"""Truth-free, receipt-ordered event stream of one sensor log (REQ-EST-007, ADR-051).

The stream is built from two hash-verified products only:

- the sensor bundle's ``sensor_log.parquet`` (through the M5 reader's column and product
  guard, so truth or audit tables are refused);
- optionally an M5 ``model_outputs.parquet`` whose manifest names the same sensor-log hash.

From the bundle's saved project it reads only the S1 map knowledge a phone user also has:
the ``world`` block (floor plans and geodetic anchor) and the magnetic reference date, for
the IGRF declination and intensity. The pedestrian route, gait, device, faults and every
truth or audit product stay unread.

Events are processed at their report (receipt) time. Heading and dwell epochs are
``k / rate`` for ``k >= 1``; each uses only reports received in ``(t - window, t]``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import yaml
from pydantic import Field

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError, LeakageError
from thesisim.core.provenance import PhysicalParameter
from thesisim.estimation.interface import FloatArray, wrap
from thesisim.magnetic.field import reference_field
from thesisim.models.preprocessing import android_orientation_deg
from thesisim.models.sensor_log import SENSOR_LOG, SensorLog, verified_artifact
from thesisim.world.composition import World, WorldConfig, compose_world
from thesisim.world.materials import quantity

MODEL_OUTPUTS = "model_outputs.parquet"


@dataclass(frozen=True, slots=True)
class GnssEvent:
    """One GNSS report; ``position`` is None for a no-fix report."""

    time_s: float
    measured_s: float
    valid: bool
    position: tuple[float, float] | None
    sigma_m: float | None
    satellites_in_view: int
    satellites_in_use: int
    cn0_dbhz: float | None


@dataclass(frozen=True, slots=True)
class FixEvent:
    """One valid M5 model output (ML model, dummy, kNN or multilateration)."""

    time_s: float
    measured_s: float
    source: str
    label: str
    position: tuple[float, float]
    covariance: tuple[float, float, float, float] | None


@dataclass(frozen=True, slots=True)
class StepEvent:
    """One PDR displacement: measured heading, step length and ENU increment."""

    time_s: float
    measured_s: float
    dx: float
    dy: float
    heading_rad: float
    length_m: float
    count: int
    interval_s: float


@dataclass(frozen=True, slots=True)
class HeadingEvent:
    """Magnetometer walking-heading epoch with its disturbance verdict.

    ``heading_rad`` is None when Android's ``getRotationMatrix`` would fail. ``disturbed``
    is the magnetic-disturbance gate; ``yaw_rate_radps`` is the mean vertical gyro rate of
    the window (gravity direction from the window-mean accelerometer).
    """

    time_s: float
    heading_rad: float | None
    field_ut: float | None
    field_std_ut: float | None
    disturbed: bool
    yaw_rate_radps: float | None
    dwelling: bool


@dataclass(frozen=True, slots=True)
class VioEvent:
    """One VIO-like relative displacement (ENU m) and yaw increment (rad)."""

    time_s: float
    dx: float
    dy: float
    dyaw: float


Event = GnssEvent | FixEvent | StepEvent | HeadingEvent | VioEvent
_ORDER = {GnssEvent: 0, FixEvent: 1, StepEvent: 2, VioEvent: 3, HeadingEvent: 4}


def event_order(event: Event) -> tuple[float, int, str]:
    """Stable receipt order: report time, then a fixed kind order, then the source name."""
    source = event.source if isinstance(event, FixEvent) else ""
    return (event.time_s, _ORDER[type(event)], source)


class HeadingConfig(ConfigModel):
    """Declared magnetometer-heading and dwell parameters (ADR-051).

    The heading is ENU yaw of the device y axis from Android's ``getOrientation``
    azimuth, corrected by the IGRF declination, plus a declared walking-heading offset. It
    uses only the measured azimuth, never the vertical-component formula of BLK-005.
    """

    rate_hz: float = Field(default=2.0, gt=0, le=50)
    window_s: float = Field(default=0.5, gt=0, le=10)
    walking_heading_offset: PhysicalParameter
    intensity_tolerance: PhysicalParameter
    field_std_limit: PhysicalParameter
    dwell_after: PhysicalParameter


@dataclass(frozen=True, slots=True)
class Site:
    """S1 map knowledge read from the saved project: world, declination, intensity."""

    world: World | None
    declination_rad: float
    intensity_ut: float
    simulation_date: str


def site_from_bundle(bundle: Path, *, compose: bool = True) -> Site:
    """Read only the world block and the magnetic date from ``project.thesisim.yaml``."""
    path, _ = verified_artifact(bundle, "project.thesisim.yaml")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "world" not in raw:
        raise ConfigError(f"{path}: the saved project has no world block")
    world_config = WorldConfig.model_validate_json(json.dumps(raw["world"]))
    try:
        date = str(raw["magnetic"]["simulation_date"])
    except (KeyError, TypeError) as exc:
        raise ConfigError(f"{path}: no magnetic simulation_date for the reference field") from exc
    reference = reference_field(world_config.geodesy.anchor.position(), date)
    return Site(
        world=compose_world(world_config) if compose else None,
        declination_rad=reference.declination_rad,
        intensity_ut=reference.intensity_ut,
        simulation_date=date,
    )


@dataclass(frozen=True, slots=True)
class VectorSeries:
    """Receipt-ordered three-axis reports (report time, value N x 3)."""

    report_time_s: FloatArray
    value: FloatArray

    def cut(self, start: float, end: float) -> FloatArray:
        """Values received in ``(start, end]``."""
        i = int(np.searchsorted(self.report_time_s, start, side="right"))
        j = int(np.searchsorted(self.report_time_s, end, side="right"))
        return self.value[i:j]


@dataclass(frozen=True, slots=True)
class EstimationInputs:
    """Verified sensor log, model outputs and the derived event stream."""

    sensor_log: SensorLog
    gyroscope: VectorSeries
    accelerometer: VectorSeries
    magnetometer: VectorSeries
    events: tuple[Event, ...]
    model_sources: tuple[str, ...]
    model_bundle_sha256: str | None
    last_report_s: float
    context: tuple[tuple[float, str, float], ...]


def _series(table: Any, kind: str) -> VectorSeries:
    rows = table.filter(pc.equal(table.column("sensor"), kind))
    if rows.num_rows == 0:
        return VectorSeries(np.empty(0), np.empty((0, 3)))
    return VectorSeries(
        rows.column("report_time_s").to_numpy(),
        np.asarray(rows.column("value").to_pylist(), dtype=np.float64),
    )


def _rows(table: Any, kind: str, columns: list[str]) -> list[dict[str, Any]]:
    rows = table.filter(pc.equal(table.column("sensor"), kind))
    present = [c for c in columns if c in table.schema.names]
    return list(rows.select(present).to_pylist()) if rows.num_rows else []


def _gnss_events(table: Any) -> list[GnssEvent]:
    events = []
    for r in _rows(table, "gnss", ["report_time_s", "timestamp_s", "value", "gnss"]):
        q = r["gnss"]
        value = r["value"]
        events.append(
            GnssEvent(
                time_s=float(r["report_time_s"]),
                measured_s=float(r["timestamp_s"]),
                valid=bool(q["valid"]),
                position=(float(value[0]), float(value[1])) if q["valid"] and value else None,
                sigma_m=q["horizontal_sigma_m"],
                satellites_in_view=int(q["satellites_in_view"]),
                satellites_in_use=int(q["satellites_in_use"]),
                cn0_dbhz=q["mean_cn0_dbhz"],
            )
        )
    return events


def _step_events(table: Any) -> list[StepEvent]:
    events: list[StepEvent] = []
    previous: float | None = None
    for r in _rows(table, "pdr", ["report_time_s", "timestamp_s", "value", "odometry"]):
        o = r["odometry"]
        measured = float(r["timestamp_s"])
        events.append(
            StepEvent(
                time_s=float(r["report_time_s"]),
                measured_s=measured,
                dx=float(r["value"][0]),
                dy=float(r["value"][1]),
                heading_rad=float(o["heading_rad"]),
                length_m=float(o["step_length_m"]),
                count=int(o["step_count"]),
                interval_s=0.0 if previous is None else max(measured - previous, 0.0),
            )
        )
        previous = measured
    return events


def _vio_events(table: Any) -> list[VioEvent]:
    return [
        VioEvent(
            time_s=float(r["report_time_s"]),
            dx=float(r["value"][0]),
            dy=float(r["value"][1]),
            dyaw=float(r["value"][2]),
        )
        for r in _rows(table, "vio", ["report_time_s", "value"])
    ]


def _context(table: Any) -> tuple[tuple[float, str, float], ...]:
    return tuple(
        (float(r["report_time_s"]), str(r["channel_id"]), float(r["value"][0]))
        for r in _rows(table, "context", ["report_time_s", "channel_id", "value"])
    )


def read_model_fixes(
    model_bundle: Path, sensor_sha256: str
) -> tuple[list[FixEvent], tuple[str, ...], str]:
    """Valid M5 outputs of a model bundle built on the same sensor log."""
    path, digest = verified_artifact(model_bundle, MODEL_OUTPUTS)
    manifest = json.loads((model_bundle / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("source_sensor_log_sha256") != sensor_sha256:
        raise LeakageError(f"{model_bundle}: model outputs were produced on another sensor log")
    table = pq.read_table(path)
    product = (table.schema.metadata or {}).get(b"thesisim.product", b"").decode()
    if "truth" in product.lower() or "audit" in product.lower():
        raise LeakageError(f"Refusing {product!r} as model outputs")
    fixes: list[FixEvent] = []
    sources: set[str] = set()
    for r in table.to_pylist():
        sources.add(str(r["model"]))
        if not r["valid"]:
            continue
        cov = r["covariance_m2"]
        fixes.append(
            FixEvent(
                time_s=float(r["report_time_s"]),
                measured_s=float(r["time_s"]),
                source=str(r["model"]),
                label=str(r["label"]),
                position=(float(r["position_enu_m"][0]), float(r["position_enu_m"][1])),
                covariance=tuple(float(v) for v in cov) if cov else None,  # type: ignore[arg-type]
            )
        )
    return fixes, tuple(sorted(sources)), digest


def heading_events(
    gyro: VectorSeries,
    accel: VectorSeries,
    mag: VectorSeries,
    steps: list[StepEvent],
    config: HeadingConfig,
    site: Site,
    last_report_s: float,
) -> list[HeadingEvent]:
    """Causal magnetometer heading, disturbance gate, vertical gyro rate and dwell flag."""
    if config.walking_heading_offset.unit != "rad":
        raise ConfigError("walking_heading_offset must be in rad")
    offset = config.walking_heading_offset.value
    tolerance = quantity(config.intensity_tolerance, "uT", positive=True)
    std_limit = quantity(config.field_std_limit, "uT", positive=True)
    dwell_after = quantity(config.dwell_after, "s", positive=True)
    step_reports = np.asarray([s.time_s for s in steps], dtype=np.float64)
    events: list[HeadingEvent] = []
    count = int(math.floor(last_report_s * config.rate_hz + 1e-9))
    for k in range(1, count + 1):
        t = k / config.rate_hz
        start = t - config.window_s
        a = accel.cut(start, t)
        m = mag.cut(start, t)
        g = gyro.cut(start, t)
        gravity = a.mean(axis=0) if len(a) else None
        heading: float | None = None
        field: float | None = None
        spread: float | None = None
        if gravity is not None and len(m):
            magnitudes = np.linalg.norm(m, axis=1)
            field = float(magnitudes.mean())
            spread = float(magnitudes.std())
            angles = android_orientation_deg(gravity, m.mean(axis=0))
            if angles is not None:
                azimuth = math.radians(float(angles[0])) + site.declination_rad
                heading = wrap(math.pi / 2 - azimuth + offset)
        disturbed = (
            heading is None
            or field is None
            or abs(field - site.intensity_ut) > tolerance
            or (spread is not None and spread > std_limit)
        )
        rate: float | None = None
        if gravity is not None and len(g) and np.linalg.norm(gravity) > 0:
            up = gravity / np.linalg.norm(gravity)
            rate = float(g.mean(axis=0) @ up)
        last = int(np.searchsorted(step_reports, t, side="right"))
        last_step = step_reports[last - 1] if last else None
        dwelling = last_step is None or t - float(last_step) > dwell_after
        events.append(
            HeadingEvent(
                time_s=t,
                heading_rad=heading,
                field_ut=field,
                field_std_ut=spread,
                disturbed=bool(disturbed),
                yaw_rate_radps=rate,
                dwelling=bool(dwelling),
            )
        )
    return events


def load_inputs(
    sensor_bundle: Path,
    heading: HeadingConfig,
    site: Site,
    model_bundle: Path | None = None,
) -> EstimationInputs:
    """Verify, read and merge the truth-free inputs of one estimation run."""
    path, digest = verified_artifact(sensor_bundle, SENSOR_LOG)
    table = pq.read_table(path)
    log = SensorLog.from_table(table, digest)
    gyro = _series(table, "gyroscope")
    accel = _series(table, "accelerometer")
    mag = _series(table, "magnetometer")
    steps = _step_events(table)
    events: list[Event] = [*_gnss_events(table), *steps, *_vio_events(table)]
    sources: tuple[str, ...] = ()
    model_sha: str | None = None
    if model_bundle is not None:
        fixes, sources, model_sha = read_model_fixes(model_bundle, digest)
        events.extend(fixes)
    events.extend(heading_events(gyro, accel, mag, steps, heading, site, log.last_report_s))
    events.sort(key=event_order)
    return EstimationInputs(
        sensor_log=log,
        gyroscope=gyro,
        accelerometer=accel,
        magnetometer=mag,
        events=tuple(events),
        model_sources=sources,
        model_bundle_sha256=model_sha,
        last_report_s=log.last_report_s,
        context=_context(table),
    )
