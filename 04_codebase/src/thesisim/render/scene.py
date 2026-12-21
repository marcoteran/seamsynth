"""Headless playback scene of one run: world, truth, estimator layers and scores (no Qt).

The scene is the shared model of the GUI canvas and docks (REQ-GUI-024..054) and of the
future offscreen video renderer (M11). It only *reads* published bundles, after checking
each artifact against its manifest hash, and it is immutable: visualization settings can
never change a computed result (§5.1 principle 3).

Units: ENU meters, elapsed seconds, radians. Everything here is synthetic E0.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from thesisim.core.errors import ConfigError
from thesisim.evaluation.metrics import error_statistics
from thesisim.models.sensor_log import verified_artifact
from thesisim.rf.config import Transmitter
from thesisim.rf.placement import place_transmitters
from thesisim.rf.propagation import make_propagation
from thesisim.sensors.project import InertialProject, load_inertial_project
from thesisim.world.composition import World, compose_world

if TYPE_CHECKING:
    from thesisim.render.signals import RunSignals

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

SYNTHETIC_BADGE = "SYNTHETIC SIMULATION"
CATEGORIES = (
    "Ground truth",
    "Raw sensors",
    "ML models",
    "Dead reckoning",
    "Kalman family",
    "Particle",
    "Federated & MFKF",
    "Factor graph",
    "Oracle",
)
"""Layer-panel groups of REQ-GUI-026, in display order."""


def categorize(estimator: str, oracle: bool) -> str:
    """Return the REQ-GUI-026 layer group of an ``estimator_outputs`` layer name."""
    name = estimator.lower()
    if oracle:
        return "Oracle"
    if name.startswith("source:gnss"):
        return "Raw sensors"
    if name.startswith("source:"):
        return "ML models"
    if name in ("pdr_only", "pedometer"):
        return "Dead reckoning"
    if "federated" in name or name in ("thesis/fkf", "thesis/mfkf", "thesis/cafkf"):
        return "Federated & MFKF"
    if "factor_graph" in name or name == "thesis/fgo":
        return "Factor graph"
    if name.endswith("_pf") or name == "thesis/pf":
        return "Particle"
    return "Kalman family"


def _xy(value: Any) -> tuple[float, float]:
    if value is None or len(value) < 2:
        return (np.nan, np.nan)
    return (float(value[0]), float(value[1]))


def _cov2(value: Any) -> FloatArray:
    out = np.full((2, 2), np.nan)
    if value is None:
        return out
    n = len(value)
    side = int(round(n**0.5))
    if side * side == n and side >= 2:
        out[:] = np.asarray(value, dtype=float).reshape(side, side)[:2, :2]
    return out


@dataclass(frozen=True)
class TruthTrack:
    """Ground-truth body track at the truth rate (default 100 Hz)."""

    time: FloatArray
    xy: FloatArray
    heading: FloatArray
    speed: FloatArray
    segment: tuple[str, ...]
    carrying_mode: tuple[str, ...]

    def index_at(self, t: float) -> int:
        """Index of the last sample at or before ``t`` (0 before the first sample)."""
        return max(int(np.searchsorted(self.time, t, side="right")) - 1, 0)


@dataclass(frozen=True)
class Track:
    """One estimator or source layer of ``estimator_outputs.parquet``."""

    name: str
    label: str
    layer: str
    oracle: bool
    category: str
    time: FloatArray
    xy: FloatArray
    cov: FloatArray
    valid: BoolArray

    @property
    def probe(self) -> bool:
        """True for representation-probe layers (illustration only, never thesis evidence)."""
        return self.layer == "probe"

    def index_at(self, t: float) -> int:
        """Index of the last output at or before ``t``; -1 when none exists yet."""
        return int(np.searchsorted(self.time, t, side="right")) - 1


@dataclass(frozen=True)
class ErrorSeries:
    """Scored horizontal error and position NEES of one layer (``error_series.parquet``)."""

    time: FloatArray
    error: FloatArray
    nees: FloatArray


@dataclass(frozen=True)
class GammaSeries:
    """EQ-008/EQ-009 diagnostic γ of one local filter, with the frozen-boundary label."""

    estimator: str
    representation: str
    local: str
    time: FloatArray
    gamma: FloatArray
    label: str


@dataclass(frozen=True)
class PlaybackScene:
    """Immutable model of one finished run for playback; read-only views of its bundles."""

    world: World
    transmitters: tuple[Transmitter, ...]
    truth: TruthTrack
    tracks: dict[str, Track]
    errors: dict[str, ErrorSeries]
    metrics: list[dict[str, Any]]
    anees_bands: dict[str, tuple[float, float]]
    gammas: tuple[GammaSeries, ...]
    clouds: dict[str, tuple[FloatArray, list[FloatArray]]]
    events: tuple[tuple[float, str], ...]
    speed_commands: tuple[tuple[float, float], ...]
    bundles: dict[str, Path] = field(default_factory=dict)
    project: InertialProject | None = None
    signals: RunSignals | None = None
    receiver_height_m: float = 1.0
    """Median truth body height [m]; the receiver height of the canvas heatmap overlays."""

    @property
    def start(self) -> float:
        """First truth time [s]."""
        return float(self.truth.time[0])

    @property
    def end(self) -> float:
        """Last truth time [s]."""
        return float(self.truth.time[-1])

    def segment_bands(self) -> list[tuple[float, float, str]]:
        """Contiguous ``(t0, t1, segment)`` bands of the truth segment label."""
        bands: list[tuple[float, float, str]] = []
        seg, time = self.truth.segment, self.truth.time
        start = 0
        for i in range(1, len(seg) + 1):
            if i == len(seg) or seg[i] != seg[start]:
                bands.append((float(time[start]), float(time[min(i, len(seg) - 1)]), seg[start]))
                start = i
        return bands

    def segment_at(self, t: float) -> str:
        """Truth segment label at ``t``."""
        return self.truth.segment[self.truth.index_at(t)]

    def output_times(self) -> FloatArray:
        """Sorted union of all layer output times (the "one output step" grid)."""
        times = [track.time for track in self.tracks.values() if len(track.time)]
        if not times:
            return self.truth.time.copy()
        return np.unique(np.concatenate(times))

    def marks(self) -> FloatArray:
        """Sorted segment starts, scripted events and speed commands (jump targets)."""
        values = [b[0] for b in self.segment_bands()[1:]]
        values += [t for t, _ in self.events] + [t for t, _ in self.speed_commands]
        return np.unique(np.asarray(values, dtype=float)) if values else np.zeros(0)

    def with_tracks(self, extra: dict[str, Track]) -> PlaybackScene:
        """A copy with ``extra`` layers added or replaced (GUI catch-up layers, REQ-GUI-018).

        Only ``tracks`` changes: scores, metrics, diagnostics and bundles stay those of the
        published run, so an added layer is drawn but never scored here.
        """
        return replace(self, tracks={**self.tracks, **extra})

    def running_metrics(self, t: float) -> list[dict[str, Any]]:
        """Running error statistics per layer up to ``t`` (REQ-GUI-054).

        Uses ``thesisim.evaluation.metrics.error_statistics`` on the scored errors with
        ``time <= t``, so the final row equals the S5 overall scope of the same layer.
        """
        rows: list[dict[str, Any]] = []
        for name, series in self.errors.items():
            k = int(np.searchsorted(series.time, t, side="right"))
            stats = error_statistics(series.error[:k].tolist())
            track = self.tracks.get(name)
            rows.append(
                dict(
                    estimator=name,
                    label=track.label if track is not None else name,
                    category=track.category if track is not None else "",
                    current_m=float(series.error[k - 1]) if k else None,
                    rmse_m=stats["rmse_m"],
                    p75_m=stats["p75_m"],
                    n=stats["n"],
                )
            )
        return rows


def _read(bundle: Path, name: str, columns: list[str] | None = None) -> Any:
    path, _ = verified_artifact(bundle, name)
    return pq.read_table(path, columns=columns)


def _truth_height(sensor_bundle: Path) -> float:
    table = _read(sensor_bundle, "truth_log.parquet", ["body_position_enu_m"]).to_pydict()
    heights = [p[2] for p in table["body_position_enu_m"] if p is not None and len(p) >= 3]
    finite = [h for h in heights if np.isfinite(h)]
    return float(np.median(finite)) if finite else 1.0


def _truth(sensor_bundle: Path) -> TruthTrack:
    table = _read(
        sensor_bundle,
        "truth_log.parquet",
        [
            "time_s",
            "body_position_enu_m",
            "body_heading_rad",
            "horizontal_speed_mps",
            "segment_label",
            "carrying_mode",
        ],
    ).to_pydict()
    return TruthTrack(
        time=np.asarray(table["time_s"], dtype=float),
        xy=np.asarray([_xy(p) for p in table["body_position_enu_m"]], dtype=float),
        heading=np.asarray(table["body_heading_rad"], dtype=float),
        speed=np.asarray(table["horizontal_speed_mps"], dtype=float),
        segment=tuple(str(s) for s in table["segment_label"]),
        carrying_mode=tuple(str(s) for s in table["carrying_mode"]),
    )


def _tracks(estimation_bundle: Path) -> dict[str, Track]:
    table = _read(
        estimation_bundle,
        "estimator_outputs.parquet",
        [
            "estimator",
            "label",
            "layer",
            "oracle",
            "time_s",
            "valid",
            "position_enu_m",
            "covariance_m2",
        ],
    ).to_pydict()
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(table["estimator"]):
        groups.setdefault(str(name), []).append(i)
    return {name: _track(name, table, rows) for name, rows in groups.items()}


def _track(name: str, table: dict[str, list[Any]], rows: list[int]) -> Track:
    order = sorted(rows, key=lambda i: table["time_s"][i])
    first = order[0]
    oracle = bool(table["oracle"][first])
    return Track(
        name=name,
        label=str(table["label"][first]),
        layer=str(table["layer"][first]),
        oracle=oracle,
        category=categorize(name, oracle),
        time=np.asarray([table["time_s"][i] for i in order], dtype=float),
        xy=np.asarray([_xy(table["position_enu_m"][i]) for i in order], dtype=float),
        cov=np.asarray([_cov2(table["covariance_m2"][i]) for i in order], dtype=float),
        valid=np.asarray([bool(table["valid"][i]) for i in order], dtype=bool),
    )


def track_from_rows(name: str, rows: list[dict[str, Any]]) -> Track:
    """A layer built from ``estimator_outputs`` rows held in memory (the GUI catch-up).

    The same construction as a layer read from ``estimator_outputs.parquet``.

    Raises:
        ConfigError: if ``rows`` is empty.
    """
    if not rows:
        raise ConfigError(f"{name}: no output rows yet")
    columns = ("label", "layer", "oracle", "time_s", "valid", "position_enu_m", "covariance_m2")
    table = {c: [r[c] for r in rows] for c in columns}
    return _track(name, table, list(range(len(rows))))


def _errors(evaluation_bundle: Path) -> dict[str, ErrorSeries]:
    table = _read(
        evaluation_bundle, "error_series.parquet", ["estimator", "time_s", "error_m", "nees"]
    )
    data = table.to_pydict()
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(data["estimator"]):
        groups.setdefault(str(name), []).append(i)
    out: dict[str, ErrorSeries] = {}
    for name, rows in groups.items():
        order = sorted(rows, key=lambda i: data["time_s"][i])
        out[name] = ErrorSeries(
            time=np.asarray([data["time_s"][i] for i in order], dtype=float),
            error=np.asarray([data["error_m"][i] for i in order], dtype=float),
            nees=np.asarray(
                [np.nan if data["nees"][i] is None else data["nees"][i] for i in order], dtype=float
            ),
        )
    return out


def _gammas(estimation_bundle: Path) -> tuple[GammaSeries, ...]:
    data = _read(estimation_bundle, "observability_diagnostics.parquet").to_pydict()
    groups: dict[tuple[str, str, str], list[int]] = {}
    for i in range(len(data["estimator"])):
        key = (str(data["estimator"][i]), str(data["representation"][i]), str(data["local"][i]))
        groups.setdefault(key, []).append(i)
    out = []
    for (estimator, representation, local), rows in sorted(groups.items()):
        order = sorted(rows, key=lambda i: data["time_s"][i])
        out.append(
            GammaSeries(
                estimator=estimator,
                representation=representation,
                local=local,
                time=np.asarray([data["time_s"][i] for i in order], dtype=float),
                gamma=np.asarray(
                    [np.nan if data["gamma"][i] is None else data["gamma"][i] for i in order],
                    dtype=float,
                ),
                label=str(data["label"][order[0]]),
            )
        )
    return tuple(out)


def _clouds(estimation_bundle: Path) -> dict[str, tuple[FloatArray, list[FloatArray]]]:
    manifest = json.loads((estimation_bundle / "run_manifest.json").read_text(encoding="utf-8"))
    if "particle_cloud.parquet" not in manifest.get("artifact_hashes", {}):
        return {}
    data = _read(estimation_bundle, "particle_cloud.parquet").to_pydict()
    out: dict[str, tuple[list[float], list[FloatArray]]] = {}
    for i, name in enumerate(data["estimator"]):
        times, points = out.setdefault(str(name), ([], []))
        times.append(float(data["time_s"][i]))
        points.append(np.column_stack([data["x"][i], data["y"][i]]).astype(float))
    return {k: (np.asarray(t, dtype=float), p) for k, (t, p) in out.items()}


def _metrics(
    evaluation_bundle: Path,
) -> tuple[list[dict[str, Any]], dict[str, tuple[float, float]]]:
    rows = _read(evaluation_bundle, "run_metrics.parquet").to_pylist()
    bands = {
        str(r["estimator"]): (float(r["anees_band_low"]), float(r["anees_band_high"]))
        for r in rows
        if r["scope_kind"] == "overall"
        and r["anees_band_low"] is not None
        and r["anees_band_high"] is not None
    }
    return rows, bands


def _events(evaluation_bundle: Path) -> tuple[tuple[float, str], ...]:
    rows = _read(evaluation_bundle, "transition_events.parquet", ["event_kind", "event", "onset_s"])
    seen = {(float(r["onset_s"]), f"{r['event_kind']}: {r['event']}") for r in rows.to_pylist()}
    return tuple(sorted(seen))


def transmitters_of(world: World, project: InertialProject) -> tuple[Transmitter, ...]:
    """Placed radios of ``project`` (none when the project has no radio block)."""
    if project.radio is None:
        return ()
    model = make_propagation(project.radio.propagation)
    return tuple(sorted(place_transmitters(world, project.radio.radios, model), key=lambda t: t.id))


def load_scene(
    sensor_bundle: Path,
    estimation_bundle: Path,
    evaluation_bundle: Path,
    model_bundle: Path | None = None,
    *,
    signals: bool = True,
) -> PlaybackScene:
    """Load a finished run for playback, verifying every artifact against its manifest.

    Args:
        sensor_bundle: S3 bundle (truth log, saved project with world and speed commands).
        estimation_bundle: S4 estimation bundle (layers, diagnostics, particle clouds).
        evaluation_bundle: S5 evaluation bundle scored on the two bundles above.
        model_bundle: Optional S4 model bundle the estimation consumed (ML-output panel).
        signals: Also read the block-2 panel series (``thesisim.render.signals``).

    Raises:
        ConfigError: on a missing or hash-mismatched artifact, or bundles of different runs.
    """
    manifest = json.loads((evaluation_bundle / "run_manifest.json").read_text(encoding="utf-8"))
    scored = manifest.get("source_input_sha256", {})
    pairs = (
        (sensor_bundle, "truth_log.parquet"),
        (estimation_bundle, "estimator_outputs.parquet"),
    )
    for bundle, name in pairs:
        if scored.get(name) != verified_artifact(bundle, name)[1]:
            raise ConfigError(
                f"{evaluation_bundle}: this evaluation was not scored on {bundle.name}; "
                "choose the three bundles of the same run"
            )
    project = load_inertial_project(sensor_bundle / "project.thesisim.yaml")
    world = compose_world(project.world)
    metrics, bands = _metrics(evaluation_bundle)
    transmitters = transmitters_of(world, project)
    run_signals = None
    if signals:
        from thesisim.render.signals import load_signals

        run_signals = load_signals(
            sensor_bundle,
            estimation_bundle,
            model_bundle,
            ((t.id, t.technology) for t in transmitters),
        )
    bundles = dict(
        sensors=sensor_bundle, estimation=estimation_bundle, evaluation=evaluation_bundle
    )
    if model_bundle is not None:
        bundles["models"] = model_bundle
    return PlaybackScene(
        world=world,
        transmitters=transmitters,
        truth=_truth(sensor_bundle),
        tracks=_tracks(estimation_bundle),
        errors=_errors(evaluation_bundle),
        metrics=metrics,
        anees_bands=bands,
        gammas=_gammas(estimation_bundle),
        clouds=_clouds(estimation_bundle),
        events=_events(evaluation_bundle),
        speed_commands=tuple((e.time.value, e.speed.value) for e in project.controls.events),
        bundles=bundles,
        project=project,
        signals=run_signals,
        receiver_height_m=_truth_height(sensor_bundle),
    )
