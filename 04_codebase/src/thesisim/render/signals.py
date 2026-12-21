"""Headless series behind the M8 block-2 live panels (REQ-GUI-043..049, 051..053); no Qt.

Every series is read from published, hash-verified bundles of one run, through the same
readers the stages use, so the panels show exactly what the estimators received:

- radio, GNSS, step/PDR and magnetometer-heading series come from
  ``thesisim.estimation.events.load_inputs`` with the run's saved heading configuration
  (the truth-free S3 sensor log; nothing here reads ``truth_log.parquet``);
- ML model outputs, confidences and invalid reasons come from ``model_outputs.parquet``;
- detector posteriors from ``detector_outputs.parquet``;
- IMM mode probabilities and factor-graph window diagnostics from the ``diagnostics``
  column of ``estimator_outputs.parquet``;
- compute time from ``estimator_timing.json`` and ``model_timing.json`` (wall clock on the
  machine that ran the stage, never deterministic);
- the preprocessing preview re-runs ``thesisim.models.preprocessing.Pipeline`` on the
  sensor-log window at the playhead with a declared display pipeline (the EXP-ML-07 RSS
  encoding preset and the convention-free magnetic magnitude).

Everything is synthetic E0 and display-only.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import yaml

from thesisim.core.errors import ConfigError
from thesisim.estimation.events import (
    GnssEvent,
    HeadingEvent,
    StepEvent,
    load_inputs,
    site_from_bundle,
)
from thesisim.estimation.transition import STATES
from thesisim.models.interface import InputSpec, Stage
from thesisim.models.preprocessing import (
    MagneticBlock,
    Pipeline,
    PipelineConfig,
    RssBlock,
    RssEncoding,
)
from thesisim.models.sensor_log import SensorLog, verified_artifact
from thesisim.render.scene import FloatArray

PREVIEW_WINDOW_S = 2.0
"""Causal window of the preprocessing preview [s] (the default dummy-model window)."""
PREVIEW_NOTE = (
    "Display pipeline: last RSS per transmitter in the 2 s causal window, EXP-ML-07 "
    "exponential encoding preset, plus the convention-free magnetic magnitude; it previews "
    "preprocessing only and is not the input of any default model (the default models are "
    "DUMMY oracle-error models)."
)
TIMING_NOTE = "Wall-clock time on the machine that ran the stage; not deterministic."

npt_bool = np.ndarray[tuple[int, ...], np.dtype[np.bool_]]
"""Boolean array alias of this module."""


@dataclass(frozen=True)
class RadioSeries:
    """Reported RSSI of one transmitter (receipt time order)."""

    technology: str
    time: FloatArray
    rssi_dbm: FloatArray


@dataclass(frozen=True)
class GnssSeries:
    """GNSS reports: reported 1σ (NaN without a fix) and satellite counts."""

    time: FloatArray
    valid: npt_bool
    sigma_m: FloatArray
    satellites_in_view: FloatArray
    satellites_in_use: FloatArray


@dataclass(frozen=True)
class HeadingSeries:
    """Magnetometer heading epochs of the estimators (ADR-051, ADR-059)."""

    time: FloatArray
    heading_rad: FloatArray
    field_ut: FloatArray
    disturbed: npt_bool
    reference_ut: float


@dataclass(frozen=True)
class StepSeries:
    """PDR steps: report time, step length, measured heading and cumulative count."""

    time: FloatArray
    length_m: FloatArray
    heading_rad: FloatArray
    count: FloatArray


@dataclass(frozen=True)
class ModelSeries:
    """One S4 model: reported horizontal 1σ, confidence and invalid reasons."""

    label: str
    time: FloatArray
    valid: npt_bool
    sigma_m: FloatArray
    confidence: FloatArray
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class DetectorSeries:
    """One context detector: posterior over ``STATES`` and its decision per epoch."""

    kind: str
    posterior_kind: str
    time: FloatArray
    posterior: FloatArray
    label: tuple[str, ...]


@dataclass(frozen=True)
class ModeSeries:
    """Mode probabilities of one multiple-model estimator."""

    modes: tuple[str, ...]
    time: FloatArray
    probability: FloatArray


@dataclass(frozen=True)
class GraphSeries:
    """Fixed-lag factor-graph window diagnostics per output.

    ``residual_cost[kind]`` (robust-weighted ``sum w ||L^T r||^2``, dimensionless; the kinds
    add up to ``cost``) and ``residual_sq[kind]`` (unweighted ``sum ||L^T r||^2``) are the
    residuals by factor type after each solve: 0 where the kind is absent from the window,
    NaN for outputs written before these diagnostics existed (REQ-FIG-024).
    """

    time: FloatArray
    nodes: FloatArray
    factors: dict[str, FloatArray]
    iterations: FloatArray
    cost: FloatArray
    marginalised: FloatArray
    residual_cost: dict[str, FloatArray] = field(default_factory=dict)
    residual_sq: dict[str, FloatArray] = field(default_factory=dict)


@dataclass(frozen=True)
class TimingRow:
    """Per-call wall-clock statistics of one estimator or model."""

    name: str
    stage: str
    calls: int
    mean_ms: float
    p95_ms: float
    max_ms: float


@dataclass(frozen=True)
class RunSignals:
    """All block-2 panel series of one run (immutable, display-only)."""

    radio: dict[str, RadioSeries]
    gnss: GnssSeries
    heading: HeadingSeries
    steps: StepSeries
    models: dict[str, ModelSeries]
    detectors: dict[str, DetectorSeries]
    modes: dict[str, ModeSeries]
    graphs: dict[str, GraphSeries]
    timing: tuple[TimingRow, ...]
    sensor_log: SensorLog
    transmitters: tuple[tuple[str, str], ...]
    """``(transmitter_id, technology)`` pairs in scene order (preview columns)."""
    _pipeline: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    def preview(self, t: float) -> tuple[Stage, ...]:
        """Preprocessing stages at playback time ``t`` [s]; empty before any report."""
        pipeline = self._pipeline.get("pipeline")
        if pipeline is None:
            pipeline = self._pipeline["pipeline"] = preview_pipeline(self.transmitters)
        if t <= 0:
            return ()
        return pipeline.run(self.sensor_log.window(t, PREVIEW_WINDOW_S)).trace


def preview_pipeline(transmitters: Iterable[tuple[str, str]]) -> Pipeline:
    """The declared display pipeline of the preprocessing preview (see ``PREVIEW_NOTE``).

    Args:
        transmitters: ``(transmitter_id, technology)`` pairs; technology ``ble`` or ``wifi``.
    """
    pairs = tuple(transmitters)
    ids = tuple(i for i, _ in pairs)
    raw = yaml.safe_load(files("thesisim.presets").joinpath("models.yaml").read_text("utf-8"))
    encoding = RssEncoding.model_validate(raw["exp_ml_07_encoding"])
    technologies: tuple[Literal["ble", "wifi"], ...] = tuple(
        t for t in ("ble", "wifi") if any(tech == t for _, tech in pairs)
    )
    blocks: list[RssBlock | MagneticBlock] = []
    if ids:
        blocks.append(
            RssBlock(
                technologies=technologies,
                transmitter_ids=ids,
                aggregation="last",
                encoding=encoding,
            )
        )
    blocks.append(MagneticBlock(features=("magnitude",)))
    config = PipelineConfig(blocks=tuple(blocks))
    modalities: tuple[Any, ...] = (*technologies, "magnetic", "accelerometer")
    spec = InputSpec(
        modalities=modalities,
        transmitter_ids=ids,
        window_s=PREVIEW_WINDOW_S,
        rate_hz=1.0,
    )
    return Pipeline(config, spec, None)


def _optional(value: Any) -> float:
    return float("nan") if value is None else float(value)


def _radio(log: SensorLog) -> dict[str, RadioSeries]:
    radio = log.radio
    out: dict[str, RadioSeries] = {}
    for tx in sorted(set(radio.transmitter_id.tolist())):
        rows = radio.transmitter_id == tx
        out[tx] = RadioSeries(
            technology=str(radio.technology[rows][0]),
            time=np.asarray(radio.report_time_s[rows], dtype=float),
            rssi_dbm=np.asarray(radio.rssi_dbm[rows], dtype=float),
        )
    return out


def _gnss(events: list[GnssEvent]) -> GnssSeries:
    return GnssSeries(
        time=np.asarray([e.time_s for e in events], dtype=float),
        valid=np.asarray([e.valid for e in events], dtype=bool),
        sigma_m=np.asarray([_optional(e.sigma_m) for e in events], dtype=float),
        satellites_in_view=np.asarray([e.satellites_in_view for e in events], dtype=float),
        satellites_in_use=np.asarray([e.satellites_in_use for e in events], dtype=float),
    )


def _heading(events: list[HeadingEvent], reference_ut: float) -> HeadingSeries:
    return HeadingSeries(
        time=np.asarray([e.time_s for e in events], dtype=float),
        heading_rad=np.asarray([_optional(e.heading_rad) for e in events], dtype=float),
        field_ut=np.asarray([_optional(e.field_ut) for e in events], dtype=float),
        disturbed=np.asarray([e.disturbed for e in events], dtype=bool),
        reference_ut=reference_ut,
    )


def _steps(events: list[StepEvent]) -> StepSeries:
    return StepSeries(
        time=np.asarray([e.time_s for e in events], dtype=float),
        length_m=np.asarray([e.length_m for e in events], dtype=float),
        heading_rad=np.asarray([e.heading_rad for e in events], dtype=float),
        count=np.asarray([e.count for e in events], dtype=float),
    )


def _sigma(covariance: Any) -> float:
    if covariance is None or len(covariance) < 4:
        return float("nan")
    side = int(round(len(covariance) ** 0.5))
    if side * side != len(covariance):
        return float("nan")
    cov = np.asarray(covariance, dtype=float).reshape(side, side)
    return float(np.sqrt(max(cov[0, 0] + cov[1, 1], 0.0) / 2.0))


def _models(model_bundle: Path) -> dict[str, ModelSeries]:
    path, _ = verified_artifact(model_bundle, "model_outputs.parquet")
    rows = pq.read_table(
        path, columns=["model", "label", "time_s", "valid", "covariance_m2", "confidence", "reason"]
    ).to_pylist()
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["model"]), []).append(row)
    out: dict[str, ModelSeries] = {}
    for name, items in sorted(groups.items()):
        items.sort(key=lambda r: r["time_s"])
        out[name] = ModelSeries(
            label=str(items[0]["label"]),
            time=np.asarray([r["time_s"] for r in items], dtype=float),
            valid=np.asarray([bool(r["valid"]) for r in items], dtype=bool),
            sigma_m=np.asarray(
                [_sigma(r["covariance_m2"]) if r["valid"] else np.nan for r in items], dtype=float
            ),
            confidence=np.asarray([_optional(r["confidence"]) for r in items], dtype=float),
            reasons=tuple(str(r["reason"] or "") for r in items),
        )
    return out


def _detectors(estimation_bundle: Path) -> dict[str, DetectorSeries]:
    path, _ = verified_artifact(estimation_bundle, "detector_outputs.parquet")
    rows = pq.read_table(
        path, columns=["detector", "kind", "time_s", "label", "posterior", "posterior_kind"]
    ).to_pylist()
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["detector"]), []).append(row)
    out: dict[str, DetectorSeries] = {}
    for name, items in sorted(groups.items()):
        items.sort(key=lambda r: r["time_s"])
        posterior = np.full((len(items), len(STATES)), np.nan)
        for i, r in enumerate(items):
            if r["posterior"] is not None and len(r["posterior"]) == len(STATES):
                posterior[i] = r["posterior"]
        out[name] = DetectorSeries(
            kind=str(items[0]["kind"]),
            posterior_kind=str(items[0]["posterior_kind"]),
            time=np.asarray([r["time_s"] for r in items], dtype=float),
            posterior=posterior,
            label=tuple(str(r["label"]) for r in items),
        )
    return out


def _diagnostics(
    estimation_bundle: Path,
) -> tuple[dict[str, ModeSeries], dict[str, GraphSeries]]:
    path, _ = verified_artifact(estimation_bundle, "estimator_outputs.parquet")
    table = pq.read_table(path, columns=["estimator", "time_s", "diagnostics"]).to_pydict()
    modes: dict[str, list[tuple[float, dict[str, float]]]] = {}
    graphs: dict[str, list[tuple[float, dict[str, Any]]]] = {}
    for name, t, text in zip(
        table["estimator"], table["time_s"], table["diagnostics"], strict=True
    ):
        if not text:
            continue
        diag = json.loads(text)
        if not isinstance(diag, dict):
            continue
        if isinstance(diag.get("mode_probabilities"), dict):
            modes.setdefault(str(name), []).append(
                (float(t), {str(k): float(v) for k, v in diag["mode_probabilities"].items()})
            )
        elif isinstance(diag.get("model_probs"), list):
            probs = diag["model_probs"]
            modes.setdefault(str(name), []).append(
                (float(t), {f"model {i + 1}": float(v) for i, v in enumerate(probs)})
            )
        if "nodes" in diag and isinstance(diag.get("factors"), dict):
            graphs.setdefault(str(name), []).append((float(t), diag))
    mode_out: dict[str, ModeSeries] = {}
    for name, items in sorted(modes.items()):
        items.sort(key=lambda x: x[0])
        labels = tuple(sorted({k for _, d in items for k in d}))
        mode_out[name] = ModeSeries(
            modes=labels,
            time=np.asarray([t for t, _ in items], dtype=float),
            probability=np.asarray(
                [[d.get(k, np.nan) for k in labels] for _, d in items], dtype=float
            ),
        )
    graph_out: dict[str, GraphSeries] = {}
    for name, entries in sorted(graphs.items()):
        entries.sort(key=lambda x: x[0])
        kinds = sorted({k for _, d in entries for k in d["factors"]})
        graph_out[name] = GraphSeries(
            time=np.asarray([t for t, _ in entries], dtype=float),
            nodes=np.asarray([_optional(d.get("nodes")) for _, d in entries], dtype=float),
            factors={
                k: np.asarray([float(d["factors"].get(k, 0)) for _, d in entries], dtype=float)
                for k in kinds
            },
            iterations=np.asarray(
                [_optional(d.get("iterations")) for _, d in entries], dtype=float
            ),
            cost=np.asarray([_optional(d.get("cost")) for _, d in entries], dtype=float),
            marginalised=np.asarray(
                [_optional(d.get("marginalised")) for _, d in entries], dtype=float
            ),
            residual_cost=_by_kind(entries, "residual_cost"),
            residual_sq=_by_kind(entries, "residual_sq"),
        )
    return mode_out, graph_out


def _by_kind(entries: list[tuple[float, dict[str, Any]]], key: str) -> dict[str, FloatArray]:
    """Per-kind series of a ``{kind: value}`` diagnostic (0 if absent, NaN if not logged)."""
    logged = [d.get(key) if isinstance(d.get(key), dict) else None for _, d in entries]
    kinds = sorted({k for d in logged if d is not None for k in d})
    return {
        k: np.asarray([np.nan if d is None else float(d.get(k, 0.0)) for d in logged], dtype=float)
        for k in kinds
    }


def _timing(bundle: Path, name: str, key: str, stage: str) -> list[TimingRow]:
    path, _ = verified_artifact(bundle, name)
    data = json.loads(path.read_text(encoding="utf-8")).get(key, {})
    rows = []
    for item, stats in sorted(data.items()):
        if not isinstance(stats, dict) or not stats.get("calls"):
            continue
        rows.append(
            TimingRow(
                name=str(item),
                stage=stage,
                calls=int(stats["calls"]),
                mean_ms=float(stats.get("mean_ms", np.nan)),
                p95_ms=float(stats.get("p95_ms", np.nan)),
                max_ms=float(stats.get("max_ms", np.nan)),
            )
        )
    return rows


def load_signals(
    sensor_bundle: Path,
    estimation_bundle: Path,
    model_bundle: Path | None = None,
    transmitters: Iterable[tuple[str, str]] = (),
) -> RunSignals:
    """Read every block-2 panel series of one run from its verified bundles.

    Args:
        sensor_bundle: S3 sensor bundle (truth-free sensor log and saved project).
        estimation_bundle: S4 estimation bundle of the same run.
        model_bundle: S4 model bundle; its outputs must be the ones the estimation consumed.
        transmitters: ``(id, technology)`` pairs of the preview, in scene order.

    Raises:
        ConfigError: on a missing or hash-mismatched artifact, or a model bundle that the
            estimation did not consume.
    """
    from thesisim.estimation.runner import load_estimation_project

    manifest = json.loads((estimation_bundle / "run_manifest.json").read_text(encoding="utf-8"))
    log_path, log_sha = verified_artifact(sensor_bundle, "sensor_log.parquet")
    if manifest.get("source_sensor_log_sha256") not in (None, log_sha):
        raise ConfigError(f"{estimation_bundle}: estimated on another sensor log than {log_path}")
    timing = _timing(estimation_bundle, "estimator_timing.json", "estimators", "estimation")
    models: dict[str, ModelSeries] = {}
    if model_bundle is not None:
        _, outputs_sha = verified_artifact(model_bundle, "model_outputs.parquet")
        if manifest.get("source_model_outputs_sha256") != outputs_sha:
            raise ConfigError(
                f"{model_bundle}: these model outputs were not consumed by {estimation_bundle.name}"
            )
        models = _models(model_bundle)
        timing += _timing(model_bundle, "model_timing.json", "models", "models")
    saved, _ = verified_artifact(estimation_bundle, "project.thesisim.yaml")
    project = load_estimation_project(saved)
    site = site_from_bundle(sensor_bundle, compose=False)
    inputs = load_inputs(sensor_bundle, project.heading, site)
    gnss = [e for e in inputs.events if isinstance(e, GnssEvent)]
    steps = [e for e in inputs.events if isinstance(e, StepEvent)]
    heading = [e for e in inputs.events if isinstance(e, HeadingEvent)]
    modes, graphs = _diagnostics(estimation_bundle)
    return RunSignals(
        radio=_radio(inputs.sensor_log),
        gnss=_gnss(gnss),
        heading=_heading(heading, site.intensity_ut),
        steps=_steps(steps),
        models=models,
        detectors=_detectors(estimation_bundle),
        modes=modes,
        graphs=graphs,
        timing=tuple(timing),
        sensor_log=inputs.sensor_log,
        transmitters=tuple(transmitters),
    )
