"""Headless S4 estimation run: every estimator on the identical event stream (REQ-EST-007).

Stages, in order: verified inputs and event stream; the pinned reference PDR-EKF; detector
features and detectors; then every layer and estimator in parallel on the same events, each
fed every event in receipt order. The E0 bundle holds:

- ``estimator_outputs.parquet`` (all layers; ``oracle`` column flags ``[ORACLE]`` arms);
- ``detector_outputs.parquet``; ``observability_diagnostics.parquet`` (EQ-008/EQ-009 panel
  data, base and representation-probe rows); optional ``particle_cloud.parquet``;
- ``estimator_specs.json``, ``summary.json`` and ``estimator_timing.json`` (wall time, the
  only non-deterministic product, excluded from replay).

Nothing here claims that any estimator is accurate, superior, novel or validated.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import yaml
from pydantic import Field

from thesisim.core.config import ConfigModel, ProjectConfig, load_config
from thesisim.core.errors import ConfigError
from thesisim.core.rng import RandomStreams
from thesisim.estimation.events import HeadingConfig, load_inputs, site_from_bundle
from thesisim.estimation.federated import FederatedConfig, FederatedFilter, LocalSpec, ProbeConfig
from thesisim.estimation.graph import FactorGraphSmoother, GraphConfig
from thesisim.estimation.interface import (
    EQ_BOUNDARY,
    ORACLE_SUFFIX,
    VEHICLE_APPROXIMATION,
    Estimator,
    EstimatorOutput,
)
from thesisim.estimation.oracle_arms import OracleSegmentLabels
from thesisim.estimation.particle import MapParticleFilter
from thesisim.estimation.pedestrian import (
    FILTERS,
    FilterConfig,
    ParticleConfig,
    PdrEkf,
    PdrOnlyLayer,
    PedestrianNoise,
    PedometerLayer,
    SourceLayer,
    VioLayer,
)
from thesisim.estimation.policies import ChannelPolicy, ContextSource, PolicyConfig
from thesisim.estimation.thesis import ThesisConfig, ThesisEstimator
from thesisim.estimation.transition import DetectorConfig, extract_features, run_detector, series
from thesisim.io.bundle import EngineeringBundle
from thesisim.io.preview import _json
from thesisim.models.runner import write_parquet

PRODUCT = "S4 estimator outputs; ENU m; elapsed s"
_META = {
    b"thesisim.schema_version": b"1",
    b"thesisim.synthetic": b"true",
    b"thesisim.evidence_label": b"E0",
}


class LayerConfig(ConfigModel):
    """Standalone layers: GNSS, every model source, pure PDR, pedometer and VIO."""

    model_layers: bool = True
    gnss_layer: bool = True
    dead_reckoning_sources: tuple[str, ...] = ("gnss", "dummy_ble_wifi")


class EstimationProject(ProjectConfig):
    """Estimation run: heading, detectors, layers and every estimator family."""

    heading: HeadingConfig
    reference: FilterConfig
    detectors: tuple[DetectorConfig, ...] = ()
    layers: LayerConfig = Field(default_factory=LayerConfig)
    filters: tuple[FilterConfig, ...] = ()
    federated: tuple[FederatedConfig, ...] = ()
    graphs: tuple[GraphConfig, ...] = ()
    thesis: tuple[ThesisConfig, ...] = ()
    max_outputs: int = Field(default=2_000_000, ge=1)


def load_estimation_project(path: Path) -> EstimationProject:
    """Load an estimation-run YAML."""
    return load_config(path, EstimationProject)


def preset() -> dict[str, Any]:
    """The packaged ``presets/estimation.yaml`` mapping."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("estimation.yaml").read_text("utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError("presets/estimation.yaml must be a mapping")
    return raw


def default_noise() -> PedestrianNoise:
    """Declared pedestrian noise preset."""
    return PedestrianNoise.model_validate_json(json.dumps(preset()["noise"]))


def default_heading() -> HeadingConfig:
    """Declared magnetometer-heading preset."""
    return HeadingConfig.model_validate_json(json.dumps(preset()["heading"]))


def default_estimation_project() -> EstimationProject:
    """Section 7 default roster: every M6 family once, plus the policy and probe variants."""
    noise = default_noise()
    sources = ("gnss", "dummy_ble_wifi", "dummy_magnetic")

    def f(kind: str, name: str, **extra: Any) -> FilterConfig:
        return FilterConfig.model_validate(
            dict(kind=kind, name=name, sources=sources, noise=noise) | extra
        )

    locals_ = (
        LocalSpec(name="gnss", channels=("gnss",)),
        LocalSpec(name="ble", channels=("dummy_ble",)),
        LocalSpec(name="wifi", channels=("dummy_wifi",)),
        LocalSpec(name="magnetic", channels=("dummy_magnetic", "magnetometer")),
    )

    def fed(name: str, weighting: str, **extra: Any) -> FederatedConfig:
        return FederatedConfig.model_validate(
            dict(name=name, locals=locals_, weighting=weighting, noise=noise) | extra
        )

    def th(kind: str, name: str, **extra: Any) -> ThesisConfig:
        return ThesisConfig.model_validate(dict(kind=kind, name=name) | extra)

    return EstimationProject(
        heading=default_heading(),
        reference=f("pdr_ekf", "reference_pdr_ekf", sources=("gnss",)),
        detectors=(
            DetectorConfig(kind="thesis_hmm", name="thesis_hmm"),
            DetectorConfig(kind="thesis_threshold", name="thesis_threshold"),
            DetectorConfig(kind="extended", name="extended"),
        ),
        filters=(
            f("pdr_ekf", "pdr_ekf"),
            f("pdr_ukf", "pdr_ukf"),
            f("pdr_imm", "pdr_imm"),
            f("complementary", "complementary", use_zaru=False),
            f("map_pf", "map_pf", particles=ParticleConfig(cloud_every=50)),
            f(
                "pdr_ekf",
                "pdr_ekf/detector_switching",
                policy=PolicyConfig(kind="detector_switching", detector="extended"),
            ),
            f(
                "pdr_ekf",
                "pdr_ekf/soft_weighting",
                policy=PolicyConfig(kind="soft_weighting", detector="extended"),
            ),
            f(
                "pdr_ekf",
                "pdr_ekf/covariance_driven",
                policy=PolicyConfig(kind="covariance_driven"),
            ),
            f(
                "pdr_ekf",
                "pdr_ekf/oracle_labels" + ORACLE_SUFFIX,
                policy=PolicyConfig(kind="oracle_labels"),
            ),
        ),
        federated=(
            fed("federated/unit_information", "unit_information"),
            fed("federated/covariance_adaptive", "covariance_adaptive"),
            fed(
                "federated/observability_weighted",
                "observability_weighted",
                policy=PolicyConfig(kind="observability_weighted"),
                probe=ProbeConfig(transform="branch_units", local="gnss", scale=100.0),
            ),
        ),
        graphs=(GraphConfig(name="factor_graph", sources=sources, noise=noise),),
        thesis=(
            th("thesis_ekf", "thesis/ekf"),
            th("thesis_ukf", "thesis/ukf"),
            th("thesis_pf", "thesis/pf", native=dict(n_particles=500)),
            th("thesis_imm", "thesis/imm_ekf"),
            th("thesis_fkf", "thesis/fkf"),
            th("thesis_mfkf", "thesis/mfkf"),
            th("thesis_cafkf", "thesis/cafkf"),
            th("thesis_fgo", "thesis/fgo", native=dict(window_length=20)),
        ),
    )


def _schema(
    fields: list[tuple[str, Any]], product: str, extra: dict[bytes, bytes] | None = None
) -> Any:
    return pa.schema(
        fields, metadata=_META | {b"thesisim.product": product.encode()} | (extra or {})
    )


def output_schema(oracle_arms: list[str]) -> Any:
    """Arrow schema of ``estimator_outputs.parquet``."""
    f64, s = pa.float64(), pa.string()
    return _schema(
        [
            ("estimator", s),
            ("label", s),
            ("layer", s),
            ("oracle", pa.bool_()),
            ("time_s", f64),
            ("valid", pa.bool_()),
            ("position_enu_m", pa.list_(f64)),
            ("covariance_m2", pa.list_(f64)),
            ("state", pa.list_(f64)),
            ("state_covariance", pa.list_(f64)),
            ("updates", pa.list_(s)),
            ("rejections", pa.list_(s)),
            ("nis", s),
            ("diverged", pa.bool_()),
            ("diagnostics", s),
        ],
        PRODUCT,
        {b"thesisim.oracle_arms": json.dumps(oracle_arms).encode()},
    )


def detector_schema() -> Any:
    f64, s = pa.float64(), pa.string()
    return _schema(
        [
            ("detector", s),
            ("kind", s),
            ("time_s", f64),
            ("label", s),
            ("posterior", pa.list_(f64)),
            ("posterior_kind", s),
            ("confidence", f64),
            ("features", s),
        ],
        "S4 transition-detector outputs; measured features only",
    )


def observability_schema() -> Any:
    f64, s = pa.float64(), pa.string()
    return _schema(
        [
            ("estimator", s),
            ("representation", s),
            ("time_s", f64),
            ("local", s),
            ("active", pa.bool_()),
            ("rank", pa.int64()),
            ("D", pa.list_(f64)),
            ("lambda", f64),
            ("gamma", f64),
            ("fallback", pa.bool_()),
            ("label", s),
        ],
        "EQ-008/EQ-009 diagnostics; adopted criterion; probe rows are illustration "
        "only, not thesis evidence (SCIENTIFIC_FREEZE.md)",
    )


def cloud_schema() -> Any:
    f64 = pa.float64()
    return _schema(
        [
            ("estimator", pa.string()),
            ("time_s", f64),
            ("x", pa.list_(f64)),
            ("y", pa.list_(f64)),
            ("weight", pa.list_(f64)),
        ],
        "S4 particle cloud snapshots; ENU m",
    )


class _Context:
    """Lazy context sources: detector series and one oracle label source."""

    def __init__(self, sensor_bundle: Path, detectors: dict[str, Any]) -> None:
        self.bundle, self.detectors = sensor_bundle, detectors
        self.oracle: OracleSegmentLabels | None = None

    def policy(self, config: PolicyConfig, name: str) -> ChannelPolicy:
        oracle = config.kind == "oracle_labels"
        if oracle != name.endswith(ORACLE_SUFFIX):
            raise ConfigError(
                f"{name}: oracle arms, and only they, must end with {ORACLE_SUFFIX.strip()!r}"
            )
        source: ContextSource | None = None
        if oracle:
            if self.oracle is None:
                self.oracle = OracleSegmentLabels(self.bundle)
            source = self.oracle
        elif config.kind in ("detector_switching", "soft_weighting"):
            if config.detector not in self.detectors:
                raise ConfigError(f"{name}: unknown detector {config.detector!r}")
            source = self.detectors[config.detector]
        return ChannelPolicy(config, source)


def build_estimators(
    project: EstimationProject,
    context: _Context,
    world: Any,
    seed: int,
    model_sources: tuple[str, ...],
    has_vio: bool,
) -> list[Estimator]:
    """Every layer and estimator of the project (names must be unique)."""
    streams = RandomStreams(seed)
    est: list[Estimator] = []
    if project.layers.gnss_layer:
        est.append(SourceLayer("gnss", "GNSS fixes"))
    if project.layers.model_layers:
        est += [SourceLayer(s) for s in model_sources]
    dr = project.layers.dead_reckoning_sources
    est += [PdrOnlyLayer(dr), PedometerLayer(dr)]
    if has_vio:
        est.append(VioLayer(dr))
    for cfg in project.filters:
        policy = context.policy(cfg.policy, cfg.name)
        if cfg.kind == "map_pf":
            est.append(
                MapParticleFilter(cfg, policy, cfg.name, world, streams.seed("estimation/map_pf"))
            )
        else:
            est.append(FILTERS[cfg.kind](cfg, policy, cfg.name))
    for fcfg in project.federated:
        if (fcfg.policy.kind == "observability_weighted") != (
            fcfg.weighting == "observability_weighted"
        ):
            raise ConfigError(
                f"{fcfg.name}: observability_weighted policy and weighting go together"
            )
        policy = context.policy(fcfg.policy, fcfg.name)
        est.append(FederatedFilter(fcfg, policy, fcfg.name))
        if fcfg.probe is not None:
            p = fcfg.probe
            probe_name = f"{fcfg.name} [probe {p.transform} {p.local} x{p.scale:g}]"
            est.append(
                FederatedFilter(
                    fcfg.model_copy(update=dict(name=probe_name)),
                    policy,
                    probe_name,
                    representation=f"probe:{p.transform}:{p.local}:{p.scale:g}",
                )
            )
        for p in fcfg.probes:
            probe_name = f"{fcfg.name} [probe {p.tag()}]"
            est.append(
                FederatedFilter(
                    fcfg.model_copy(update=dict(name=probe_name, probe=p, probes=())),
                    policy,
                    probe_name,
                    representation=f"probe:{p.tag()}",
                )
            )
    for gcfg in project.graphs:
        policy = context.policy(gcfg.policy, gcfg.name)
        src = None if gcfg.policy.detector is None else context.detectors.get(gcfg.policy.detector)
        est.append(
            FactorGraphSmoother(gcfg, policy, gcfg.name, world, src if gcfg.door_factors else None)
        )
    for tcfg in project.thesis:
        policy = context.policy(tcfg.policy, tcfg.name)
        est.append(
            ThesisEstimator(tcfg, policy, tcfg.name, streams.seed(f"estimation/{tcfg.kind}"))
        )
    names = [e.name for e in est]
    if len(set(names)) != len(names):
        raise ConfigError(f"Estimator names must be unique: {sorted(names)}")
    return est


def _timing(ns: list[int]) -> dict[str, float | int]:
    ms = np.asarray(ns, dtype=np.float64) / 1e6
    if not ms.size:
        return dict(calls=0)
    return dict(
        calls=int(ms.size),
        mean_ms=float(ms.mean()),
        p95_ms=float(np.percentile(ms, 95)),
        max_ms=float(ms.max()),
        total_s=float(ms.sum() / 1e3),
    )


class PreparedRun:
    """The shared front of an estimation run: inputs, reference, detectors and estimators.

    ``run_estimation`` and the GUI catch-up (``thesisim.estimation.catch_up``) both start
    here, so an estimator computed alone sees exactly the inputs, detector series, context
    sources and name-keyed random seed it would see inside a full run.
    """

    def __init__(
        self, project: EstimationProject, sensor_bundle: Path, model_bundle: Path | None
    ) -> None:
        site = site_from_bundle(sensor_bundle)
        self.inputs = load_inputs(sensor_bundle, project.heading, site, model_bundle)
        self.source = yaml.safe_load((sensor_bundle / "project.thesisim.yaml").read_text("utf-8"))
        self.seed = int(self.source["run_seed"])
        reference = PdrEkf(project.reference, ChannelPolicy(PolicyConfig()), "reference")
        reference_nis: list[tuple[float, float]] = []
        for event in self.inputs.events:
            for out in reference.consume(event):
                reference_nis += [(out.time_s, n) for ch, n, _ in out.nis if ch == "gnss"]
        self.detector_rows: dict[str, list[dict[str, Any]]] = {}
        for d in project.detectors:
            feats = extract_features(self.inputs, d.rate_hz, d.window_s, reference_nis)
            self.detector_rows[d.name] = run_detector(d, feats)
        self.context = _Context(
            sensor_bundle, {k: series(v) for k, v in self.detector_rows.items()}
        )
        has_vio = any(type(e).__name__ == "VioEvent" for e in self.inputs.events)
        self.estimators = build_estimators(
            project, self.context, site.world, self.seed, self.inputs.model_sources, has_vio
        )


def output_row(e: Estimator, o: EstimatorOutput) -> dict[str, Any]:
    """The ``estimator_outputs.parquet`` row of one output (oracle flag and label marking)."""
    row = o.row() | dict(oracle=e.oracle)
    if e.oracle:
        row["label"] = f"{o.label} (oracle upper-bound arm)"
    return row


def run_estimation(
    project: EstimationProject,
    sensor_bundle: Path,
    model_bundle: Path | None = None,
    *,
    output_root: Path | None = None,
    run_id: str | None = None,
    command: str = "thesisim estimate run",
) -> Path:
    """Run every estimator on one sensor bundle (and optional model bundle); publish E0."""
    prepared = PreparedRun(project, sensor_bundle, model_bundle)
    inputs, source, seed = prepared.inputs, prepared.source, prepared.seed
    detector_rows, context = prepared.detector_rows, prepared.context
    estimators = prepared.estimators
    oracle_arms = sorted(e.name for e in estimators if e.oracle)
    rows: list[tuple[float, str, str, int, dict[str, Any]]] = []
    timing: dict[str, list[int]] = {e.name: [] for e in estimators}
    serial = 0

    def collect(e: Estimator, outs: list[EstimatorOutput]) -> None:
        nonlocal serial
        for o in outs:
            rows.append((o.time_s, o.estimator, o.layer, serial, output_row(e, o)))
            serial += 1
        if len(rows) > project.max_outputs:
            raise ConfigError(f"Outputs exceed max_outputs={project.max_outputs}")

    for event in inputs.events:
        for e in estimators:
            started = time.perf_counter_ns()
            outs = e.consume(event)
            timing[e.name].append(time.perf_counter_ns() - started)
            collect(e, outs)
    for e in estimators:
        collect(e, e.finish())
    rows.sort(key=lambda r: r[:4])
    saved = project.model_copy(update=dict(run_seed=seed, survey_seed=int(source["survey_seed"])))
    bundle = EngineeringBundle(
        saved, "estimator outputs", output_root=output_root, run_id=run_id, command=command
    )
    count = write_parquet(
        bundle.path / "estimator_outputs.parquet", output_schema(oracle_arms), (r[4] for r in rows)
    )
    write_parquet(
        bundle.path / "detector_outputs.parquet",
        detector_schema(),
        (r for name in sorted(detector_rows) for r in detector_rows[name]),
    )
    obs = [
        dict(r, **{"lambda": r["lambda_"]})
        for e in estimators
        for r in getattr(e, "diagnostic_rows", [])
    ]
    for r in obs:
        r.pop("lambda_")
    write_parquet(bundle.path / "observability_diagnostics.parquet", observability_schema(), obs)
    clouds = [c for e in estimators for c in getattr(e, "cloud", [])]
    if clouds:
        write_parquet(bundle.path / "particle_cloud.parquet", cloud_schema(), clouds)
    _json(
        bundle.path / "estimator_specs.json",
        {e.name: e.spec().model_dump(mode="json") for e in estimators},
    )
    _json(
        bundle.path / "estimator_timing.json",
        dict(
            note="Wall-clock consume() time per event on this machine; not deterministic",
            estimators={k: _timing(v) for k, v in sorted(timing.items())},
        ),
    )
    per = Counter(r[1] for r in rows)
    valid = Counter(r[1] for r in rows if r[4]["valid"])
    oracle_queries = context.oracle.queries if context.oracle is not None else 0
    summary = dict(
        rows=count,
        events=len(inputs.events),
        estimators={k: dict(outputs=per[k], valid=valid[k]) for k in sorted(per)},
        detectors={
            k: dict(Counter(r["label"] for r in v)) for k, v in sorted(detector_rows.items())
        },
        observability_rows=len(obs),
        oracle_arms=oracle_arms,
        evidence_label="E0",
    )
    _json(bundle.path / "summary.json", summary)
    card: dict[str, object] = dict(
        source_sensor_bundle=sensor_bundle.name,
        source_sensor_log_sha256=inputs.sensor_log.sha256,
        source_model_bundle=model_bundle.name if model_bundle is not None else None,
        source_model_outputs_sha256=inputs.model_bundle_sha256,
        oracle_arms=oracle_arms,
        units="ENU m; elapsed s; covariance m2; angles rad (ENU yaw)",
        scope=(
            "Causal S4 estimator outputs on a synthetic sensor log; every estimator consumes "
            "the identical receipt-ordered event stream. estimator_timing.json is "
            "machine-dependent wall time and is excluded from replay comparison."
        ),
        limitations=(
            "Uncalibrated E0 engineering output; no accuracy, superiority, novelty or validation "
            "claim for any estimator. " + VEHICLE_APPROXIMATION + " " + EQ_BOUNDARY + " Oracle "
            "arms receive true segment labels and are upper-bound comparators only. Dummy "
            "model fixes come from truth through the labelled oracle-error-model channel. "
            "Synthetic crossings do not close S3-R1. BLK-005 is decided for thesisim (ADR-059, "
            "Android getOrientation); only the EXP-ML-07 preprocessing preset keeps the "
            "historical formula, flagged."
        ),
    )
    return bundle.finish(
        summary="summary.json",
        dataset="estimator_outputs.parquet",
        card=card,
        manifest_extra=dict(
            source_sensor_log_sha256=inputs.sensor_log.sha256,
            source_model_outputs_sha256=inputs.model_bundle_sha256,
            oracle_arms=oracle_arms,
            oracle_truth_sha256=context.oracle.truth_sha256 if context.oracle else None,
            oracle_truth_queries=oracle_queries,
            estimators=sorted(e.name for e in estimators),
        ),
    )
