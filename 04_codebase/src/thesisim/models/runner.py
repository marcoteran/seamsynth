"""Online S4 execution of position models on a published sensor log (REQ-MDL-006).

Each model runs causally at its declared rate. At ``t_k = k / rate_hz`` it sees only the
reports received in ``(t_k - window_s, t_k]``, and its output is reported
``latency_s`` later. The run writes a non-overwriting E0 bundle:

- ``model_outputs.parquet``: deterministic outputs, ordered by report time, model and
  window end;
- ``feature_trace.parquet`` (optional): every preprocessing stage per tick;
- ``models/<name>/model_card.yaml``, ``leakage_report.json``, ``summary.json``;
- ``model_timing.json``: measured wall-clock inference time per call. It is machine
  dependent and is the one product excluded from replay comparison.

Leakage findings and the dummy-model labels are also written into the run manifest.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from pydantic import Field

from thesisim.core.config import ConfigModel, ProjectConfig, load_config
from thesisim.core.errors import ConfigError, LeakageError
from thesisim.io.bundle import EngineeringBundle
from thesisim.io.preview import _json
from thesisim.models.card import ModelCard, save_model_card
from thesisim.models.dummy import DummyConfig, DummyModel, fit_error_model
from thesisim.models.interface import Features, ModelOutput, PositionModel
from thesisim.models.leakage import (
    LeakageFinding,
    RadioMapIdentity,
    RunContext,
    check_card,
    check_matcher_map,
    run_context,
)
from thesisim.models.loaders import load_model
from thesisim.models.matchers import (
    KnnConfig,
    KnnMatcher,
    Multilateration,
    MultilaterationConfig,
    RadioMap,
)
from thesisim.models.sensor_log import SensorLog, sha256_file

_ROW_GROUP = 4096
PRODUCT = "S4 model outputs; ENU m; elapsed s"


class PackageSpec(ConfigModel):
    """An external model package directory (relative to the run file's folder)."""

    kind: Literal["package"] = "package"
    package: str = Field(min_length=1)


class KnnSpec(ConfigModel):
    """A training-free kNN matcher over a radio-map bundle."""

    kind: Literal["knn"] = "knn"
    radio_map: str = Field(min_length=1)
    config: KnnConfig


class MultilaterationSpec(ConfigModel):
    """RSS multilateration with the transmitter positions of a radio-map bundle."""

    kind: Literal["multilateration"] = "multilateration"
    radio_map: str = Field(min_length=1)
    config: MultilaterationConfig


class DummySpec(ConfigModel):
    """A dummy model generated through the labelled oracle-error-model channel."""

    kind: Literal["dummy"] = "dummy"
    config: DummyConfig


ModelSpec = Annotated[
    PackageSpec | KnnSpec | MultilaterationSpec | DummySpec, Field(discriminator="kind")
]


class ModelRunProject(ProjectConfig):
    """Models to run on one sensor bundle. Seeds are replaced by the sensor run's seeds."""

    project_name: str = Field(default="models", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    models: tuple[ModelSpec, ...] = Field(min_length=1, max_length=32)
    trace: bool = False
    max_outputs: int = Field(default=200_000, ge=1, le=5_000_000)


def load_model_run(path: Path) -> ModelRunProject:
    """Load and validate a model-run YAML file."""
    return load_config(path, ModelRunProject)


@dataclass(frozen=True, slots=True)
class LoadedModel:
    """A ready model with the provenance the manifest records for it."""

    model: PositionModel
    provenance: dict[str, Any]


def _resolve(base: Path, text: str) -> Path:
    path = Path(text)
    return (path if path.is_absolute() else base / path).resolve()


def build_models(
    project: ModelRunProject, base: Path, context: RunContext, sensor_bundle: Path
) -> tuple[list[LoadedModel], list[LeakageFinding]]:
    """Instantiate every model and run the leakage guard (errors raise)."""
    loaded: list[LoadedModel] = []
    findings: list[LeakageFinding] = []
    maps: list[RadioMapIdentity] = []
    for spec in project.models:
        if isinstance(spec, PackageSpec):
            package = _resolve(base, spec.package)
            model, card_sha = load_model(package)
            card = model.model_card()
            artifact = card.artifact
            loaded.append(
                LoadedModel(
                    model,
                    dict(
                        kind="package",
                        package=str(package),
                        card_sha256=card_sha,
                        artifact_sha256=artifact.sha256 if artifact else None,
                    ),
                )
            )
        elif isinstance(spec, DummySpec):
            dummy = DummyModel(spec.config, sensor_bundle, context.run_seed)
            loaded.append(
                LoadedModel(
                    dummy,
                    dict(
                        kind="dummy",
                        label=dummy.label,
                        truth_log_sha256=dummy.channel.sha256,
                        error_model=fit_error_model(spec.config).model_dump(mode="json"),
                    ),
                )
            )
        else:
            radio_map = RadioMap.from_bundle(_resolve(base, spec.radio_map))
            maps.append(radio_map.identity)
            findings += check_matcher_map(spec.config.name, radio_map.identity, context)
            matcher: PositionModel = (
                KnnMatcher(spec.config, radio_map)
                if isinstance(spec, KnnSpec)
                else Multilateration(spec.config, radio_map)
            )
            loaded.append(
                LoadedModel(
                    matcher,
                    dict(kind=spec.kind, radio_map=radio_map.identity.model_dump(mode="json")),
                )
            )
    names = [m.model.name for m in loaded]
    if len(set(names)) != len(names):
        raise ConfigError(f"Model names must be unique: {names}")
    for item in loaded:
        findings += check_card(item.model.model_card(), context, maps)
    if any(f.severity == "error" for f in findings):
        raise LeakageError("; ".join(f.message for f in findings if f.severity == "error"))
    return loaded, findings


def ticks(rate_hz: float, last_report_s: float) -> list[float]:
    """Output epochs ``k / rate_hz`` for ``k >= 1`` up to the last received report."""
    count = int(np.floor(last_report_s * rate_hz + 1e-9))
    return [k / rate_hz for k in range(1, count + 1)]


def _output_row(output: ModelOutput) -> dict[str, Any]:
    return dict(
        model=output.model,
        label=output.label,
        time_s=output.time_s,
        report_time_s=output.report_time_s,
        valid=output.valid,
        position_enu_m=list(output.position_enu_m) if output.position_enu_m else None,
        covariance_m2=list(output.covariance_m2) if output.covariance_m2 else None,
        confidence=output.confidence,
        reason=output.reason,
        class_probabilities=json.dumps(
            [c.model_dump(mode="json") for c in output.class_probabilities], sort_keys=True
        )
        if output.class_probabilities
        else None,
        predicted_classes=json.dumps(
            [c.model_dump(mode="json") for c in output.predicted_classes], sort_keys=True
        )
        if output.predicted_classes
        else None,
    )


def output_schema(dummy_models: Sequence[str] = ()) -> Any:
    """Arrow schema of ``model_outputs.parquet``."""
    return pa.schema(
        [
            ("model", pa.string()),
            ("label", pa.string()),
            ("time_s", pa.float64()),
            ("report_time_s", pa.float64()),
            ("valid", pa.bool_()),
            ("position_enu_m", pa.list_(pa.float64())),
            ("covariance_m2", pa.list_(pa.float64())),
            ("confidence", pa.float64()),
            ("reason", pa.string()),
            ("class_probabilities", pa.string()),
            ("predicted_classes", pa.string()),
        ],
        metadata={
            b"thesisim.schema_version": b"1",
            b"thesisim.synthetic": b"true",
            b"thesisim.evidence_label": b"E0",
            b"thesisim.product": PRODUCT.encode(),
            b"thesisim.dummy_models": json.dumps(list(dummy_models)).encode(),
        },
    )


def trace_schema() -> Any:
    """Arrow schema of the optional ``feature_trace.parquet``."""
    return pa.schema(
        [
            ("model", pa.string()),
            ("time_s", pa.float64()),
            ("stage", pa.string()),
            ("labels", pa.list_(pa.string())),
            ("values", pa.list_(pa.float64())),
        ],
        metadata={
            b"thesisim.schema_version": b"1",
            b"thesisim.synthetic": b"true",
            b"thesisim.evidence_label": b"E0",
            b"thesisim.product": b"S4 preprocessing trace per output epoch",
        },
    )


def write_parquet(path: Path, schema: Any, rows: Iterable[dict[str, Any]]) -> int:
    """Deterministic, non-overwriting Parquet writer (same options as the truth log)."""
    count = 0
    buffer: list[dict[str, Any]] = []
    with (
        path.open("xb") as stream,
        pq.ParquetWriter(
            stream,
            schema,
            version="2.6",
            compression="NONE",
            use_dictionary=False,
            write_statistics=True,
            data_page_version="1.0",
            store_schema=True,
        ) as writer,
    ):
        for row in rows:
            buffer.append(row)
            if len(buffer) == _ROW_GROUP:
                writer.write_table(
                    pa.Table.from_pylist(buffer, schema=schema), row_group_size=_ROW_GROUP
                )
                count += len(buffer)
                buffer.clear()
        if buffer:
            writer.write_table(
                pa.Table.from_pylist(buffer, schema=schema), row_group_size=_ROW_GROUP
            )
            count += len(buffer)
    return count


@dataclass
class ModelRun:
    """Outputs, trace rows and measured call times of one model."""

    outputs: list[ModelOutput]
    trace: list[dict[str, Any]]
    call_ns: list[int]


def run_model(model: PositionModel, log: SensorLog, *, trace: bool = False) -> ModelRun:
    """Run one model causally over the whole log."""
    spec = model.input_spec()
    result = ModelRun([], [], [])
    for t in ticks(spec.rate_hz, log.last_report_s):
        started = time.perf_counter_ns()
        window = log.window(t, spec.window_s)
        features: Features = model.preprocess(window)
        output = (
            model.predict(features)
            if features.valid
            else model.invalid(features, features.reason or "invalid features")
        )
        result.call_ns.append(time.perf_counter_ns() - started)
        if output.model != model.name or output.time_s != t:
            raise ConfigError(f"{model.name}: output identity or epoch does not match the tick")
        if not np.isclose(output.report_time_s, t + spec.latency_s, rtol=0, atol=1e-9):
            raise ConfigError(f"{model.name}: report time must equal epoch plus declared latency")
        result.outputs.append(output)
        if trace:
            result.trace += [
                dict(
                    model=model.name,
                    time_s=t,
                    stage=s.name,
                    labels=list(s.labels),
                    values=list(s.values),
                )
                for s in features.trace
            ]
    return result


def _timing(call_ns: list[int]) -> dict[str, float | int]:
    ms = np.asarray(call_ns, dtype=np.float64) / 1e6
    if not ms.size:
        return dict(calls=0)
    return dict(
        calls=int(ms.size),
        mean_ms=float(ms.mean()),
        median_ms=float(np.median(ms)),
        p95_ms=float(np.percentile(ms, 95)),
        max_ms=float(ms.max()),
    )


def run_models(
    project: ModelRunProject,
    sensor_bundle: Path,
    *,
    base_dir: Path,
    output_root: Path | None = None,
    run_id: str | None = None,
    command: str = "thesisim models run",
) -> Path:
    """Run every model on a sensor bundle and publish the E0 output bundle."""
    log = SensorLog.from_bundle(sensor_bundle)
    context = run_context(sensor_bundle, log.sha256)
    loaded, findings = build_models(project, base_dir, context, sensor_bundle)
    total = sum(len(ticks(m.model.input_spec().rate_hz, log.last_report_s)) for m in loaded)
    if total > project.max_outputs:
        raise ConfigError(f"{total} outputs exceed max_outputs={project.max_outputs}")
    saved = ModelRunProject(
        **(project.model_dump() | dict(run_seed=context.run_seed, survey_seed=context.survey_seed))
    )
    bundle = EngineeringBundle(
        saved, "model outputs", output_root=output_root, run_id=run_id, command=command
    )
    runs = {m.model.name: run_model(m.model, log, trace=project.trace) for m in loaded}
    dummies = sorted(
        name
        for name, m in zip(runs, loaded, strict=True)
        if m.model.model_card().framework == "dummy"
    )
    rows = sorted(
        (o for r in runs.values() for o in r.outputs),
        key=lambda o: (o.report_time_s, o.model, o.time_s),
    )
    count = write_parquet(
        bundle.path / "model_outputs.parquet",
        output_schema(dummies),
        (_output_row(o) for o in rows),
    )
    if project.trace:
        write_parquet(
            bundle.path / "feature_trace.parquet",
            trace_schema(),
            (row for name in sorted(runs) for row in runs[name].trace),
        )
    (bundle.path / "models").mkdir()
    cards: dict[str, Any] = {}
    for item in loaded:
        folder = bundle.path / "models" / item.model.name
        folder.mkdir()
        card: ModelCard = item.model.model_card()
        save_model_card(card, folder / "model_card.yaml")
        if isinstance(item.model, DummyModel):
            _json(folder / "error_model_validation.json", item.model.fitted.model_dump(mode="json"))
        cards[item.model.name] = dict(
            item.provenance,
            label=item.model.label,
            framework=card.framework,
            saved_card_sha256=sha256_file(folder / "model_card.yaml"),
        )
    report = dict(
        context=context.model_dump(mode="json"),
        findings=[f.model_dump(mode="json") for f in findings],
    )
    _json(bundle.path / "leakage_report.json", report)
    _json(
        bundle.path / "model_timing.json",
        dict(
            note="Wall-clock preprocess+predict time per call on this machine; not deterministic",
            models={name: _timing(r.call_ns) for name, r in sorted(runs.items())},
        ),
    )
    counts = {
        name: dict(
            outputs=len(r.outputs),
            valid=sum(o.valid for o in r.outputs),
            reasons=dict(Counter(o.reason for o in r.outputs if o.reason)),
        )
        for name, r in sorted(runs.items())
    }
    _json(
        bundle.path / "summary.json",
        dict(rows=count, models=counts, leakage_findings=len(findings), evidence_label="E0"),
    )
    card_payload: dict[str, object] = dict(
        source_sensor_bundle=sensor_bundle.name,
        source_sensor_log_sha256=log.sha256,
        models=cards,
        dummy_models=dummies,
        dummy_label="DUMMY (oracle-error-model)" if dummies else None,
        leakage_findings=[f.message for f in findings],
        units="ENU m; elapsed s; covariance m2",
        scope=(
            "Causal S4 model outputs on a synthetic sensor log. Windows contain reports "
            "received in (t - window, t]. Nothing is trained in thesisim. model_timing.json "
            "is machine-dependent wall time and is excluded from replay comparison."
        ),
        limitations=(
            "Uncalibrated E0 engineering output; no model accuracy, superiority or validation "
            "claim. Dummy outputs are generated from truth through the labelled "
            "oracle-error-model channel. EXP-ML-07 evidence is not reused or rehabilitated."
        ),
    )
    return bundle.finish(
        summary="summary.json",
        dataset="model_outputs.parquet",
        card=card_payload,
        manifest_extra=dict(
            leakage_guard=report,
            dummy_models=dummies,
            source_sensor_log_sha256=log.sha256,
        ),
    )


def default_model_run(radio_map: str | None = None) -> ModelRunProject:
    """Section 7 default models: the four default dummies plus, given a map, a kNN matcher.

    The kNN matcher uses BLE and Wi-Fi with the EXP-ML-07 exponential-encoding preset.
    The map must come from a survey seed other than the run seed (leakage guard).
    """
    from thesisim.models.dummy import default_dummies, preset_block
    from thesisim.models.preprocessing import RssEncoding

    specs: list[ModelSpec] = [DummySpec(config=d) for d in default_dummies()]
    if radio_map is not None:
        encoding = RssEncoding.model_validate_json(json.dumps(preset_block("exp_ml_07_encoding")))
        specs.append(
            KnnSpec(
                radio_map=radio_map,
                config=KnnConfig(technologies=("ble", "wifi"), encoding=encoding),
            )
        )
    return ModelRunProject(models=tuple(specs))
