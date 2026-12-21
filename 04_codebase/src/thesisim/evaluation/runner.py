"""Headless S5 evaluation of one run: scorer, tables and the single-run report (M7).

Inputs are one estimation bundle, the sensor bundle whose log it consumed and, when it used
models, that model bundle; every artifact is hash-verified (``evaluation.inputs``). The E0
evaluation bundle holds:

- ``run_metrics.parquet``: one row per estimator and scope (``overall``, each truth
  ``segment``, each ``context``) with every per-run metric (REQ-EVL-002..014);
- ``error_series.parquet``: the scored horizontal error of every output, with its segment,
  context and position NEES;
- ``transition_events.parquet``: error around every true transition and scripted dropout
  (REQ-EVL-012, REQ-EST-055);
- ``detector_metrics.json`` (REQ-EVL-015), ``summary.json``;
- ``report.md`` and ``report.html`` (REQ-EVL-024, per run).

Nothing in it claims that an estimator is accurate, superior, novel or validated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
from pydantic import Field

from thesisim.core.config import ProjectConfig, load_config
from thesisim.evaluation.inputs import load_inputs, scripted_dropouts
from thesisim.evaluation.report import build_report, render_html, render_markdown
from thesisim.evaluation.scorer import INTEGER_COLUMNS, METRIC_COLUMNS, EvaluationConfig, score_run
from thesisim.io.bundle import EngineeringBundle
from thesisim.io.preview import _json
from thesisim.models.runner import write_parquet

_META = {
    b"thesisim.schema_version": b"1",
    b"thesisim.synthetic": b"true",
    b"thesisim.evidence_label": b"E0",
}
PRODUCTS = (
    "run_metrics.parquet",
    "error_series.parquet",
    "transition_events.parquet",
    "detector_metrics.json",
    "summary.json",
    "report.md",
    "report.html",
)


class EvaluationProject(ProjectConfig):
    """S5 run: the declared analysis settings (seeds are copied from the scored run)."""

    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)


def load_evaluation_project(path: Path) -> EvaluationProject:
    """Load an evaluation YAML."""
    return load_config(path, EvaluationProject)


def _schema(fields: list[tuple[str, Any]], product: str) -> Any:
    return pa.schema(fields, metadata=_META | {b"thesisim.product": product.encode()})


def metrics_schema() -> Any:
    """Arrow schema of ``run_metrics.parquet``."""
    s = pa.string()
    return _schema(
        [
            ("estimator", s),
            ("label", s),
            ("kind", s),
            ("oracle", pa.bool_()),
            ("scope_kind", s),
            ("scope", s),
        ]
        + [(c, pa.int64() if c in INTEGER_COLUMNS else pa.float64()) for c in METRIC_COLUMNS],
        "S5 per-run metrics; m, s, dimensionless ratios; E0",
    )


def errors_schema() -> Any:
    """Arrow schema of ``error_series.parquet``."""
    f64, s = pa.float64(), pa.string()
    return _schema(
        [
            ("estimator", s),
            ("oracle", pa.bool_()),
            ("time_s", f64),
            ("error_m", f64),
            ("segment", s),
            ("context", s),
            ("nees", f64),
        ],
        "S5 horizontal error series; m; elapsed s",
    )


def events_schema() -> Any:
    """Arrow schema of ``transition_events.parquet``."""
    f64, s = pa.float64(), pa.string()
    return _schema(
        [
            ("estimator", s),
            ("oracle", pa.bool_()),
            ("event_kind", s),
            ("event", s),
            ("mode", s),
            ("onset_s", f64),
            ("duration_s", f64),
            ("peak_error_during_m", f64),
            ("recovery_time_s", f64),
            ("pre_mean_error_m", f64),
            ("post_mean_error_m", f64),
        ],
        "S5 error around true transitions and scripted dropouts; m; s",
    )


def run_evaluation(
    project: EvaluationProject,
    estimation_bundle: Path,
    sensor_bundle: Path,
    model_bundle: Path | None = None,
    *,
    output_root: Path | None = None,
    run_id: str | None = None,
    command: str = "thesisim evaluate run",
) -> Path:
    """Score one run against its truth and publish an E0 evaluation bundle with a report."""
    inputs = load_inputs(estimation_bundle, sensor_bundle, model_bundle)
    config = project.evaluation
    dropouts, zone_only = scripted_dropouts(inputs.sensor_project)
    score = score_run(
        inputs.outputs, inputs.specs, inputs.truth, inputs.detectors, dropouts, config
    )
    manifest = inputs.estimation.manifest
    saved = project.model_copy(
        update=dict(
            run_seed=int(manifest["seed"]),
            survey_seed=int(manifest["survey_seed"]),
        )
    )
    bundle = EngineeringBundle(
        saved, "evaluation report", output_root=output_root, run_id=run_id, command=command
    )
    count = write_parquet(bundle.path / "run_metrics.parquet", metrics_schema(), score.metrics)
    write_parquet(bundle.path / "error_series.parquet", errors_schema(), score.errors)
    write_parquet(bundle.path / "transition_events.parquet", events_schema(), score.events)
    _json(bundle.path / "detector_metrics.json", score.detectors)
    overall = [r for r in score.metrics if r["scope_kind"] == "overall"]
    summary = dict(
        metric_rows=count,
        error_rows=len(score.errors),
        event_rows=len(score.events),
        estimators=len(overall),
        detectors=sorted(score.detectors),
        segments=sorted(set(inputs.truth.segment)),
        transitions=sum(1 for r in inputs.truth.runs() if r[0].startswith("transition")),
        scripted_dropouts=len(dropouts),
        zone_only_dropout_rules=zone_only,
        flags=score.flags,
        input_sha256=inputs.hashes,
        evidence_label="E0",
    )
    _json(bundle.path / "summary.json", summary)
    sections = build_report(inputs, score, config, dropouts, zone_only, saved.computation_hash())
    for name, text in (
        ("report.md", render_markdown(sections)),
        ("report.html", render_html(sections)),
    ):
        with (bundle.path / name).open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    card: dict[str, object] = dict(
        source_estimation_bundle=inputs.estimation.name,
        source_sensor_bundle=inputs.sensors.name,
        source_model_bundle=inputs.models.name if inputs.models is not None else None,
        input_sha256=inputs.hashes,
        oracle_arms=score.flags["oracle"],
        units="horizontal error m; elapsed s; NEES/NIS dimensionless; availability fraction",
        scope=(
            "S5 single-run scoring of synthetic S4 outputs against the same bundle's truth: "
            "per-run metrics overall, per segment and per context, transition, dropout, "
            "consistency and detector metrics, and report.md/report.html. Monte Carlo "
            "aggregation and paired statistics are M10; figures are M11."
        ),
        limitations=(
            "Uncalibrated E0 engineering output on one synthetic run; no confidence interval, "
            "ranking, accuracy, superiority, novelty or validation claim for any estimator. "
            "Oracle arms are upper-bound comparators; dummy-model fixes come from truth "
            "through the labelled oracle-error-model channel. ISO/IEC 18305 definitions were "
            "not consulted (unverified). Synthetic crossings do not close S3-R1. BLK-005 is "
            "decided for thesisim (ADR-059)."
        ),
    )
    return bundle.finish(
        summary="summary.json",
        dataset="run_metrics.parquet",
        card=card,
        manifest_extra=dict(
            source_estimation_bundle=inputs.estimation.name,
            source_input_sha256=inputs.hashes,
            oracle_arms=score.flags["oracle"],
            report=["report.md", "report.html"],
        ),
    )
