"""Picklable fake batch runners for the M10 executor and aggregation tests (not collected).

They stand in for ``run_single`` (about 30 s per run) so the executor's file-system
contract can be tested in a few seconds, including in ``spawn`` worker processes: they
are top-level functions of an importable module. Each writes a minimal published layout:
an ``evaluation`` bundle with a ``run_metrics.parquet`` of the real schema and a ``sensors``
bundle with a "heavy" Parquet log and its manifest hash. Values are deterministic
functions of the run seed and levels; nothing here is a simulation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from thesisim.batch.executor import RunPayload

ESTIMATORS = (("alpha", False), ("beta", False), ("gamma [ORACLE]", True))
SCOPES = (("overall", "overall"), ("context", "indoor"))


def _manifest(bundle: Path) -> None:
    hashes = {
        p.relative_to(bundle).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(bundle.rglob("*"))
        if p.is_file()
    }
    (bundle / "run_manifest.json").write_text(
        json.dumps(dict(artifact_hashes=hashes, dummy_models=["dummy_ble"]), sort_keys=True),
        encoding="utf-8",
    )


def _rows(payload: RunPayload) -> list[dict[str, Any]]:
    from thesisim.evaluation.scorer import INTEGER_COLUMNS, METRIC_COLUMNS

    rng = np.random.default_rng(payload.seed)
    shift = float(payload.levels.get("shift", 0.0))
    rows: list[dict[str, Any]] = []
    for k, (name, oracle) in enumerate(ESTIMATORS):
        for scope_kind, scope in SCOPES:
            row: dict[str, Any] = dict(
                estimator=name,
                label=name,
                kind="fake",
                oracle=oracle,
                scope_kind=scope_kind,
                scope=scope,
            )
            for column in METRIC_COLUMNS:
                row[column] = 10 if column in INTEGER_COLUMNS else None
            rmse = 1.0 + 0.5 * k + shift + float(rng.normal(0.0, 0.2))
            row.update(
                rmse_m=rmse,
                p75_m=rmse * 0.9,
                p90_m=rmse * 1.2,
                mean_m=rmse * 0.8,
                availability=float(min(1.0, 0.9 + 0.01 * k + float(rng.normal(0.0, 0.01)))),
                anees=float(1.0 + rng.normal(0.0, 0.1)),
            )
            rows.append(row)
    return rows


def good_runner(payload: RunPayload, directory: Path) -> None:
    """Write a fake but well-formed run (evaluation + sensors bundles)."""
    from thesisim.evaluation.runner import metrics_schema
    from thesisim.models.runner import write_parquet

    sensors = directory / "sensors" / "20260101T000000Z_sensors"
    sensors.mkdir(parents=True)
    (sensors / "truth_log.parquet").write_bytes(b"heavy per-step log " * 100)
    (sensors / "summary.json").write_text("{}", encoding="utf-8")
    _manifest(sensors)
    models = directory / "models" / "20260101T000000Z_models"
    models.mkdir(parents=True)
    (models / "model_outputs.parquet").write_bytes(b"model outputs " * 10)
    _manifest(models)
    evaluation = directory / "evaluation" / "20260101T000001Z_evaluation"
    evaluation.mkdir(parents=True)
    write_parquet(evaluation / "run_metrics.parquet", metrics_schema(), _rows(payload))
    (evaluation / "error_series.parquet").write_bytes(b"kept")
    _manifest(evaluation)


def failing_runner(payload: RunPayload, directory: Path) -> None:
    """Fail run ``dp001_r0001`` (after writing part of it); every other run is good."""
    if payload.run_id == "dp001_r0001":
        (directory / "partial.txt").write_text("half-written", encoding="utf-8")
        raise RuntimeError("injected failure")
    good_runner(payload, directory)


def no_evaluation_runner(payload: RunPayload, directory: Path) -> None:
    """Publish nothing: the executor must record the run as failed."""
    del payload
    (directory / "sensors").mkdir()
