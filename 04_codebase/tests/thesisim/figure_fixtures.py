"""Shared inputs for the M11 figure tests (not collected): one real run, two fake batches.

- :func:`figure_run`: one short real ``run_single`` (20 s of the default route), built once
  per test session even when several test modules import the fixture.
- :func:`figure_batches`: two tiny batches of the real M10 executor driven by a fake
  runner (:func:`fake_figure_runner`), two design points x three replicates each; one with
  ``log_level: full`` (and an ``aggregate/``), one with ``log_level: summary`` (heavy logs
  pruned). The fake evaluation bundles have the real ``run_metrics``/``error_series``
  schemas and manifest hashes; values are deterministic functions of the run seed. Nothing
  here is a simulation.

Import the fixtures into a test module (``from figure_fixtures import figure_batches,
figure_run``). When the working tree has no ``.git`` (a staging copy), the bundle writers'
repository lookup is pointed at the tree root for the duration of the build only.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from thesisim.batch.executor import RunPayload
from thesisim.batch.single_run import RunBundles

TREE_ROOT = Path(__file__).resolve().parents[3]
FAKE_ESTIMATORS = (
    ("alpha", "pdr_ekf", False),
    ("beta", "map_pf", False),
    ("gamma [ORACLE]", "pdr_ekf", True),
    ("source:dummy_ble", "source", False),
)
FAKE_SEGMENTS = (("indoor_A", 0.0), ("transition_A", 8.0), ("outdoor", 10.0))
_CACHE: dict[str, Any] = {}


@contextlib.contextmanager
def repository_shim() -> Iterator[None]:
    """Let bundle writers run in a tree without ``.git`` (no-op inside a git checkout)."""
    from thesisim.core.errors import ConfigError
    from thesisim.io import preview

    try:
        preview.repository_root()
    except ConfigError:
        pass
    else:
        yield
        return
    import thesisim.io.bundle as bundle

    def _root(start: Path | None = None) -> Path:
        del start
        return TREE_ROOT

    def _git(repo: Path, *arguments: str) -> str:
        del repo
        return "" if arguments[:1] == ("status",) else "0" * 40

    patch = pytest.MonkeyPatch()
    patch.setattr(preview, "repository_root", _root)
    patch.setattr(bundle, "repository_root", _root)
    patch.setattr(bundle, "_git", _git)
    try:
        yield
    finally:
        patch.undo()


# ---------------------------------------------------------------------------- fake runner
def _manifest(bundle: Path, **extra: Any) -> None:
    hashes = {
        p.relative_to(bundle).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(bundle.rglob("*"))
        if p.is_file()
    }
    (bundle / "run_manifest.json").write_text(
        json.dumps(dict(artifact_hashes=hashes, **extra), sort_keys=True), encoding="utf-8"
    )


def _segment(t: float) -> str:
    label = FAKE_SEGMENTS[0][0]
    for name, start in FAKE_SEGMENTS:
        if t >= start:
            label = name
    return label


def _rows(payload: RunPayload) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from thesisim.evaluation.scorer import INTEGER_COLUMNS, METRIC_COLUMNS

    shift = float(payload.levels.get("shift", 1.0))
    metrics: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    times = np.arange(0.0, 20.0, 0.5)
    for k, (name, kind, oracle) in enumerate(FAKE_ESTIMATORS):
        rng = np.random.default_rng([payload.seed % 2**32, k])
        values = np.exp(rng.normal(np.log(0.5 + 0.4 * k + 0.3 * shift), 0.5, times.size))
        for t, e in zip(times, values, strict=True):
            seg = _segment(float(t))
            errors.append(
                dict(
                    estimator=name,
                    oracle=oracle,
                    time_s=float(t),
                    error_m=float(e),
                    segment=seg,
                    context=seg.split("_")[0],
                    nees=1.0,
                )
            )
        row: dict[str, Any] = dict(
            estimator=name,
            label=name,
            kind=kind,
            oracle=oracle,
            scope_kind="overall",
            scope="all",
        )
        for column in METRIC_COLUMNS:
            row[column] = 0 if column in INTEGER_COLUMNS else None
        row.update(rmse_m=float(np.sqrt(np.mean(values**2))), availability=1.0)
        metrics.append(row)
    return metrics, errors


def fake_figure_runner(payload: RunPayload, directory: Path) -> None:
    """Write a fake but well-formed run: sensors/models/estimation/evaluation bundles."""
    from thesisim.evaluation.runner import errors_schema, metrics_schema
    from thesisim.models.runner import write_parquet

    sensors = directory / "sensors" / "20260101T000000Z_sensors"
    sensors.mkdir(parents=True)
    (sensors / "truth_log.parquet").write_bytes(b"truth placeholder " * 50)
    (sensors / "sensor_log.parquet").write_bytes(b"sensor placeholder " * 50)
    _manifest(sensors, seed=payload.seed, survey_seed=7)
    models = directory / "models" / "20260101T000001Z_models"
    models.mkdir(parents=True)
    (models / "model_outputs.parquet").write_bytes(b"model outputs " * 10)
    _manifest(models, dummy_models=["dummy_ble"])
    estimation = directory / "estimation" / "20260101T000002Z_estimation"
    estimation.mkdir(parents=True)
    (estimation / "estimator_outputs.parquet").write_bytes(b"estimator outputs " * 10)
    _manifest(estimation)
    evaluation = directory / "evaluation" / "20260101T000003Z_evaluation"
    evaluation.mkdir(parents=True)
    metrics, errors = _rows(payload)
    write_parquet(evaluation / "run_metrics.parquet", metrics_schema(), metrics)
    write_parquet(evaluation / "error_series.parquet", errors_schema(), errors)
    _manifest(evaluation, seed=payload.seed)


# ---------------------------------------------------------------------------- fixtures
@dataclass(frozen=True)
class FigureBatches:
    """The two fake batches (``full`` has an aggregate; ``summary`` is pruned)."""

    full: Path
    summary: Path


def _sweep(log_level: str) -> Any:
    from thesisim.batch.sweep import SweepDefinition

    return SweepDefinition.model_validate_json(
        json.dumps(
            dict(
                name=f"fig_{log_level}",
                log_level=log_level,
                factors=[
                    dict(
                        name="shift",
                        target="sensors",
                        path="presentation.playback_rate",
                        levels=[1.0, 2.0],
                    )
                ],
            )
        )
    )


@pytest.fixture(scope="session")
def figure_batches(tmp_path_factory: pytest.TempPathFactory) -> FigureBatches:
    """Two fake 2-design-point x 3-replicate batches (built once per session)."""
    if "batches" not in _CACHE:
        from thesisim.batch.aggregate import aggregate_batch
        from thesisim.batch.executor import run_batch
        from thesisim.batch.sweep import load_base

        root = tmp_path_factory.mktemp("m11_batches")
        out: dict[str, Path] = {}
        with repository_shim():
            for level in ("full", "summary"):
                sweep = _sweep(level)
                out[level] = root / level
                run_batch(
                    sweep,
                    out[level],
                    n_runs=3,
                    workers=1,
                    runner=fake_figure_runner,
                    base=load_base(sweep),
                )
            aggregate_batch(out["full"], n_resamples=100)
        _CACHE["batches"] = FigureBatches(out["full"], out["summary"])
    batches: FigureBatches = _CACHE["batches"]
    return batches


@pytest.fixture(scope="session")
def figure_run(tmp_path_factory: pytest.TempPathFactory) -> RunBundles:
    """One real 20 s default run (built once per session)."""
    if "run" not in _CACHE:
        from thesisim.batch.single_run import run_single, with_duration
        from thesisim.sensors.suite import default_sensor_suite

        root = tmp_path_factory.mktemp("m11_run")
        with repository_shim():
            _CACHE["run"] = run_single(with_duration(default_sensor_suite(), 20.0), root)
    bundles: RunBundles = _CACHE["run"]
    return bundles
