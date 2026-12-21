"""M10 batch executor: atomic layout, resume, force, failures, cancellation, spawn workers.

Most tests use the fake runners of ``batch_fakes`` (a real run takes about 30 s); one test
runs two real ``run_single`` runs in two spawn workers to check determinism across
processes and the ``summary`` log level on real bundles. Everything is synthetic E0.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import pytest
from batch_fakes import failing_runner, good_runner, no_evaluation_runner

from thesisim.batch.executor import (
    INDEX,
    RUN_RECORD,
    BatchProgress,
    BatchResult,
    batch_status,
    read_index,
    run_batch,
)
from thesisim.batch.sweep import (
    RunDocuments,
    SweepDefinition,
    load_base,
    load_sweep,
    replicate_seed,
)
from thesisim.core.errors import ConfigError, OutputExistsError


def _sweep(**extra: Any) -> SweepDefinition:
    raw: dict[str, Any] = dict(
        name="fake",
        factors=[
            dict(
                name="shift",
                target="sensors",
                path="presentation.playback_rate",
                levels=[1.0, 2.0],
            )
        ],
    )
    raw.update(extra)
    return SweepDefinition.model_validate_json(json.dumps(raw))


@functools.cache
def _base() -> RunDocuments:
    """Default base documents, loaded once (composing the default world takes seconds)."""
    return load_base(SweepDefinition(name="base"))


def _go(sweep: SweepDefinition, out: Path, **kwargs: Any) -> BatchResult:
    """``run_batch`` over the cached default base documents."""
    return run_batch(sweep, out, base=_base(), **kwargs)


def _runs(out: Path) -> dict[str, dict[str, Any]]:
    return {r["run_id"]: r for r in read_index(out)["runs"]}


def test_in_process_batch_layout_index_and_summary_pruning(tmp_path: Path) -> None:
    out = tmp_path / "batch"
    events: list[BatchProgress] = []
    result = _go(_sweep(), out, n_runs=2, workers=1, runner=good_runner, progress=events.append)
    assert (result.total, result.done, result.failed, result.executed) == (4, 4, 0, 4)
    assert (out / "sweep.thesisim.yaml").is_file()
    assert {p.name for p in (out / "base").iterdir()} == {
        "sensors.thesisim.yaml",
        "models.yaml",
        "estimation.yaml",
    }
    index = read_index(out)
    assert index["environment"]["workers"] == 1
    assert index["environment"]["start_method"] == "in-process"
    assert index["environment"]["cpu_count"] is not None
    assert index["counts"]["done"] == 4 and index["evidence_label"] == "E0"
    assert [r["run_id"] for r in index["runs"]] == [
        "dp000_r0000",
        "dp001_r0000",
        "dp000_r0001",
        "dp001_r0001",
    ]
    # Common random numbers: the replicate, not the design point, fixes the seed.
    runs = _runs(out)
    assert runs["dp000_r0001"]["seed"] == runs["dp001_r0001"]["seed"]
    assert runs["dp000_r0001"]["seed"] == replicate_seed(index["batch_master_seed"], 1)
    run_dir = out / "runs" / "dp000_r0000"
    record = json.loads((run_dir / RUN_RECORD).read_text("utf-8"))
    assert record["status"] == "done" and record["levels"] == {"shift": 1.0}
    # summary: the heavy sensor log is gone, its hash and the manifest stay; the
    # evaluation bundle (error series included) is untouched.
    assert sorted(p["path"].split("/")[-1] for p in record["pruned_logs"]) == [
        "model_outputs.parquet",
        "truth_log.parquet",
    ]
    assert record["pruned_logs"][0]["sha256"]
    sensors = run_dir / record["bundles"]["sensors"]
    assert not (sensors / "truth_log.parquet").exists()
    assert (sensors / "run_manifest.json").is_file()
    assert (run_dir / record["bundles"]["evaluation"] / "error_series.parquet").is_file()
    assert not list((out / "runs").glob("*.tmp"))
    assert events[-1].done == 4 and events[-1].eta_s == 0.0


def test_full_log_level_keeps_heavy_logs(tmp_path: Path) -> None:
    out = tmp_path / "batch"
    _go(_sweep(log_level="full"), out, n_runs=1, workers=1, runner=good_runner)
    record = json.loads((out / "runs" / "dp000_r0000" / RUN_RECORD).read_text("utf-8"))
    assert record["pruned_logs"] == []
    assert (
        out / "runs" / "dp000_r0000" / record["bundles"]["sensors"] / "truth_log.parquet"
    ).exists()


def test_resume_skips_done_runs_and_redoes_a_stale_tmp(tmp_path: Path) -> None:
    out = tmp_path / "batch"
    _go(_sweep(), out, n_runs=1, workers=1, runner=good_runner)
    # Simulate a crash: one run half-written, the index still says "running".
    stale = out / "runs" / "dp001_r0001.tmp"
    stale.mkdir()
    (stale / "junk.bin").write_bytes(b"partial")
    index = read_index(out)
    result = _go(_sweep(), out, n_runs=2, workers=1, runner=good_runner)
    assert result.skipped == 2 and result.executed == 2 and result.done == 4
    assert not stale.exists()
    assert (out / "runs" / "dp001_r0001" / RUN_RECORD).is_file()
    assert len(read_index(out)["sessions"]) == len(index["sessions"]) + 1
    again = _go(_sweep(), out, n_runs=2, workers=1, runner=good_runner)
    assert again.executed == 0 and again.skipped == 4


def test_a_run_published_but_not_indexed_counts_as_done(tmp_path: Path) -> None:
    out = tmp_path / "batch"
    _go(_sweep(), out, n_runs=1, workers=1, runner=good_runner)
    index = read_index(out)
    for entry in index["runs"]:
        entry["status"] = "running"  # crash between the rename and the index write
    (out / INDEX).write_text(json.dumps(index), encoding="utf-8")
    assert batch_status(out).counts["done"] == 2
    assert _go(_sweep(), out, n_runs=1, workers=1, runner=good_runner).executed == 0


def test_force_redoes_every_run(tmp_path: Path) -> None:
    out = tmp_path / "batch"
    _go(_sweep(), out, n_runs=1, workers=1, runner=good_runner)
    first = (out / "runs" / "dp000_r0000" / RUN_RECORD).read_text("utf-8")
    result = _go(_sweep(), out, n_runs=1, workers=1, runner=good_runner, force=True)
    assert result.skipped == 0 and result.executed == 2
    second = json.loads((out / "runs" / "dp000_r0000" / RUN_RECORD).read_text("utf-8"))
    assert second["run_metrics_content_sha256"] == json.loads(first)["run_metrics_content_sha256"]
    assert len(read_index(out)["sessions"]) == 1


def test_another_sweep_is_refused_unless_forced(tmp_path: Path) -> None:
    out = tmp_path / "batch"
    _go(_sweep(), out, n_runs=1, workers=1, runner=good_runner)
    other = _sweep(description="another sweep")
    with pytest.raises(ConfigError, match="another sweep"):
        _go(other, out, n_runs=1, workers=1, runner=good_runner)
    result = _go(other, out, n_runs=1, workers=1, runner=good_runner, force=True)
    assert result.executed == 2


def test_frozen_copy_resumes_the_same_batch(tmp_path: Path) -> None:
    out = tmp_path / "batch"
    _go(_sweep(), out, n_runs=1, workers=1, runner=good_runner)
    frozen = load_sweep(out / "sweep.thesisim.yaml")
    # No in-memory base: the frozen sweep reloads base/ and must hash identically.
    result = run_batch(frozen, out, n_runs=1, workers=1, runner=good_runner)
    assert result.executed == 0 and result.skipped == 2


def test_non_batch_directory_is_refused(tmp_path: Path) -> None:
    out = tmp_path / "busy"
    out.mkdir()
    (out / "notes.txt").write_text("user file", encoding="utf-8")
    with pytest.raises(OutputExistsError):
        _go(_sweep(), out, n_runs=1, workers=1, runner=good_runner)
    assert (out / "notes.txt").exists()


def test_failed_run_is_recorded_and_retried(tmp_path: Path) -> None:
    out = tmp_path / "batch"
    result = _go(_sweep(), out, n_runs=2, workers=1, runner=failing_runner)
    assert (result.done, result.failed) == (3, 1)
    entry = _runs(out)["dp001_r0001"]
    assert entry["status"] == "failed" and "injected failure" in entry["error"]
    assert "RuntimeError" in entry["traceback"]
    assert (out / "runs" / "dp001_r0001.failed" / "partial.txt").is_file()
    retry = _go(_sweep(), out, n_runs=2, workers=1, runner=good_runner)
    assert retry.executed == 1 and retry.done == 4 and retry.failed == 0
    assert not (out / "runs" / "dp001_r0001.failed").exists()


def test_run_without_evaluation_bundle_fails(tmp_path: Path) -> None:
    out = tmp_path / "batch"
    result = _go(_sweep(), out, n_runs=1, workers=1, runner=no_evaluation_runner)
    assert result.failed == 2
    assert "evaluation bundle" in _runs(out)["dp000_r0000"]["error"]


def test_cancellation_leaves_pending_runs_and_resume_continues(tmp_path: Path) -> None:
    out = tmp_path / "batch"
    seen: list[BatchProgress] = []

    def cancelled() -> bool:
        return any(p.done >= 1 for p in seen)

    result = _go(
        _sweep(),
        out,
        n_runs=2,
        workers=1,
        runner=good_runner,
        progress=seen.append,
        cancelled=cancelled,
    )
    assert result.cancelled and (result.done, result.pending) == (1, 3)
    assert read_index(out)["sessions"][-1]["cancelled"] is True
    assert [r["status"] for r in read_index(out)["runs"]].count("pending") == 3
    resumed = _go(_sweep(), out, n_runs=2, workers=1, runner=good_runner)
    assert resumed.skipped == 1 and resumed.executed == 3 and not resumed.cancelled


def test_spawn_workers_run_in_parallel_and_survive_a_failure(tmp_path: Path) -> None:
    out = tmp_path / "batch"
    seen: list[BatchProgress] = []
    result = _go(_sweep(), out, n_runs=2, workers=2, runner=failing_runner, progress=seen.append)
    assert (result.done, result.failed, result.pending) == (3, 1, 0)
    index = read_index(out)
    assert index["environment"]["start_method"] == "spawn"
    assert index["environment"]["executor"] == "ProcessPoolExecutor"
    assert "injected failure" in _runs(out)["dp001_r0001"]["error"]
    assert max(p.running for p in seen) <= 2
    # Same seeds and levels give the same data in another process (in-process redo).
    twin = tmp_path / "twin"
    _go(_sweep(), twin, n_runs=2, workers=1, runner=good_runner)
    a, b = _runs(out), _runs(twin)
    for run_id in ("dp000_r0000", "dp001_r0000", "dp000_r0001"):
        assert a[run_id]["run_metrics_content_sha256"] == b[run_id]["run_metrics_content_sha256"]


def test_spawn_cancellation_lets_running_runs_finish(tmp_path: Path) -> None:
    out = tmp_path / "batch"
    seen: list[BatchProgress] = []
    result = _go(
        _sweep(),
        out,
        n_runs=3,
        workers=2,
        runner=good_runner,
        progress=seen.append,
        cancelled=lambda: any(p.done >= 1 for p in seen),
    )
    assert result.cancelled
    assert 1 <= result.done <= 2 and result.done + result.pending == 6
    assert not list((out / "runs").glob("*.tmp"))


def test_invalid_level_is_refused_before_any_run(tmp_path: Path) -> None:
    calls: list[str] = []
    bad = _sweep(
        factors=[dict(name="ble", alias="ble_beacons", levels=[4, -1])],
    )
    out = tmp_path / "batch"
    with pytest.raises(ConfigError, match=r"ble=-1"):
        _go(bad, out, n_runs=1, workers=1, runner=lambda p, d: calls.append(p.run_id))
    assert not calls and not out.exists()


def test_invalid_arguments(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="workers"):
        _go(_sweep(), tmp_path / "b", n_runs=1, workers=0, runner=good_runner)
    with pytest.raises(ConfigError, match="n_runs"):
        _go(_sweep(), tmp_path / "b", n_runs=0, workers=1, runner=good_runner)


def test_real_runs_in_two_spawn_workers_are_identical(tmp_path: Path) -> None:
    """Two real runs with the same seed in two processes give identical run metrics.

    The factor is ``presentation.theme`` (display only, excluded from every computation
    hash), so both design points simulate the same configuration with the same replicate
    seed. Also checks ``summary`` pruning on real bundles. About 40 s.
    """
    sweep = SweepDefinition.model_validate_json(
        json.dumps(
            dict(
                name="real",
                base=dict(duration_s=2.0),
                factors=[
                    dict(
                        name="theme",
                        target="sensors",
                        path="presentation.theme",
                        levels=["light", "dark"],
                    )
                ],
            )
        )
    )
    out = tmp_path / "batch"
    result = run_batch(sweep, out, n_runs=1, workers=2)
    runs = _runs(out)
    assert result.done == 2, [r["error"] for r in runs.values()]
    a, b = runs["dp000_r0000"], runs["dp001_r0000"]
    assert a["seed"] == b["seed"]
    assert a["run_metrics_content_sha256"] == b["run_metrics_content_sha256"]
    record = json.loads((out / "runs" / "dp000_r0000" / RUN_RECORD).read_text("utf-8"))
    assert set(record["bundles"]) == {"sensors", "models", "estimation", "evaluation"}
    pruned = {p["path"].split("/")[0] for p in record["pruned_logs"]}
    assert pruned == {"sensors", "models", "estimation"}
    run_dir = out / "runs" / "dp000_r0000"
    for stage in ("sensors", "models", "estimation"):
        bundle = run_dir / record["bundles"][stage]
        assert not list(bundle.rglob("*.parquet"))
        assert (bundle / "run_manifest.json").is_file()
    evaluation = run_dir / record["bundles"]["evaluation"]
    for name in ("run_metrics.parquet", "error_series.parquet", "report.md", "run_manifest.json"):
        assert (evaluation / name).is_file()
    saved = (run_dir / record["bundles"]["sensors"] / "project.thesisim.yaml").read_text("utf-8")
    assert f"run_seed: {a['seed']}" in saved
