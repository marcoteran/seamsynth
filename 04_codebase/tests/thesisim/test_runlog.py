"""REQ-ARC-006: the per-run JSON-lines run log (``thesisim.io.runlog``) and ``run_single``.

The log lives next to the stage directories, outside every bundle; one test runs the same
short project with and without it and checks that no deterministic bundle artifact changes.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import pytest

from thesisim.batch.single_run import RunCancelled, run_single, with_duration
from thesisim.io.runlog import (
    LEVELS,
    REQUIRED_KEYS,
    RUN_LOG,
    RunLog,
    open_run_log,
    read_run_log,
)
from thesisim.sensors.suite import default_sensor_suite

pytestmark = pytest.mark.slow

VOLATILE = {
    "data_card.yaml",  # carries the timestamped dataset_id
    "source_hashes.json",  # source tree: other edits may land between two runs
    "model_timing.json",
    "estimator_timing.json",  # measured wall-clock compute time
    "summary.json",
    "report.md",
    "report.html",  # name the timestamped bundle IDs and timings
}
"""Bundle files that differ between two executions of one project by design."""


def test_records_carry_the_required_keys_and_sessions_append(tmp_path: Path) -> None:
    path = tmp_path / RUN_LOG
    with open_run_log(path) as log:
        log.event("run", "start", "first", seed=1, where=tmp_path, values=(1.0, float("nan")))
        with log.stage_scope("sensors"):
            log.event("sensors", "bundle", "published", level="DEBUG")
    with open_run_log(path) as log:
        with pytest.raises(ZeroDivisionError):
            with log.stage_scope("models"):
                _ = 1 / 0
    content = read_run_log(path)
    assert content.bad_lines == () and len(content.sessions()) == 2
    assert all(all(k in r for k in REQUIRED_KEYS) for r in content.records)
    assert all(r["level"] in LEVELS for r in content.records)
    first = content.records[0]
    assert first["seed"] == 1 and first["where"] == tmp_path.as_posix()
    assert first["values"] == [1.0, None]  # strict JSON: no NaN
    events = [(r["stage"], r["event"]) for r in content.records]
    assert events == [
        ("run", "start"),
        ("sensors", "start"),
        ("sensors", "bundle"),
        ("sensors", "end"),
        ("models", "start"),
        ("models", "error"),
    ]
    error = content.records[-1]
    assert error["level"] == "ERROR" and error["error_type"] == "ZeroDivisionError"
    assert content.records[3]["duration_s"] >= 0


def test_refusals_bad_lines_and_thread_isolation(tmp_path: Path) -> None:
    path = tmp_path / RUN_LOG
    log = RunLog(path)
    with pytest.raises(ValueError, match="level"):
        log.event("run", "x", "y", level="LOUD")
    with pytest.raises(ValueError, match="required keys"):
        log.event("run", "x", "y", session="mine")
    log.close()
    log.event("run", "ignored", "after close")  # never raises
    path.write_text(path.read_text("utf-8") + '{"half": \n[1]\n', encoding="utf-8")
    assert read_run_log(path).bad_lines == (1, 2)
    # the thesisim logger is copied only from the run's own thread
    other = tmp_path / "other.jsonl"
    with open_run_log(other) as run:
        run.stage = "estimation"
        logging.getLogger("thesisim.estimation.test").warning("own thread %d", 7)
        thread = threading.Thread(
            target=lambda: logging.getLogger("thesisim.x").warning("foreign thread")
        )
        thread.start()
        thread.join()
    records = read_run_log(other).records
    assert [r["message"] for r in records] == ["own thread 7"]
    assert records[0]["stage"] == "estimation" and records[0]["event"] == "log"
    assert records[0]["logger"] == "thesisim.estimation.test"


def _hashes(bundle: Path) -> dict[str, str]:
    manifest = json.loads((bundle / "run_manifest.json").read_text(encoding="utf-8"))
    hashes: dict[str, str] = manifest["artifact_hashes"]
    return hashes


def test_run_single_writes_the_log_outside_the_bundles_without_changing_them(
    tmp_path: Path,
) -> None:
    project = with_duration(default_sensor_suite(), 5.0)
    before = run_single(project, tmp_path / "without", log=False)
    after = run_single(project, tmp_path / "with")
    assert not (before.root / RUN_LOG).exists()
    compared = 0
    for stage in ("sensors", "models", "estimation", "evaluation"):
        a, b = _hashes(getattr(before, stage)), _hashes(getattr(after, stage))
        assert set(a) == set(b) and RUN_LOG not in b
        assert not any(p.name == RUN_LOG for p in getattr(after, stage).rglob("*"))
        for name in sorted(set(a) - {n for n in a if Path(n).name in VOLATILE}):
            assert a[name] == b[name], (stage, name)
            compared += name.endswith(".parquet")
    assert compared >= 15  # every Parquet table of the four bundles is byte-identical
    content = read_run_log(after.root / RUN_LOG)
    assert content.bad_lines == () and len(content.sessions()) == 1
    events = [(r["stage"], r["event"]) for r in content.records]
    assert events[0] == ("run", "start") and events[-1] == ("run", "end")
    for stage in ("sensors", "models", "estimation", "evaluation"):
        assert (stage, "start") in events and (stage, "end") in events
        bundle = next(r for r in content.records if r["stage"] == stage and r["event"] == "bundle")
        assert bundle["bundle"] == getattr(after, stage).name
        assert bundle["evidence_label"] == "E0"
    codes = {r.get("code") for r in content.records if r["level"] == "WARNING"}
    assert {"dummy_models", "oracle_arms"} <= codes
    start = content.records[0]
    assert start["run_seed"] == project.run_seed and start["survey_seed"] == project.survey_seed
    assert start["config_hash"] == project.computation_hash()


def test_a_cancelled_run_logs_why(tmp_path: Path) -> None:
    with pytest.raises(RunCancelled):
        run_single(with_duration(default_sensor_suite(), 5.0), tmp_path, cancelled=lambda: True)
    records = read_run_log(tmp_path / RUN_LOG).records
    assert [(r["stage"], r["event"], r["level"]) for r in records] == [
        ("run", "start", "INFO"),
        ("run", "cancelled", "WARNING"),
    ]
