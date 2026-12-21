"""REQ-ARC-006: the stage commands (``thesisim sensors generate``, ``radiomap generate``,
``models run``, ``estimate run``, ``evaluate run``) append to ``run_log.jsonl`` in their
output root, next to the published bundles and never inside one.

``sensors generate`` is run through the CLI (logged) and through the Python API (no log)
with the same run ID; every deterministic bundle artifact is byte-identical. A refused
second call is logged as an error in a new session (the root already has a log); a call
refused before writing anything leaves a fresh root untouched; a protected repository root
gets no log file.
"""

from __future__ import annotations

import json
from pathlib import Path

from thesisim.cli import _stage_log_root, main
from thesisim.core.config import save_project
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.io.preview import repository_root
from thesisim.io.runlog import RUN_LOG, read_run_log
from thesisim.sensors.generate import write_inertial
from thesisim.sensors.project import InertialProject, load_inertial_project

VOLATILE = {"source_hashes.json"}
"""Bundle files that may differ between two executions (other edits to the source tree)."""


def _hashes(bundle: Path) -> dict[str, str]:
    manifest = json.loads((bundle / "run_manifest.json").read_text(encoding="utf-8"))
    hashes: dict[str, str] = manifest["artifact_hashes"]
    return hashes


def test_sensors_cli_logs_the_stage_without_changing_the_bundle(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    base = load_inertial_project()
    duration = PhysicalParameter(
        value=0.3,
        unit="s",
        provenance=Provenance(kind="declared_assumption", note="Test fixture, not calibration"),
    )
    project = InertialProject(**(base.model_dump() | {"acquisition_duration": duration}))
    path = tmp_path / "project.yaml"
    save_project(project, path)
    root = tmp_path / "cli"
    args = ["sensors", "generate", str(path), "--output-root", str(root), "--run-id", "same"]
    assert main(args) == 0
    capsys.readouterr()
    logged = root / "same"
    direct = write_inertial(project, output_root=tmp_path / "api", run_id="same")
    assert not (tmp_path / "api" / RUN_LOG).exists()
    a, b = _hashes(direct), _hashes(logged)
    assert set(a) == set(b) and RUN_LOG not in b
    assert not any(p.name == RUN_LOG for p in logged.rglob("*"))
    compared = 0
    for name in sorted(n for n in a if Path(n).name not in VOLATILE):
        assert a[name] == b[name], name
        assert (direct / name).read_bytes() == (logged / name).read_bytes(), name
        compared += name.endswith(".parquet")
    assert compared >= 2  # sensor and truth logs at least
    content = read_run_log(root / RUN_LOG)
    assert content.bad_lines == () and len(content.sessions()) == 1
    events = [(r["stage"], r["event"]) for r in content.records]
    assert events == [("sensors", "start"), ("sensors", "end"), ("sensors", "bundle")]
    start, _, bundle = content.records
    assert start["project_name"] == project.project_name and start["entry"] == "stage command"
    assert bundle["bundle"] == "same" and bundle["evidence_label"] == "E0"
    assert bundle["seed"] == project.run_seed and bundle["config_hash"] == (
        project.computation_hash()
    )
    # the same run ID again: refused (no overwrite) and logged as an error in a new session
    assert main(args) == 2
    assert "exists" in capsys.readouterr().err
    content = read_run_log(root / RUN_LOG)
    assert len(content.sessions()) == 2
    last = content.records[-1]
    assert (last["stage"], last["event"], last["level"]) == ("sensors", "error", "ERROR")
    assert last["error_type"] == "OutputExistsError"
    assert _hashes(logged) == b  # the published bundle is untouched
    # refused before anything is written: the output root stays untouched (no log file)
    fresh = tmp_path / "fresh"
    bad = ["sensors", "generate", str(path), "--output-root", str(fresh), "--run-id", "bad id"]
    assert main(bad) == 2
    assert not fresh.exists()
    capsys.readouterr()


def test_protected_roots_get_no_log(tmp_path: Path) -> None:
    project = load_inertial_project()
    repo = repository_root()
    assert _stage_log_root(tmp_path / "out", project) == (tmp_path / "out").resolve()
    assert _stage_log_root(repo / "04_codebase" / "results", project) is None
    assert _stage_log_root(repo, project) is None
    default = _stage_log_root(None, project)
    assert default == (repo / "data/thesisim" / project.project_name).resolve()
