"""M7 headless S5 run: verified inputs, deterministic bundle, report wording, CLI, refusals."""

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from thesisim.cli import main
from thesisim.core.errors import ConfigError
from thesisim.evaluation.runner import (
    PRODUCTS,
    EvaluationProject,
    load_evaluation_project,
    run_evaluation,
)
from thesisim.evaluation.scorer import EvaluationConfig

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    from thesisim.estimation.runner import default_estimation_project, run_estimation
    from thesisim.models.runner import default_model_run, run_models
    from thesisim.sensors.generate import write_inertial
    from thesisim.sensors.suite import default_sensor_suite

    sys.path.insert(0, str(ROOT / "04_codebase/scripts"))
    import thesisim_paired_replay as replay

    out = tmp_path_factory.mktemp("m7_runner")
    sensors = write_inertial(
        replay.with_duration(default_sensor_suite(), 30.0), output_root=out / "sensors"
    )
    models = run_models(default_model_run(), sensors, base_dir=out, output_root=out / "models")
    estimation = run_estimation(
        default_estimation_project(), sensors, models, output_root=out / "est"
    )
    return out, sensors, models, estimation


def _digests(bundle: Path) -> dict[str, str]:
    return {
        p.relative_to(bundle).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(bundle.rglob("*"))
        if p.is_file()
    }


@pytest.fixture(scope="module")
def evaluations(chain):
    out, sensors, models, estimation = chain
    before = [_digests(b) for b in (sensors, models, estimation)]
    first = run_evaluation(EvaluationProject(), estimation, sensors, models, output_root=out / "ev")
    second = run_evaluation(
        EvaluationProject(), estimation, sensors, models, output_root=out / "ev"
    )
    after = [_digests(b) for b in (sensors, models, estimation)]
    return first, second, before, after


def test_evaluation_is_deterministic_and_leaves_sources_untouched(evaluations):
    first, second, before, after = evaluations
    assert first != second
    for name in PRODUCTS:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
    assert before == after


def test_manifest_card_and_tables_are_e0_and_flag_oracle_arms(evaluations, chain):
    first = evaluations[0]
    manifest = json.loads((first / "run_manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["artifact_hashes"].items():
        assert hashlib.sha256((first / name).read_bytes()).hexdigest() == digest
    assert manifest["evidence_label"] == "E0" and manifest["synthetic"] is True
    assert manifest["verified"] is False and manifest["registered_experiment"] is False
    assert manifest["oracle_arms"] == ["pdr_ekf/oracle_labels [ORACLE]"]
    assert (
        manifest["seed"]
        == json.loads((chain[3] / "run_manifest.json").read_text(encoding="utf-8"))["seed"]
    )
    rows = pq.read_table(first / "run_metrics.parquet").to_pylist()
    meta = pq.read_schema(first / "run_metrics.parquet").metadata
    assert meta[b"thesisim.evidence_label"] == b"E0" and meta[b"thesisim.synthetic"] == b"true"
    overall = [r for r in rows if r["scope_kind"] == "overall"]
    names = [r["estimator"] for r in overall]
    assert names == sorted(names) and len(names) == len(set(names))
    assert all(r["oracle"] == r["estimator"].endswith("[ORACLE]") for r in rows)
    summary = json.loads((first / "summary.json").read_text(encoding="utf-8"))
    assert summary["segments"] == ["indoor_A"] and summary["transitions"] == 0
    assert summary["scripted_dropouts"] == 0 and summary["evidence_label"] == "E0"
    for r in overall:
        if r["n_scored"]:
            assert r["p50_m"] <= r["p75_m"] <= r["p90_m"] <= r["p95_m"] <= r["max_m"]
            assert 0.0 <= r["availability"] <= 1.0
    detectors = json.loads((first / "detector_metrics.json").read_text(encoding="utf-8"))
    assert sorted(detectors) == ["extended", "thesis_hmm", "thesis_threshold"]
    assert all(d["true_changes"] == 0 for d in detectors.values())
    errors = pq.read_table(first / "error_series.parquet").to_pylist()
    assert {e["estimator"] for e in errors} <= set(names)


def test_report_states_synthetic_scope_warnings_and_never_ranks(evaluations):
    first = evaluations[0]
    md = (first / "report.md").read_text(encoding="utf-8")
    html_text = (first / "report.html").read_text(encoding="utf-8")
    for text in (md, html_text):
        assert "SYNTHETIC" in text and "S3-R1" in text and "E0" in text and "D-F" in text
        assert "Oracle arms used" in text and "Dummy models used" in text
        assert "Leakage-guard findings" in text and "Unverified parameters" in text
        assert "not thesis evidence" in text and "BLK-005" in text
        assert "ISO/IEC 18305" in text and "unverified" in text
    lowered = md.lower()
    for forbidden in ("best", "outperform", "winner", "superior to", "is accurate", "validated."):
        assert forbidden not in lowered, forbidden
    assert md.index("## Synthetic-data statement") < md.index("## Accuracy, overall")
    table = md.split("**Overall horizontal error**")[1].split("\n\n")[1].splitlines()[2:]
    listed = [re.sub(r" \(oracle\)$", "", line.split(" | ")[0].lstrip("| ")) for line in table]
    assert listed == sorted(listed)
    assert md.count("**") // 2 == html_text.count("<table>")


def test_inputs_must_belong_together_and_verify(chain, tmp_path):
    out, sensors, models, estimation = chain
    with pytest.raises(ConfigError, match="pass that model bundle"):
        run_evaluation(EvaluationProject(), estimation, sensors, output_root=tmp_path)
    with pytest.raises(ConfigError, match="sensor_log.parquet"):
        run_evaluation(EvaluationProject(), estimation, models, models, output_root=tmp_path)
    tampered = tmp_path / "tampered"
    shutil.copytree(estimation, tampered)
    with (tampered / "estimator_outputs.parquet").open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(ConfigError, match="does not match the manifest"):
        run_evaluation(EvaluationProject(), tampered, sensors, models, output_root=tmp_path)
    truthless = tmp_path / "truthless"
    shutil.copytree(sensors, truthless)
    (truthless / "truth_log.parquet").unlink()
    with pytest.raises(ConfigError, match="truth_log.parquet is missing"):
        run_evaluation(EvaluationProject(), estimation, truthless, models, output_root=tmp_path)
    with pytest.raises(ConfigError, match="Repository outputs"):
        run_evaluation(
            EvaluationProject(), estimation, sensors, models, output_root=ROOT / "08_evidence"
        )


def test_project_yaml_round_trip_and_cli(chain, tmp_path, capsys):
    out, sensors, models, estimation = chain
    path = tmp_path / "evaluation.thesisim.yaml"
    assert main(["evaluate", "default-project", str(path)]) == 0
    assert load_evaluation_project(path) == EvaluationProject()
    assert main(["evaluate", "schema"]) == 0
    assert "EvaluationConfig" in capsys.readouterr().out
    custom = EvaluationProject(evaluation=EvaluationConfig(max_age_s=0.5))
    from thesisim.core.config import save_project

    save_project(custom, path, overwrite=True)
    args = ["evaluate", "run", str(estimation), "--sensors", str(sensors), "--models",
            str(models), "--project", str(path), "--output-root", str(tmp_path / "cli"),
            "--run-id", "cli_report"]  # fmt: skip
    assert main(args) == 0
    printed = capsys.readouterr().out
    assert "SYNTHETIC S5 evaluation report (E0)" in printed and "report.md" in printed
    report = tmp_path / "cli" / "cli_report" / "report.md"
    assert "| max_age_s | 0.500 |" in report.read_text(encoding="utf-8")
    assert main(args) == 2  # existing output is never overwritten
    assert main(["evaluate", "run", str(estimation), "--sensors", str(models)]) == 2


def test_evaluation_is_not_reachable_from_ordinary_inference(repo_root):
    """S5 may read truth; S4 may not import S5 (pyproject contract, checked statically here)."""
    import ast

    for package in ("estimation", "models"):
        for path in (repo_root / "04_codebase/src/thesisim" / package).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("thesisim.evaluation"), path
                if isinstance(node, ast.Import):
                    assert all(not a.name.startswith("thesisim.evaluation") for a in node.names)
