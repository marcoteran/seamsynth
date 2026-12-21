"""M6 headless end-to-end run: default roster, determinism, oracle flags, CLI and firewall."""

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from thesisim.cli import main
from thesisim.core.errors import ConfigError
from thesisim.estimation.runner import (
    EstimationProject,
    default_estimation_project,
    load_estimation_project,
    run_estimation,
)

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    from thesisim.models.runner import default_model_run, run_models
    from thesisim.sensors.generate import write_inertial
    from thesisim.sensors.suite import default_sensor_suite

    sys.path.insert(0, str(ROOT / "04_codebase/scripts"))
    import thesisim_paired_replay as replay

    out = tmp_path_factory.mktemp("m6_runner")
    sensors = write_inertial(
        replay.with_duration(default_sensor_suite(), 30.0), output_root=out / "sensors"
    )
    models = run_models(default_model_run(), sensors, base_dir=out, output_root=out / "models")
    return out, sensors, models


@pytest.fixture(scope="module")
def runs(bundles):
    out, sensors, models = bundles
    project = default_estimation_project()
    first = run_estimation(project, sensors, models, output_root=out / "est")
    second = run_estimation(project, sensors, models, output_root=out / "est")
    return first, second


def test_default_roster_runs_end_to_end_deterministically(runs):
    first, second = runs
    for name in (
        "estimator_outputs.parquet",
        "detector_outputs.parquet",
        "observability_diagnostics.parquet",
        "estimator_specs.json",
        "summary.json",
    ):
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
    summary = json.loads((first / "summary.json").read_text(encoding="utf-8"))
    names = set(summary["estimators"])
    for expected in (
        "source:gnss",
        "pdr_only",
        "pedometer",
        "pdr_ekf",
        "pdr_ukf",
        "pdr_imm",
        "complementary",
        "map_pf",
        "federated/observability_weighted",
        "factor_graph",
        "factor_graph (smoothed)",
        "thesis/ekf",
        "thesis/mfkf",
        "thesis/fgo",
        "pdr_ekf/oracle_labels [ORACLE]",
    ):
        assert expected in names, expected
    assert summary["evidence_label"] == "E0"


def test_manifest_card_and_rows_flag_oracle_arms_and_e0(runs):
    first, _ = runs
    manifest = json.loads((first / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["evidence_label"] == "E0" and manifest["synthetic"] is True
    assert manifest["oracle_arms"] == ["pdr_ekf/oracle_labels [ORACLE]"]
    assert manifest["oracle_truth_queries"] > 0
    table = pq.read_table(first / "estimator_outputs.parquet")
    meta = json.loads(table.schema.metadata[b"thesisim.oracle_arms"])
    assert meta == manifest["oracle_arms"]
    for row in table.select(["estimator", "oracle", "label"]).to_pylist():
        assert row["oracle"] == row["estimator"].endswith("[ORACLE]")
        if row["oracle"]:
            assert "oracle upper-bound arm" in row["label"]
    card = (first / "data_card.yaml").read_text(encoding="utf-8")
    assert "S3-R1" in card and "not representation-invariant" in card
    specs = json.loads((first / "estimator_specs.json").read_text(encoding="utf-8"))
    assert "Engineering approximation" in specs["thesis/ekf"]["notes"][0]
    assert any(
        "bounded counterexample" in n for n in specs["federated/observability_weighted"]["notes"]
    )


def test_observability_panel_rows_and_probe_label(runs):
    first, _ = runs
    rows = pq.read_table(first / "observability_diagnostics.parquet").to_pylist()
    probe = [r for r in rows if r["representation"].startswith("probe:")]
    base = [r for r in rows if r["representation"] == "base"]
    assert probe and base
    assert all("not thesis evidence" in r["label"] for r in probe)
    assert {r["estimator"] for r in base} >= {"federated/observability_weighted", "thesis/mfkf"}


def test_detector_outputs_are_measured_only(runs):
    first, _ = runs
    rows = pq.read_table(first / "detector_outputs.parquet").to_pylist()
    assert {r["detector"] for r in rows} == {"thesis_hmm", "thesis_threshold", "extended"}
    for r in rows:
        features = json.loads(r["features"])
        assert "segment_label" not in features and "truth" not in r["features"]


def test_project_yaml_round_trip_and_cli(tmp_path, bundles, capsys):
    out, sensors, models = bundles
    path = tmp_path / "estimation.thesisim.yaml"
    assert main(["estimate", "default-project", str(path)]) == 0
    assert load_estimation_project(path) == default_estimation_project()
    assert main(["estimate", "schema"]) == 0
    assert "EstimationProject" in capsys.readouterr().out
    small = default_estimation_project().model_copy(
        update=dict(
            filters=default_estimation_project().filters[:1], federated=(), graphs=(), thesis=()
        )
    )
    small_path = tmp_path / "small.thesisim.yaml"
    from thesisim.core.config import save_project

    save_project(small, small_path)
    assert (
        main(
            [
                "estimate",
                "run",
                str(sensors),
                "--models",
                str(models),
                "--project",
                str(small_path),
                "--output-root",
                str(tmp_path / "cli"),
            ]
        )
        == 0
    )
    assert "SYNTHETIC S4 estimator outputs (E0)" in capsys.readouterr().out


def test_oracle_names_and_policy_pairing_are_enforced(bundles):
    _, sensors, models = bundles
    base = default_estimation_project()
    bad = base.filters[0].model_copy(update=dict(name="pdr_ekf [ORACLE]"))
    with pytest.raises(ConfigError, match="oracle arms"):
        run_estimation(
            base.model_copy(update=dict(filters=(bad,), federated=(), graphs=(), thesis=())),
            sensors,
            models,
            output_root=sensors.parent / "bad",
        )
    assert isinstance(base, EstimationProject)


def test_information_gain_arm_and_probe_twins_end_to_end(bundles):
    """Every probe twin of the information-gain arm fuses the same positions (thesisim data)."""
    from thesisim.estimation.federated import ProbeConfig

    _, sensors, models = bundles
    base = default_estimation_project()
    iga = base.federated[0].model_copy(
        update=dict(
            name="federated/information_gain",
            weighting="information_gain",
            probes=(
                ProbeConfig(transform="heterogeneous_units", local="gnss", second_local="ble"),
                ProbeConfig(transform="position_state_units", local="gnss"),
                ProbeConfig(transform="duplicate_row", local="wifi"),
            ),
        )
    )
    project = base.model_copy(
        update=dict(filters=(), federated=(iga,), graphs=(), thesis=(), detectors=())
    )
    out = run_estimation(project, sensors, models, output_root=sensors.parent / "iga")
    rows = pq.read_table(out / "estimator_outputs.parquet").to_pylist()
    by_name: dict[str, list] = {}
    for r in rows:
        if r["estimator"].startswith("federated/information_gain"):
            by_name.setdefault(r["estimator"], []).append(r["position_enu_m"])
    assert len(by_name) == 4
    ref = by_name.pop("federated/information_gain")
    assert len(ref) > 5
    for name, positions in by_name.items():
        assert len(positions) == len(ref), name
        gap = max(abs(a - b) for p, q in zip(ref, positions, strict=True) for a, b in zip(p, q))
        assert gap <= 1e-9, name


def test_estimation_replay_script_short_pair(tmp_path):
    sys.path.insert(0, str(ROOT / "04_codebase/scripts"))
    import thesisim_estimation_replay as script

    record = script.run(12.0, tmp_path)
    assert "estimator_outputs.parquet" in record["identical"]
    assert record["checks"][0]["oracle_arms"] == ["pdr_ekf/oracle_labels [ORACLE]"]
