"""Section 7 default sensor suite composition and the tracked paired-replay script."""

import importlib.util
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq
import pytest

from thesisim.cli import main
from thesisim.gnss.receiver import default_gnss
from thesisim.pedestrian.controls import ControlEvent
from thesisim.sensors.generate import write_inertial
from thesisim.sensors.project import InertialProject, load_inertial_project
from thesisim.sensors.suite import DEFAULT_SUITE_SENSORS, default_sensor_suite

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[3]


def _replay():
    spec = importlib.util.spec_from_file_location(
        "thesisim_paired_replay_test", ROOT / "04_codebase/scripts/thesisim_paired_replay.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_suite_adds_only_missing_blocks_and_keeps_legacy_default():
    base = load_inertial_project()
    legacy_hash = base.computation_hash()
    suite = default_sensor_suite(base)
    assert base.computation_hash() == legacy_hash
    assert load_inertial_project().computation_hash() == legacy_hash
    assert all(x is not None for x in (suite.gnss, suite.radio, suite.steps, suite.pdr))
    assert suite.optional_sensors is None and suite.plugin_sensors is None
    enabled = [i.kind for i in suite.instruments if i.clock.enabled]
    assert enabled == ["accelerometer", "gyroscope", "magnetometer"]
    assert suite.radio.wifi.clock.enabled and suite.radio.ble.enabled
    assert suite.steps.enabled and suite.pdr.enabled and suite.gnss.clock.enabled
    assert suite.steps.output is None and suite.pdr.output is None
    assert suite.radio.receiver_white_sigma is None
    raw = base.model_dump()
    custom = default_gnss().model_dump()
    custom["clock"]["enabled"] = False
    raw["gnss"] = custom
    kept = default_sensor_suite(InertialProject(**raw))
    assert kept.gnss is not None and not kept.gnss.clock.enabled
    assert default_sensor_suite(suite).computation_hash() == suite.computation_hash()


def test_default_suite_bundle_modalities_and_cli(tmp_path, capsys):
    replay = _replay()
    project = replay.with_duration(default_sensor_suite(), 3.0)
    out = write_inertial(project, output_root=tmp_path)
    card = (out / "data_card.yaml").read_text(encoding="utf-8")
    for kind in DEFAULT_SUITE_SENSORS:
        assert f"- {kind}\n" in card
    for kind in ("barometer", "vio", "uwb", "context"):
        assert f"- {kind}\n" not in card
    assert main(["sensors", "generate", "--default-suite", "--output-root", str(tmp_path)]) == 0
    printed = Path(capsys.readouterr().out.split(": ", 1)[1].strip())
    saved = json.loads((printed / "run_manifest.json").read_text())
    assert saved["evidence_label"] == "E0" and saved["synthetic"] is True
    cli_card = (printed / "data_card.yaml").read_text(encoding="utf-8")
    assert all(f"- {kind}\n" in cli_card for kind in DEFAULT_SUITE_SENSORS)


@pytest.mark.parametrize("scenario", ["default_suite", "f2_transport", "vector_extensions"])
def test_paired_replay_script_short_pair(scenario, tmp_path):
    replay = _replay()
    record = replay.replay(scenario, 2.0, tmp_path / "runs", tmp_path / "exports")
    assert record["identical_parquet"] >= (19 if scenario == "f2_transport" else 11)
    assert record["identical_exports"] > 3
    first, second = record["runs"]
    assert first["path"] != second["path"] and first["observations"] == second["observations"]
    assert first["summary"] == second["summary"]
    assert (Path(first["export_path"]) / "ipin_logfile_truth.txt").is_file()
    assert any((Path(first["export_path"]) / "wide").glob("*.parquet"))
    if scenario == "vector_extensions":
        card = (Path(first["path"]) / "data_card.yaml").read_text(encoding="utf-8")
        assert "Gauss-Markov" in card
    if scenario == "f2_transport":
        assert "derived_output_status" in first["summary"]
        assert (Path(first["path"]) / "derived_output_audit.parquet").is_file()


def test_paired_replay_detects_tampering_and_unknown_scenario(tmp_path):
    replay = _replay()
    with pytest.raises(ValueError, match="Unknown scenario"):
        replay.scenario_project("nope")
    project = replay.with_duration(default_sensor_suite(), 1.0)
    out = write_inertial(project, output_root=tmp_path)
    assert replay.verify_bundle(out)["observations"] > 0
    target = out / "accelerometer.parquet"
    target.write_bytes(target.read_bytes() + b"\0")
    with pytest.raises(AssertionError, match="artifact hash"):
        replay.verify_bundle(out)
    other = write_inertial(project, output_root=tmp_path)
    with pytest.raises(AssertionError, match="differs"):
        replay.compare_files(out, other, "accelerometer.parquet")
    with pytest.raises(SystemExit):
        replay.main(["--scenario", "nope"])


def test_paired_replay_main_writes_results(tmp_path, capsys):
    replay = _replay()
    results = tmp_path / "results.json"
    code = replay.main(
        [
            "--scenario",
            "default_suite",
            "--durations",
            "1",
            "--output-root",
            str(tmp_path / "runs"),
            "--results",
            str(results),
        ]
    )
    assert code == 0 and "PAIRED REPLAY PASSED (1 pairs; E0)" in capsys.readouterr().out
    (record,) = json.loads(results.read_text(encoding="utf-8"))
    assert record["scenario"] == "default_suite" and record["duration_s"] == 1.0


def test_speed_control_keeps_every_earlier_sensor_report(tmp_path):
    """A saved set_speed event at t* changes no sensor or truth row before t* (REQ-PED-015)."""
    replay = _replay()
    project, registry = replay.scenario_project("f2_transport")
    t_star = 12.0
    plain = replay.with_duration(project, 20.0)
    raw = plain.model_dump()
    raw["controls"]["events"] = (
        ControlEvent(time=replay._q(t_star, "s"), speed=replay._q(1.7, "m/s")).model_dump(),
    )
    steered = InertialProject(**raw)
    assert steered.computation_hash() != plain.computation_hash()
    first = write_inertial(plain, output_root=tmp_path, registry=registry)
    second = write_inertial(steered, output_root=tmp_path, registry=registry)
    for name, key in (("sensor_log.parquet", "report_time_s"), ("truth_log.parquet", "time_s")):
        a = pq.read_table(first / name).to_pylist()
        b = pq.read_table(second / name).to_pylist()
        before = [r for r in a if r[key] < t_star]
        assert before and before == [r for r in b if r[key] < t_star]
        assert [r for r in a if r[key] >= t_star] != [r for r in b if r[key] >= t_star]
