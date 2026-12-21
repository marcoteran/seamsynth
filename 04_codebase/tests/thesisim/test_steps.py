"""Causal measured-step fixtures, audit accounting, legacy bytes and integrated replay."""

import hashlib
import json
import math
from pathlib import Path

from hypothesis import given, strategies as st
import pyarrow.parquet as pq
from pydantic import ValidationError
import pytest

from thesisim.cli import main
from thesisim.core.config import save_project
from thesisim.core.errors import ConfigError
from thesisim.core.measurements import StepObservation, VectorObservation
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.gnss.receiver import default_gnss
from thesisim.sensors.generate import observation_schema, write_inertial
from thesisim.sensors.project import InertialProject, load_inertial_project
from thesisim.sensors.radio import default_radio_sensors
from thesisim.sensors.step_audit import match_steps
from thesisim.sensors.steps import StepDetector, StepDetectorConfig, default_steps


def q(value, unit):
    return PhysicalParameter(
        value=float(value),
        unit=unit,
        provenance=Provenance(kind="declared_assumption", note="Analytical step test"),
    )


def config(**kwargs):
    return StepDetectorConfig(**(default_steps().model_dump() | kwargs))


def sample(t, z, stamp=None, xy=(0.0, 0.0)):
    return VectorObservation(
        sensor="accelerometer",
        index=round(t * 100),
        timestamp_s=t if stamp is None else stamp,
        report_time_s=t,
        value=(*xy, float(z)),
        unit="m/s2",
        clipped=(False,) * 3,
    )


def wave(detector, duration=10.0, phase=0.0, offset=0.0):
    records = []
    for i in range(round(duration * 100) + 1):
        t = i / 100 + offset
        result = detector.sample(sample(t, 9.8 + 2 * math.sin(4 * math.pi * t + phase)))
        if result is not None:
            records.append(result)
    return records


def test_sinusoid_count_refractory_timing_and_counter():
    detector = StepDetector(default_steps())
    records = wave(detector)
    assert len(records) == 20
    assert [r.step.count for r in records] == list(range(1, 21))
    assert all(b.timestamp_s - a.timestamp_s >= 0.3 for a, b in zip(records, records[1:]))
    assert all(r.report_time_s >= r.timestamp_s + 0.0199 for r in records)
    assert all(r.step.prominence_mps2 > 0.5 for r in records)
    assert len(wave(StepDetector(config(refractory_interval=q(0.7, "s"))))) == 10


def test_no_stationary_or_below_threshold_steps():
    detector = StepDetector(default_steps())
    assert all(detector.sample(sample(i / 100, 9.8)) is None for i in range(1000))
    assert wave(StepDetector(config(peak_threshold=q(100, "m/s2")))) == []
    assert wave(StepDetector(config(minimum_prominence=q(100, "m/s2")))) == []


def test_confirmation_is_causal_and_terminal_peak_is_not_invented():
    detector = StepDetector(config(smoothing_time_constant=q(0, "s")))
    assert detector.sample(sample(0.0, 9.8)) is None
    assert detector.sample(sample(0.01, 15)) is None
    assert detector.count == 0
    result = detector.sample(sample(0.02, 9.8))
    assert result.timestamp_s == 0.01
    assert result.report_time_s == pytest.approx(0.03)
    assert result.step.count == 1
    assert result.value == (1.0,)


def test_gap_resets_filters_without_resetting_cumulative_count():
    detector = StepDetector(config(smoothing_time_constant=q(0, "s")))
    for t, v in [(0.0, 9.8), (0.01, 15), (0.02, 9.8)]:
        detector.sample(sample(t, v))
    assert detector.sample(sample(2.0, 25)) is None
    assert detector.sample(sample(2.01, 30)) is None
    assert detector.sample(sample(2.02, 25)).step.count == 2


def test_jittered_timestamps_are_preserved_not_used_as_filter_time():
    left, right = StepDetector(default_steps()), StepDetector(default_steps())
    for i in range(501):
        t = i / 100
        a = sample(t, 9.8 + 2 * math.sin(4 * math.pi * t))
        b = a.model_copy(update={"timestamp_s": -t})
        x, y = left.sample(a), right.sample(b)
        assert (x is None) == (y is None)
        if x:
            assert x.report_time_s == y.report_time_s
            assert x.timestamp_s == -y.timestamp_s
            assert x.step == y.step


@given(angle=st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False))
def test_device_rotation_does_not_change_magnitude_detection(angle):
    left, right = StepDetector(default_steps()), StepDetector(default_steps())
    for i in range(201):
        t = i / 100
        z = 9.8 + 2 * math.sin(4 * math.pi * t)
        a = left.sample(sample(t, z))
        b = right.sample(sample(t, z * math.cos(angle), xy=(z * math.sin(angle), 0.0)))
        assert (a is None) == (b is None)
        if a:
            assert a.timestamp_s == b.timestamp_s
            assert a.step.prominence_mps2 == pytest.approx(b.step.prominence_mps2)


def test_invalid_source_order_and_overflow():
    detector = StepDetector(default_steps())
    with pytest.raises(ConfigError, match="accelerometer"):
        detector.sample(sample(0.0, 0).model_copy(update={"sensor": "gyroscope"}))
    detector.sample(sample(1.0, 9.8))
    for t in (1.0, 0.5):
        with pytest.raises(ConfigError, match="increasing"):
            detector.sample(sample(t, 9.8))
    with pytest.raises(ConfigError, match="overflow"):
        StepDetector(default_steps()).sample(sample(0.0, 1.7e308, xy=(1.7e308, 1.7e308)))
    assert wave(StepDetector(config(enabled=False))) == []


@pytest.mark.parametrize(
    "field,parameter",
    [
        ("latency", q(-1, "s")),
        ("matching_tolerance", q(-1, "s")),
        ("baseline_time_constant", q(0, "s")),
        ("maximum_gap", q(0, "s")),
        ("refractory_interval", q(0, "s")),
        ("smoothing_time_constant", q(2, "Hz")),
        ("peak_threshold", q(0, "m/s2")),
        ("minimum_prominence", q(1, "m")),
    ],
)
def test_parameter_units_and_ranges(field, parameter):
    with pytest.raises(ValidationError):
        config(**{field: parameter})


def test_observation_forbids_truth_and_inconsistent_counts():
    record = wave(StepDetector(default_steps()), 1.0)[0]
    for extra in (
        {"position": (0.0, 0.0)},
        {"truth_index": 1},
        {"fault_ids": []},
        {"value": (2.0,)},
        {"index": 20},
    ):
        with pytest.raises(ValidationError):
            StepObservation(**(record.model_dump() | extra))


def test_audit_false_missed_and_ambiguous_pairing():
    rows = match_steps([0.5, 1.0, 1.1, 4.0], [1.05, 2.0, 4.2], 0.25)
    assert [r["status"] for r in rows] == ["false", "matched", "false", "missed", "matched"]
    assert [r["detected_index"] for r in rows if r["detected_index"] is not None] == [0, 1, 2, 3]
    assert [r["truth_index"] for r in rows if r["truth_index"] is not None] == [1, 2, 3]
    assert rows[1]["residual_s"] == pytest.approx(-0.05)
    assert match_steps([], [], 0) == []
    assert match_steps([1.0], [], 0)[0]["status"] == "false"
    assert match_steps([], [1.0], 0)[0]["status"] == "missed"
    assert match_steps([1.0], [1.0], 0)[0]["status"] == "matched"


@pytest.mark.parametrize(
    "detected,truth,tolerance",
    [
        ([1.0, 1.0], [], 1),
        ([], [2.0, 1.0], 1),
        ([float("nan")], [], 1),
        ([], [-1.0], 1),
        ([], [], -1),
        ([], [], float("inf")),
    ],
)
def test_audit_rejects_invalid_clocks(detected, truth, tolerance):
    with pytest.raises(ConfigError):
        match_steps(detected, truth, tolerance)


@pytest.mark.parametrize("version", [1, 2, 3])
def test_legacy_parquet_bytes_and_project_hash_are_unchanged(version, tmp_path):
    expected = json.loads(
        (Path(__file__).parent / "golden/sensor_schema_1_3_hashes.json").read_text()
    )[str(version)]
    project = load_inertial_project()
    extra = {"acquisition_duration": q(0.1, "s")}
    # The golden uses the original provenance, not this test's synthetic label.
    extra["acquisition_duration"] = project.acquisition_duration.model_copy(update={"value": 0.1})
    if version >= 2:
        extra["gnss"] = default_gnss()
    if version >= 3:
        extra["radio"] = default_radio_sensors()
    project = InertialProject(**(project.model_dump() | extra))
    assert project.computation_hash() == expected["config_hash"]
    directory = write_inertial(project, output_root=tmp_path)
    actual = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob("*.parquet")
    }
    assert actual == expected["parquet"]


def test_bundle_replay_separation_counts_and_enabled_dependency(tmp_path):
    base = load_inertial_project()
    project = InertialProject(
        **(
            base.model_dump()
            | {
                # Exercise nonempty serialization during the low-amplitude startup.
                # This is an explicit test fixture, not a calibration of the preset.
                "steps": config(peak_threshold=q(0.05, "m/s2"), minimum_prominence=q(0.05, "m/s2")),
                "acquisition_duration": q(20, "s"),
            }
        )
    )
    saved = tmp_path / "steps.yaml"
    save_project(project, saved)
    replay = load_inertial_project(saved)
    assert project.computation_hash() == replay.computation_hash()
    a = write_inertial(project, output_root=tmp_path)
    b = write_inertial(replay, output_root=tmp_path)
    for p in a.glob("*.parquet"):
        assert p.read_bytes() == (b / p.name).read_bytes()
    rows = pq.read_table(a / "sensor_log.parquet").to_pylist()
    assert [(r["report_time_s"], r["sensor"], r["index"]) for r in rows] == sorted(
        (r["report_time_s"], r["sensor"], r["index"]) for r in rows
    )
    steps = pq.read_table(a / "step_detector.parquet").to_pylist()
    summary = json.loads((a / "summary.json").read_text())
    assert steps and summary["detected_steps"] == len(steps)
    assert len(rows) == summary["observations"]
    assert set(rows[0]) == set(observation_schema(steps=True).names)
    assert not {"truth_index", "position_enu_m", "status", "residual_s"}.intersection(rows[0])
    audit = pq.read_table(a / "step_audit.parquet")
    assert b"forbidden for ordinary inference" in audit.schema.metadata[b"thesisim.product"]
    assert len(steps) == summary["step_audit"]["matched"] + summary["step_audit"]["false"]
    for bad in [(), tuple(i for i in base.instruments if i.kind != "accelerometer")]:
        with pytest.raises(ValidationError):
            InertialProject(**(project.model_dump() | {"instruments": bad}))
    disabled = tuple(
        i.model_copy(update={"clock": i.clock.model_copy(update={"enabled": False})})
        if i.kind == "accelerometer"
        else i
        for i in base.instruments
    )
    with pytest.raises(ValidationError, match="enabled accelerometer"):
        InertialProject(**(project.model_dump() | {"instruments": disabled}))


def test_cli_steps_opt_in_and_disabled_config(tmp_path, capsys):
    project = load_inertial_project()
    project = InertialProject(**(project.model_dump() | {"acquisition_duration": q(0.1, "s")}))
    path = tmp_path / "project.yaml"
    save_project(project, path)
    assert (
        main(
            [
                "sensors",
                "generate",
                str(path),
                "--steps",
                "--output-root",
                str(tmp_path),
                "--run-id",
                "cli_steps",
            ]
        )
        == 0
    )
    assert "SYNTHETIC" in capsys.readouterr().out
    assert (
        pq.read_schema(tmp_path / "cli_steps/sensor_log.parquet").metadata[
            b"thesisim.schema_version"
        ]
        == b"4"
    )
    off = InertialProject(**(project.model_dump() | {"steps": config(enabled=False)}))
    directory = write_inertial(off, output_root=tmp_path)
    assert (
        pq.read_schema(directory / "sensor_log.parquet").metadata[b"thesisim.schema_version"]
        == b"1"
    )
    assert not (directory / "step_detector.parquet").exists()
