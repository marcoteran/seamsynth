"""Analytical gyro/stride fixtures, freshness boundaries and causal bundle replay."""

import json
import math

import numpy as np
import pyarrow.parquet as pq
from pydantic import ValidationError
import pytest

from thesisim.cli import main
from thesisim.core.config import save_project
from thesisim.core.errors import ConfigError
from thesisim.core.measurements import (
    PdrObservation,
    StepObservation,
    StepQuality,
    VectorObservation,
)
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.sensors.generate import observation_schema, write_inertial
from thesisim.sensors.pdr import PdrConfig, PdrOdometry, default_pdr
from thesisim.sensors.project import InertialProject, load_inertial_project
from thesisim.sensors.steps import StepDetectorConfig, default_steps


def q(value, unit):
    return PhysicalParameter(
        value=float(value),
        unit=unit,
        provenance=Provenance(kind="declared_assumption", note="PDR analytical test"),
    )


def config(**kwargs):
    return PdrConfig(**(default_pdr().model_dump() | kwargs))


def vector(t, kind, values):
    return VectorObservation(
        sensor=kind,
        index=round(t * 100),
        timestamp_s=t,
        report_time_s=t,
        value=tuple(float(v) for v in values),
        clipped=(False,) * 3,
        unit={"accelerometer": "m/s2", "gyroscope": "rad/s", "magnetometer": "uT"}[kind],
    )


def step(t, count=1, prominence=1.0):
    return StepObservation(
        index=count - 1,
        timestamp_s=t - 0.03,
        report_time_s=t,
        step=StepQuality(count=count, prominence_mps2=prominence),
    )


def prime(engine, t=0.0, rate=0.0):
    engine.sample(vector(t, "accelerometer", (0, 0, 9.8)))
    engine.sample(vector(t, "gyroscope", (0, 0, rate)))


def test_fourth_root_calibration_bounds_and_enu_displacement():
    engine = PdrOdometry(
        config(
            initial_heading=q(math.pi / 2, "rad"),
            calibration_error=q(0.1, "1"),
            length_coefficient=q(0.5, "m/(m/s2)^0.25"),
        )
    )
    prime(engine)
    record = engine.sample(step(0.01, prominence=1.0))
    assert record.value == pytest.approx((0.0, 0.55))
    assert record.odometry.step_length_m == pytest.approx(0.55)
    assert record.report_time_s == 0.02
    assert record.timestamp_s == pytest.approx(-0.02)
    assert engine.sample(step(0.02, 2, 16.0)).odometry.step_length_m == pytest.approx(1.1)
    assert engine.sample(step(0.03, 3, 1e12)).odometry.step_length_m == 1.2
    assert engine.sample(step(0.04, 4, 1e-12)).odometry.step_length_m == 0.1


def test_constant_yaw_rate_and_calibration_drift_are_analytical():
    engine = PdrOdometry(config(walking_heading_offset=q(0.2, "rad")))
    for i in range(101):
        prime(engine, i / 100, 0.3)
    record = engine.sample(step(1.001))
    assert engine.heading == pytest.approx(0.3)
    assert record.odometry.heading_rad == pytest.approx(0.5)
    assert record.value == pytest.approx(tuple(0.5775 * np.array([math.cos(0.5), math.sin(0.5)])))


def test_tilted_device_projection_and_trapezoid():
    engine = PdrOdometry(default_pdr())
    for t, rate in [(0.0, 0.0), (0.1, 2.0)]:
        engine.sample(vector(t, "accelerometer", (9.8, 0, 0)))
        engine.sample(vector(t, "gyroscope", (rate, 100, 0)))
    assert engine.sample(step(0.11)).odometry.heading_rad == pytest.approx(0.1)


def test_stale_inputs_and_gaps_never_integrate_unobserved_motion():
    engine = PdrOdometry(default_pdr())
    assert engine.sample(step(0.0)) is None
    prime(engine, 0.1, 1.0)
    assert engine.sample(step(0.11, 2)) is not None
    assert engine.sample(step(1.0, 3)) is None
    engine.sample(vector(1.1, "gyroscope", (0, 0, 1)))
    assert engine.sample(step(1.11, 4)) is None  # stale tilt
    prime(engine, 2.0, 1.0)
    record = engine.sample(step(2.01, 5))
    assert record.odometry.heading_rad == 0.0
    assert record.index == 1 and record.odometry.step_count == 5
    prime(engine, 2.1, 1.0)
    assert engine.sample(step(2.11, 6)).odometry.heading_rad == pytest.approx(0.1)


def test_zero_specific_force_suppresses_heading_until_fresh_vectors():
    engine = PdrOdometry(default_pdr())
    prime(engine)
    engine.sample(vector(0.1, "accelerometer", (0, 0, 0)))
    engine.sample(vector(0.1, "gyroscope", (0, 0, 1)))
    assert engine.sample(step(0.11)) is None
    prime(engine, 0.2)
    assert engine.sample(step(0.21, 2)) is not None


def test_magnetometer_has_no_implicit_aiding_and_disabled_has_no_output():
    engine = PdrOdometry(default_pdr())
    prime(engine)
    engine.sample(vector(0.01, "magnetometer", (1, 20, 300)))
    assert engine.sample(step(0.02)).odometry.heading_rad == 0.0
    off = PdrOdometry(config(enabled=False))
    prime(off)
    assert off.sample(step(0.01)) is None


def test_reject_duplicate_order_step_count_and_observation_truth_fields():
    engine = PdrOdometry(default_pdr())
    prime(engine)
    with pytest.raises(ConfigError, match="order"):
        engine.sample(vector(0.0, "accelerometer", (0, 0, 9.8)))
    record = engine.sample(step(0.01))
    with pytest.raises(ConfigError, match="counts"):
        engine.sample(step(0.02))
    for extra in ({"truth_heading": 0.0}, {"position_enu_m": (0.0, 0.0)}, {"true_length": 1.0}):
        with pytest.raises(ValidationError):
            PdrObservation(**(record.model_dump() | extra))


@pytest.mark.parametrize(
    "key,value",
    [
        ("calibration_error", q(-1, "1")),
        ("calibration_error", q(0, "m")),
        ("length_coefficient", q(0, "m/(m/s2)^0.25")),
        ("minimum_length", q(2, "m")),
        ("initial_heading", q(0, "deg")),
        ("walking_heading_offset", q(0, "s")),
        ("maximum_gap", q(0, "s")),
        ("tilt_time_constant", q(0, "s")),
        ("latency", q(0, "s")),
    ],
)
def test_invalid_physical_parameters(key, value):
    with pytest.raises(ValidationError):
        config(**{key: value})


def test_overflow_guards_and_unrepresentable_latency():
    engine = PdrOdometry(config(length_coefficient=q(1e308, "m/(m/s2)^0.25")))
    prime(engine)
    with pytest.raises(ConfigError, match="length overflow"):
        engine.sample(step(0.01, prominence=1e308))
    engine = PdrOdometry(config(latency=q(1e-320, "s")))
    prime(engine, 1.0)
    with pytest.raises(ConfigError, match="representable"):
        engine.sample(step(1.01))
    engine = PdrOdometry(config(maximum_gap=q(10, "s")))
    prime(engine, 0.0, 1e308)
    with pytest.raises(ConfigError, match="increment overflow"):
        prime(engine, 3.0, 1e308)


def test_future_samples_do_not_change_emitted_increment():
    engine = PdrOdometry(default_pdr())
    prime(engine)
    emitted = engine.sample(step(0.01))
    expected = emitted.model_dump()
    prime(engine, 0.1, 10.0)
    assert emitted.model_dump() == expected
    assert engine.sample(step(0.11, 2)).odometry.heading_rad != expected["odometry"]["heading_rad"]


def test_dependencies_and_schema_superset():
    base = load_inertial_project()
    with pytest.raises(ValidationError, match="requires enabled"):
        InertialProject(**(base.model_dump() | {"pdr": default_pdr()}))
    instruments = tuple(i for i in base.instruments if i.kind != "gyroscope")
    with pytest.raises(ValidationError, match="requires enabled"):
        InertialProject(
            **(
                base.model_dump()
                | {"pdr": default_pdr(), "steps": default_steps(), "instruments": instruments}
            )
        )
    assert set(observation_schema(steps=True).names) < set(observation_schema(pdr=True).names)


def test_bundle_receipt_order_nonempty_replay_and_cli(tmp_path, capsys):
    base = load_inertial_project()
    steps = StepDetectorConfig(
        **(
            default_steps().model_dump()
            | {"peak_threshold": q(0.05, "m/s2"), "minimum_prominence": q(0.05, "m/s2")}
        )
    )
    project = InertialProject(
        **(
            base.model_dump()
            | {"steps": steps, "pdr": default_pdr(), "acquisition_duration": q(20, "s")}
        )
    )
    a = write_inertial(project, output_root=tmp_path)
    saved = tmp_path / "pdr.yaml"
    save_project(project, saved)
    assert (
        main(
            [
                "sensors",
                "generate",
                str(saved),
                "--pdr",
                "--output-root",
                str(tmp_path),
                "--run-id",
                "replay",
            ]
        )
        == 0
    )
    assert "SYNTHETIC" in capsys.readouterr().out
    b = tmp_path / "replay"
    for p in a.glob("*.parquet"):
        assert p.read_bytes() == (b / p.name).read_bytes()
    rows = pq.read_table(a / "sensor_log.parquet").to_pylist()
    keys = [(r["report_time_s"], r["sensor"], r["index"]) for r in rows]
    assert keys == sorted(keys)
    odometry = pq.read_table(a / "pdr.parquet").to_pylist()
    summary = json.loads((a / "summary.json").read_text())
    assert odometry and len(odometry) == summary["pdr_reports"]
    assert len(rows) == summary["observations"]
    assert all(
        math.hypot(*r["value"]) == pytest.approx(r["odometry"]["step_length_m"]) for r in odometry
    )
    # Initial CLI enablement composes both dependencies without changing defaults.
    save_project(
        InertialProject(**(base.model_dump() | {"acquisition_duration": q(0.1, "s")})),
        tmp_path / "base.yaml",
    )
    assert (
        main(
            [
                "sensors",
                "generate",
                str(tmp_path / "base.yaml"),
                "--pdr",
                "--output-root",
                str(tmp_path),
                "--run-id",
                "enabled",
            ]
        )
        == 0
    )
    assert (
        pq.read_schema(tmp_path / "enabled/sensor_log.parquet").metadata[b"thesisim.schema_version"]
        == b"5"
    )
    off = InertialProject(
        **(
            project.model_dump()
            | {"pdr": config(enabled=False), "acquisition_duration": q(0.1, "s")}
        )
    )
    result = write_inertial(off, output_root=tmp_path)
    assert not (result / "pdr.parquet").exists()
