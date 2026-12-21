"""Analytic inertial frames, stochastic moments, ADC and inference-safe bundle replay."""

import json
from dataclasses import replace

import numpy as np
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from thesisim.cli import main
from thesisim.core.config import save_project
from thesisim.core.errors import ConfigError
from thesisim.core.measurements import VectorObservation
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.rng import RandomStreams
from thesisim.sensors.clock import acquisition_schedule
from thesisim.sensors.faults import FaultRule
from thesisim.sensors.generate import observation_schema, write_inertial
from thesisim.sensors.project import InertialProject, load_inertial_project
from thesisim.sensors.vector import (
    VectorInstrument,
    VectorInstrumentConfig,
    rotate_to_device,
    specific_force,
)


def q(value, unit):
    return PhysicalParameter(
        value=float(value),
        unit=unit,
        provenance=Provenance(kind="declared_assumption", note="Synthetic instrument test"),
    )


@pytest.fixture(scope="module")
def project():
    return load_inertial_project()


def quiet(config):
    data = config.model_dump()
    for name in ("white_density", "bias_diffusion", "initial_bias", "quantization"):
        data[name] = tuple(q(0, v.unit) for v in getattr(config, name))
    return VectorInstrumentConfig(**data)


def events(config, duration):
    return list(acquisition_schedule((config.clock,), duration, RandomStreams(17)))


def test_specific_force_and_magnetic_frame_projection():
    identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    roll90 = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))
    assert specific_force(identity, (0.0, 0.0, 0.0), 10.0) == (0.0, 0.0, 10.0)
    assert specific_force(identity, (0.0, 0.0, -10.0), 10.0) == (0.0, 0.0, 0.0)
    assert specific_force(roll90, (1.0, 2.0, 3.0), 10.0) == (1.0, 13.0, -2.0)
    assert rotate_to_device(roll90, (20.0, 30.0, 40.0)) == (20.0, 40.0, -30.0)
    for rotation in (
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
        ((2.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        ((1.0, 0.0, 0.0),),
    ):
        with pytest.raises(ConfigError):
            rotate_to_device(rotation, (0.0, 0.0, 1.0))
    with pytest.raises(ConfigError):
        specific_force(identity, (0.0, 0.0, 0.0), 0.0)


def test_response_bias_quantization_saturation_and_safe_contract(project):
    config = quiet(project.instruments[0])
    config = VectorInstrumentConfig(
        **(
            config.model_dump()
            | dict(
                response=(
                    (q(2, "1"), q(0.1, "1"), q(0, "1")),
                    (q(0, "1"), q(1, "1"), q(0, "1")),
                    (q(0, "1"), q(0, "1"), q(1, "1")),
                ),
                initial_bias=(q(1, "m/s2"), q(-1, "m/s2"), q(0, "m/s2")),
                quantization=(q(0.5, "m/s2"),) * 3,
                saturation=(q(10, "m/s2"),) * 3,
            )
        )
    )
    engine = VectorInstrument(config, (), RandomStreams(1))
    record, audit = engine.sample(events(config, 0)[0], (8.0, 2.2, -11.0))
    assert record.value == (10.0, 1.0, -10.0) and record.clipped == (True, False, True)
    assert audit.value[0] == pytest.approx(17.22)
    assert set(record.model_dump()) == set(observation_schema().names)
    for extra in (
        {"position_enu_m": (1.0, 2.0, 3.0)},
        {"active_fault_ids": ("secret",)},
        {"acquisition_time_s": 0.0},
    ):
        with pytest.raises(ValidationError):
            VectorObservation(**(record.model_dump() | extra))
    with pytest.raises(ValidationError):
        VectorObservation(**(record.model_dump() | dict(unit="uT")))


def test_noise_density_and_bias_increment_variance(project):
    config = VectorInstrumentConfig(
        **(project.instruments[0].model_dump() | dict(quantization=(q(0, "m/s2"),) * 3))
    )
    engine = VectorInstrument(config, (), RandomStreams(91))
    residuals = []
    biases = []
    for event in events(config, 100):
        record, _ = engine.sample(event, (0.0, 0.0, 0.0))
        residuals.append(np.array(record.value) - engine.bias)
        biases.append(engine.bias.copy())
    residuals = np.array(residuals)
    sigma = config.white_density[0].value * np.sqrt(config.clock.rate.value)
    n = len(residuals)
    assert np.max(np.abs(residuals.mean(axis=0))) < 6 * sigma / np.sqrt(n)
    assert np.max(np.abs(residuals.var(axis=0, ddof=1) - sigma**2)) < 6 * sigma**2 * np.sqrt(
        2 / (n - 1)
    )
    increments = np.diff(biases, axis=0)
    expected = config.bias_diffusion[0].value ** 2 / config.clock.rate.value
    assert np.max(np.abs(increments.var(axis=0, ddof=1) - expected)) < 6 * expected * np.sqrt(
        2 / (n - 2)
    )


def test_dropped_attempts_advance_bias_and_noise_and_faults(project):
    config = project.instruments[1]
    first = VectorInstrument(config, (), RandomStreams(10))
    second = VectorInstrument(config, (), RandomStreams(10))
    sequence = events(config, 0.1)
    for i, event in enumerate(sequence):
        a, _ = first.sample(event, (0.1, 0.2, 0.3))
        b, _ = second.sample(replace(event, dropped=i % 2 == 0), (0.1, 0.2, 0.3))
        if i % 2:
            assert a == b
        else:
            assert b is None
        np.testing.assert_array_equal(first.bias, second.bias)
    freeze = FaultRule(
        id="freeze", sensor_id="gyroscope", mode="stuck", start=q(0.01, "s"), end=q(0.03, "s")
    )
    engine = VectorInstrument(quiet(config), (freeze,), RandomStreams(1))
    values = [
        engine.sample(event, (float(i), 0.0, 0.0))[0].value[0]
        for i, event in enumerate(sequence[:4])
    ]
    assert values == [0.0, 0.0, 0.0, 3.0]


def test_instrument_and_project_validation(project):
    config = project.instruments[0]
    for changes in (
        dict(kind="gyroscope"),
        dict(white_density=(q(-1, "m/s2 sqrt(s)"),) * 3),
        dict(saturation=(q(0, "m/s2"),) * 3),
        dict(quantization=(q(1000, "m/s2"),) * 3),
        dict(quantization=(q(1e-320, "m/s2"),) * 3),
        dict(response=((q(0, "1"),) * 3,) * 3),
    ):
        with pytest.raises(ValidationError):
            VectorInstrumentConfig(**(config.model_dump() | changes))
    for changes in (
        dict(instruments=(config, config)),
        dict(device_lever_arm=(q(1, "m"),) * 3),
        dict(faults=(FaultRule(id="bad", sensor_id="missing", mode="hard", zones=("a",)),)),
    ):
        with pytest.raises(ValidationError):
            InertialProject(**(project.model_dump() | changes))
    engine = VectorInstrument(config, (), RandomStreams(1))
    event = events(config, 0)[0]
    with pytest.raises(ConfigError):
        engine.sample(replace(event, index=1), (0.0, 0.0, 0.0))
    with pytest.raises(ConfigError):
        engine.sample(event, (np.nan, 0.0, 0.0))
    engine.sample(event, (0.0, 0.0, 0.0))
    with pytest.raises(ConfigError):
        engine.sample(event, (0.0, 0.0, 0.0))


def test_cli_and_bundle_separate_truth_replay_and_fault_loss(project, tmp_path, capsys):
    loss = FaultRule(
        id="loss", sensor_id="accelerometer", mode="hard", start=q(0.01, "s"), end=q(0.03, "s")
    )
    configured = InertialProject(
        **(project.model_dump() | dict(acquisition_duration=q(0.04, "s"), faults=(loss,)))
    )
    source = tmp_path / "project.yaml"
    save_project(configured, source)
    assert load_inertial_project(source) == configured
    assert main(["sensors", "schema"]) == 0
    assert "instruments" in json.loads(capsys.readouterr().out)["properties"]
    assert (
        main(
            [
                "sensors",
                "generate",
                str(source),
                "--output-root",
                str(tmp_path),
                "--run-id",
                "first",
            ]
        )
        == 0
    )
    path = tmp_path / "first"
    replay = write_inertial(configured, output_root=tmp_path, run_id="replay")
    for name in ("sensor_log.parquet", "truth_log.parquet", "synthesis_audit.parquet"):
        assert (path / name).read_bytes() == (replay / name).read_bytes()
    sensor = pq.read_table(path / "sensor_log.parquet")
    assert sensor.num_rows == 11 and set(sensor.column_names) == set(observation_schema().names)
    for row in sensor.to_pylist():
        VectorObservation.model_validate_json(json.dumps(row))
    reports = sensor["report_time_s"].to_pylist()
    assert reports == sorted(reports) and max(reports) > 0.04
    audit = pq.read_table(path / "synthesis_audit.parquet").to_pylist()
    assert len(audit) == 13 and sum(r["dropped"] for r in audit) == 2
    assert pq.read_table(path / "truth_log.parquet").num_rows == 5
    assert (
        sum(pq.read_table(path / f"{c.kind}.parquet").num_rows for c in configured.instruments)
        == 11
    )
    with pytest.raises(ConfigError):
        write_inertial(configured, output_root=tmp_path, run_id="limit", max_attempts=1)
    assert not (tmp_path / "limit").exists()
