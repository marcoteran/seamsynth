"""Opt-in Gauss-Markov bias instability and gyroscope g-sensitivity (ADR-047)."""

import math

import numpy as np
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
import yaml

from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.rng import RandomStreams
from thesisim.sensors.clock import acquisition_schedule
from thesisim.sensors.generate import write_inertial
from thesisim.sensors.project import InertialProject, load_inertial_project
from thesisim.sensors.vector import (
    G_SENSITIVITY_UNIT,
    VectorInstrument,
    VectorInstrumentConfig,
    with_vector_extensions,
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


def configure(config, quiet=True, **changes):
    data = config.model_dump()
    if quiet:
        for name in ("white_density", "bias_diffusion", "initial_bias", "quantization"):
            data[name] = tuple(q(0, v.unit) for v in getattr(config, name))
        data["saturation"] = tuple(q(1e6, v.unit) for v in config.saturation)
    return VectorInstrumentConfig(**(data | changes))


def schedule(config, duration, seed=17):
    return list(acquisition_schedule((config.clock,), duration, RandomStreams(seed)))


def test_absent_options_keep_saved_form_and_preset_is_declared(project):
    for config in project.instruments:
        dumped = config.model_dump()
        assert {"bias_instability", "bias_correlation_time", "g_sensitivity"}.isdisjoint(dumped)
        extended = with_vector_extensions(config)
        assert extended.bias_instability is not None and extended.bias_correlation_time
        assert (extended.g_sensitivity is not None) == (config.kind == "gyroscope")
        values = [*extended.bias_instability, extended.bias_correlation_time]
        values += [v for row in extended.g_sensitivity or () for v in row]
        assert all(
            v.provenance.kind == "declared_assumption" and not v.provenance.verified for v in values
        )
    assert project.computation_hash() == load_inertial_project().computation_hash()


def test_gauss_markov_matches_independent_exact_reference(project):
    sigma, tau = 0.03, 0.05
    config = configure(
        project.instruments[0],
        bias_instability=(q(sigma, "m/s2"), q(2 * sigma, "m/s2"), q(0, "m/s2")),
        bias_correlation_time=q(tau, "s"),
    )
    engine = VectorInstrument(config, (), RandomStreams(41))
    reference = RandomStreams(41).generator("sensor/accelerometer/bias_instability")
    scale = np.array([sigma, 2 * sigma, 0.0])
    state = scale * reference.normal(size=3)
    previous = 0.0
    values = []
    for event in schedule(config, 400):
        record, _ = engine.sample(event, (0.0, 0.0, 0.0))
        phi = math.exp(-(event.acquisition_time_s - previous) / tau)
        state = phi * state + scale * math.sqrt(1 - phi * phi) * reference.normal(size=3)
        previous = event.acquisition_time_s
        np.testing.assert_array_equal(engine.total_bias, state)
        values.append(record.value)
    values = np.array(values)
    n = len(values)
    phi = math.exp(-0.01 / tau)
    effective = n * (1 - phi) / (1 + phi)
    for axis, expected in ((0, sigma**2), (1, (2 * sigma) ** 2)):
        assert abs(values[:, axis].var() - expected) < 6 * expected * math.sqrt(2 / effective)
        lag = np.corrcoef(values[:-1, axis], values[1:, axis])[0, 1]
        assert abs(lag - phi) < 6 * math.sqrt((1 - phi**2) / n) + 0.01
    assert np.all(values[:, 2] == 0.0)


def test_instability_keeps_other_draws_and_advances_through_dropout(project):
    base = project.instruments[1]
    plain = configure(base, quiet=False, quantization=(q(0, "rad/s"),) * 3)
    extended = VectorInstrumentConfig(
        **(with_vector_extensions(plain).model_dump() | {"g_sensitivity": None})
    )
    with_dropout = VectorInstrumentConfig(
        **(
            extended.model_dump()
            | {"clock": extended.clock.model_copy(update={"dropout_probability": q(0.5, "1")})}
        )
    )
    engines = [VectorInstrument(c, (), RandomStreams(7)) for c in (plain, extended, with_dropout)]
    attempts = schedule(plain, 5)
    dropped = schedule(with_dropout, 5)
    assert [e.acquisition_time_s for e in attempts] == [e.acquisition_time_s for e in dropped]
    assert any(e.dropped for e in dropped)
    for kept, lossy in zip(attempts, dropped, strict=True):
        a, _ = engines[0].sample(kept, (0.1, 0.2, 0.3))
        b, _ = engines[1].sample(kept, (0.1, 0.2, 0.3))
        c, _ = engines[2].sample(lossy, (0.1, 0.2, 0.3))
        np.testing.assert_allclose(
            np.array(b.value) - engines[1].total_bias,
            np.array(a.value) - engines[0].total_bias,
            atol=1e-12,
        )
        np.testing.assert_array_equal(engines[1].total_bias, engines[2].total_bias)
        assert c is None or c.value == b.value


def test_g_sensitivity_adds_matrix_times_specific_force(project):
    gyro = project.instruments[1]
    unit = G_SENSITIVITY_UNIT
    matrix = ((q(1e-3, unit), q(2e-4, unit), q(0, unit)),) + ((q(0, unit),) * 3,) * 2
    config = configure(gyro, g_sensitivity=matrix)
    engine = VectorInstrument(config, (), RandomStreams(3))
    events = schedule(config, 0.05)
    record, _ = engine.sample(events[0], (0.1, -0.2, 0.3), specific_force=(1.0, 2.0, 9.8))
    assert record.value == pytest.approx((0.1 + 1e-3 + 4e-4, -0.2, 0.3), abs=1e-15)
    with pytest.raises(ConfigError, match="specific force"):
        engine.sample(events[1], (0.0, 0.0, 0.0))
    with pytest.raises(ConfigError, match="finite"):
        engine.sample(events[1], (0.0, 0.0, 0.0), specific_force=(math.nan, 0.0, 0.0))


@pytest.mark.parametrize(
    "kind, changes",
    [
        (0, {"bias_instability": (q(0.1, "m/s2"),) * 3}),
        (0, {"bias_correlation_time": q(10, "s")}),
        (0, {"bias_instability": (q(-0.1, "m/s2"),) * 3, "bias_correlation_time": q(10, "s")}),
        (0, {"bias_instability": (q(0.1, "rad/s"),) * 3, "bias_correlation_time": q(10, "s")}),
        (0, {"bias_instability": (q(0.1, "m/s2"),) * 3, "bias_correlation_time": q(0, "s")}),
        (0, {"bias_instability": (q(0.1, "m/s2"),) * 3, "bias_correlation_time": q(1, "ms")}),
        (0, {"g_sensitivity": ((q(0, G_SENSITIVITY_UNIT),) * 3,) * 3}),
        (1, {"g_sensitivity": ((q(0, "rad/s"),) * 3,) * 3}),
    ],
)
def test_option_validation(project, kind, changes):
    with pytest.raises(ValidationError):
        VectorInstrumentConfig(**(project.instruments[kind].model_dump() | changes))


def test_bundle_replay_and_audit_with_all_extensions(project, tmp_path):
    raw = project.model_dump()
    raw["instruments"] = tuple(with_vector_extensions(c) for c in project.instruments)
    raw["acquisition_duration"] = q(3, "s")
    extended = InertialProject(**raw)
    assert extended.computation_hash() != project.computation_hash()
    first = write_inertial(extended, output_root=tmp_path)
    second = write_inertial(extended, output_root=tmp_path)
    for path in first.glob("*.parquet"):
        assert path.read_bytes() == (second / path.name).read_bytes()
    plain = write_inertial(
        InertialProject(**(project.model_dump() | {"acquisition_duration": q(3, "s")})),
        output_root=tmp_path,
    )
    audit = pq.read_table(first / "synthesis_audit.parquet").to_pylist()
    baseline = pq.read_table(plain / "synthesis_audit.parquet").to_pylist()
    assert len(audit) == len(baseline)
    assert [r["ideal_device_value"] for r in audit] == [r["ideal_device_value"] for r in baseline]
    assert any(
        a["instrument_bias"] != b["instrument_bias"] for a, b in zip(audit, baseline, strict=True)
    )
    rows = pq.read_table(first / "sensor_log.parquet").to_pylist()
    assert all("instrument_bias" not in r and "bias_instability" not in r for r in rows)


def test_data_card_states_selected_extensions(project, tmp_path):
    raw = project.model_dump() | {"acquisition_duration": q(0.5, "s")}
    plain = write_inertial(InertialProject(**raw), output_root=tmp_path)
    limits = yaml.safe_load((plain / "data_card.yaml").read_text("utf-8"))["limitations"]
    assert "no flicker/OU instability" in limits
    raw["instruments"] = (with_vector_extensions(project.instruments[0]), *project.instruments[1:])
    extended = write_inertial(InertialProject(**raw), output_root=tmp_path)
    limits = yaml.safe_load((extended / "data_card.yaml").read_text("utf-8"))["limitations"]
    assert "Gauss-Markov" in limits and "no flicker/OU instability" not in limits
