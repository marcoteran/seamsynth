"""Analytic clock counts, causal delivery and independent replay under loss/jitter."""

import math

import numpy as np
import pytest
from pydantic import ValidationError

from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.rng import RandomStreams
from thesisim.sensors.clock import SensorClock, acquisition_schedule


def q(value, unit):
    return PhysicalParameter(
        value=float(value),
        unit=unit,
        provenance=Provenance(kind="declared_assumption", note="Synthetic clock unit-test fixture"),
    )


def clock(
    name="accel", *, rate=100.0, offset=0.0, latency=0.0, jitter=0.0, dropout=0.0, enabled=True
):
    return SensorClock(
        id=name,
        enabled=enabled,
        rate=q(rate, "Hz"),
        offset=q(offset, "s"),
        latency=q(latency, "s"),
        timestamp_jitter=q(jitter, "s"),
        dropout_probability=q(dropout, "1"),
    )


def schedule(clocks, duration=1.0, **kwargs):
    return list(acquisition_schedule(tuple(clocks), duration, RandomStreams(123), **kwargs))


def test_mixed_rates_exact_acquisition_and_causal_delivery():
    configs = (
        clock(rate=100, latency=0.04),
        clock("gnss", rate=1, latency=0.3),
        clock("wifi", rate=0.5, offset=0.25, latency=3),
    )
    events = schedule(configs)
    assert len(events) == 101 + 2 + 1
    assert [(e.report_time_s, e.sensor_id, e.index) for e in events] == sorted(
        (e.report_time_s, e.sensor_id, e.index) for e in events
    )
    for c in configs:
        subset = [e for e in events if e.sensor_id == c.id]
        assert [e.index for e in subset] == list(range(len(subset)))
        assert all(e.acquisition_time_s == c.offset.value + e.index / c.rate.value for e in subset)
        assert all(e.report_time_s == e.acquisition_time_s + c.latency.value for e in subset)
        assert all(e.timestamp_s == e.acquisition_time_s and not e.dropped for e in subset)
    assert events[-1].sensor_id == "wifi" and events[-1].report_time_s == 3.25
    assert schedule(configs) == schedule(reversed(configs))


def test_tick_boundary_and_ties_without_accumulation():
    a, b = clock("a", rate=10), clock("b", rate=10)
    assert len(schedule([a], duration=0.3)) == 4
    assert len(schedule([a], duration=math.nextafter(0.3, 0.0))) == 3
    assert len(schedule([a], duration=math.nextafter(0.3, math.inf))) == 4
    assert [e.sensor_id for e in schedule([b, a], duration=0.0)] == ["a", "b"]
    assert schedule([clock(offset=2), clock("disabled", enabled=False)]) == []
    assert schedule([]) == []


def test_jitter_and_loss_are_independent_of_other_sensors_and_switches():
    c = clock(jitter=0.03, dropout=0.25)
    original = schedule([c], duration=10)
    added = schedule([c, clock("mag", rate=50, jitter=0.2)], duration=10)
    assert original == [e for e in added if e.sensor_id == c.id]
    no_jitter = schedule([clock(dropout=0.25)], duration=10)
    no_loss = schedule([clock(jitter=0.03)], duration=10)
    assert [e.dropped for e in original] == [e.dropped for e in no_jitter]
    assert [e.timestamp_s for e in original] == [e.timestamp_s for e in no_loss]
    assert all(abs(e.timestamp_s - e.acquisition_time_s) <= 0.03 for e in original)
    assert any(a.timestamp_s > b.timestamp_s for a, b in zip(original, original[1:]))
    assert any(e.timestamp_s < 0 for e in schedule([clock(jitter=100)], duration=1))
    assert all(e.dropped for e in schedule([clock(dropout=1)]))
    assert any(e.dropped for e in original) and any(not e.dropped for e in original)


def test_dropout_and_uniform_jitter_moments():
    events = schedule([clock(rate=100, jitter=0.2, dropout=0.3)], duration=100)
    error = np.array([e.timestamp_s - e.acquisition_time_s for e in events])
    n = len(events)
    # Prospective six-SE sampling tolerances for Bernoulli and uniform moments.
    assert abs(np.mean([e.dropped for e in events]) - 0.3) < 6 * math.sqrt(0.3 * 0.7 / n)
    assert abs(error.mean()) < 6 * 0.2 / math.sqrt(3 * n)
    assert abs(np.mean(error**2) - 0.2**2 / 3) < 6 * math.sqrt(4 * 0.2**4 / (45 * n))


def test_clock_validation_and_resource_guards():
    for values in (
        dict(rate=0),
        dict(rate=-1),
        dict(offset=-1),
        dict(latency=-1),
        dict(jitter=-1),
        dict(dropout=-0.01),
        dict(dropout=1.01),
    ):
        with pytest.raises(ValidationError):
            clock(**values)
    with pytest.raises(ValidationError):
        SensorClock(**(clock().model_dump() | dict(rate=q(1, "s"))))
    for duration in (-1, math.nan, math.inf):
        with pytest.raises(ConfigError):
            schedule([clock()], duration=duration)
    for limit in (0, True, 10_000_001):
        with pytest.raises(ConfigError):
            schedule([clock()], max_attempts=limit)
    for clocks, duration, match in (
        ([clock(), clock()], 1, "unique"),
        ([clock()], 1, "max_attempts"),
        ([clock(rate=1e308)], 2, "10000000"),
        ([clock(rate=100, offset=1e16)], 1e16, "representable"),
        ([clock(rate=1e-308, offset=1e308, latency=1e308)], 1e308, "overflowed"),
    ):
        with pytest.raises(ConfigError, match=match):
            schedule(clocks, duration=duration, max_attempts=100)
