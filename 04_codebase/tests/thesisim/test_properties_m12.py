"""Spec section 9.2 property tests (hypothesis) added at M12; synthetic fixtures only (E0).

- RSS is monotonically non-increasing with distance for the deterministic log-distance
  component in free space (native log-distance, dual-slope and wall-free multi-wall).
- Sensor rates and timestamps are monotonic: per-sensor ticks are exact multiples of the
  period, acquisition and report times strictly increase, the merged stream is ordered by
  report time, and without jitter device timestamps strictly increase.
"""

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.rng import RandomStreams
from thesisim.rf.config import PropagationConfig, Transmitter, default_propagation
from thesisim.rf.propagation import NativePropagation
from thesisim.sensors.clock import SensorClock, acquisition_schedule
from thesisim.world.composition import World, compose_world
from thesisim.world.project import load_world_project

PROPERTY = settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def q(value, unit):
    return PhysicalParameter(
        value=float(value),
        unit=unit,
        provenance=Provenance(kind="declared_assumption", note="Synthetic property fixture"),
    )


@pytest.fixture(scope="module")
def free_space():
    world = compose_world(load_world_project().world)
    return World(**(world.model_dump() | {"buildings": ()}))


def transmitter(position, reference_rss):
    return Transmitter(
        id="tx",
        building_id="fixture",
        technology="ble",
        position_enu_m=position,
        position_provenance=q(0.0, "m").provenance,
        band="2.4GHz",
        channels=(37, 38, 39),
        transmit_power=q(0.0, "dBm"),
        reference_rss=q(reference_rss, "dBm"),
        interval=q(0.1, "s"),
        mounting="ceiling",
        uuid="00000000-0000-0000-0000-000000000001",
        major=1,
        minor=1,
        antenna_heading=q(0.0, "rad"),
        antenna_exponent=q(2.0, "1"),
        antenna_back_loss=q(20.0, "dB"),
    )


finite = st.floats(allow_nan=False, allow_infinity=False)


@PROPERTY
@given(
    model=st.sampled_from(["log_distance", "dual_slope", "multi_wall"]),
    origin=st.tuples(
        finite.filter(lambda v: abs(v) <= 100),
        finite.filter(lambda v: abs(v) <= 100),
        finite.filter(lambda v: abs(v) <= 10),
    ),
    azimuth=st.floats(-math.pi, math.pi),
    elevation=st.floats(-1.5, 1.5),
    distances=st.lists(st.floats(0.0, 300.0), min_size=2, max_size=25),
    exponent=st.floats(0.5, 6.0),
    far_exponent=st.floats(0.5, 6.0),
    reference=st.floats(0.1, 5.0),
    breakpoint_gap=st.floats(0.01, 50.0),
    reference_rss=st.floats(-90.0, 0.0),
)
def test_free_space_rss_is_non_increasing_with_distance(
    free_space,
    model,
    origin,
    azimuth,
    elevation,
    distances,
    exponent,
    far_exponent,
    reference,
    breakpoint_gap,
    reference_rss,
):
    config = PropagationConfig(
        **(
            default_propagation().model_dump()
            | dict(
                model=model,
                reference_distance=q(reference, "m"),
                exponent=q(exponent, "1"),
                far_exponent=q(far_exponent, "1"),
                breakpoint=q(reference + breakpoint_gap, "m"),
            )
        )
    )
    tx = transmitter(origin, reference_rss)
    direction = np.array(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ]
    )
    ranges = np.sort(np.asarray(distances))
    points = np.asarray(origin) + ranges[:, None] * direction
    rss = NativePropagation(config).mean_rss_dbm(tx, points, free_space, "2.4GHz")
    # Non-increasing up to round-off of the slant range itself (|d| of order 1e-13 m).
    assert np.all(np.diff(rss) <= 1e-9)
    # Inside the reference distance the clamp returns the reference RSS exactly.
    inside = np.linalg.norm(points - np.asarray(origin), axis=1) <= reference
    assert np.allclose(rss[inside], reference_rss, atol=1e-12)
    assert np.all(rss <= reference_rss + 1e-12)


clock_spec = st.fixed_dictionaries(
    dict(
        rate=st.floats(0.1, 200.0),
        offset=st.floats(0.0, 5.0),
        latency=st.floats(0.0, 3.0),
        jitter=st.floats(0.0, 0.5),
        dropout=st.floats(0.0, 1.0),
        enabled=st.booleans(),
    )
)


def make_clock(index, spec, *, jitter=None):
    return SensorClock(
        id=f"s{index}",
        enabled=spec["enabled"],
        rate=q(spec["rate"], "Hz"),
        offset=q(spec["offset"], "s"),
        latency=q(spec["latency"], "s"),
        timestamp_jitter=q(spec["jitter"] if jitter is None else jitter, "s"),
        dropout_probability=q(spec["dropout"], "1"),
    )


@PROPERTY
@given(
    specs=st.lists(clock_spec, min_size=1, max_size=4),
    duration=st.floats(0.0, 20.0),
    seed=st.integers(0, 2**32 - 1),
)
def test_sensor_rates_and_timestamps_are_monotonic(specs, duration, seed):
    clocks = tuple(make_clock(i, s) for i, s in enumerate(specs))
    events = list(acquisition_schedule(clocks, duration, RandomStreams(seed)))
    keys = [(e.report_time_s, e.sensor_id, e.index) for e in events]
    assert keys == sorted(keys)  # causal delivery: merged by report time
    for c in clocks:
        own = [e for e in events if e.sensor_id == c.id]
        if not c.enabled or c.offset.value > duration:
            assert own == []
            continue
        period = 1 / c.rate.value
        assert [e.index for e in own] == list(range(len(own)))
        acquired = np.array([e.acquisition_time_s for e in own])
        reported = np.array([e.report_time_s for e in own])
        stamped = np.array([e.timestamp_s for e in own])
        assert np.all(np.diff(acquired) > 0) and np.all(np.diff(reported) > 0)
        # Fixed rate: every tick is offset + k / rate, without accumulated additions.
        assert np.array_equal(acquired, c.offset.value + np.arange(len(own)) / c.rate.value)
        assert np.allclose(np.diff(acquired), period, rtol=1e-9, atol=1e-12)
        # Complete coverage of [offset, duration]: the last tick is inside, the next is not.
        assert acquired[0] == c.offset.value and acquired[-1] <= duration
        assert c.offset.value + len(own) / c.rate.value > duration
        assert np.array_equal(reported, acquired + c.latency.value)
        assert np.all(np.abs(stamped - acquired) <= c.timestamp_jitter.value)
    # Without jitter the device timestamps are the acquisition times, hence monotonic.
    still = tuple(make_clock(i, s, jitter=0.0) for i, s in enumerate(specs))
    for c in still:
        own = [
            e
            for e in acquisition_schedule(still, duration, RandomStreams(seed))
            if e.sensor_id == c.id
        ]
        stamps = [e.timestamp_s for e in own]
        assert stamps == [e.acquisition_time_s for e in own]
        assert all(a < b for a, b in zip(stamps, stamps[1:]))
