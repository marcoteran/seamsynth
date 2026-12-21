"""Reproducible distribution/stream tests against analytical RF moments."""

import math

import numpy as np
import pytest

from thesisim.core.errors import ConfigError
from thesisim.core.rng import RandomStreams
from thesisim.rf.config import default_propagation
from thesisim.rf.placement import default_layout, place_transmitters
from thesisim.rf.propagation import NativePropagation
from thesisim.rf.stochastic import (
    RFNoiseConfig,
    RadioLink,
    ReceiverProfile,
    ShadowGrid,
    TemporalLink,
    default_noise,
    fading_db,
    legacy_uji_receiver,
)
from thesisim.world.composition import compose_world
from thesisim.world.project import load_world_project


@pytest.fixture(scope="module")
def radio():
    world = compose_world(load_world_project().world)
    return place_transmitters(world, default_layout(), NativePropagation(default_propagation()))[0]


def noise(**changes):
    base = default_noise()[0]
    return RFNoiseConfig(**(base.model_dump() | changes))


def quiet(**changes):
    return noise(
        **(
            dict(
                shadowing_enabled=False,
                fading_enabled=False,
                temporal_enabled=False,
                body_enabled=False,
                detection_enabled=False,
            )
            | changes
        )
    )


def sample(link, t, value=-60.0, **changes):
    args = dict(
        time_s=t,
        mean_dbm=value,
        rx_enu_m=(1.0, 1.0, 1.0),
        heading_rad=0.0,
        carrying_mode="handheld_texting",
        los=True,
        indoor=True,
    )
    return link.sample(**(args | changes))


def test_stationary_shadow_cache_preserves_exact_field_and_invalidates(radio, monkeypatch):
    field = ShadowGrid((0.0, 0.0, 5.0, 5.0), 1.0, 2.0, np.random.default_rng(4))
    outdoor = ShadowGrid((0.0, 0.0, 5.0, 5.0), 1.0, 2.0, np.random.default_rng(5))
    original = ShadowGrid.at
    queries = []

    def counted(self, xy):
        queries.append((self, xy.copy()))
        return original(self, xy)

    monkeypatch.setattr(ShadowGrid, "at", counted)
    config = quiet(shadowing_enabled=True)
    link = RadioLink(
        radio,
        "stationary",
        radio.channels[0],
        config,
        default_noise()[1],
        RandomStreams(4),
        field,
        outdoor,
    )
    positions = [(1.0, 1.0, 1.0), (1.0, 1.0, 2.0), (2.0, 1.0, 1.0), (2.0, 1.0, 1.0)]
    for t, (position, indoor) in enumerate(zip(positions, (True, True, True, False), strict=True)):
        report = sample(link, float(t), rx_enu_m=position, indoor=indoor)
        expected_shadow = original(field if indoor else outdoor, np.array([position[:2]]))[0]
        sigma = config.indoor_sigma.value if indoor else config.outdoor_sigma.value
        assert report.rssi_dbm == np.rint(-60 + sigma * expected_shadow)
    assert len(queries) == 3


@pytest.mark.parametrize("los,k", [(False, 4.0), (True, 0.0), (True, 4.0), (True, 100.0)])
def test_fading_linear_moments(los, k):
    values = fading_db(np.random.default_rng(197), 100000, los, k)
    power = 10 ** (values / 10)
    assert power.mean() == pytest.approx(1.0, abs=0.012)
    expected = (2 * k + 1) / (k + 1) ** 2 if los else 1.0
    assert power.var() == pytest.approx(expected, rel=0.035)
    assert values.mean() < 0  # Linear normalization is not zero-mean dB.


def test_shadow_grid_covariance_nodes_interpolation_and_replay():
    # Independent realizations, not correlated spatial samples treated as replicates.
    values = np.array(
        [
            ShadowGrid((0.0, 0.0, 1.0, 1.0), 1.0, 2.0, np.random.default_rng(i)).values.ravel()
            for i in range(1800)
        ]
    )
    assert np.max(np.abs(values.mean(axis=0))) < 0.08
    covariance = np.cov(values.T)
    assert covariance[0, 1] == pytest.approx(math.exp(-0.5), abs=0.065)
    assert covariance[0, 3] == pytest.approx(math.exp(-math.sqrt(2) / 2), abs=0.065)
    field = ShadowGrid((0.0, 0.0, 1.0, 1.0), 1.0, 2.0, np.random.default_rng(7))
    replay = ShadowGrid((0.0, 0.0, 1.0, 1.0), 1.0, 2.0, np.random.default_rng(7))
    np.testing.assert_array_equal(field.values, replay.values)
    points = np.array([[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]])
    np.testing.assert_allclose(
        field.at(points), [field.values[0, 0], field.values[1, 1], field.values.mean()]
    )
    np.testing.assert_array_equal(field.at(points[::-1]), field.at(points)[::-1])
    assert field.at(np.empty((0, 2))).size == 0
    assert not field.values.flags.writeable
    for bad in (np.array([[2.0, 0.0]]), np.array([[np.nan, 0.0]]), np.zeros(2)):
        with pytest.raises(ConfigError):
            field.at(bad)
    for bounds, spacing, length in [
        ((0.0, 0.0, 0.0, 1.0), 1.0, 1.0),
        ((0.0, 0.0, 1.0, 1.0), 0.0, 1.0),
        ((0.0, 0.0, 100.0, 100.0), 0.1, 1.0),
    ]:
        with pytest.raises(ConfigError):
            ShadowGrid(bounds, spacing, length, np.random.default_rng(0))


def test_temporal_stationarity_correlation_and_prefix():
    a = TemporalLink(2.0, 3.0, np.random.default_rng(44))
    b = TemporalLink(2.0, 3.0, np.random.default_rng(44))
    values = np.array([a.at(float(i)) for i in range(30000)])
    assert abs(values.mean()) < 0.1
    assert values.var() == pytest.approx(4.0, rel=0.04)
    assert np.corrcoef(values[:-1], values[1:])[0, 1] == pytest.approx(math.exp(-1 / 3), abs=0.015)
    np.testing.assert_array_equal(values[:10], [b.at(float(i)) for i in range(10)])
    assert b.at(9.0) == values[9]
    with pytest.raises(ConfigError):
        b.at(8.0)
    with pytest.raises(ConfigError):
        b.at(float("nan"))
    with pytest.raises(ConfigError):
        TemporalLink(-1.0, 2.0, np.random.default_rng(0))


def test_receiver_missing_quantization_saturation_and_latency(radio):
    profile = default_noise()[1]
    legacy = legacy_uji_receiver()
    assert legacy.wifi_sensitivity.value == -104.0
    assert legacy.ble_sensitivity == profile.ble_sensitivity
    assert not legacy.wifi_sensitivity.provenance.verified
    link = RadioLink(radio, "receiver", 37, quiet(), profile, RandomStreams(1))
    assert sample(link, 0.0, -95.01).rssi_dbm is None
    assert sample(link, 1.0, -95.0).rssi_dbm == -95.0
    report = sample(link, 2.0, -60.4)
    assert report.rssi_dbm == -60.0
    assert report.report_time_s == 2.05
    assert sample(link, 3.0, -10.0).rssi_dbm == -20.0
    with pytest.raises(ConfigError):
        sample(link, 3.0)
    with pytest.raises(ConfigError):
        sample(link, 4.0, carrying_mode="unknown")


def test_gain_offset_and_body_direction(radio):
    profile = default_noise()[1]
    offset = profile.offset.model_copy(update={"value": 2.0})
    gain = profile.gain.model_copy(update={"value": 0.9})
    profile = ReceiverProfile(**(profile.model_dump() | {"offset": offset, "gain": gain}))
    link = RadioLink(radio, "receiver", 37, quiet(body_enabled=True), profile, RandomStreams(1))
    x, y, z = radio.position_enu_m
    front = sample(link, 0.0, rx_enu_m=(x - 1, y, z))
    behind = sample(link, 1.0, rx_enu_m=(x + 1, y, z))
    assert front.rssi_dbm == -52.0
    assert behind.rssi_dbm == -57.0


def test_detection_rate_channels_and_stream_isolation(radio):
    profile = default_noise()[1]
    link = RadioLink(
        radio, "receiver", 37, quiet(detection_enabled=True), profile, RandomStreams(9)
    )
    reports = [sample(link, float(i), -95.0) for i in range(10000)]
    assert all(r.detection_probability == 0.5 for r in reports)
    assert np.mean([r.rssi_dbm is not None for r in reports]) == pytest.approx(0.5, abs=0.02)
    a = RadioLink(radio, "receiver", 37, quiet(fading_enabled=True), profile, RandomStreams(9))
    b = RadioLink(radio, "receiver", 38, quiet(fading_enabled=True), profile, RandomStreams(9))
    replay = RadioLink(
        radio,
        "receiver",
        37,
        quiet(fading_enabled=True, detection_enabled=True),
        profile,
        RandomStreams(9),
    )
    va = [sample(a, float(i), -50.0).rssi_dbm for i in range(100)]
    vb = [sample(b, float(i), -50.0).rssi_dbm for i in range(100)]
    vr = [sample(replay, float(i), -50.0).rssi_dbm for i in range(100)]
    assert va == vr and va != vb


def test_shadow_required_and_query_sigma(radio):
    n, profile = default_noise()
    with pytest.raises(ConfigError, match="shared"):
        RadioLink(radio, "receiver", 37, n, profile, RandomStreams(1))
    with pytest.raises(ConfigError, match="Channel"):
        RadioLink(radio, "receiver", 1, quiet(), profile, RandomStreams(1))
    field = ShadowGrid((0.0, 0.0, 2.0, 2.0), 1.0, 2.0, np.random.default_rng(3))
    link = RadioLink(
        radio,
        "receiver",
        37,
        quiet(shadowing_enabled=True),
        profile,
        RandomStreams(1),
        field,
        field,
    )
    value = float(field.at(np.array([[1.0, 1.0]]))[0])
    assert sample(link, 0.0).rssi_dbm == np.rint(-60.0 + 3 * value)
    assert sample(link, 1.0, indoor=False).rssi_dbm == np.rint(-60.0 + 2 * value)
