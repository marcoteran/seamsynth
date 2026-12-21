"""Independent analytical RF checks; synthetic fixtures are not calibration data."""

import numpy as np
import pytest
from pydantic import ValidationError

from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.rf.config import PropagationConfig, Transmitter, default_propagation
from thesisim.rf.itu import ITUCoefficients, ITUIndoorMean, coefficient_table
from thesisim.rf.propagation import NativePropagation, make_propagation
from thesisim.world.composition import World, compose_world
from thesisim.world.geometry import Aperture, FloorPlan, Polygon2, Solid, Wall
from thesisim.world.project import load_world_project


def scalar(value, unit):
    return PhysicalParameter(
        value=value,
        unit=unit,
        provenance=Provenance(kind="declared_assumption", note="Analytical RF fixture"),
    )


def tx(**changes):
    values = dict(
        id="tx",
        building_id="fixture",
        technology="ble",
        position_enu_m=(0.0, 0.0, 1.0),
        position_provenance=scalar(0.0, "m").provenance,
        band="2.4GHz",
        channels=(37, 38, 39),
        transmit_power=scalar(0.0, "dBm"),
        reference_rss=scalar(-41.5, "dBm"),
        interval=scalar(0.1, "s"),
        mounting="ceiling",
        uuid="00000000-0000-0000-0000-000000000001",
        major=1,
        minor=1,
        antenna_heading=scalar(0.0, "rad"),
        antenna_exponent=scalar(2.0, "1"),
        antenna_back_loss=scalar(20.0, "dB"),
    )
    return Transmitter(**(values | changes))


def config(**changes):
    return PropagationConfig(**(default_propagation().model_dump() | changes))


def poly(coords):
    return Polygon2(exterior=coords, provenance=scalar(0.0, "m").provenance)


@pytest.fixture(scope="module")
def empty_world():
    world = compose_world(load_world_project().world)
    return World(**(world.model_dump() | {"buildings": ()}))


def wall_world(world, state="open", kind="door", furniture=False):
    wall = Wall(
        id="wall", start=(5.0, -5.0), end=(5.0, 5.0), thickness=scalar(0.2, "m"), material="drywall"
    )
    aperture = Aperture(
        id="aperture",
        wall_id="wall",
        kind=kind,
        center=(5.0, 0.0),
        width=scalar(2.0, "m"),
        material="glass" if kind == "window" else "wood",
        state=state if kind == "door" else None,
    )
    solids = (
        (
            Solid(
                id="cabinet",
                kind="cabinet",
                footprint=poly(((6.0, -1.0), (7.0, -1.0), (7.0, 1.0), (6.0, 1.0))),
                material="metal",
                magnetic_moment=scalar(0.0, "A m2"),
            ),
        )
        if furniture
        else ()
    )
    building = FloorPlan(
        id="fixture",
        footprint=poly(((-1.0, -6.0), (11.0, -6.0), (11.0, 6.0), (-1.0, 6.0))),
        walls=(wall,),
        apertures=(aperture,),
        solids=solids,
    )
    return World(**(world.model_dump() | {"buildings": (building,)}))


@pytest.mark.parametrize(
    "closed,alpha,beta,gamma", [(False, 1.47, 34.17, 2.08), (True, 2.39, 30.13, 2.40)]
)
@pytest.mark.parametrize("band,frequency", [("2.4GHz", 2.4), ("5GHz", 5.0)])
def test_itu_verified_office_formula_and_geometry(
    empty_world, closed, alpha, beta, gamma, band, frequency
):
    world = wall_world(empty_world, state="closed" if closed else "open")
    transmitter = tx(
        band=band,
        channels=(36,) if band == "5GHz" else (37, 38, 39),
        technology="wifi" if band == "5GHz" else "ble",
        bssid="02:00:00:00:00:01" if band == "5GHz" else None,
        ssid="fixture" if band == "5GHz" else None,
        uuid=None if band == "5GHz" else "00000000-0000-0000-0000-000000000001",
        major=None if band == "5GHz" else 1,
        minor=None if band == "5GHz" else 1,
    )
    model = make_propagation(config(model="itu_p1238_style"))
    assert isinstance(model, ITUIndoorMean)
    points = np.array([[10.0, 0.0, 1.0]])
    result, regimes = model.predict_with_regime(transmitter, points, world, band)
    expected = -(10 * alpha + beta + 10 * gamma * np.log10(frequency))
    assert result[0] == pytest.approx(expected)
    assert regimes == ("itu_nlos" if closed else "itu_los",)
    # Site-general loss uses transmit power, never the native calibrated intercept.
    modified = Transmitter(
        **(
            transmitter.model_dump()
            | {"reference_rss": scalar(-90.0, "dBm"), "transmit_power": scalar(7.0, "dBm")}
        )
    )
    assert model.mean_rss_dbm(modified, points, world, band)[0] == pytest.approx(expected + 7)


def test_itu_domain_and_explicit_per_row_fallback(empty_world):
    world = wall_world(empty_world)
    points = np.array([[1.0, 0.0, 1.0], [10.0, 0.0, 1.0], [40.0, 0.0, 1.0]])
    with pytest.raises(ConfigError, match="outside P.1238"):
        ITUIndoorMean(config(model="itu_p1238_style")).mean_rss_dbm(tx(), points, world, "2.4GHz")
    model = ITUIndoorMean(config(model="itu_p1238_style", itu_out_of_domain="native_fallback"))
    result, regimes = model.predict_with_regime(tx(), points, world, "2.4GHz")
    assert regimes == ("native_fallback", "itu_los", "native_fallback")
    native = NativePropagation(config(model="multi_wall")).mean_rss_dbm(
        tx(), points, world, "2.4GHz"
    )
    np.testing.assert_array_equal(result[[0, 2]], native[[0, 2]])
    assert (
        model.predict_with_regime(tx(), points, empty_world, "2.4GHz")[1]
        == ("native_fallback",) * 3
    )
    assert model.mean_rss_dbm(tx(), np.empty((0, 3)), world, "2.4GHz").shape == (0,)
    with pytest.raises(ConfigError, match="band"):
        model.mean_rss_dbm(tx(), points, world, "5GHz")
    with pytest.raises(ConfigError, match="isotropic"):
        model.mean_rss_dbm(tx(antenna="cosine"), points, world, "2.4GHz")
    with pytest.raises(ConfigError):
        model.mean_rss_dbm(tx(), np.array([[np.nan, 0, 1]]), world, "2.4GHz")
    with pytest.raises(ConfigError):
        ITUIndoorMean(config())
    with pytest.raises(ConfigError):
        NativePropagation(config(model="itu_p1238_style"))
    assert model.describe()["evidence_label"] == "E0"


def test_itu_table_provenance_and_units():
    table = coefficient_table()
    assert len({(r.environment, r.los) for r in table}) == 8
    for row in table:
        for name in ("alpha", "beta", "gamma", "sigma", "minimum_distance", "maximum_frequency"):
            assert getattr(row, name).provenance.verified
        with pytest.raises(ValidationError):
            ITUCoefficients(**(row.model_dump() | {"minimum_distance": scalar(1000.0, "m")}))
        with pytest.raises(ValidationError):
            ITUCoefficients(**(row.model_dump() | {"alpha": scalar(1.0, "dB")}))


def test_log_distance_sign_reference_clamp_and_slant_range(empty_world):
    model = NativePropagation(config(model="log_distance"))
    points = np.array(
        [[0.0, 0.0, 1.0], [0.5, 0.0, 1.0], [1.0, 0.0, 1.0], [10.0, 0.0, 1.0], [0.0, 0.0, 11.0]]
    )
    np.testing.assert_allclose(
        model.mean_rss_dbm(tx(), points, empty_world, "2.4GHz"),
        [-41.5, -41.5, -41.5, -61.5, -61.5],
        atol=1e-12,
    )
    assert model.mean_rss_dbm(tx(), np.empty((0, 3)), empty_world, "2.4GHz").shape == (0,)


def test_dual_slope_continuity_and_far_exponent(empty_world):
    model = NativePropagation(config(model="dual_slope"))
    points = np.array(
        [[5.0, 0.0, 1.0], [50.0, 0.0, 1.0], [5.0 - 1e-8, 0.0, 1.0], [5.0 + 1e-8, 0.0, 1.0]]
    )
    rss = model.mean_rss_dbm(tx(), points, empty_world, "2.4GHz")
    assert rss[0] == pytest.approx(-41.5 - 20 * np.log10(5))
    assert rss[1] == pytest.approx(rss[0] - 30)
    assert abs(rss[2] - rss[3]) < 1e-6


@pytest.mark.parametrize(
    "kind,state,material",
    [
        ("door", "open", None),
        ("door", "closed", "wood"),
        ("door", "locked", "wood"),
        ("window", None, "glass"),
        ("opening", None, None),
    ],
)
def test_apertures_replace_parent_material(empty_world, kind, state, material):
    world = wall_world(empty_world, state, kind)
    model = NativePropagation(config())
    hits = model.obstructions(tx(), (10.0, 0.0, 1.0), world, "2.4GHz")
    assert [h.material for h in hits] == ([] if material is None else [material])
    loss = 0 if material is None else world.config.materials.get(material).loss_24.value
    assert model.mean_rss_dbm(tx(), np.array([[10.0, 0.0, 1.0]]), world, "2.4GHz")[
        0
    ] == pytest.approx(-61.5 - loss)


def test_wall_furniture_tangency_band_and_saturation(empty_world):
    world = wall_world(empty_world, furniture=True)
    model = NativePropagation(config())
    hits = model.obstructions(tx(), (10.0, 0.0, 1.0), world, "2.4GHz")
    assert [h.object_id for h in hits] == ["cabinet"]
    assert (
        len(
            model.obstructions(
                tx(position_enu_m=(0.0, 3.0, 1.0)), (10.0, 3.0, 1.0), world, "2.4GHz"
            )
        )
        == 1
    )
    # Along the wall's outer face is not positive interior overlap.
    assert not model.obstructions(
        tx(position_enu_m=(4.9, -4.0, 1.0)), (4.9, 4.0, 1.0), world, "2.4GHz"
    )
    wifi = tx(
        technology="wifi",
        band="5GHz",
        channels=(36,),
        uuid=None,
        major=None,
        minor=None,
        bssid="02:00:00:00:00:01",
        ssid="synthetic",
    )
    assert (
        model.obstructions(wifi, (10.0, 0.0, 1.0), world, "5GHz")[0].loss_db
        == world.config.materials.get("metal").loss_5.value
    )
    capped = NativePropagation(config(saturation_loss=scalar(10.0, "dB")))
    assert capped.mean_rss_dbm(tx(), np.array([[10.0, 0.0, 1.0]]), world, "2.4GHz")[
        0
    ] == pytest.approx(-61.5 - 10 * (1 - np.exp(-hits[0].loss_db / 10)))
    assert not model.obstructions(tx(), tx().position_enu_m, world, "2.4GHz")


def test_directional_pattern_and_world_cache_invalidation(empty_world):
    model = NativePropagation(config())
    radio = tx(antenna="cosine")
    points = np.array([[10.0, 0.0, 1.0], [-10.0, 0.0, 1.0]])
    np.testing.assert_allclose(
        model.mean_rss_dbm(radio, points, empty_world, "2.4GHz"), [-61.5, -81.5]
    )
    closed = wall_world(empty_world, "closed")
    assert model.mean_rss_dbm(radio, points, closed, "2.4GHz")[0] < -61.5
    assert model.mean_rss_dbm(radio, points, empty_world, "2.4GHz")[0] == -61.5
    assert model.describe()["evidence_label"] == "E0"


@pytest.mark.parametrize(
    "changes",
    [
        {"band": "5GHz"},
        {"channels": (37, 37)},
        {"channels": (1,)},
        {"interval": scalar(0.0, "s")},
        {"reference_rss": scalar(-40.0, "dB")},
        {"uuid": None},
        {"bssid": "02:00:00:00:00:01"},
        {"position_enu_m": (float("nan"), 0.0, 0.0)},
        {"technology": "wifi"},
    ],
)
def test_invalid_radio(changes):
    with pytest.raises(ValidationError):
        tx(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"model": "unverified_backend"},
        {"breakpoint": scalar(0.5, "m")},
        {"exponent": scalar(0.0, "1")},
        {"saturation_loss": scalar(-1.0, "dB")},
    ],
)
def test_invalid_propagation(changes):
    with pytest.raises(ValidationError):
        config(**changes)


def test_bad_receiver_shape_and_band(empty_world):
    model = NativePropagation(config())
    for points in (np.zeros(3), np.zeros((2, 2)), np.array([[np.inf, 0.0, 0.0]])):
        with pytest.raises(ConfigError):
            model.mean_rss_dbm(tx(), points, empty_world, "2.4GHz")
    with pytest.raises(ConfigError):
        model.mean_rss_dbm(tx(), np.zeros((1, 3)), empty_world, "5GHz")
