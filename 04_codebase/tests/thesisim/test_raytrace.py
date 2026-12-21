"""Closed-form checks of the optional raytrace_2d model (REQ-RF-021); synthetic E0 only."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.radiomap.raster import field_grid
from thesisim.rf.config import PropagationConfig, Transmitter, default_propagation
from thesisim.rf.placement import place_transmitters
from thesisim.rf.project import load_rf_project
from thesisim.rf.propagation import NativePropagation, make_propagation
from thesisim.rf.raytrace import SPEED_OF_LIGHT_M_S, RaytraceSettings, RayTrace2D
from thesisim.world.composition import World, compose_world
from thesisim.world.geometry import FloorPlan, Polygon2, Wall
from thesisim.world.project import load_world_project

pytestmark = pytest.mark.slow

RSS0 = -41.5
# Pinned before raytrace_2d existed (2026-11-20): default propagation preset JSON, the
# default RF project computation hash and the default 16-radio x 16-point mean RSS digest.
DEFAULT_PROPAGATION_SHA = "46f4994885b532178b31b540e7035cd916de68608348fbb59cb925944188d75b"
DEFAULT_RF_PROJECT_HASH = "da1d667e8682ff2f90a4629bb8f5cb78fec392d33737967bd7e8df3511125425"
DEFAULT_RSS_DIGEST = "7e61ad43c7d291636793b403223c3002559ea2e87da9e80549d2b751d3dd72c3"


def scalar(value: float, unit: str) -> PhysicalParameter:
    return PhysicalParameter(
        value=value,
        unit=unit,
        provenance=Provenance(kind="declared_assumption", note="Analytical ray fixture"),
    )


def tx(position=(0.0, 2.0, 1.0), **changes) -> Transmitter:
    values = dict(
        id="tx",
        building_id="fixture",
        technology="ble",
        position_enu_m=position,
        position_provenance=scalar(0.0, "m").provenance,
        band="2.4GHz",
        channels=(37, 38, 39),
        transmit_power=scalar(0.0, "dBm"),
        reference_rss=scalar(RSS0, "dBm"),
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


def config(model: str = "raytrace_2d", **changes) -> PropagationConfig:
    return PropagationConfig(**(default_propagation().model_dump() | {"model": model} | changes))


def poly(coords) -> Polygon2:
    return Polygon2(exterior=coords, provenance=scalar(0.0, "m").provenance)


@pytest.fixture(scope="module")
def base_world() -> World:
    world = compose_world(load_world_project().world)
    return World(**(world.model_dump() | {"buildings": ()}))


def mirror_world(base: World, walls, reflection: float, material: str = "metal") -> World:
    """Walls of one material whose reflection magnitude is replaced for the fixture."""
    dump = base.model_dump()
    for entry in dump["config"]["materials"]["materials"]:
        if entry["name"] == material:
            entry["reflection_magnitude"]["value"] = reflection
    building = FloorPlan(
        id="fixture",
        footprint=poly(
            ((-2000.0, -2000.0), (2000.0, -2000.0), (2000.0, 2000.0), (-2000.0, 2000.0))
        ),
        walls=tuple(walls),
        apertures=(),
        solids=(),
    )
    return World(**(dump | {"buildings": (building,)}))


def long_wall(wall_id: str, y_center: float) -> Wall:
    return Wall(
        id=wall_id,
        start=(-1000.0, y_center),
        end=(1000.0, y_center),
        thickness=scalar(0.2, "m"),
        material="metal",
    )


def dbm(power_mw):
    return 10 * np.log10(power_mw)


DISTANCES = np.array([1.5, 3.0, 7.0, 15.0, 40.0, 120.0])


@pytest.mark.parametrize("gamma", [1.0, 0.5])
@pytest.mark.parametrize("dz", [0.0, 1.7])
def test_single_mirror_power_sum_equals_two_ray_closed_form(base_world, gamma, dz):
    # Mirror face at y=0 (wall centred at y=-0.1, 0.2 m thick); heights above the face.
    world = mirror_world(base_world, [long_wall("mirror", -0.1)], gamma)
    ht, hr = 2.0, 1.3
    model = RayTrace2D(config(), RaytraceSettings(max_order=1))
    points = np.column_stack((DISTANCES, np.full(len(DISTANCES), hr), np.full(len(DISTANCES), dz)))
    result = model.mean_rss_dbm(tx((0.0, ht, 0.0)), points, world, "2.4GHz")
    d1 = np.sqrt(DISTANCES**2 + (ht - hr) ** 2 + dz**2)
    d2 = np.sqrt(DISTANCES**2 + (ht + hr) ** 2 + dz**2)
    expected = RSS0 + dbm((1 / np.maximum(d1, 1)) ** 2 + gamma**2 * (1 / np.maximum(d2, 1)) ** 2)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("band,frequency", [("2.4GHz", 2.44e9), ("5GHz", 5.5e9)])
def test_single_mirror_coherent_sum_equals_two_ray_closed_form(base_world, band, frequency):
    world = mirror_world(base_world, [long_wall("mirror", -0.1)], 1.0)
    ht, hr, gamma = 2.0, 1.3, 1.0
    model = RayTrace2D(config(), RaytraceSettings(summation="coherent"))
    transmitter = tx(
        (0.0, ht, 0.0),
        band=band,
        channels=(36,) if band == "5GHz" else (37, 38, 39),
        technology="wifi" if band == "5GHz" else "ble",
        bssid="02:00:00:00:00:01" if band == "5GHz" else None,
        ssid="fixture" if band == "5GHz" else None,
        uuid=None if band == "5GHz" else "00000000-0000-0000-0000-000000000001",
        major=None if band == "5GHz" else 1,
        minor=None if band == "5GHz" else 1,
    )
    points = np.column_stack((DISTANCES, np.full(len(DISTANCES), hr), np.zeros(len(DISTANCES))))
    result = model.mean_rss_dbm(transmitter, points, world, band)
    k = 2 * np.pi * frequency / SPEED_OF_LIGHT_M_S
    d1 = np.hypot(DISTANCES, ht - hr)
    d2 = np.hypot(DISTANCES, ht + hr)
    field = np.exp(-1j * k * d1) / d1 - gamma * np.exp(-1j * k * d2) / d2
    np.testing.assert_allclose(result, RSS0 + dbm(np.abs(field) ** 2), rtol=0, atol=1e-7)


def test_parallel_mirrors_second_order_power_sum_equals_image_series(base_world):
    # Corridor faces at y=0 and y=W; images to second order (no triple bounce).
    width, gamma, ht, hr = 3.0, 0.7, 1.0, 2.2
    walls = [long_wall("south", -0.1), long_wall("north", width + 0.1)]
    world = mirror_world(base_world, walls, gamma)
    points = np.column_stack((DISTANCES, np.full(len(DISTANCES), hr), np.zeros(len(DISTANCES))))
    model = RayTrace2D(config(), RaytraceSettings(max_order=2))
    result = model.mean_rss_dbm(tx((0.0, ht, 0.0)), points, world, "2.4GHz")
    images = {0: [ht], 1: [-ht, 2 * width - ht], 2: [2 * width + ht, ht - 2 * width]}
    power = sum(
        gamma ** (2 * order) / np.maximum(np.hypot(DISTANCES, y - hr), 1) ** 2
        for order, ys in images.items()
        for y in ys
    )
    np.testing.assert_allclose(result, RSS0 + dbm(power), rtol=0, atol=1e-9)
    first = RayTrace2D(config(), RaytraceSettings(max_order=1))
    assert (result > first.mean_rss_dbm(tx((0.0, ht, 0.0)), points, world, "2.4GHz")).all()


@pytest.mark.parametrize("exponent", [2.0, 3.1])
def test_no_walls_equals_log_distance(base_world, exponent):
    points = np.array([[0.0, 2.0, 1.0], [0.3, 2.0, 1.0], [5.0, -4.0, 2.5], [80.0, 3.0, 0.0]])
    ray = make_propagation(config(exponent=scalar(exponent, "1")))
    native = NativePropagation(config("log_distance", exponent=scalar(exponent, "1")))
    assert isinstance(ray, RayTrace2D)
    expected = native.mean_rss_dbm(tx(), points, base_world, "2.4GHz")
    np.testing.assert_array_equal(ray.mean_rss_dbm(tx(), points, base_world, "2.4GHz"), expected)
    distance = np.maximum(np.linalg.norm(points - np.array([0.0, 2.0, 1.0]), axis=1), 1.0)
    np.testing.assert_allclose(expected, RSS0 - 10 * exponent * np.log10(distance), atol=1e-12)


@pytest.mark.parametrize("material,loss", [("drywall", 3.0), ("concrete", 12.0)])
def test_transmission_through_one_wall_equals_multi_wall(base_world, material, loss):
    dump = base_world.model_dump()
    wall = Wall(
        id="wall", start=(5.0, -5.0), end=(5.0, 5.0), thickness=scalar(0.2, "m"), material=material
    )
    building = FloorPlan(
        id="fixture",
        footprint=poly(((-1.0, -6.0), (11.0, -6.0), (11.0, 6.0), (-1.0, 6.0))),
        walls=(wall,),
        apertures=(),
        solids=(),
    )
    world = World(**(dump | {"buildings": (building,)}))
    points = np.array([[10.0, 0.0, 1.0], [9.0, 3.0, 1.0], [7.0, -4.0, 1.0]])
    transmitter = tx((0.0, 0.0, 1.0))
    ray = RayTrace2D(config(), RaytraceSettings(max_order=2))
    result = ray.mean_rss_dbm(transmitter, points, world, "2.4GHz")
    native = NativePropagation(config("multi_wall")).mean_rss_dbm(
        transmitter, points, world, "2.4GHz"
    )
    np.testing.assert_array_equal(result, native)
    free = RSS0 - 20 * np.log10(np.linalg.norm(points - np.array([0.0, 0.0, 1.0]), axis=1))
    np.testing.assert_allclose(result, free - loss, atol=1e-12)


@pytest.fixture(scope="module")
def default_scene():
    project = load_rf_project()
    world = compose_world(project.world)
    radios = place_transmitters(world, project.radios, make_propagation(project.propagation))
    grid = field_grid(world, 1.0, 1.2)
    return project, world, radios, grid.points


def test_order_zero_equals_direct_multi_wall_on_default_world(default_scene):
    project, world, radios, points = default_scene
    ray_config = PropagationConfig(**(project.propagation.model_dump() | {"model": "raytrace_2d"}))
    ray = RayTrace2D(ray_config, RaytraceSettings(max_order=0))
    native = NativePropagation(project.propagation)
    for radio in radios[:6]:
        np.testing.assert_array_equal(
            ray.mean_rss_dbm(radio, points, world, radio.band),
            native.mean_rss_dbm(radio, points, world, radio.band),
        )


def test_reflections_only_add_power_and_saturation_applies_per_path(default_scene):
    project, world, radios, points = default_scene
    saturated = scalar(15.0, "dB")
    for saturation in (None, saturated):
        dump = project.propagation.model_dump() | {"model": "raytrace_2d"}
        ray_config = PropagationConfig(**(dump | {"saturation_loss": saturation}))
        direct = RayTrace2D(ray_config, RaytraceSettings(max_order=0))
        first = RayTrace2D(ray_config, RaytraceSettings(max_order=1))
        for radio in radios[:3]:
            base = direct.mean_rss_dbm(radio, points, world, radio.band)
            more = first.mean_rss_dbm(radio, points, world, radio.band)
            assert np.isfinite(more).all() and (more >= base).all() and (more > base).any()


def test_deterministic_cached_and_order_independent_of_instances(default_scene):
    project, world, radios, points = default_scene
    ray_config = PropagationConfig(**(project.propagation.model_dump() | {"model": "raytrace_2d"}))
    one, two = RayTrace2D(ray_config), RayTrace2D(ray_config, RaytraceSettings(cache_entries=0))
    radio = radios[0]
    first = one.mean_rss_dbm(radio, points, world, radio.band)
    first[:] = 0.0  # mutating a returned array must not poison the cache
    again = one.mean_rss_dbm(radio, points, world, radio.band)
    fresh = two.mean_rss_dbm(radio, points, world, radio.band)
    assert again.tobytes() == fresh.tobytes()
    assert one.mean_rss_dbm(radio, points, world, radio.band).tobytes() == again.tobytes()
    assert len(one._cache) == 1 and not two._cache


def test_defaults_unchanged_and_raytrace_is_off(default_scene):
    project, world, radios, _ = default_scene
    assert default_propagation().model == "multi_wall" == project.propagation.model
    canonical = json.dumps(
        default_propagation().model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    )
    assert hashlib.sha256(canonical.encode()).hexdigest() == DEFAULT_PROPAGATION_SHA
    assert project.computation_hash() == DEFAULT_RF_PROJECT_HASH
    model = make_propagation(project.propagation)
    assert type(model) is NativePropagation
    grid = field_grid(world, 4.0, 1.2)
    digest = hashlib.sha256()
    for radio in radios:
        digest.update(
            np.round(model.mean_rss_dbm(radio, grid.points, world, radio.band), 9).tobytes()
        )
    assert digest.hexdigest() == DEFAULT_RSS_DIGEST


def test_settings_provenance_validation_and_description():
    defaults = RaytraceSettings()
    assert defaults.max_order == 2 and defaults.summation == "power"
    for frequency in (defaults.frequency_24, defaults.frequency_5):
        assert frequency.unit == "Hz"
        assert frequency.provenance.kind == "declared_assumption"
        assert frequency.provenance.verified is False
    with pytest.raises(ValidationError):
        RaytraceSettings(max_order=4)
    with pytest.raises(ValidationError):
        RaytraceSettings(frequency_24=scalar(2.4, "GHz"))
    with pytest.raises(ConfigError, match="raytrace_2d"):
        RayTrace2D(config("multi_wall"))
    with pytest.raises(ConfigError, match="make_propagation"):
        NativePropagation(config())
    description = RayTrace2D(config()).describe()
    assert description["evidence_label"] == "E0"
    assert description["validated"] is False and description["calibrated"] is False
    assert "diffraction" in description["exclusions"]


def test_rejects_band_mismatch_bad_points_and_huge_image_trees(base_world):
    world = mirror_world(base_world, [long_wall("a", -0.1), long_wall("b", 3.1)], 0.5)
    model = RayTrace2D(config())
    with pytest.raises(ConfigError, match="band"):
        model.mean_rss_dbm(tx(), np.zeros((1, 3)), world, "5GHz")
    with pytest.raises(ConfigError, match="N x 3"):
        model.mean_rss_dbm(tx(), np.zeros((1, 2)), world, "2.4GHz")
    assert model.mean_rss_dbm(tx(), np.zeros((0, 3)), world, "2.4GHz").shape == (0,)
    tiny = RayTrace2D(config(), RaytraceSettings(max_order=3, max_image_sources=2))
    with pytest.raises(ConfigError, match="max_image_sources"):
        tiny.mean_rss_dbm(tx((0.0, 1.0, 1.0)), np.array([[4.0, 1.0, 1.0]]), world, "2.4GHz")


@settings(max_examples=40, deadline=None)
@given(
    x=st.floats(0.0, 60.0),
    hr=st.floats(0.05, 20.0),
    gamma=st.floats(0.0, 1.0),
)
def test_property_single_mirror_matches_closed_form(base_world, x, hr, gamma):
    world = mirror_world(base_world, [long_wall("m", -0.1)], gamma)
    ht = 2.0
    result = RayTrace2D(config()).mean_rss_dbm(
        tx((0.0, ht, 1.0)), np.array([[x, hr, 1.0]]), world, "2.4GHz"
    )
    d1 = max(float(np.hypot(x, ht - hr)), 1.0)
    d2 = max(float(np.hypot(x, ht + hr)), 1.0)
    expected = RSS0 + dbm(1 / d1**2 + gamma**2 / d2**2)
    np.testing.assert_allclose(result, [expected], atol=1e-9)
