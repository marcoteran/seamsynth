"""IGRF coordinate cross-checks and analytical synthetic magnetic-field tests."""

from datetime import datetime
import math

import numpy as np
import ppigrf
import pytest
from pydantic import ValidationError

from thesisim.core.errors import ConfigError
from thesisim.core.rng import RandomStreams
from thesisim.magnetic.field import (
    DipoleSource,
    MagneticConfig,
    MagneticField,
    SpectralPerturbation,
    default_magnetic,
    dipole_field,
    reference_field,
)
from thesisim.world.composition import compose_world
from thesisim.world.geodesy import GeodeticPosition, default_geodesy, geodetic_to_ecef
from thesisim.world.project import load_world_project


@pytest.mark.parametrize(
    "lat,lon,height",
    [(4.711, -74.0721, 2640.0), (60.39299, 5.32415, 0.0), (-33.8688, 151.2093, 50.0)],
)
def test_reference_against_independent_geocentric_path(lat, lon, height):
    # Bogota placeholder, Bergen upstream example, Sydney. Separate geodetic->ECEF
    # implementation, spherical harmonic API and explicit basis rotation.
    anchor = GeodeticPosition(
        latitude_rad=math.radians(lat), longitude_rad=math.radians(lon), height_m=height
    )
    result = reference_field(anchor, "2026-09-17T12:00:00")
    xyz = np.array(geodetic_to_ecef(anchor, default_geodesy().ellipsoid))
    radius = np.linalg.norm(xyz)
    theta = math.acos(xyz[2] / radius)
    phi = math.radians(lon)
    br, bt, bp = (
        float(np.asarray(v).item())
        for v in ppigrf.igrf_gc(radius / 1000, math.degrees(theta), lon, datetime(2026, 9, 17, 12))
    )
    radial = np.array(
        [math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)]
    )
    south = np.array(
        [math.cos(theta) * math.cos(phi), math.cos(theta) * math.sin(phi), -math.sin(theta)]
    )
    east = np.array([-math.sin(phi), math.cos(phi), 0.0])
    field_ecef = (br * radial + bt * south + bp * east) / 1000
    latitude = math.radians(lat)
    north = np.array(
        [
            -math.sin(latitude) * math.cos(phi),
            -math.sin(latitude) * math.sin(phi),
            math.cos(latitude),
        ]
    )
    up = np.array(
        [math.cos(latitude) * math.cos(phi), math.cos(latitude) * math.sin(phi), math.sin(latitude)]
    )
    independent = np.array([east @ field_ecef, north @ field_ecef, up @ field_ecef])
    # ppigrf.geoc2geod uses a truncated latitude series and sin(delta) as the
    # vector rotation angle. Its independently rotated output differs by up to
    # 0.00026 nT here; require agreement within 0.001 nT, not bit equality.
    np.testing.assert_allclose(result.enu_ut, independent, rtol=0, atol=1e-6)
    e, n, u = result.enu_ut
    assert result.ned_ut == (n, e, -u)
    assert result.intensity_ut == pytest.approx(np.linalg.norm(independent))
    assert result.declination_rad == pytest.approx(math.atan2(e, n))
    assert result.inclination_rad == pytest.approx(math.atan2(-u, math.hypot(e, n)))
    assert result.generation == "IGRF-14" and len(result.coefficient_sha256) == 64


def source(**changes):
    config = default_magnetic()
    values = dict(
        id="dipole",
        position_enu_m=(0.0, 0.0, 0.0),
        moment_enu_am2=(0.0, 0.0, 2.0),
        core_radius=config.core_radius,
        provenance=config.core_radius.provenance,
        modulation_fraction=config.modulation_fraction,
        modulation_period=config.modulation_period,
    )
    return DipoleSource(**(values | changes))


def test_soft_dipole_core_far_limit_and_divergence():
    s = source()
    a = s.core_radius.value
    core = dipole_field(s, np.zeros((1, 3)), 0.0, 0.1)[0]
    np.testing.assert_allclose(core, [0.0, 0.0, 0.4 / a**3])
    points = np.array([[0.0, 0.0, 100.0], [100.0, 0.0, 0.0]])
    actual = dipole_field(s, points, 0.0, 0.1)
    np.testing.assert_allclose(
        actual, [[0.0, 0.0, 0.4 / 100**3], [0.0, 0.0, -0.2 / 100**3]], rtol=1e-4
    )
    point = np.array([[0.4, 0.7, 0.8]])
    h = 1e-5
    divergence = 0.0
    for axis in range(3):
        shift = np.zeros((1, 3))
        shift[0, axis] = h
        divergence += (
            dipole_field(s, point + shift, 0.0, 0.1)[0, axis]
            - dipole_field(s, point - shift, 0.0, 0.1)[0, axis]
        ) / (2 * h)
    assert abs(divergence) < 1e-8


def test_moving_and_modulated_sources():
    moving = source(velocity_enu_mps=(1.0, 0.0, 0.0))
    points = np.array([[3.0, 2.0, 1.0]])
    np.testing.assert_array_equal(
        dipole_field(moving, points, 2.0, 0.1),
        dipole_field(source(), points - np.array([2.0, 0.0, 0.0]), 0.0, 0.1),
    )
    base = default_magnetic().modulation_fraction
    modulated = source(modulation_fraction=base.model_copy(update={"value": 0.5}))
    np.testing.assert_allclose(
        dipole_field(modulated, points, 5.0, 0.1), 1.5 * dipole_field(source(), points, 0.0, 0.1)
    )
    assert dipole_field(source(), np.empty((0, 3)), 0.0, 0.1).shape == (0, 3)
    with pytest.raises(ConfigError):
        dipole_field(source(), points, -1.0, 0.1)


def test_spectral_stationarity_covariance_replay_and_query_order():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    values = np.array(
        [
            SpectralPerturbation(2.0, 128, np.random.default_rng(i)).at(points)[:, 0]
            for i in range(1200)
        ]
    )
    assert np.max(abs(values.mean(axis=0))) < 0.08
    assert np.var(values[:, 0]) == pytest.approx(1.0, abs=0.08)
    assert np.cov(values.T)[0, 1] == pytest.approx(math.exp(-1 / 8), abs=0.09)
    a = SpectralPerturbation(2.0, 128, np.random.default_rng(7))
    b = SpectralPerturbation(2.0, 128, np.random.default_rng(7))
    np.testing.assert_array_equal(a.at(points), b.at(points))
    np.testing.assert_allclose(a.at(points[::-1]), a.at(points)[::-1], atol=1e-14)
    assert a.at(np.empty((0, 3))).shape == (0, 3)
    with pytest.raises(ConfigError):
        SpectralPerturbation(0.0, 128, np.random.default_rng(0))


def test_world_field_toggles_objects_and_replay():
    world = compose_world(load_world_project().world)
    config = default_magnetic()
    field = MagneticField(world, config, RandomStreams(7))
    assert field.sources and all(s.provenance.verified is False for s in field.sources)
    points = np.array([[3.0, 4.0, 1.2], [10.0, -4.0, 1.2]])
    weight = np.array([1.0, 0.0])
    replay = MagneticField(world, config, RandomStreams(7))
    np.testing.assert_array_equal(field.at(points, 0.0, weight), replay.at(points, 0.0, weight))
    np.testing.assert_array_equal(field.at(points, 0.0, weight), field.at(points, 20.0, weight))
    quiet = MagneticConfig(
        **(config.model_dump() | dict(object_dipoles_enabled=False, perturbations_enabled=False))
    )
    clean = MagneticField(world, quiet, RandomStreams(7))
    np.testing.assert_array_equal(
        clean.at(points, 0.0, weight), np.tile(clean.reference.enu_ut, (2, 1))
    )
    assert not clean.sources
    with pytest.raises(ConfigError):
        field.at(points, 0.0, np.array([1.0, 2.0]))


@pytest.mark.parametrize("date", ["bad", "2031-01-01", "1899-12-31", "2026-01-01T00:00:00+00:00"])
def test_invalid_dates(date):
    with pytest.raises(ConfigError):
        reference_field(default_geodesy().anchor.position(), date)
    with pytest.raises(ValidationError):
        MagneticConfig(**(default_magnetic().model_dump() | {"simulation_date": date}))


def test_invalid_direction_and_modulation():
    config = default_magnetic()
    with pytest.raises(ValidationError):
        MagneticConfig(**(config.model_dump() | {"moment_direction_enu": (0.0, 0.0, 0.0)}))
    with pytest.raises(ValidationError):
        source(modulation_fraction=config.modulation_fraction.model_copy(update={"value": 2.0}))


def test_magnetic_project_and_cli(tmp_path, capsys):
    import json

    from thesisim.cli import main
    from thesisim.core.config import save_project
    from thesisim.magnetic.project import load_magnetic_project

    project = load_magnetic_project()
    path = tmp_path / "magnetic.thesisim.yaml"
    save_project(project, path)
    assert load_magnetic_project(path) == project
    assert main(["magnetic", "reference", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["reference"]["generation"] == "IGRF-14"
    assert main(["magnetic", "point", "--east", "3", "--north", "4", "--up", "1.2"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert len(result["enu_ut"]) == 3 and result["source_count"] > 0
    assert main(["magnetic", "schema"]) == 0
    assert "magnetic" in json.loads(capsys.readouterr().out)["properties"]
