"""Raster orientation/masking and independent analytic parameter-recovery checks."""

import json

import numpy as np
import pytest

from thesisim.core.errors import ConfigError
from thesisim.radiomap.diagnostics import fit_log_distance, write_recovery_qa
from thesisim.radiomap.project import load_radiomap_project
from thesisim.radiomap.raster import field_grid, write_field_rasters
from thesisim.rf.placement import place_transmitters
from thesisim.rf.propagation import make_propagation
from thesisim.world.composition import compose_world


@pytest.fixture(scope="module")
def scene():
    project = load_radiomap_project()
    world = compose_world(project.world)
    radios = place_transmitters(world, project.radios, make_propagation(project.propagation))
    return project, world, radios


def test_regular_grid_orientation_mask_and_guard(scene):
    _, world, _ = scene
    grid = field_grid(world, 2.0, 1.2)
    assert grid.mask.shape == (len(grid.y), len(grid.x))
    assert not grid.mask.all() and grid.mask.any()
    np.testing.assert_allclose(np.diff(grid.x), 2.0)
    np.testing.assert_allclose(np.diff(grid.y), 2.0)
    analytic = grid.points[:, 0] + 10 * grid.points[:, 1]
    raster = grid.scatter(analytic)
    iy, ix = np.where(grid.mask)
    np.testing.assert_allclose(raster[iy, ix], grid.x[ix] + 10 * grid.y[iy])
    assert np.isnan(raster[~grid.mask]).all()
    assert grid.scatter(grid.points).shape == (*grid.mask.shape, 3)
    for invalid in (np.zeros(len(grid.points) + 1), np.array(1.0)):
        with pytest.raises(ConfigError):
            grid.scatter(invalid)
    for spacing, height in (
        (0.0, 1.2),
        (1.0, -1.0),
        (float("nan"), 1.2),
        (0.00001, 1.2),
        (1e-320, 1.2),
        (1e9, 1.2),
    ):
        with pytest.raises(ConfigError):
            field_grid(world, spacing, height)


def test_raster_export_nodes_equal_model_and_magnetic_magnitude(scene, tmp_path):
    project, world, radios = scene
    tx = radios[0]
    write_field_rasters(tmp_path / "maps", world, project, (tx,))
    with np.load(tmp_path / "maps" / f"{tx.id}.npz", allow_pickle=False) as data:
        mask = data["walkable_mask"]
        iy, ix = np.where(mask)
        xyz = np.column_stack(
            (data["east_m"][ix], data["north_m"][iy], np.full(len(ix), float(data["height_m"])))
        )
        expected = make_propagation(project.propagation).mean_rss_dbm(tx, xyz, world, tx.band)
        np.testing.assert_array_equal(data["mean_rss_dbm"][mask], expected)
        assert np.isnan(data["mean_rss_dbm"][~mask]).all()
        assert (data["regime"][~mask] == "outside_walkable_mask").all()
    with np.load(tmp_path / "maps/magnetic_map.npz", allow_pickle=False) as data:
        mask = data["walkable_mask"]
        np.testing.assert_allclose(
            data["magnetic_magnitude_ut"][mask],
            np.linalg.norm(data["magnetic_enu_ut"][mask], axis=1),
        )
        assert np.isnan(data["magnetic_enu_ut"][~mask]).all()
    assert json.loads((tmp_path / "maps/scope.json").read_text())["evidence_label"] == "E0"


def test_fit_recovers_independent_analytic_line_and_rejects_nonestimable():
    distance = np.geomspace(2.0, 200.0, 101)
    rss = -37.0 - 10 * 2.75 * np.log10(distance / 2.0)
    fit = fit_log_distance(distance, rss, 2.0)
    assert fit.intercept_dbm == pytest.approx(-37.0)
    assert fit.exponent == pytest.approx(2.75)
    assert fit.sigma_db < 1e-12
    for ranges, values, d0 in (
        (np.ones(3), np.ones(3), 1.0),
        (distance[:2], rss[:2], 2.0),
        (distance, rss[:-1], 2.0),
        (distance, rss * np.nan, 2.0),
        (distance, rss, 3.0),
        (distance, rss, 0.0),
    ):
        with pytest.raises(ConfigError):
            fit_log_distance(ranges, values, d0)


def test_recovery_gate_persists_all_control_draws_and_replays(scene, tmp_path):
    project, world, radios = scene
    grid = field_grid(world, 2.0, 1.2)
    tx = radios[0]
    means = make_propagation(project.propagation).mean_rss_dbm(tx, grid.points, world, tx.band)
    for name in ("first", "again"):
        write_recovery_qa(tmp_path / name, world, project, tx, grid.points, means)
    first = json.loads((tmp_path / "first/recovery.json").read_text())
    assert first["passed"] and first["samples"] == 4096
    assert first["config"]["model"] == "log_distance"
    assert first["evidence_label"] == "E0"
    with (
        np.load(tmp_path / "first/recovery.npz", allow_pickle=False) as a,
        np.load(tmp_path / "again/recovery.npz", allow_pickle=False) as b,
    ):
        for field in a.files:
            np.testing.assert_array_equal(a[field], b[field])
        fit = fit_log_distance(
            a["distance_m"], a["observed_dbm"], project.propagation.reference_distance.value
        )
        assert fit.intercept_dbm == first["fit"]["intercept_dbm"]
        analytic = tx.reference_rss.value - 10 * project.propagation.exponent.value * np.log10(
            a["distance_m"] / project.propagation.reference_distance.value
        )
        np.testing.assert_allclose(a["mean_dbm"], analytic, atol=1e-12)
