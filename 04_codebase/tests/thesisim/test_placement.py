"""Radio identity, placement, objective and singular-geometry contracts."""

import numpy as np
import pytest

from thesisim.core.errors import ConfigError
from thesisim.rf.config import default_propagation
from thesisim.rf.placement import (
    BuildingPlacement,
    PlacementConfig,
    RadioLayout,
    default_layout,
    geometric_dop,
    place_transmitters,
)
from thesisim.rf.propagation import NativePropagation
from thesisim.world.composition import compose_world
from thesisim.world.project import load_world_project


@pytest.fixture(scope="module")
def world():
    return compose_world(load_world_project().world)


def layout(**changes):
    base = default_layout()
    return RadioLayout(default=PlacementConfig(**(base.default.model_dump() | changes)))


def test_default_counts_identities_and_repeatability(world):
    model = NativePropagation(default_propagation())
    a = place_transmitters(world, default_layout(), model)
    assert a == place_transmitters(world, default_layout(), model)
    assert len(a) == 16
    for building in world.buildings:
        for technology in ("ble", "wifi"):
            radios = [r for r in a if r.building_id == building.id and r.technology == technology]
            assert len(radios) == 4
            assert len({r.position_enu_m for r in radios}) == 4
            assert all(not r.position_provenance.verified for r in radios)
    assert all(r.bssid.startswith("02:") for r in a if r.bssid)
    assert len({(r.uuid, r.major, r.minor) for r in a if r.uuid}) == 8


@pytest.mark.parametrize("strategy", ["uniform_grid", "max_coverage", "min_gdop"])
def test_automatic_strategies_repeat_and_respect_counts(world, strategy):
    # Two radios suffice for range-only horizontal geometry away from collinearity.
    spec = layout(strategy=strategy, ble_count=2, wifi_count=0)
    model = NativePropagation(default_propagation())
    radios = place_transmitters(world, spec, model)
    assert len(radios) == 4
    assert radios == place_transmitters(world, spec, model)
    assert all(r.technology == "ble" for r in radios)


def test_gdop_known_orthogonal_and_singular_cases():
    rx = np.array([[0.0, 0.0, 0.0]])
    tx = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    assert geometric_dop(tx, rx)[0] == pytest.approx(1.0)
    assert geometric_dop(tx[:2], rx)[0] == pytest.approx(np.sqrt(2))
    assert np.isinf(geometric_dop(tx[[0, 2]], rx)[0])
    assert np.isinf(geometric_dop(np.empty((0, 3)), rx)[0])
    assert np.isinf(geometric_dop(np.zeros((4, 3)), rx)[0])
    assert geometric_dop(tx, np.empty((0, 3))).size == 0


def test_manual_overrides_roundtrip_and_count_guard(world):
    model = NativePropagation(default_propagation())
    radios = place_transmitters(world, default_layout(), model)
    overrides = tuple(
        BuildingPlacement(
            building_id=b.id,
            placement=PlacementConfig(
                **(
                    default_layout().default.model_dump()
                    | {
                        "strategy": "manual",
                        "manual": tuple(r for r in radios if r.building_id == b.id),
                    }
                )
            ),
        )
        for b in world.buildings
    )
    spec = RadioLayout(default=default_layout().default, overrides=overrides)
    replay = RadioLayout.model_validate_json(spec.model_dump_json())
    assert place_transmitters(world, replay, model) == radios
    with pytest.raises(ConfigError, match="counts"):
        place_transmitters(world, layout(strategy="manual"), model)
    with pytest.raises(ConfigError, match="candidates"):
        place_transmitters(world, layout(ble_count=128), model)
    unknown = RadioLayout(
        default=spec.default,
        overrides=(BuildingPlacement(building_id="unknown", placement=spec.default),),
    )
    with pytest.raises(ConfigError, match="Unknown"):
        place_transmitters(world, unknown, model)


def test_zero_radios_and_grid_resource_guard(world):
    model = NativePropagation(default_propagation())
    assert not place_transmitters(world, layout(ble_count=0, wifi_count=0), model)
    value = default_layout().default.spacing
    tiny = type(value)(**(value.model_dump() | {"value": 0.01}))
    with pytest.raises(ConfigError, match="4096"):
        place_transmitters(world, layout(spacing=tiny), model)


def test_rf_project_roundtrip_and_cli(tmp_path, capsys):
    import json

    from thesisim.cli import main
    from thesisim.core.config import save_project
    from thesisim.rf.project import load_rf_project

    project = load_rf_project()
    path = tmp_path / "rf.thesisim.yaml"
    save_project(project, path)
    assert load_rf_project(path) == project
    assert main(["rf", "validate", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["transmitter_count"] == 16
    assert result["evidence_label"] == "E0"
    assert main(["rf", "point", "--east", "3", "--north", "4", "--up", "1.2"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert len(result["mean_rss_dbm"]) == 16
    assert all(v < 0 for v in result["mean_rss_dbm"].values())
    assert main(["rf", "schema"]) == 0
    assert "radios" in json.loads(capsys.readouterr().out)["properties"]
    assert main(["rf", "point", "--east", "nan", "--north", "0", "--up", "1"]) == 2
    assert "finite" in capsys.readouterr().err
