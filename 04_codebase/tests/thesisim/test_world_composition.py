"""Default two-building world: connectivity, reflection and road exclusion."""

import pytest
from shapely import Point

from thesisim.core.errors import GeometryError
from thesisim.world.composition import WorldConfig, compose_world, validate_world
from thesisim.world.geodesy import default_geodesy
from thesisim.world.materials import default_materials
from thesisim.world.office_generator import default_office_config
from thesisim.world.outdoor import default_street_config


def world_config() -> WorldConfig:
    return WorldConfig(
        office=default_office_config(),
        street=default_street_config(),
        geodesy=default_geodesy(),
        materials=default_materials(),
        layout_seed_a=11,
        layout_seed_b=12,
    )


def test_default_world_is_connected_and_road_only_crosswalk() -> None:
    world = compose_world(world_config())
    assert validate_world(world).valid
    assert len(world.buildings) == 2
    assert len(world.transition_zones) == 2
    assert world.free_space().covers(Point(48, -8))
    assert not world.free_space().covers(Point(30, -8))
    for floor in world.buildings:
        assert sum(p.kind == "workstation" for p in floor.access_points) == 12
    canyon = world.outdoor.quality_zones[0]
    assert canyon.zone.footprint.shape().bounds == (20, -3, 45, 0)
    assert canyon.sigma_scale.value == 4
    assert world.model_dump_json() == compose_world(world_config()).model_dump_json()


def test_no_crosswalk_is_explicit_failure() -> None:
    world = compose_world(world_config())
    broken = world.model_copy(
        update={
            "outdoor": world.outdoor.model_copy(update={"walkable": world.outdoor.walkable[:2]})
        }
    )
    report = validate_world(broken)
    assert not report.valid
    assert "world_unreachable" in {i.code for i in report.issues}
    with pytest.raises(GeometryError):
        report.require_valid()


def test_rain_is_optional_declared_scenario_proxy() -> None:
    config = world_config()
    config = config.model_copy(
        update={"street": config.street.model_copy(update={"rain_enabled": True})}
    )
    world = compose_world(config)
    assert len(world.outdoor.quality_zones) == 2
    assert world.outdoor.quality_zones[1].zone.tags == ("rain", "gnss_degraded")
