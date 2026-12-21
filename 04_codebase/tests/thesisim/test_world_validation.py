"""Adversarial floor validation fixtures with element-level error reports."""

import pytest

from thesisim.core.errors import GeometryError
from thesisim.world.geometry import AccessPoint, Aperture, FloorPlan, Room, Solid, Wall
from thesisim.world.materials import default_materials
from thesisim.world.validation import validate_floorplan

from test_geometry import divided_floor, rectangle, scalar


def valid_floor() -> FloorPlan:
    original = divided_floor()
    edge = Wall(
        id="facade", start=(0.0, 0.0), end=(10.0, 0.0), thickness=scalar(0.2), material="concrete"
    )
    door = Aperture(
        id="exit",
        wall_id="facade",
        kind="door",
        center=(2.0, 0.0),
        width=scalar(1.8),
        material="glass",
        state="open",
    )
    return FloorPlan(
        id="valid",
        footprint=original.footprint,
        walls=(*original.walls, edge),
        apertures=(*original.apertures, door),
        rooms=(Room(id="room", name="Room", kind="office", footprint=rectangle(5, 0, 5, 10)),),
        access_points=(
            AccessPoint(id="entry", position=(2.0, 1.0), kind="entrance"),
            AccessPoint(
                id="desk_access",
                position=(8.0, 5.0),
                kind="workstation",
                clearance=rectangle(7, 4, 2, 2),
            ),
        ),
    )


def test_valid_floor_report_and_closed_door_access() -> None:
    floor = valid_floor()
    report = validate_floorplan(floor, default_materials(), 0.25)
    assert report.valid, report
    assert report.connected_components == 1
    assert report.free_area_m2 > 50
    report.require_valid()
    closed = floor.apertures[0].model_copy(update={"state": "closed"})
    blocked = floor.model_copy(update={"apertures": (closed, floor.apertures[1])})
    failure = validate_floorplan(blocked, default_materials(), 0.25)
    assert {issue.code for issue in failure.issues} >= {"unreachable_access", "unreachable_room"}
    assert any("desk_access" in issue.element_ids for issue in failure.issues)
    with pytest.raises(GeometryError, match="desk_access"):
        failure.require_valid()


def test_duplicate_missing_wall_and_unknown_material_are_reported() -> None:
    floor = valid_floor()
    duplicate = floor.model_copy(update={"walls": (*floor.walls, floor.walls[0])})
    assert validate_floorplan(duplicate, default_materials(), 0.25).issues[0].code == "duplicate_id"
    invalid = floor.model_copy(update={"walls": ()})
    assert "unknown_wall" in {
        i.code for i in validate_floorplan(invalid, default_materials(), 0.25).issues
    }
    bad_wall = floor.walls[0].model_copy(update={"material": "absent"})
    invalid = floor.model_copy(update={"walls": (bad_wall, floor.walls[1])})
    assert "unknown_material" in {
        i.code for i in validate_floorplan(invalid, default_materials(), 0.25).issues
    }


def test_aperture_width_placement_and_overlap() -> None:
    floor = valid_floor()
    door = floor.apertures[0]
    bad = door.model_copy(update={"width": scalar(0.4), "center": (5.5, 5.0)})
    invalid = floor.model_copy(update={"apertures": (bad, floor.apertures[1])})
    codes = {i.code for i in validate_floorplan(invalid, default_materials(), 0.25).issues}
    assert {"aperture_clearance", "aperture_off_wall"} <= codes
    extra = door.model_copy(update={"id": "extra"})
    invalid = floor.model_copy(update={"apertures": (*floor.apertures, extra)})
    assert "overlapping_apertures" in {
        i.code for i in validate_floorplan(invalid, default_materials(), 0.25).issues
    }


def test_furniture_overlap_clearance_and_outside_report_coordinates() -> None:
    floor = valid_floor()
    desk = Solid(
        id="desk",
        kind="desk",
        footprint=rectangle(4.8, 2, 2, 2),
        material="wood",
        magnetic_moment=scalar(0, "A m2"),
    )
    outside = desk.model_copy(update={"id": "outside", "footprint": rectangle(9, 8, 2, 2)})
    blocked = desk.model_copy(update={"id": "blocked", "footprint": rectangle(7.5, 4.5, 1, 1)})
    duplicate = desk.model_copy(update={"id": "overlap"})
    invalid = floor.model_copy(update={"solids": (desk, outside, blocked, duplicate)})
    report = validate_floorplan(invalid, default_materials(), 0.25)
    assert {"solid_outside", "solid_wall_overlap", "solid_overlap", "clearance_blocked"} <= {
        i.code for i in report.issues
    }
    assert all(i.position is not None for i in report.issues)


def test_missing_entrance_exterior_opening_and_radius() -> None:
    floor = valid_floor().model_copy(update={"access_points": (), "apertures": ()})
    report = validate_floorplan(floor, default_materials(), 0.25)
    assert {"no_entrance_point", "no_exterior_opening"} <= {i.code for i in report.issues}
    with pytest.raises(GeometryError, match="positive"):
        validate_floorplan(floor, default_materials(), 0)


def test_outside_walls_rooms_and_overlapping_rooms() -> None:
    floor = valid_floor()
    outside_wall = floor.walls[0].model_copy(update={"id": "outside_wall", "start": (-1.0, 0.0)})
    outside_room = floor.rooms[0].model_copy(
        update={"id": "outside_room", "footprint": rectangle(9, 0, 3, 4)}
    )
    overlap = floor.rooms[0].model_copy(update={"id": "overlap"})
    invalid = floor.model_copy(
        update={
            "walls": (*floor.walls, outside_wall),
            "rooms": (*floor.rooms, outside_room, overlap),
        }
    )
    codes = {i.code for i in validate_floorplan(invalid, default_materials(), 0.25).issues}
    assert {"wall_outside", "room_outside", "room_overlap"} <= codes
