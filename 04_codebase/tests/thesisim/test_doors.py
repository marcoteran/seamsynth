"""Door centering, whole-curve certification, slowdown and conservative failures."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from shapely import LineString, Point, Polygon, box, union_all
from shapely.affinity import rotate
from shapely.geometry.base import BaseGeometry

from thesisim.cli import main
from thesisim.core.config import save_project
from thesisim.core.errors import PlanningError
from thesisim.pedestrian.doors import (
    DoorConfig,
    DoorMotionProject,
    DoorPortal,
    DoorRoute,
    center_door_route,
    default_doors,
    load_door_project,
    plan_door_motion,
    world_portals,
)
from thesisim.pedestrian.motion import default_motion, schedule_motion
from thesisim.pedestrian.route import RouteConfig
from thesisim.pedestrian.smoothing import CurvePiece, SmoothLeg, SmoothRoute, default_smoothing
from thesisim.world.composition import compose_world

from test_geometry import scalar
from test_motion import fixture_config, stop, straight


def domain() -> BaseGeometry:
    """Analytic body-center domain: two rooms separated by a wall with a door."""
    return union_all((box(-4, -3, -0.1, 3), box(-0.1, -0.75, 0.1, 0.75), box(0.1, -3, 4, 3)))


def portal() -> DoorPortal:
    return DoorPortal(
        building_id="test", door_id="door", center=(0.0, 0.0), normal=(1.0, 0.0), width_m=1.5
    )


def route() -> RouteConfig:
    return RouteConfig(waypoints=(stop("start", (-3.0, 0.3)), stop("end", (3.0, 0.3))))


def test_general_route_is_centered_without_injecting_stops() -> None:
    config = default_doors()
    original = route()
    centered = center_door_route(domain(), original, default_smoothing(), config, (portal(),))
    assert centered.path.route == original
    assert len(centered.path.legs) == 1
    assert centered.contacts_by_leg == ((("test", "door"),),)
    crossings = []
    for piece in centered.path.legs[0].pieces:
        assert domain().covers(piece.certificate())
        if piece.corner is not None:
            assert not piece.certificate().intersects(portal().line())
        else:
            hit = LineString((piece.start, piece.end)).intersection(portal().line())
            if not hit.is_empty:
                assert hit.distance(Point(0, 0)) < 1e-10
                assert piece.at(piece.length_m / 2).yaw_rad == pytest.approx(0.0)
                crossings.append(hit)
    assert len(crossings) == 1
    motion = schedule_motion(
        centered.path, domain(), default_motion(), speed_caps=centered.speed_caps
    )
    # Public bisection finds the crossing time without relying on scheduler internals.
    low, high = 0.0, motion.duration_s
    for _ in range(60):
        middle = (low + high) / 2
        if motion.at(middle).position_enu_m[0] < 0:
            low = middle
        else:
            high = middle
    crossing = motion.at(high)
    assert crossing.position_enu_m == pytest.approx((0.0, 0.0), abs=1e-10)
    assert crossing.speed_mps == pytest.approx(config.speed_limit.value)
    assert crossing.phase == "cruising" and crossing.waypoint_id is None


@settings(max_examples=12, deadline=None)
@given(angle=st.floats(-math.pi, math.pi, allow_nan=False), reverse=st.booleans())
def test_centering_and_collision_are_invariant_under_rotation_and_direction(
    angle: float, reverse: bool
) -> None:
    c, s = math.cos(angle), math.sin(angle)

    def turn(p: tuple[float, float]) -> tuple[float, float]:
        return (c * p[0] - s * p[1], s * p[0] + c * p[1])

    points = [turn((-3.0, 0.3)), turn((3.0, 0.3))]
    if reverse:
        points.reverse()
    config = RouteConfig(waypoints=(stop("a", points[0]), stop("b", points[1])))
    door = portal().model_copy(update={"normal": turn((1.0, 0.0))})
    free = rotate(domain(), angle, origin=(0, 0), use_radians=True)
    result = center_door_route(free, config, default_smoothing(), default_doors(), (door,))
    assert result.contacts_by_leg == ((("test", "door"),),)
    assert result.path.route == config
    assert all(free.covers(p.certificate()) for leg in result.path.legs for p in leg.pieces)


def test_explicit_door_center_endpoint_and_repeat_preserve_all_pois() -> None:
    config = RouteConfig(
        waypoints=(
            stop("a", (-2.0, 0.0)),
            stop("door", (0.0, 0.0), 1.0),
            stop("repeat", (0.0, 0.0)),
            stop("b", (2.0, 0.0)),
        )
    )
    result = center_door_route(domain(), config, default_smoothing(), default_doors(), (portal(),))
    assert result.contacts_by_leg == ((("test", "door"),), (), (("test", "door"),))
    assert not result.path.legs[1].pieces
    assert result.path.route == config
    assert result.speed_caps[1] == ()


def test_door_plane_waypoint_off_center_is_rejected_not_moved() -> None:
    config = RouteConfig(waypoints=(stop("a", (-2.0, 0.2)), stop("b", (0.0, 0.2))))
    with pytest.raises(PlanningError, match="move the door-plane waypoint to its center"):
        center_door_route(domain(), config, default_smoothing(), default_doors(), (portal(),))
    assert config.waypoints[-1].position == (0.0, 0.2)


def test_travel_along_door_plane_fails_with_explicit_reason() -> None:
    config = RouteConfig(waypoints=(stop("a", (0.0, -0.3)), stop("b", (0.0, 0.3))))
    with pytest.raises(PlanningError, match="along door plane is ambiguous"):
        center_door_route(domain(), config, default_smoothing(), default_doors(), (portal(),))


def test_no_door_contact_means_no_added_speed_limit() -> None:
    config = RouteConfig(waypoints=(stop("a", (-3.0, 2.0)), stop("b", (-2.0, 2.0))))
    result = center_door_route(domain(), config, default_smoothing(), default_doors(), (portal(),))
    assert result.contacts_by_leg == ((),)
    assert result.speed_caps == ((None,),)


def test_two_portals_are_processed_in_route_order_not_catalog_order() -> None:
    doors = (
        portal().model_copy(update={"door_id": "right", "center": (1.0, 0.0)}),
        portal().model_copy(update={"door_id": "left", "center": (-1.0, 0.0)}),
    )
    free = box(-4, -3, 4, 3)
    config = RouteConfig(waypoints=(stop("a", (-3.0, 0.4)), stop("b", (3.0, 0.4))))
    a = center_door_route(free, config, default_smoothing(), default_doors(), doors)
    b = center_door_route(
        free, config, default_smoothing(), default_doors(), tuple(reversed(doors))
    )
    assert a.model_dump_json() == b.model_dump_json()
    assert a.contacts_by_leg == ((("test", "left"), ("test", "right")),)


def test_portals_do_not_open_blocked_space_or_repair_invalid_geometry() -> None:
    closed = domain().difference(box(-0.11, -0.8, 0.11, 0.8))
    with pytest.raises(PlanningError, match="Unreachable"):
        center_door_route(closed, route(), default_smoothing(), default_doors(), (portal(),))
    for free in (
        Polygon(),
        Polygon(((0, 0), (1, 1), (0, 1), (1, 0))),
        LineString(((0, 0), (1, 1))),
    ):
        with pytest.raises(PlanningError, match="valid polygonal"):
            center_door_route(free, route(), default_smoothing(), default_doors(), (portal(),))
    with pytest.raises(PlanningError, match="Duplicate"):
        center_door_route(
            domain(), route(), default_smoothing(), default_doors(), (portal(), portal())
        )


def test_config_portal_and_metadata_validation() -> None:
    for field, value in (
        ("approach_offset", scalar(0.0)),
        ("slowdown_distance", scalar(1.0, "s")),
        ("speed_limit", scalar(-1.0, "m/s")),
    ):
        with pytest.raises(ValidationError):
            DoorConfig(**{**default_doors().model_dump(), field: value})
    with pytest.raises(ValidationError, match="unit ENU"):
        DoorPortal(**{**portal().model_dump(), "normal": (2.0, 0.0)})
    result = center_door_route(domain(), route(), default_smoothing(), default_doors(), (portal(),))
    for change in (
        {"contacts_by_leg": ()},
        {"speed_caps": ((0.1,),)},
        {"portals": (portal(), portal())},
        {"contacts_by_leg": ((("bad", "door"),),)},
    ):
        with pytest.raises(ValidationError):
            DoorRoute(**{**result.model_dump(), **change})


@pytest.mark.parametrize(
    "caps",
    [
        (),
        ((1.0, 1.0),),
        ((float("inf"),),),
        ((float("nan"),),),
        ((0.0,),),
        ((-1.0,),),
        ((True,),),
        ((0.1,),),
    ],
)
def test_speed_caps_reject_misalignment_nonfinite_or_incompatible_values(caps: tuple) -> None:
    with pytest.raises(PlanningError):
        schedule_motion(straight(10.0), box(-1, -1, 11, 1), fixture_config(), speed_caps=caps)


def test_no_limits_preserve_original_motion_states_exactly() -> None:
    path = straight(10.0)
    a = schedule_motion(path, box(-1, -1, 11, 1), fixture_config())
    b = schedule_motion(path, box(-1, -1, 11, 1), fixture_config(), speed_caps=((None,),))
    assert a.duration_s == b.duration_s
    for t in np.linspace(0, a.duration_s, 100):
        assert a.at(float(t)).model_dump_json() == b.at(float(t)).model_dump_json()


def test_braking_anticipates_a_later_piece_limit_without_velocity_jumps() -> None:
    pieces = tuple(
        CurvePiece(start=(a, 0.0), end=(b, 0.0)) for a, b in ((0.0, 5.0), (5.0, 6.0), (6.0, 11.0))
    )
    config = RouteConfig(waypoints=(stop("a", (0.0, 0.0)), stop("b", (11.0, 0.0))))
    path = SmoothRoute(
        route=config,
        smoothing=default_smoothing(),
        legs=(SmoothLeg(start=(0.0, 0.0), end=(11.0, 0.0), pieces=pieces),),
    )
    motion = schedule_motion(
        path, box(-1, -1, 12, 1), fixture_config(), speed_caps=((None, 0.65, None),)
    )
    previous = None
    saw_fast_before = saw_braking_before = False
    for sample in motion.samples():
        x = sample.position_enu_m[0]
        if 5 <= x <= 6:
            assert sample.speed_mps <= 0.65 + 1e-10
        if x < 5:
            saw_fast_before |= sample.speed_mps > 1.5
            saw_braking_before |= sample.phase == "braking"
        if previous is not None:
            assert (
                abs(sample.speed_mps - previous.speed_mps) <= sample.time_s - previous.time_s + 1e-9
            )
        previous = sample
    assert saw_fast_before and saw_braking_before


def test_replanning_cannot_silently_introduce_an_off_center_second_door() -> None:
    unexpected = DoorPortal(
        building_id="test", door_id="unexpected", center=(1.8, 0.15), normal=(0.0, 1.0), width_m=1.0
    )
    with pytest.raises(PlanningError, match="final route crosses off-center"):
        center_door_route(
            box(-4, -3, 4, 3), route(), default_smoothing(), default_doors(), (portal(), unexpected)
        )


def test_arc_hull_contact_with_an_additional_door_is_rejected() -> None:
    unexpected = DoorPortal(
        building_id="test",
        door_id="unexpected",
        center=(0.3, 0.001),
        normal=(0.0, 1.0),
        width_m=0.2,
    )
    with pytest.raises(PlanningError, match="arc hull touches opening"):
        center_door_route(
            box(-4, -3, 4, 3), route(), default_smoothing(), default_doors(), (portal(), unexpected)
        )


@pytest.fixture(scope="module")
def default_result() -> tuple:
    project = load_door_project()
    world = compose_world(project.world)
    route, motion = plan_door_motion(world, project)
    return project, world, route, motion


def test_default_world_open_doors_whole_curve_safety_and_continuous_slowdown(
    default_result: tuple,
) -> None:
    project, world, result, motion = default_result
    free = world.free_space()
    physical = {
        (b.id, a.id)
        for b in world.buildings
        for a in b.apertures
        if a.kind == "door" and a.state == "open"
    }
    assert {p.key for p in world_portals(world)} == physical
    assert result.path.route == project.route
    assert any(result.contacts_by_leg)
    active = {key for keys in result.contacts_by_leg for key in keys}
    previous = None
    for sample in motion.samples():
        assert free.covers(Point(sample.position_enu_m))
        if any(
            p.key in active
            and p.line().distance(Point(sample.position_enu_m))
            <= project.doors.slowdown_distance.value
            for p in result.portals
        ):
            # Bound is enforced where the traversed door neighborhood is entered.
            assert sample.speed_mps <= project.doors.speed_limit.value + 1e-8
        if previous is not None:
            dt = sample.time_s - previous.time_s
            assert (
                abs(sample.speed_mps - previous.speed_mps)
                <= max(project.motion.acceleration.value, project.motion.deceleration.value) * dt
                + 1e-8
            )
        previous = sample
    for leg in result.path.legs:
        assert all(free.covers(piece.certificate()) for piece in leg.pieces)


def test_yaml_roundtrip_and_deterministic_metadata(default_result: tuple, tmp_path: Path) -> None:
    project, world, original, motion = default_result
    path = tmp_path / "doors.yaml"
    save_project(project, path)
    loaded = load_door_project(path)
    assert loaded == project
    result, replay = plan_door_motion(world, loaded)
    assert original.model_dump_json() == result.model_dump_json()
    assert motion.duration_s == replay.duration_s
    for time in (0.0, 10.5, 100.0, motion.duration_s):
        assert motion.at(time).model_dump_json() == replay.at(time).model_dump_json()
    display = loaded.model_copy(
        update={"presentation": loaded.presentation.model_copy(update={"playback_rate": 16.0})}
    )
    assert display.computation_hash() == loaded.computation_hash()
    assert all(
        not value.provenance.verified
        for value in (
            loaded.doors.approach_offset,
            loaded.doors.speed_limit,
            loaded.doors.slowdown_distance,
        )
    )


def test_default_invalid_approach_and_world_mismatch(default_result: tuple) -> None:
    project, world, _, _ = default_result
    doors = DoorConfig(**{**project.doors.model_dump(), "approach_offset": scalar(0.45)})
    with pytest.raises(PlanningError, match="outside body-center"):
        plan_door_motion(world, project.model_copy(update={"doors": doors}))
    with pytest.raises(PlanningError, match="config must match"):
        plan_door_motion(
            world,
            project.model_copy(
                update={"world": project.world.model_copy(update={"layout_seed_a": 1})}
            ),
        )


def test_door_cli_schema_default_and_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["route", "doors-schema"]) == 0
    assert json.loads(capsys.readouterr().out) == DoorMotionProject.model_json_schema()
    assert main(["route", "doors"]) == 0
    assert "geometric door contacts" in capsys.readouterr().out
    assert main(["route", "doors", str(tmp_path / "missing.yaml")]) == 2
    assert "missing.yaml" in capsys.readouterr().err


def test_even_centered_unplanned_door_changes_fail_closed() -> None:
    unexpected = DoorPortal(
        building_id="test",
        door_id="unexpected",
        center=(1.65, 0.15),
        normal=(9 / math.sqrt(82), 1 / math.sqrt(82)),
        width_m=0.05,
    )
    with pytest.raises(PlanningError, match="contact sequence changed"):
        center_door_route(
            box(-4, -3, 4, 3), route(), default_smoothing(), default_doors(), (portal(), unexpected)
        )
