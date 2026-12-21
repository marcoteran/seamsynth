"""Analytic posture bounds, support-only collision exceptions and composition tests."""

import json
import math
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from shapely import LineString, Point

from thesisim.cli import main
from thesisim.core.config import PresentationConfig, save_project
from thesisim.core.errors import ConfigError, PlanningError
from thesisim.pedestrian.motion import MotionConfig, schedule_motion
from thesisim.pedestrian.posture import (
    PostureConfig,
    PosturePlan,
    PostureProject,
    SeatVisit,
    default_posture,
    load_posture_project,
    plan_posture_motion,
    schedule_posture,
)
from thesisim.pedestrian.route import RouteConfig, Waypoint
from thesisim.pedestrian.smoothing import SmoothLeg, SmoothRoute
from thesisim.truth.posture import PostureSample
from thesisim.world.composition import World, compose_world
from thesisim.world.geometry import FloorPlan, free_space

from test_geometry import scalar


@pytest.fixture(scope="module")
def scene() -> tuple[World, PostureProject]:
    project = load_posture_project()
    return compose_world(project.world), project


@pytest.fixture(scope="module")
def tour(scene: tuple[World, PostureProject]) -> PosturePlan:
    world, project = scene
    return plan_posture_motion(world, project)


def stationary(
    scene: tuple[World, PostureProject],
    *,
    start_seated: bool = True,
    terminal_seat: bool = True,
    duration: float = 4.0,
    parameters: dict[str, object] | None = None,
    anchor: tuple[float, float] | None = None,
) -> PosturePlan:
    world, project = scene
    original = project.route.waypoints[0]
    position = original.position if anchor is None else anchor
    first = Waypoint(
        **{**original.model_dump(), "position": position, "dwell": scalar(duration, "s")}
    )
    last = Waypoint(**{**first.model_dump(), "id": "last", "dwell": scalar(3.0, "s")})
    visit = SeatVisit(**{**project.posture.visits[0].model_dump(), "start_seated": start_seated})
    visits = (visit,)
    if terminal_seat:
        visits += (
            SeatVisit(**{**visit.model_dump(), "waypoint_id": "last", "start_seated": False}),
        )
    config = PostureConfig(
        **{**project.posture.model_dump(), **(parameters or {}), "visits": visits}
    )
    path = SmoothRoute(
        route=RouteConfig(waypoints=(first, last)),
        smoothing=project.smoothing,
        legs=(SmoothLeg(start=position, end=position, pieces=()),),
    )
    motion = schedule_motion(path, world.free_space(), project.motion)
    return schedule_posture(world, motion, config)


def test_default_starts_on_named_chair_with_full_seated_dwell(tour: PosturePlan) -> None:
    sample = tour.at(0.0)
    assert sample.posture == "seated" and sample.dwell
    assert sample.support_building_id == "A" and sample.support_chair_id == "A-chair-1"
    assert sample.position_enu_m == (
        *tour.config.visits[0].position,
        tour.config.seated_height.value,
    )
    first = tour.intervals[0]
    assert (first.start_s, first.end_s) == (0.0, 20.0)
    assert tour.at(20.0).posture == "rising"
    b = [i for i in tour.intervals if i.chair_id == "B-chair-1"]
    assert [i.posture for i in b] == [
        "seat_transfer",
        "sitting",
        "seated",
        "rising",
        "seat_transfer",
    ]
    assert b[2].end_s - b[2].start_s == pytest.approx(20.0)
    assert tour.at(tour.duration_s).motion_phase == "rest"
    assert tour.at(tour.duration_s).velocity_enu_mps == (0.0, 0.0, 0.0)


def test_terminal_seat_stays_seated_and_repeated_visits_are_distinct(
    scene: tuple[World, PostureProject],
) -> None:
    plan = stationary(scene)
    state = plan.at(plan.duration_s)
    assert state.posture == "seated" and not state.dwell
    assert state.waypoint_id == "last"
    assert state.position_enu_m == plan.at(0.0).position_enu_m
    assert state.velocity_enu_mps == (0.0, 0.0, 0.0)
    assert [i.posture for i in plan.intervals] == [
        "seated",
        "rising",
        "seat_transfer",
        "seat_transfer",
        "sitting",
        "seated",
    ]
    assert plan.motion.path.length_m == 0.0


def test_nonseated_start_transfers_then_sits_without_reducing_dwell(
    scene: tuple[World, PostureProject],
) -> None:
    plan = stationary(scene, start_seated=False, terminal_seat=False)
    assert [i.posture for i in plan.intervals[:3]] == ["seat_transfer", "sitting", "seated"]
    assert plan.at(0).position_enu_m[:2] == scene[1].route.waypoints[0].position
    assert plan.intervals[2].end_s - plan.intervals[2].start_s == pytest.approx(4.0)
    assert plan.at(plan.duration_s).posture == "upright"


def test_quintic_midpoint_and_peak_acceleration_match_independent_formulas(
    scene: tuple[World, PostureProject],
) -> None:
    plan = stationary(scene)
    for interval in plan.intervals:
        if interval.posture in ("upright", "seated"):
            continue
        start, end = plan.at(interval.start_s), plan.at(interval.end_s)
        delta = np.array(end.position_enu_m) - np.array(start.position_enu_m)
        duration = interval.end_s - interval.start_s
        middle = plan.at(interval.start_s + duration / 2)
        np.testing.assert_allclose(
            middle.position_enu_m, np.array(start.position_enu_m) + delta / 2, atol=1e-12
        )
        np.testing.assert_allclose(middle.velocity_enu_mps, delta * 1.875 / duration, atol=1e-12)
        np.testing.assert_allclose(middle.acceleration_enu_mps2, 0, atol=1e-12)
        u = (3 - math.sqrt(3)) / 6
        peak = plan.at(interval.start_s + u * duration)
        np.testing.assert_allclose(
            peak.acceleration_enu_mps2, delta * (10 / math.sqrt(3)) / duration**2, atol=1e-11
        )


@settings(max_examples=12, deadline=None)
@given(speed=st.floats(0.03, 0.8), acceleration=st.floats(0.05, 2.0))
def test_support_speed_and_acceleration_bounds(
    scene: tuple[World, PostureProject], speed: float, acceleration: float
) -> None:
    plan = stationary(
        scene,
        parameters={
            "transfer_speed": scalar(speed, "m/s"),
            "vertical_speed": scalar(speed, "m/s"),
            "transfer_acceleration": scalar(acceleration, "m/s^2"),
            "vertical_acceleration": scalar(acceleration, "m/s^2"),
        },
    )
    for interval in plan.intervals:
        for fraction in (0.0, (3 - math.sqrt(3)) / 6, 0.5, (3 + math.sqrt(3)) / 6, 1.0):
            state = plan.at(interval.start_s + fraction * (interval.end_s - interval.start_s))
            assert math.hypot(*state.velocity_enu_mps) <= speed + 1e-11
            assert math.hypot(*state.acceleration_enu_mps2) <= acceleration + 1e-10


def test_support_derivatives_and_boundary_continuity(scene: tuple[World, PostureProject]) -> None:
    plan = stationary(scene)
    for interval in plan.intervals:
        t = (interval.start_s + interval.end_s) / 2 + 0.123
        h = 1e-4
        before, state, after = plan.at(t - h), plan.at(t), plan.at(t + h)
        np.testing.assert_allclose(
            (np.array(after.position_enu_m) - before.position_enu_m) / (2 * h),
            state.velocity_enu_mps,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            (np.array(after.velocity_enu_mps) - before.velocity_enu_mps) / (2 * h),
            state.acceleration_enu_mps2,
            atol=1e-8,
        )
    for left, right in zip(plan.intervals, plan.intervals[1:]):
        assert left.end_s == right.start_s
        a, b = plan.at(left.end_s - 1e-7), plan.at(right.start_s)
        np.testing.assert_allclose(a.position_enu_m, b.position_enu_m, atol=1e-10)
        np.testing.assert_allclose(a.velocity_enu_mps, b.velocity_enu_mps, atol=1e-10)
        np.testing.assert_allclose(a.acceleration_enu_mps2, b.acceleration_enu_mps2, atol=1e-6)


def test_default_samples_respect_ordinary_or_named_support_domain(
    scene: tuple[World, PostureProject], tour: PosturePlan
) -> None:
    world, _ = scene
    walking = world.free_space()
    domains = {}
    for visit in tour.config.visits:
        building = next(b for b in world.buildings if b.id == visit.building_id)
        floor = FloorPlan(
            **{
                **building.model_dump(),
                "solids": tuple(s for s in building.solids if s.id != visit.chair_id),
            }
        )
        domains[visit.chair_id] = free_space(floor, world.config.office.body_radius.value)
    samples = list(tour.samples())
    assert len(samples) == math.floor(tour.duration_s * 100) + 1
    for index, state in enumerate(samples):
        assert state.time_s == index / 100
        domain = walking if state.posture == "upright" else domains[state.support_chair_id]
        assert domain.covers(Point(state.position_enu_m[:2]))
        if state.posture != "upright":
            assert state.motion_phase is None
        else:
            assert state.support_chair_id is None
        assert (
            tour.config.seated_height.value
            <= state.position_enu_m[2]
            <= tour.config.standing_height.value
        )
    assert not walking.covers(Point(samples[0].position_enu_m[:2]))
    assert all(not s.walkable for b in world.buildings for s in b.solids)


def test_empty_posture_config_preserves_all_original_kinematics(
    scene: tuple[World, PostureProject], tour: PosturePlan
) -> None:
    plan = schedule_posture(scene[0], tour.motion, default_posture())
    assert plan.duration_s == tour.motion.duration_s
    for time in np.linspace(0, plan.duration_s, 130):
        original, lifted = tour.motion.at(float(time)), plan.at(float(time))
        assert lifted.position_enu_m[:2] == original.position_enu_m
        assert lifted.velocity_enu_mps[:2] == original.velocity_enu_mps
        assert lifted.acceleration_enu_mps2[:2] == original.acceleration_enu_mps2
        assert lifted.heading_rad == original.heading_rad
        assert lifted.motion_phase == original.phase


def test_zero_duration_stationary_route_has_defined_state(
    scene: tuple[World, PostureProject],
) -> None:
    world, project = scene
    a = Waypoint(**{**project.route.waypoints[0].model_dump(), "dwell": None})
    b = Waypoint(**{**a.model_dump(), "id": "end"})
    path = SmoothRoute(
        route=RouteConfig(waypoints=(a, b)),
        smoothing=project.smoothing,
        legs=(SmoothLeg(start=a.position, end=b.position, pieces=()),),
    )
    plan = schedule_posture(
        world, schedule_motion(path, world.free_space(), project.motion), default_posture()
    )
    assert plan.duration_s == 0
    assert list(plan.samples()) == [plan.at(0)]
    assert plan.at(0).motion_phase == "rest"


@pytest.mark.parametrize("value", [-1.0, math.nan, math.inf])
def test_invalid_query_times_reject(tour: PosturePlan, value: float) -> None:
    with pytest.raises(PlanningError, match="finite"):
        tour.at(value)
    with pytest.raises(PlanningError):
        tour.at(tour.duration_s + 1)


@pytest.mark.parametrize(
    "field,value",
    [
        ("standing_height", scalar(0.5, "m")),
        ("transfer_speed", scalar(0, "m/s")),
        ("vertical_acceleration", scalar(1, "m/s")),
        ("minimum_transition_duration", scalar(0, "s")),
    ],
)
def test_posture_parameter_validation(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        PostureConfig(**{**default_posture().model_dump(), field: value})


def test_seat_and_sample_validation(scene: tuple[World, PostureProject], tour: PosturePlan) -> None:
    visit = scene[1].posture.visits[0]
    with pytest.raises(ValidationError, match="heading"):
        SeatVisit(**{**visit.model_dump(), "heading": scalar(4.0, "rad")})
    with pytest.raises(ValidationError, match="Duplicate"):
        PostureConfig(**{**default_posture().model_dump(), "visits": (visit, visit)})
    with pytest.raises(ValidationError):
        PostureSample(**{**tour.at(0).model_dump(), "position_enu_m": (0.0, 0.0, math.nan)})
    with pytest.raises(FrozenInstanceError):
        tour.intervals[0].end_s = 1.0


@pytest.mark.parametrize(
    "updates,match",
    [
        ({"waypoint_id": "missing"}, "positive dwell"),
        ({"building_id": "missing"}, "unknown building/chair"),
        ({"chair_id": "A-desk-1"}, "unknown building/chair"),
        ({"position": (0.0, 0.0)}, "fit inside"),
    ],
)
def test_unresolvable_or_invalid_support_rejects(
    scene: tuple[World, PostureProject], tour: PosturePlan, updates: dict[str, object], match: str
) -> None:
    visit = SeatVisit(**{**tour.config.visits[0].model_dump(), **updates})
    config = PostureConfig(**{**tour.config.model_dump(), "visits": (visit,)})
    with pytest.raises(PlanningError, match=match):
        schedule_posture(scene[0], tour.motion, config)


def test_only_initial_poi_may_start_seated(
    scene: tuple[World, PostureProject], tour: PosturePlan
) -> None:
    visit = SeatVisit(**{**tour.config.visits[-1].model_dump(), "start_seated": True})
    with pytest.raises(PlanningError, match="first POI"):
        schedule_posture(
            scene[0], tour.motion, PostureConfig(**{**tour.config.model_dump(), "visits": (visit,)})
        )


def test_transfer_cannot_cross_other_furniture(scene: tuple[World, PostureProject]) -> None:
    world, project = scene
    seat = project.posture.visits[0]
    # Find an ordinary legal anchor beyond the desk, leaving the physical map unchanged.
    building = world.buildings[0]
    desk = next(s for s in building.solids if s.id == "A-desk-1").footprint.shape()
    candidates = [
        (seat.position[0] + dx, seat.position[1] + dy)
        for dx in (0.0, 1.0, 2.0)
        for dy in (2.0, 3.0, 4.0)
    ]
    anchor = next(
        p
        for p in candidates
        if world.free_space().covers(Point(p)) and LineString((p, seat.position)).intersects(desk)
    )
    with pytest.raises(PlanningError, match="blocked by another obstacle"):
        stationary(scene, anchor=anchor)


def test_conflicting_and_initial_heading_errors(scene: tuple[World, PostureProject]) -> None:
    world, project = scene
    wrong = MotionConfig(**{**project.motion.model_dump(), "initial_heading": scalar(0.0, "rad")})
    with pytest.raises(PlanningError, match="initial_heading"):
        plan_posture_motion(world, PostureProject(**{**project.model_dump(), "motion": wrong}))
    stops = list(project.route.waypoints)
    stops[0] = Waypoint(**{**stops[0].model_dump(), "dwell_heading": scalar(0.0, "rad")})
    with pytest.raises(PlanningError, match="conflicting explicit"):
        plan_posture_motion(
            world,
            PostureProject(
                **{**project.model_dump(), "route": RouteConfig(waypoints=tuple(stops))}
            ),
        )


def test_project_yaml_schema_presentation_and_determinism(
    scene: tuple[World, PostureProject], tour: PosturePlan, tmp_path: Path
) -> None:
    world, project = scene
    path = tmp_path / "posture.yaml"
    save_project(project, path)
    restored = load_posture_project(path)
    assert restored == project
    display = PostureProject(
        **{
            **project.model_dump(),
            "presentation": PresentationConfig(playback_rate=8.0, theme="dark"),
        }
    )
    assert display.computation_hash() == project.computation_hash()
    repeated = plan_posture_motion(world, display)
    assert repeated.duration_s == tour.duration_s
    assert [repeated.at(t).model_dump_json() for t in (0.0, 20.0, 100.0, tour.duration_s)] == [
        tour.at(t).model_dump_json() for t in (0.0, 20.0, 100.0, tour.duration_s)
    ]
    schema = PostureProject.model_json_schema()
    assert "posture" in schema["required"]
    assert "SeatVisit" in schema["$defs"]
    assert all(
        not p.provenance.verified
        for p in (
            project.posture.standing_height,
            project.posture.vertical_speed,
            project.posture.visits[0].heading,
        )
    )
    with pytest.raises(ConfigError):
        load_posture_project(tmp_path / "missing.yaml")


def test_cli_posture_and_schema(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert main(["route", "posture-schema"]) == 0
    assert "posture" in json.loads(capsys.readouterr().out)["properties"]
    assert main(["route", "posture"]) == 0
    assert "2 seat visits" in capsys.readouterr().out
    assert main(["route", "posture", str(tmp_path / "missing.yaml")]) == 2
    assert "missing.yaml" in capsys.readouterr().err


def test_low_level_schedule_rejects_wrong_heading_and_initial_turn(
    scene: tuple[World, PostureProject], tour: PosturePlan
) -> None:
    visit = SeatVisit(**{**tour.config.visits[0].model_dump(), "heading": scalar(0.0, "rad")})
    wrong = PostureConfig(**{**tour.config.model_dump(), "visits": (visit,)})
    with pytest.raises(PlanningError, match="dwell heading differs"):
        schedule_posture(scene[0], tour.motion, wrong)
    ordinary = stationary(scene).motion
    stops = tuple(
        Waypoint(**{**s.model_dump(), "dwell_heading": scalar(0.0, "rad")})
        for s in ordinary.path.route.waypoints
    )
    path = SmoothRoute(**{**ordinary.path.model_dump(), "route": RouteConfig(waypoints=stops)})
    motion = schedule_motion(path, scene[0].free_space(), ordinary.config)
    with pytest.raises(PlanningError, match="without a prior turn"):
        schedule_posture(scene[0], motion, wrong)


def test_sampling_rate_does_not_change_posture_states(scene: tuple[World, PostureProject]) -> None:
    plan = stationary(scene)
    config = MotionConfig(**{**plan.motion.config.model_dump(), "sample_rate": scalar(7.0, "Hz")})
    base = schedule_motion(plan.motion.path, scene[0].free_space(), config)
    other = schedule_posture(scene[0], base, plan.config)
    assert other.duration_s == plan.duration_s
    assert other.at(10.1) == plan.at(10.1)
    assert all(s.time_s == i / 7 for i, s in enumerate(other.samples()))


def test_walking_anchor_cannot_be_inside_the_supported_chair(
    scene: tuple[World, PostureProject], tour: PosturePlan
) -> None:
    world, project = scene
    stops = list(project.route.waypoints)
    stops[0] = Waypoint(**{**stops[0].model_dump(), "position": project.posture.visits[0].position})
    bad = PostureProject(**{**project.model_dump(), "route": RouteConfig(waypoints=tuple(stops))})
    with pytest.raises(PlanningError, match="ordinary free space"):
        plan_posture_motion(world, bad)


def test_unrepresentable_posture_timing_rejects(scene: tuple[World, PostureProject]) -> None:
    with pytest.raises(PlanningError, match="not representable"):
        stationary(scene, parameters={"transfer_speed": scalar(1e-320, "m/s")})
    with pytest.raises(PlanningError, match="not representable"):
        stationary(scene, parameters={"minimum_transition_duration": scalar(1e200, "s")})


def test_default_support_joins_are_continuous(tour: PosturePlan) -> None:
    for left, right in zip(tour.intervals, tour.intervals[1:]):
        if left.posture == right.posture == "upright":
            continue
        a, b = tour.at(left.end_s - 1e-7), tour.at(right.start_s)
        np.testing.assert_allclose(a.position_enu_m, b.position_enu_m, atol=1e-9)
        np.testing.assert_allclose(a.velocity_enu_mps, b.velocity_enu_mps, atol=1e-6)
        assert math.atan2(
            math.sin(a.heading_rad - b.heading_rad), math.cos(a.heading_rad - b.heading_rad)
        ) == pytest.approx(0, abs=1e-6)
