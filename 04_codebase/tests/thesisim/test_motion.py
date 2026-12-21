"""Independent analytic timing, derivatives, collision, dwell and determinism checks."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from shapely import LineString, Point, Polygon, box

from thesisim.cli import main
from thesisim.core.config import save_project
from thesisim.core.errors import PlanningError
from thesisim.core.provenance import Provenance
from thesisim.pedestrian.motion import (
    MotionConfig,
    MotionPlan,
    MotionProject,
    default_motion,
    load_motion_project,
    schedule_motion,
)
from thesisim.pedestrian.route import RouteConfig, Waypoint
from thesisim.pedestrian.smoothing import (
    CurvePiece,
    SmoothLeg,
    SmoothRoute,
    default_smoothing,
    plan_smooth_route,
)
from thesisim.world.composition import compose_world

from test_geometry import scalar


def stop(
    name: str, position: tuple[float, float], dwell: float = 0.0, heading: float | None = None
) -> Waypoint:
    return Waypoint(
        id=name,
        position=position,
        provenance=Provenance(kind="declared_assumption", note="Analytic test fixture"),
        dwell=scalar(dwell, "s"),
        dwell_heading=None if heading is None else scalar(heading, "rad"),
    )


def straight(length: float, dwell: float = 0.0) -> SmoothRoute:
    piece = CurvePiece(start=(0.0, 0.0), end=(length, 0.0))
    return SmoothRoute(
        route=RouteConfig(waypoints=(stop("start", piece.start, dwell), stop("end", piece.end))),
        smoothing=default_smoothing(),
        legs=(SmoothLeg(start=piece.start, end=piece.end, pieces=(piece,)),),
    )


def fixture_config() -> MotionConfig:
    return MotionConfig(
        **{
            **default_motion().model_dump(),
            "acceleration": scalar(1.0, "m/s^2"),
            "deceleration": scalar(1.0, "m/s^2"),
            "nominal_speed": scalar(2.0, "m/s"),
            "turn_rate": scalar(1.0, "rad/s"),
        }
    )


def test_straight_trapezoid_has_closed_form_time_and_derivatives() -> None:
    # 2s acceleration (2m), 3s cruise (6m), 2s braking (2m).
    motion = schedule_motion(straight(10.0), box(-1, -1, 11, 1), fixture_config())
    assert motion.duration_s == pytest.approx(7.0)
    assert motion.phase_count == 3
    expected = ((1.0, 0.5, 1.0, 1.0), (3.0, 4.0, 2.0, 0.0), (6.0, 9.5, 1.0, -1.0))
    for time, position, speed, acceleration in expected:
        sample = motion.at(time)
        assert sample.position_enu_m == pytest.approx((position, 0.0))
        assert sample.velocity_enu_mps == pytest.approx((speed, 0.0))
        assert sample.acceleration_enu_mps2 == pytest.approx((acceleration, 0.0))
        assert sample.path_distance_m == pytest.approx(position)
    assert motion.at(2.0).phase == "cruising"
    assert motion.at(5.0).phase == "braking"
    assert motion.at(7.0).phase == "rest"
    assert motion.at(7.0).position_enu_m == (10.0, 0.0)
    assert motion.at(7.0).speed_mps == 0.0


def test_short_leg_is_triangular_without_artificial_minimum_speed_jump() -> None:
    motion = schedule_motion(straight(0.04), box(-1, -1, 1, 1), fixture_config())
    assert motion.duration_s == pytest.approx(0.4)
    assert motion.at(0.2).speed_mps == pytest.approx(0.2)
    assert motion.at(0.0).speed_mps == 0.0
    assert motion.at(0.1).phase == "accelerating"
    assert motion.at(0.3).phase == "braking"
    assert motion.at(motion.duration_s).position_enu_m == (0.04, 0.0)


@settings(max_examples=35, deadline=None)
@given(
    length=st.floats(0.001, 50, allow_nan=False),
    a=st.floats(0.2, 2, allow_nan=False),
    b=st.floats(0.2, 2, allow_nan=False),
)
def test_asymmetric_speed_profile_matches_independent_analytic_solution(
    length: float, a: float, b: float
) -> None:
    config = MotionConfig(
        **{
            **fixture_config().model_dump(),
            "acceleration": scalar(a, "m/s^2"),
            "deceleration": scalar(b, "m/s^2"),
        }
    )
    motion = schedule_motion(straight(length), box(-1, -1, 51, 1), config)
    peak = min(2.0, math.sqrt(2 * length / (1 / a + 1 / b)))
    cruise_distance = max(0.0, length - peak**2 / (2 * a) - peak**2 / (2 * b))
    duration = peak / a + cruise_distance / peak + peak / b
    assert motion.duration_s == pytest.approx(duration, rel=1e-12)
    previous_distance = -1.0
    for t in np.linspace(0, motion.duration_s, 80):
        sample = motion.at(float(t))
        assert previous_distance <= sample.path_distance_m + 1e-10 <= length + 1e-9
        assert 0 <= sample.speed_mps <= 2.0 + 1e-12
        assert -b - 1e-10 <= sample.acceleration_enu_mps2[0] <= a + 1e-10
        assert sample.position_enu_m[0] == pytest.approx(sample.path_distance_m)
        previous_distance = sample.path_distance_m


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_arc_kinematics_match_position_and_velocity_derivatives(sign: float) -> None:
    arc = CurvePiece(start=(0.0, 0.0), corner=(1.0, 0.0), end=(1.0, sign))
    path = SmoothRoute(
        route=RouteConfig(waypoints=(stop("a", arc.start), stop("b", arc.end))),
        smoothing=default_smoothing(),
        legs=(SmoothLeg(start=arc.start, end=arc.end, pieces=(arc,)),),
    )
    motion = schedule_motion(path, box(-2, -2, 2, 2), fixture_config())
    # Radius one, yaw bound one -> speed cap 1. Normal acceleration <= 1.
    assert motion.duration_s == pytest.approx(math.pi / 2 + 1.0)
    sample = motion.at(motion.duration_s / 2)
    assert sample.speed_mps == pytest.approx(1.0)
    assert sample.yaw_rate_radps == pytest.approx(sign)
    assert sample.heading_rad == pytest.approx(sign * math.pi / 4)
    for t in (0.3, motion.duration_s / 2, motion.duration_s - 0.3):
        epsilon = 1e-5
        before, sample, after = motion.at(t - epsilon), motion.at(t), motion.at(t + epsilon)
        numerical_velocity = (np.array(after.position_enu_m) - before.position_enu_m) / (
            2 * epsilon
        )
        numerical_acceleration = (np.array(after.velocity_enu_mps) - before.velocity_enu_mps) / (
            2 * epsilon
        )
        np.testing.assert_allclose(numerical_velocity, sample.velocity_enu_mps, atol=1e-9)
        np.testing.assert_allclose(numerical_acceleration, sample.acceleration_enu_mps2, atol=1e-9)


def test_curve_limit_rejects_incompatible_minimum_cruise() -> None:
    arc = CurvePiece(start=(0.0, 0.0), corner=(0.3, 0.0), end=(0.3, 0.3))
    path = SmoothRoute(
        route=RouteConfig(waypoints=(stop("a", arc.start), stop("b", arc.end))),
        smoothing=default_smoothing(),
        legs=(SmoothLeg(start=arc.start, end=arc.end, pieces=(arc,)),),
    )
    with pytest.raises(PlanningError, match="below minimum_speed.*increase curve radius"):
        schedule_motion(path, box(-2, -2, 2, 2), fixture_config())


def test_adjacent_line_arc_phases_preserve_velocity_through_the_join() -> None:
    pieces = (
        CurvePiece(start=(-3.0, 0.0), end=(0.0, 0.0)),
        CurvePiece(start=(0.0, 0.0), corner=(1.0, 0.0), end=(1.0, 1.0)),
        CurvePiece(start=(1.0, 1.0), end=(1.0, 4.0)),
    )
    path = SmoothRoute(
        route=RouteConfig(waypoints=(stop("a", pieces[0].start), stop("b", pieces[-1].end))),
        smoothing=default_smoothing(),
        legs=(SmoothLeg(start=pieces[0].start, end=pieces[-1].end, pieces=pieces),),
    )
    motion = schedule_motion(path, box(-5, -5, 5, 5), fixture_config())
    for target in (3.0, 3.0 + math.pi / 2):
        # Locate the join using the public monotonic arclength output.
        lower, upper = 0.0, motion.duration_s
        for _ in range(60):
            middle = (lower + upper) / 2
            if motion.at(middle).path_distance_m < target:
                lower = middle
            else:
                upper = middle
        before, after = motion.at(upper - 1e-7), motion.at(upper + 1e-7)
        assert before.speed_mps == pytest.approx(1.0, abs=2e-7)
        assert after.speed_mps == pytest.approx(1.0, abs=2e-7)
        np.testing.assert_allclose(before.velocity_enu_mps, after.velocity_enu_mps, atol=3e-7)


def test_extreme_arithmetic_is_an_actionable_planning_error() -> None:
    config = MotionConfig(
        **{
            **fixture_config().model_dump(),
            "acceleration": scalar(1e308, "m/s^2"),
            "deceleration": scalar(1e308, "m/s^2"),
        }
    )
    with pytest.raises(PlanningError, match="arithmetic|representable"):
        schedule_motion(straight(10.0), box(-1, -1, 11, 1), config)
    dwell_config = MotionConfig(
        **{
            **fixture_config().model_dump(),
            "turn_rate": scalar(1e-320, "rad/s"),
            "initial_heading": scalar(1.0, "rad"),
        }
    )
    with pytest.raises(PlanningError, match="representable"):
        schedule_motion(straight(1.0), box(-1, -1, 11, 1), dwell_config)


def test_dwell_heading_turns_and_repeated_points_are_executed_in_order() -> None:
    a, b = (0.0, 0.0), (1.0, 0.0)
    points = (
        stop("a", a, 2.0, math.pi / 2),
        stop("b", b, 3.0, -math.pi / 2),
        stop("repeat", b, 1.0),
        stop("return", a, 4.0, 0.0),
    )
    path = SmoothRoute(
        route=RouteConfig(waypoints=points),
        smoothing=default_smoothing(),
        legs=(
            SmoothLeg(start=a, end=b, pieces=(CurvePiece(start=a, end=b),)),
            SmoothLeg(start=b, end=b, pieces=()),
            SmoothLeg(start=b, end=a, pieces=(CurvePiece(start=b, end=a),)),
        ),
    )
    motion = schedule_motion(path, box(-2, -2, 2, 2), fixture_config())
    # 10s configured dwell + two 2s translations + 3*pi of stationary turning.
    assert motion.duration_s == pytest.approx(14 + 3 * math.pi)
    assert motion.at(0.1).phase == "turning"
    first_dwell = motion.at(math.pi / 2 + 0.5)
    assert first_dwell.phase == "dwell" and first_dwell.waypoint_id == "a"
    assert first_dwell.heading_rad == pytest.approx(math.pi / 2)
    repeat_time = math.pi + 2 + 2 + math.pi / 2 + 3 + 0.5
    repeated = motion.at(repeat_time)
    assert repeated.phase == "dwell" and repeated.waypoint_id == "repeat"
    assert repeated.position_enu_m == b and repeated.speed_mps == 0
    assert repeated.heading_rad == pytest.approx(-math.pi / 2)
    assert motion.at(motion.duration_s - 0.5).phase == "dwell"
    assert motion.at(motion.duration_s).heading_rad == 0.0


def test_stationary_routes_and_non_grid_terminal_time() -> None:
    p = (0.0, 0.0)
    path = SmoothRoute(
        route=RouteConfig(waypoints=(stop("a", p, 0.025), stop("b", p))),
        smoothing=default_smoothing(),
        legs=(SmoothLeg(start=p, end=p, pieces=()),),
    )
    motion = schedule_motion(path, box(-1, -1, 1, 1), fixture_config())
    assert [s.time_s for s in motion.samples()] == [0.0, 0.01, 0.02]
    assert motion.at(0.025).phase == "rest"
    empty = path.model_copy(update={"route": RouteConfig(waypoints=(stop("a", p), stop("b", p)))})
    at_rest = schedule_motion(empty, box(-1, -1, 1, 1), fixture_config())
    assert at_rest.duration_s == 0 and len(list(at_rest.samples())) == 1
    assert at_rest.at(0).heading_rad == fixture_config().initial_heading.value


@pytest.mark.parametrize("bad_time", [-0.01, 100.0, float("nan"), float("inf")])
def test_invalid_times_are_rejected(bad_time: float) -> None:
    motion = schedule_motion(straight(1.0), box(-1, -1, 2, 1), fixture_config())
    with pytest.raises(PlanningError, match="Motion time"):
        motion.at(bad_time)


def test_geometry_is_recertified_even_for_directly_constructed_paths() -> None:
    path = straight(10.0)
    with pytest.raises(PlanningError, match="waypoint end"):
        schedule_motion(path, box(-1, -1, 2, 1), fixture_config())
    blocked = box(-1, -1, 11, 1).difference(box(4, -0.5, 6, 0.5))
    with pytest.raises(PlanningError, match="certificate"):
        schedule_motion(path, blocked, fixture_config())
    for invalid in (Polygon(), LineString(((0, 0), (10, 0)))):
        with pytest.raises(PlanningError, match="valid polygonal"):
            schedule_motion(path, invalid, fixture_config())


@pytest.mark.parametrize(
    ("field", "value", "unit"),
    [
        ("nominal_speed", 3.0, "m/s"),
        ("minimum_speed", 1.5, "m/s"),
        ("acceleration", 0.0, "m/s^2"),
        ("deceleration", 1.0, "m/s"),
        ("lateral_acceleration", -1.0, "m/s^2"),
        ("sample_rate", 0.0, "Hz"),
        ("turn_rate", 0.0, "rad/s"),
        ("initial_heading", 4.0, "rad"),
    ],
)
def test_motion_config_rejects_wrong_units_or_bounds(field: str, value: float, unit: str) -> None:
    with pytest.raises(ValidationError):
        MotionConfig(**{**default_motion().model_dump(), field: scalar(value, unit)})


@pytest.fixture(scope="module")
def default_plan() -> MotionPlan:
    project = load_motion_project()
    world = compose_world(project.world)
    path = plan_smooth_route(world, project.route, project.smoothing)
    return schedule_motion(path, world.free_space(), project.motion)


def test_default_route_regular_samples_collision_and_bounded_dynamics(
    default_plan: MotionPlan,
) -> None:
    motion = default_plan
    world = compose_world(load_motion_project().world)
    free = world.free_space()
    previous = None
    modes = set()
    for index, sample in enumerate(motion.samples()):
        assert sample.time_s == index / 100.0
        assert free.covers(Point(sample.position_enu_m))
        assert 0 <= sample.speed_mps <= motion.config.nominal_speed.value + 1e-9
        assert abs(sample.yaw_rate_radps) <= motion.config.turn_rate.value + 1e-9
        tangent = np.array((math.cos(sample.heading_rad), math.sin(sample.heading_rad)))
        acceleration = np.array(sample.acceleration_enu_mps2)
        tangential = float(acceleration @ tangent)
        normal = float(acceleration @ np.array((-tangent[1], tangent[0])))
        assert (
            -motion.config.deceleration.value - 1e-8
            <= tangential
            <= motion.config.acceleration.value + 1e-8
        )
        assert abs(normal) <= motion.config.lateral_acceleration.value + 1e-8
        if previous is not None:
            dt = sample.time_s - previous.time_s
            assert (
                abs(sample.speed_mps - previous.speed_mps)
                <= max(motion.config.acceleration.value, motion.config.deceleration.value) * dt
                + 1e-8
            )
            angle = sample.heading_rad - previous.heading_rad
            angle = math.atan2(math.sin(angle), math.cos(angle))
            assert abs(angle) <= motion.config.turn_rate.value * dt + 1e-7
            assert sample.path_distance_m >= previous.path_distance_m - 1e-8
        modes.add(sample.phase)
        previous = sample
    assert {"accelerating", "cruising", "braking", "dwell", "turning"} <= modes
    assert motion.at(motion.duration_s).position_enu_m == motion.path.route.waypoints[-1].position


def test_motion_config_roundtrip_and_sampling_independence(
    default_plan: MotionPlan, tmp_path: Path
) -> None:
    project = load_motion_project()
    file = tmp_path / "motion.yaml"
    save_project(project, file)
    assert load_motion_project(file) == project
    config = MotionConfig(**{**project.motion.model_dump(), "sample_rate": scalar(25.0, "Hz")})
    free = compose_world(project.world).free_space()
    replay = schedule_motion(default_plan.path, free, config)
    assert replay.duration_s == default_plan.duration_s
    for time in (0.0, 0.13, 3.75, 70.0, default_plan.duration_s):
        assert replay.at(time).model_dump_json() == default_plan.at(time).model_dump_json()
    display = project.model_copy(
        update={
            "presentation": project.presentation.model_copy(
                update={"playback_rate": 16.0, "theme": "dark"}
            )
        }
    )
    assert display.computation_hash() == project.computation_hash()
    assert all(
        not p.provenance.verified
        for p in (
            project.motion.nominal_speed,
            project.motion.acceleration,
            project.motion.turn_rate,
        )
    )


def test_motion_cli_schema_default_and_invalid_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["route", "motion-schema"]) == 0
    assert json.loads(capsys.readouterr().out) == MotionProject.model_json_schema()
    assert main(["route", "motion"]) == 0
    assert "E0; no gait/full truth log" in capsys.readouterr().out
    assert main(["route", "motion", str(tmp_path / "missing.yaml")]) == 2
    assert "missing.yaml" in capsys.readouterr().err
