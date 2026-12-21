"""Independent step-time, derivative, resource, collision and gait-composition checks."""

import json
import math
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from thesisim.cli import main
from thesisim.core.config import PresentationConfig, save_project
from thesisim.core.errors import ConfigError, PlanningError
from thesisim.pedestrian.gait import (
    GaitConfig,
    GaitPlan,
    GaitProject,
    default_gait,
    load_gait_project,
    plan_gait_motion,
    schedule_gait,
)
from thesisim.pedestrian.motion import MotionConfig, schedule_motion
from thesisim.pedestrian.posture import PosturePlan, default_posture, schedule_posture
from thesisim.pedestrian.route import RouteConfig
from thesisim.pedestrian.smoothing import CurvePiece, SmoothLeg, SmoothRoute, default_smoothing
from thesisim.truth.gait import GaitSample, StepEvent
from thesisim.world.composition import World, compose_world

from test_geometry import scalar
from test_motion import fixture_config, stop


@pytest.fixture(scope="module")
def world() -> World:
    return compose_world(load_gait_project().world)


@pytest.fixture(scope="module")
def tour(world: World) -> GaitPlan:
    return plan_gait_motion(world, load_gait_project())


def straight_posture(
    world: World, length: float = 10.0, rate: float = 100.0, dwell: float = 0.0
) -> PosturePlan:
    start, end = (1.0, -1.5), (1.0 + length, -1.5)
    pieces = () if length == 0 else (CurvePiece(start=start, end=end),)
    path = SmoothRoute(
        route=RouteConfig(waypoints=(stop("a", start, dwell), stop("b", end, dwell))),
        smoothing=default_smoothing(),
        legs=(SmoothLeg(start=start, end=end, pieces=pieces),),
    )
    config = MotionConfig(**{**fixture_config().model_dump(), "sample_rate": scalar(rate, "Hz")})
    motion = schedule_motion(path, world.free_space(), config)
    return schedule_posture(world, motion, default_posture())


@pytest.fixture(scope="module")
def straight_plan(world: World) -> GaitPlan:
    # Ten one-meter steps, 2s acceleration / 3s cruise / 2s deceleration.
    config = GaitConfig(**{**default_gait().model_dump(), "body_height": scalar(2.5, "m")})
    return schedule_gait(straight_posture(world), config)


def test_step_times_match_independent_trapezoid_inverse(straight_plan: GaitPlan) -> None:
    assert len(straight_plan.steps) == 10
    for index, event in enumerate(straight_plan.steps, 1):
        x = float(index)
        expected = (
            math.sqrt(2 * x)
            if x <= 2
            else (2 + (x - 2) / 2 if x <= 8 else 7 - math.sqrt(2 * (10 - x)))
        )
        assert event.time_s == pytest.approx(expected, abs=1e-12)
        assert event.index == index and event.leg_index == 0
        assert event.step_length_m == 1.0
        assert event.route_distance_m == x
        assert event.position_enu_m == pytest.approx((x + 1, -1.5), abs=1e-12)
    assert straight_plan.steps[-1].time_s == straight_plan.duration_s == 7.0


def test_phase_and_cadence_use_distance_not_elapsed_time(straight_plan: GaitPlan) -> None:
    for t in (0.5, 1.0, 3.25, 6.5):
        sample = straight_plan.at(t)
        base = straight_plan.posture.at(t)
        assert sample.step_phase == pytest.approx(base.route_distance_m % 1.0)
        assert sample.cadence_hz * sample.step_length_m == pytest.approx(
            math.hypot(*base.velocity_enu_mps[:2])
        )
    assert straight_plan.at(1.0).cadence_hz != straight_plan.at(3.25).cadence_hz


def test_vertical_peak_and_sway_match_independent_formulas(straight_plan: GaitPlan) -> None:
    leg = straight_plan.legs[0]
    # At t=3.25, distance=4.5 m, u=0.5, f=1, f'=0, f''=-24, cadence=2.
    sample = straight_plan.at(3.25)
    assert sample.vertical_offset_m == pytest.approx(leg.vertical_amplitude_m)
    assert sample.velocity_enu_mps[2] == pytest.approx(0.0)
    assert sample.acceleration_enu_mps2[2] == pytest.approx(-96 * leg.vertical_amplitude_m)
    # At t=3.125, u=0.25 and sin(2*pi*u)=1.
    quarter = straight_plan.at(3.125)
    expected = 64 * (0.25**3) * (0.75**3)
    assert quarter.heading_sway_rad == pytest.approx(expected * leg.heading_amplitude_rad)


@pytest.mark.parametrize("time_s", [0.7, 1.3, 3.125, 3.4, 5.7, 6.3])
def test_kinematic_derivatives_are_consistent(straight_plan: GaitPlan, time_s: float) -> None:
    h = 1e-5
    before, sample, after = (straight_plan.at(time_s + d) for d in (-h, 0, h))
    np.testing.assert_allclose(
        (np.array(after.position_enu_m) - before.position_enu_m) / (2 * h),
        sample.velocity_enu_mps,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        (np.array(after.velocity_enu_mps) - before.velocity_enu_mps) / (2 * h),
        sample.acceleration_enu_mps2,
        atol=1e-6,
    )
    angle = math.atan2(
        math.sin(after.heading_rad - before.heading_rad),
        math.cos(after.heading_rad - before.heading_rad),
    )
    assert angle / (2 * h) == pytest.approx(sample.yaw_rate_radps, abs=1e-7)


def test_step_boundary_offsets_and_derivatives_vanish(straight_plan: GaitPlan) -> None:
    for event in straight_plan.steps:
        sample = straight_plan.at(event.time_s)
        assert sample.vertical_offset_m == pytest.approx(0, abs=1e-15)
        assert sample.velocity_enu_mps[2] == pytest.approx(0, abs=1e-12)
        assert sample.acceleration_enu_mps2[2] == pytest.approx(0, abs=1e-10)
        assert sample.heading_sway_rad == pytest.approx(0, abs=1e-15)
        before = straight_plan.at(event.time_s - 1e-7)
        np.testing.assert_allclose(before.position_enu_m, sample.position_enu_m, atol=3e-7)
        assert before.acceleration_enu_mps2[2] == pytest.approx(0, abs=1e-5)


@settings(max_examples=14, deadline=None)
@given(length=st.floats(0.002, 15.0), amplitude=st.floats(0.0, 0.2))
def test_short_and_long_legs_obey_derivative_and_amplitude_limits(
    world: World, length: float, amplitude: float
) -> None:
    config = GaitConfig(
        **{**default_gait().model_dump(), "vertical_amplitude": scalar(amplitude, "m")}
    )
    gait = schedule_gait(straight_posture(world, length), config)
    leg = gait.legs[0]
    assert leg.step_length_m <= config.nominal_step_length_m + 1e-14
    assert 0 <= leg.vertical_amplitude_m <= amplitude
    assert leg.heading_amplitude_rad <= config.heading_amplitude.value
    assert sum(s.step_length_m for s in gait.steps) == pytest.approx(length, abs=1e-12)
    for time in np.linspace(0, gait.duration_s, 101):
        sample = gait.at(float(time))
        assert 0 <= sample.vertical_offset_m <= amplitude + 1e-12
        assert abs(sample.velocity_enu_mps[2]) <= config.vertical_speed_limit.value + 1e-11
        assert (
            abs(sample.acceleration_enu_mps2[2]) <= config.vertical_acceleration_limit.value + 1e-10
        )
        assert (
            abs(sample.yaw_rate_radps - sample.centerline_yaw_rate_radps)
            <= config.sway_rate_limit.value + 1e-11
        )


def test_default_steps_cover_each_leg_and_only_walking_distance(tour: GaitPlan) -> None:
    assert tour.posture.at(0).posture == "seated"
    assert tour.at(0).step_phase is None
    assert tour.steps[0].time_s > tour.posture.intervals[0].end_s
    assert len(tour.steps) == sum(leg.step_count for leg in tour.legs)
    assert sum(s.step_length_m for s in tour.steps) == pytest.approx(
        tour.posture.motion.path.length_m
    )
    assert all(a.time_s < b.time_s for a, b in zip(tour.steps, tour.steps[1:]))
    for leg in tour.legs:
        steps = [s for s in tour.steps if s.leg_index == leg.leg_index]
        assert len(steps) == leg.step_count
        assert steps[-1].time_s == leg.end_s
        assert steps[-1].route_distance_m == leg.end_distance_m
        assert all(leg.start_s < s.time_s <= leg.end_s for s in steps)
        assert sum(s.step_length_m for s in steps) == pytest.approx(
            leg.end_distance_m - leg.start_distance_m
        )
    for event in tour.steps:
        assert tour.posture.at(event.time_s).route_distance_m == pytest.approx(
            event.route_distance_m, abs=1e-10
        )


def test_all_default_samples_preserve_planar_collision_certificates(tour: GaitPlan) -> None:
    # Exact planar identity transfers the posture plan's separately tested walking
    # and named-support collision certificates to every default 100 Hz gait sample.
    seen_walking = False
    for index, sample in enumerate(tour.samples()):
        assert sample.time_s == index / 100
        base = tour.posture.at(sample.time_s)
        assert sample.position_enu_m[:2] == base.position_enu_m[:2]
        assert sample.velocity_enu_mps[:2] == base.velocity_enu_mps[:2]
        assert sample.acceleration_enu_mps2[:2] == base.acceleration_enu_mps2[:2]
        assert sample.centerline_heading_rad == base.heading_rad
        assert sample.route_distance_m == base.route_distance_m
        assert sample.support_chair_id == base.support_chair_id
        if sample.step_phase is None:
            assert sample.position_enu_m == base.position_enu_m
            assert sample.heading_rad == base.heading_rad
            assert sample.cadence_hz == 0
        else:
            seen_walking = True
            assert (
                abs(sample.acceleration_enu_mps2[2])
                <= tour.config.vertical_acceleration_limit.value + 1e-9
            )
            assert (
                abs(sample.yaw_rate_radps - base.yaw_rate_radps)
                <= tour.config.sway_rate_limit.value + 1e-9
            )
    assert seen_walking
    assert tour.at(tour.duration_s).step_phase is None


def test_dwell_steps_are_not_synthesized_and_arrival_event_is_owned_by_leg(world: World) -> None:
    gait = schedule_gait(straight_posture(world, dwell=3.0), default_gait())
    assert all(s.time_s > 3 for s in gait.steps)
    arrival = gait.steps[-1]
    assert arrival.time_s == gait.duration_s - 3
    assert gait.at(arrival.time_s).dwell
    assert gait.at(arrival.time_s).step_phase is None
    assert arrival.leg_index == 0


@pytest.mark.parametrize("dwell", [0.0, 2.0])
def test_zero_length_route_has_no_gait_or_events(world: World, dwell: float) -> None:
    gait = schedule_gait(straight_posture(world, length=0.0, dwell=dwell), default_gait())
    assert gait.steps == gait.legs == ()
    assert all(s.step_phase is None for s in gait.samples())
    assert gait.at(gait.duration_s).posture == "upright"


def test_zero_amplitudes_preserve_original_states(straight_plan: GaitPlan) -> None:
    config = GaitConfig(
        **{
            **straight_plan.config.model_dump(),
            "vertical_amplitude": scalar(0.0, "m"),
            "heading_amplitude": scalar(0.0, "rad"),
        }
    )
    gait = schedule_gait(straight_plan.posture, config)
    assert gait.steps == straight_plan.steps
    for time in np.linspace(0, gait.duration_s, 100):
        sample, base = gait.at(float(time)), gait.posture.at(float(time))
        assert sample.position_enu_m == base.position_enu_m
        assert sample.velocity_enu_mps == base.velocity_enu_mps
        assert sample.acceleration_enu_mps2 == base.acceleration_enu_mps2
        assert sample.heading_rad == base.heading_rad
        assert sample.yaw_rate_radps == base.yaw_rate_radps


def test_sampling_rate_does_not_quantize_steps_or_change_states(world: World) -> None:
    low = schedule_gait(straight_posture(world, rate=1.0), default_gait())
    high = schedule_gait(straight_posture(world, rate=237.0), default_gait())
    assert low.steps == high.steps
    assert low.legs == high.legs
    assert low.at(1.123) == high.at(1.123)
    assert len(low.steps) > len(list(low.samples()))
    assert any(s.time_s != round(s.time_s) for s in low.steps)
    assert [s.time_s for s in high.samples()] == [i / 237 for i in range(7 * 237 + 1)]


@pytest.mark.parametrize(
    "changes",
    [
        {"body_height": scalar(0.0, "m")},
        {"step_length_ratio": scalar(1.1, "1")},
        {"vertical_amplitude": scalar(-0.1, "m")},
        {"heading_amplitude": scalar(4.0, "rad")},
        {"vertical_speed_limit": scalar(1.0, "m")},
        {"sway_rate_limit": scalar(0.0, "rad/s")},
        {"max_step_events": True},
        {"body_height": scalar(1e-320, "m"), "step_length_ratio": scalar(1e-320, "1")},
    ],
)
def test_invalid_gait_parameters_reject(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        GaitConfig(**{**default_gait().model_dump(), **changes})


def test_event_resource_limits_reject_without_truncation(straight_plan: GaitPlan) -> None:
    for changes in ({"max_step_events": 9}, {"body_height": scalar(1e-310, "m")}):
        with pytest.raises(PlanningError, match="max_step_events"):
            schedule_gait(
                straight_plan.posture,
                GaitConfig(**{**straight_plan.config.model_dump(), **changes}),
            )
    exactly = GaitConfig(**{**straight_plan.config.model_dump(), "max_step_events": 10})
    assert len(schedule_gait(straight_plan.posture, exactly).steps) == 10


def test_invalid_times_and_immutable_truth(straight_plan: GaitPlan) -> None:
    for time in (-1.0, math.nan, math.inf, 8.0):
        with pytest.raises(PlanningError):
            straight_plan.at(time)
    with pytest.raises(FrozenInstanceError):
        straight_plan.legs[0].step_count = 1
    with pytest.raises(ValidationError):
        StepEvent(**{**straight_plan.steps[0].model_dump(), "step_length_m": -1.0})
    with pytest.raises(ValidationError):
        GaitSample(**{**straight_plan.at(1.0).model_dump(), "step_phase": 1.0})


def test_gait_config_roundtrip_provenance_and_presentation_hash(tmp_path: Path) -> None:
    project = load_gait_project()
    path = tmp_path / "gait.yaml"
    save_project(project, path)
    assert load_gait_project(path) == project
    other = GaitProject(
        **{
            **project.model_dump(),
            "presentation": PresentationConfig(playback_rate=8.0, theme="dark"),
        }
    )
    assert other.computation_hash() == project.computation_hash()
    assert "gait" in GaitProject.model_json_schema()["required"]
    assert all(
        not p["provenance"]["verified"]
        for p in project.gait.model_dump().values()
        if isinstance(p, dict)
    )
    with pytest.raises(ConfigError):
        load_gait_project(tmp_path / "absent.yaml")


def test_cli_gait_schema_and_error(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert main(["route", "gait-schema"]) == 0
    assert "gait" in json.loads(capsys.readouterr().out)["properties"]
    assert main(["route", "gait"]) == 0
    assert "planned steps" in capsys.readouterr().out
    assert main(["route", "gait", str(tmp_path / "absent.yaml")]) == 2
    assert "absent.yaml" in capsys.readouterr().err


def test_arc_steps_use_arclength_and_derivatives_include_curvature(world: World) -> None:
    arc = CurvePiece(start=(2.0, -2.0), corner=(3.0, -2.0), end=(3.0, -1.0))
    path = SmoothRoute(
        route=RouteConfig(waypoints=(stop("a", arc.start), stop("b", arc.end))),
        smoothing=default_smoothing(),
        legs=(SmoothLeg(start=arc.start, end=arc.end, pieces=(arc,)),),
    )
    motion = schedule_motion(path, world.free_space(), fixture_config())
    gait = schedule_gait(schedule_posture(world, motion, default_posture()), default_gait())
    assert sum(s.step_length_m for s in gait.steps) == pytest.approx(math.pi / 2)
    assert math.dist(arc.start, gait.steps[0].position_enu_m) < gait.steps[0].step_length_m
    for time in (0.3, 1.2, gait.duration_s - 0.3):
        before, state, after = (gait.at(time + d) for d in (-1e-5, 0, 1e-5))
        np.testing.assert_allclose(
            (np.array(after.velocity_enu_mps) - before.velocity_enu_mps) / 2e-5,
            state.acceleration_enu_mps2,
            atol=1e-6,
        )
        assert (after.heading_rad - before.heading_rad) / 2e-5 == pytest.approx(
            state.yaw_rate_radps, abs=1e-7
        )


def test_repeated_pois_keep_original_leg_indices_and_stationary_turns(world: World) -> None:
    a, b = (1.0, -1.5), (11.0, -1.5)
    line = CurvePiece(start=a, end=b)
    route = RouteConfig(
        waypoints=(
            stop("a", a, 2.0, math.pi),
            stop("again", a, 2.0, 0.0),
            stop("b", b),
            stop("end", b, 2.0, math.pi),
        )
    )
    path = SmoothRoute(
        route=route,
        smoothing=default_smoothing(),
        legs=(
            SmoothLeg(start=a, end=a, pieces=()),
            SmoothLeg(start=a, end=b, pieces=(line,)),
            SmoothLeg(start=b, end=b, pieces=()),
        ),
    )
    motion = schedule_motion(path, world.free_space(), fixture_config())
    posture = schedule_posture(world, motion, default_posture())
    gait = schedule_gait(posture, default_gait())
    assert {s.leg_index for s in gait.steps} == {1}
    assert gait.steps[0].time_s > 4 + 2 * math.pi
    assert gait.steps[-1].time_s < gait.duration_s - 2
    for interval in posture.intervals:
        time = (interval.start_s + interval.end_s) / 2
        base = posture.at(time)
        if base.motion_phase == "turning":
            assert gait.at(time).step_phase is None
            assert gait.at(time).yaw_rate_radps == base.yaw_rate_radps


def test_repeated_planning_is_byte_identical_and_does_not_mutate_inputs(tour: GaitPlan) -> None:
    before = tour.config.model_dump_json()
    repeated = schedule_gait(tour.posture, tour.config)
    assert tour.config.model_dump_json() == before
    assert [s.model_dump_json() for s in repeated.steps] == [
        s.model_dump_json() for s in tour.steps
    ]
    for time in (0.0, 25.0, 28.0, 100.123, tour.duration_s):
        assert repeated.at(time).model_dump_json() == tour.at(time).model_dump_json()


def test_event_limit_is_global_across_legs(tour: GaitPlan) -> None:
    config = GaitConfig(**{**tour.config.model_dump(), "max_step_events": len(tour.steps) - 1})
    with pytest.raises(PlanningError, match="max_step_events"):
        schedule_gait(tour.posture, config)
