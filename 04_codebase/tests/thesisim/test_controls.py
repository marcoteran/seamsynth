"""Derivative, path-safety, command-bound and immutable-prefix replay checks."""

import math

import numpy as np
import pytest

from thesisim.core.config import save_project
from thesisim.core.errors import ConfigError, PlanningError
from thesisim.pedestrian.controls import (
    ControlConfig,
    ControlEvent,
    default_controls,
    schedule_controls,
)
from thesisim.pedestrian.forward import ForwardConfig, default_forward, schedule_forward
from thesisim.pedestrian.gait import default_gait, schedule_gait
from thesisim.pedestrian.project import (
    append_speed_control,
    load_pedestrian_project,
    plan_pedestrian,
)
from thesisim.world.composition import compose_world

from test_gait import straight_posture
from test_geometry import scalar


@pytest.fixture(scope="module")
def project():
    return load_pedestrian_project()


@pytest.fixture(scope="module")
def world(project):
    return compose_world(project.world)


@pytest.fixture(scope="module")
def plan(world, project):
    return plan_pedestrian(world, project)


def command(time, speed):
    return ControlEvent(time=scalar(time, "s"), speed=scalar(speed, "m/s"))


def test_forward_wave_analytic_derivatives_and_continuity(world):
    # Use a 1.3 m/s nominal source with headroom below its 2 m/s hard ceiling.
    from thesisim.pedestrian.motion import MotionConfig, schedule_motion
    from thesisim.pedestrian.posture import default_posture, schedule_posture

    posture = straight_posture(world, length=15)
    motion = MotionConfig(
        **{**posture.motion.config.model_dump(), "nominal_speed": scalar(1.3, "m/s")}
    )
    posture = schedule_posture(
        world, schedule_motion(posture.motion.path, world.free_space(), motion), default_posture()
    )
    original = schedule_gait(posture, default_gait())
    modulated = schedule_forward(original, default_forward())
    assert modulated.windows and modulated.steps == original.steps
    assert modulated.duration_s == original.duration_s
    h = 1e-5
    for window in modulated.windows:
        for fraction in (0.2, 0.45, 0.8):
            time = window.start_s + fraction * (window.end_s - window.start_s)
            before, current, after = (modulated.at(time + d) for d in (-h, 0, h))
            np.testing.assert_allclose(
                (np.array(after.position_enu_m) - before.position_enu_m) / (2 * h),
                current.velocity_enu_mps,
                atol=1e-7,
            )
            np.testing.assert_allclose(
                (np.array(after.velocity_enu_mps) - before.velocity_enu_mps) / (2 * h),
                current.acceleration_enu_mps2,
                atol=1e-6,
            )
            assert (
                abs(current.acceleration_enu_mps2[0])
                <= default_forward().acceleration.value + 1e-10
            )
            assert math.hypot(*current.velocity_enu_mps[:2]) <= 2
            assert (
                abs(current.acceleration_enu_mps2[2])
                <= original.config.vertical_acceleration_limit.value + 1e-10
            )
        for time in (window.start_s, window.end_s):
            assert modulated.at(time) == modulated.base.at(time)
    disabled = ForwardConfig(**{**default_forward().model_dump(), "enabled": False})
    assert schedule_forward(original, disabled).base is original


def test_saved_command_preserves_exact_prefix_and_roundtrips(tmp_path, world, project, plan):
    assert 240 <= plan.duration_s <= 360
    assert project.route.waypoints[0].dwell.value == 5.0
    event = command(175.123, 1.8)
    changed = append_speed_control(project, event)
    replay = plan_pedestrian(world, changed)
    for time in (*np.linspace(0, event.time.value, 55), event.time.value):
        assert replay.at(float(time)).model_dump_json() == plan.at(float(time)).model_dump_json()
    assert replay.duration_s < plan.duration_s
    assert tuple(e for e in replay.crossings if e.time_s <= event.time.value) == tuple(
        e for e in plan.crossings if e.time_s <= event.time.value
    )
    assert tuple(e for e in replay.device.gait.steps if e.time_s <= event.time.value) == tuple(
        e for e in plan.device.gait.steps if e.time_s <= event.time.value
    )
    saved = tmp_path / "controlled.yaml"
    save_project(changed, saved)
    loaded = plan_pedestrian(world, load_pedestrian_project(saved))
    for time in np.linspace(0, replay.duration_s, 25):
        assert replay.at(float(time)) == loaded.at(float(time))
    assert replay.device.gait.steps == loaded.device.gait.steps
    with pytest.raises(ConfigError):
        append_speed_control(changed, command(100.0, 1.0))


def test_controlled_derivatives_and_bounds(world, project):
    changed = append_speed_control(project, command(170.123, 1.8))
    changed = append_speed_control(changed, command(200.321, 0.5))
    plan = plan_pedestrian(world, changed)
    h = 1e-5
    for time in np.linspace(0.1, plan.duration_s - 0.1, 350):
        before, current, after = (plan.at(float(time + d)).device.body for d in (-h, 0, h))
        np.testing.assert_allclose(
            (np.array(after.position_enu_m) - before.position_enu_m) / (2 * h),
            current.velocity_enu_mps,
            atol=2e-6,
        )
        np.testing.assert_allclose(
            (np.array(after.velocity_enu_mps) - before.velocity_enu_mps) / (2 * h),
            current.acceleration_enu_mps2,
            atol=2e-5,
        )
        if current.step_phase is not None:
            speed = math.hypot(*current.velocity_enu_mps[:2])
            assert speed <= project.motion.maximum_speed.value + 1e-8
            if current.motion_phase == "cruising":
                assert speed >= project.motion.minimum_speed.value - 1e-8
            tangent = current.centerline_heading_rad
            ax, ay, az = current.acceleration_enu_mps2
            tangential = ax * math.cos(tangent) + ay * math.sin(tangent)
            lateral = -ax * math.sin(tangent) + ay * math.cos(tangent)
            assert (
                -project.motion.deceleration.value - 1e-7
                <= tangential
                <= project.motion.acceleration.value + 1e-7
            )
            assert abs(lateral) <= project.motion.lateral_acceleration.value + 1e-7
            assert abs(az) <= project.gait.vertical_acceleration_limit.value + 1e-7
            assert abs(current.centerline_yaw_rate_radps) <= project.motion.turn_rate.value + 1e-7
    assert all(e.time_s < plan.duration_s for e in plan.device.gait.steps)


def test_seeded_variation_is_replayable_and_disabled_by_default(world, project):
    assert project.controls.variation_fraction.value == 0
    controls = ControlConfig(
        **{**project.controls.model_dump(), "variation_fraction": scalar(0.04, "1")}
    )
    varied = project.model_copy(update={"controls": controls})
    one = plan_pedestrian(world, varied)
    two = plan_pedestrian(world, varied)
    assert one.device.gait.controls == two.device.gait.controls
    assert one.device.gait.controls and all(
        e.origin == "variation" for e in one.device.gait.controls
    )
    different = plan_pedestrian(world, varied.model_copy(update={"run_seed": varied.run_seed + 1}))
    assert one.device.gait.controls != different.device.gait.controls


def test_invalid_control_horizon_speed_and_time(world, project, plan):
    for event in (command(plan.duration_s + 1, 1.0), command(100.0, 3.0)):
        with pytest.raises(PlanningError):
            plan_pedestrian(world, append_speed_control(project, event))
    for time in (-1, math.inf, math.nan):
        with pytest.raises(PlanningError):
            plan.device.gait.at(time)


def test_stationary_control_keeps_dwell_duration(world):
    base = schedule_gait(straight_posture(world, length=0, dwell=5), default_gait())
    cfg = ControlConfig(**{**default_controls().model_dump(), "events": (command(2.0, 1.5),)})
    controlled = schedule_controls(
        base,
        cfg,
        nominal_speed=1.3,
        minimum_speed=0.5,
        maximum_speed=2.0,
        effective_minimum=0.5,
        effective_maximum=2.0,
        clock_acceleration_limit=0.2,
        seed=1,
    )
    assert controlled.duration_s == pytest.approx(base.duration_s)
    assert controlled.at(3).position_enu_m == base.at(3).position_enu_m
    assert len(controlled.controls) == 1


def test_integrated_export_preserves_saved_controls_and_replay(tmp_path, project):
    import pyarrow.parquet as pq
    from thesisim.io.trajectory import write_trajectory
    from thesisim.pedestrian.motion import MotionConfig

    motion = MotionConfig(**{**project.motion.model_dump(), "sample_rate": scalar(1, "Hz")})
    project = project.model_copy(update={"motion": motion})
    project = append_speed_control(project, command(100.0, 1.6))
    first = write_trajectory(project, output_root=tmp_path, run_id="first")
    second = write_trajectory(
        load_pedestrian_project(first / "project.thesisim.yaml"),
        output_root=tmp_path,
        run_id="replay",
    )
    for name in ("truth.parquet", "steps.parquet", "crossings.parquet", "controls.parquet"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    rows = pq.read_table(first / "controls.parquet").to_pylist()
    assert rows == [
        {"time_s": 100.0, "requested_speed_mps": 1.6, "effective_speed_mps": 1.6, "origin": "user"}
    ]


def test_control_and_forward_parameter_validation():
    from pydantic import ValidationError

    for updates in (
        {"variation_fraction": scalar(0.2, "1")},
        {"minimum_transition_duration": scalar(0, "s")},
        {"events": (command(2.0, 1.0), command(1.0, 1.0))},
    ):
        with pytest.raises(ValidationError):
            ControlConfig(**{**default_controls().model_dump(), **updates})
    with pytest.raises(ValidationError):
        ForwardConfig(**{**default_forward().model_dump(), "speed_fraction": scalar(1, "1")})
