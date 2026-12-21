"""Independent rotation, derivative, transition and device integration checks."""

import json
import math

import numpy as np
import pytest
from pydantic import ValidationError

from thesisim.cli import main
from thesisim.core.config import PresentationConfig, save_project
from thesisim.core.errors import ConfigError, PlanningError
from thesisim.pedestrian.device import (
    AttitudeConfig,
    CarryingPose,
    DeviceConfig,
    ModeChange,
    default_device,
    load_device_project,
    plan_device_motion,
    schedule_device,
)
from thesisim.pedestrian.gait import default_gait, schedule_gait
from thesisim.truth.device import DeviceSample
from thesisim.world.composition import compose_world

from test_gait import straight_posture
from test_geometry import scalar


@pytest.fixture(scope="module")
def world():
    return compose_world(load_device_project().world)


@pytest.fixture(scope="module")
def gait(world):
    return schedule_gait(straight_posture(world), default_gait())


def attitude(roll=0.0, pitch=0.0, yaw=0.0):
    return AttitudeConfig(
        roll=scalar(roll, "rad"), pitch=scalar(pitch, "rad"), yaw=scalar(yaw, "rad")
    )


def config(**changes):
    return DeviceConfig(**{**default_device().model_dump(), **changes})


def event(time=2.0, duration=2.0, mode="swinging_hand"):
    return ModeChange(time=scalar(time, "s"), duration=scalar(duration, "s"), mode=mode)


def rotation(rpy):
    """Independent axis-matrix product used as the rotation oracle."""
    r, p, y = rpy
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


@pytest.mark.parametrize(
    "mode", ["handheld_texting", "swinging_hand", "trouser_pocket", "phone_call"]
)
def test_modes_and_noncommuting_mounting(gait, mode):
    mounting = attitude(0.2, -0.3, 0.4)
    cfg = config(initial_mode=mode, mounting_misalignment=mounting)
    sample = schedule_device(gait, cfg).at(0.0)
    expected = rotation(cfg.pose(mode).attitude.rpy_rad) @ rotation(mounting.rpy_rad)
    np.testing.assert_allclose(sample.rotation_device_to_body, expected, atol=1e-15)
    np.testing.assert_allclose(
        sample.rotation_device_to_enu,
        rotation((0, 0, sample.body.heading_rad)) @ expected,
        atol=1e-15,
    )
    assert sample.carrying_mode == mode
    assert sample.transition_from is None and sample.transition_fraction == 1.0
    assert sample.body == gait.at(0.0)
    assert DeviceSample.model_validate_json(sample.model_dump_json()) == sample


@pytest.mark.parametrize("time", [0.7, 1.3, 2.01, 2.4, 3.125, 3.9, 4.2, 5.7, 6.3])
def test_angular_velocity_matches_rotation_derivative(gait, time):
    plan = schedule_device(
        gait, config(events=(event(),), mounting_misalignment=attitude(0.2, -0.3, 0.4))
    )
    h = 1e-6
    before, sample, after = (plan.at(time + d) for d in (-h, 0, h))
    r = np.array(sample.rotation_device_to_enu)
    derivative = (np.array(after.rotation_device_to_enu) - before.rotation_device_to_enu) / (2 * h)
    skew = r.T @ derivative
    np.testing.assert_allclose(
        sample.angular_velocity_device_radps, (skew[2, 1], skew[0, 2], skew[1, 0]), atol=2e-8
    )
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-14)
    assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(rotation(sample.attitude_enu_rpy_rad), r, atol=1e-14)
    assert sample.body == gait.at(time)


def test_transition_boundaries_and_adjacent_events(gait):
    plan = schedule_device(gait, config(events=(event(), event(4, 1, "phone_call"))))
    assert plan.at(1.9).carrying_mode == "handheld_texting"
    assert plan.at(2).transition_from == "handheld_texting"
    assert plan.at(2).transition_fraction == 0
    assert plan.at(3).transition_fraction == pytest.approx(0.5)
    assert plan.at(4).transition_from == "swinging_hand"
    assert plan.at(4).carrying_mode == "phone_call"
    assert plan.at(4).transition_fraction == 0
    assert plan.at(5).transition_from is None
    for t in (2, 4, 5):
        sample = plan.at(t)
        for nearby in (t - 1e-7, t + 1e-7):
            np.testing.assert_allclose(
                plan.at(nearby).rotation_device_to_enu, sample.rotation_device_to_enu, atol=1e-6
            )
            np.testing.assert_allclose(
                plan.at(nearby).angular_velocity_device_radps,
                sample.angular_velocity_device_radps,
                atol=1e-5,
            )


def test_short_angle_wrap_and_stationary_transition(world):
    poses = []
    for pose in default_device().poses:
        yaw = math.radians(170 if pose.mode == "handheld_texting" else -170)
        poses.append(
            CarryingPose(
                **{
                    **pose.model_dump(),
                    "attitude": attitude(yaw=yaw),
                    "roll_sway": scalar(0, "rad"),
                    "pitch_swing": scalar(0, "rad"),
                }
            )
        )
    stationary = schedule_gait(straight_posture(world, length=0, dwell=5), default_gait())
    plan = schedule_device(stationary, config(poses=tuple(poses), events=(event(0),)))
    np.testing.assert_allclose(
        plan.at(1).rotation_device_to_body, rotation((0, 0, math.pi)), atol=1e-14
    )
    expected_rate = math.radians(20) * 1.875 / 2
    assert plan.at(1).angular_velocity_device_radps == pytest.approx((0, 0, expected_rate))
    assert plan.at(2).angular_velocity_device_radps == (0, 0, 0)


@pytest.mark.parametrize("pitch", [-math.pi / 2, math.pi / 2])
def test_reported_euler_at_gimbal_lock_reconstructs_matrix(gait, pitch):
    poses = tuple(
        CarryingPose(**{**p.model_dump(), "attitude": attitude(0.3, pitch, 0.6)})
        for p in default_device().poses
    )
    sample = schedule_device(gait, config(poses=poses)).at(0)
    np.testing.assert_allclose(
        rotation(sample.attitude_enu_rpy_rad), sample.rotation_device_to_enu, atol=1e-14
    )


@pytest.mark.parametrize(
    "events",
    [
        (event(mode="handheld_texting"),),
        (event(), event(3, 1, "phone_call")),
        (event(4, 1), event(2, 1, "phone_call")),
        (event(), event(5)),
    ],
)
def test_invalid_timeline_rejected(events):
    with pytest.raises(ValidationError):
        config(events=events)


@pytest.mark.parametrize(
    "start,duration", [(-1, 1), (0, 0), (0, -1), (1e20, 1), (0, 1e-310), (1e308, 1e308)]
)
def test_invalid_transition_times(start, duration):
    with pytest.raises(ValidationError):
        event(start, duration)


def test_units_angles_modes_and_horizon_rejected(gait):
    with pytest.raises(ValidationError):
        attitude(pitch=4)
    with pytest.raises(ValidationError):
        AttitudeConfig(roll=scalar(1, "deg"), pitch=scalar(0, "rad"), yaw=scalar(0, "rad"))
    for value in (-0.1, 4):
        with pytest.raises(ValidationError):
            CarryingPose(
                **{**default_device().poses[0].model_dump(), "roll_sway": scalar(value, "rad")}
            )
    for poses in (default_device().poses[:3], (default_device().poses[0],) * 4):
        with pytest.raises(ValidationError):
            config(poses=poses)
    with pytest.raises(PlanningError, match="duration"):
        schedule_device(gait, config(events=(event(gait.duration_s, 1),)))
    # Ending exactly at the horizon is admissible and completes the transition.
    plan = schedule_device(gait, config(events=(event(gait.duration_s - 1, 1),)))
    assert plan.at(gait.duration_s).transition_from is None
    for time in (-0.1, gait.duration_s + 1, math.inf, math.nan):
        with pytest.raises(PlanningError):
            plan.at(time)


def test_sample_grid_and_rate_independent_events(world, gait):
    cfg = config(events=(event(0.123, 0.37),))
    plan = schedule_device(gait, cfg)
    coarse_gait = schedule_gait(straight_posture(world, rate=2), default_gait())
    coarse = schedule_device(coarse_gait, cfg)
    samples = list(coarse.samples())
    assert [s.body.time_s for s in samples] == [i / 2 for i in range(15)]
    for sample in samples:
        assert sample == plan.at(sample.body.time_s)
    assert coarse.at(0.123).transition_fraction == 0
    assert coarse.at(0.493).transition_from is None
    assert plan.at(2).model_dump_json() == plan.at(2).model_dump_json()


def test_project_roundtrip_cli_and_presentation_independence(tmp_path, capsys, world):
    project = load_device_project()
    path = tmp_path / "device.yaml"
    save_project(project, path)
    assert load_device_project(path) == project
    changed = project.model_copy(update={"presentation": PresentationConfig(playback_rate=2.0)})
    assert changed.computation_hash() == project.computation_hash()
    plan = plan_device_motion(world, project)
    # Probe the entire default tour, including its stationary body turns.
    for time in np.linspace(0, plan.duration_s, 75):
        sample = plan.at(float(time))
        assert sample.body == plan.gait.at(float(time))
        if sample.body.step_phase is None:
            expected = np.array(sample.rotation_device_to_enu).T @ [
                0,
                0,
                sample.body.yaw_rate_radps,
            ]
            np.testing.assert_allclose(sample.angular_velocity_device_radps, expected, atol=1e-14)
    assert main(["route", "device", str(path)]) == 0
    assert "SYNTHETIC device orientation (E0" in capsys.readouterr().out
    assert main(["route", "device-schema"]) == 0
    assert "device" in json.loads(capsys.readouterr().out)["properties"]
    assert main(["route", "device", str(tmp_path / "missing.yaml")]) == 2
    assert "thesisim:" in capsys.readouterr().err
    with pytest.raises(ConfigError):
        load_device_project(tmp_path / "missing.yaml")


def test_default_presets_are_unverified_declared_assumptions():
    def inspect(value):
        if isinstance(value, dict):
            if "provenance" in value:
                assert value["provenance"]["kind"] == "declared_assumption"
                assert value["provenance"]["verified"] is False
            for child in value.values():
                inspect(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                inspect(child)

    inspect(default_device().model_dump())
