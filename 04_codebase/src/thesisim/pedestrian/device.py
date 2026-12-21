"""Declared carrying orientations, mounting rotations and smooth timed mode changes."""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Self, cast

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import Field, model_validator

from thesisim.core.config import ConfigModel, load_config
from thesisim.core.errors import PlanningError
from thesisim.core.provenance import PhysicalParameter
from thesisim.pedestrian.gait import GaitProject, GaitSchedule, load_gait_project, plan_gait_motion
from thesisim.truth.device import CarryingMode, DeviceSample, Matrix3, Vector3
from thesisim.truth.gait import GaitSample
from thesisim.world.composition import World
from thesisim.world.materials import quantity

_MODES = frozenset(("handheld_texting", "swinging_hand", "trouser_pocket", "phone_call"))


class AttitudeConfig(ConfigModel):
    """Provenance-bearing roll/pitch/yaw in radians, each within [-pi, pi]."""

    roll: PhysicalParameter
    pitch: PhysicalParameter
    yaw: PhysicalParameter

    @model_validator(mode="after")
    def valid_angles(self) -> Self:
        """Check signed radians without assuming an Euler representation is unique."""
        for angle in (self.roll, self.pitch, self.yaw):
            if angle.unit != "rad" or abs(angle.value) > math.pi:
                raise ValueError("Attitude angles must use rad in [-pi, pi]")
        return self

    @property
    def rpy_rad(self) -> Vector3:
        """Return the roll, pitch, yaw triple for Rz(yaw) Ry(pitch) Rx(roll)."""
        return self.roll.value, self.pitch.value, self.yaw.value


class CarryingPose(ConfigModel):
    """One declared device-to-body base attitude and step-driven angular amplitudes."""

    mode: CarryingMode
    attitude: AttitudeConfig
    roll_sway: PhysicalParameter
    pitch_swing: PhysicalParameter

    @model_validator(mode="after")
    def valid_amplitudes(self) -> Self:
        """Require nonnegative radians no larger than pi; no calibration is implied."""
        for amplitude in (self.roll_sway, self.pitch_swing):
            if quantity(amplitude, "rad") > math.pi:
                raise ValueError("Carrying amplitudes must be in [0, pi] radians")
        return self


class ModeChange(ConfigModel):
    """Absolute start time and positive transition duration in simulation seconds."""

    time: PhysicalParameter
    duration: PhysicalParameter
    mode: CarryingMode

    @model_validator(mode="after")
    def valid_time(self) -> Self:
        """Reject nonrepresentable end times or transition rates."""
        start = quantity(self.time, "s")
        duration = quantity(self.duration, "s", positive=True)
        end = start + duration
        if not math.isfinite(end) or end <= start or not math.isfinite(12 * math.pi / duration):
            raise ValueError("Mode transition time/rate is not representable; rescale duration")
        return self


class DeviceConfig(ConfigModel):
    """All four carrying poses, fixed mounting rotation and ordered mode changes."""

    initial_mode: CarryingMode = "handheld_texting"
    mounting_misalignment: AttitudeConfig
    poses: tuple[CarryingPose, ...]
    events: tuple[ModeChange, ...] = Field(default=(), max_length=10000)

    @model_validator(mode="after")
    def valid_timeline(self) -> Self:
        """Require each mode once; reject overlaps, disorder and redundant mode events."""
        if len(self.poses) != 4 or {p.mode for p in self.poses} != _MODES:
            raise ValueError("Provide each of the four carrying modes exactly once")
        previous_end = 0.0
        previous_mode = self.initial_mode
        for event in self.events:
            if event.time.value < previous_end:
                raise ValueError("Mode events must be ordered and nonoverlapping")
            if event.mode == previous_mode:
                raise ValueError("Mode event must change the previous carrying mode")
            previous_end = event.time.value + event.duration.value
            previous_mode = event.mode
        return self

    def pose(self, mode: CarryingMode) -> CarryingPose:
        """Return the validated pose for the named carrying mode."""
        return next(p for p in self.poses if p.mode == mode)


class DeviceProject(GaitProject):
    """Opt-in carrying-orientation project; phone translation/sensor synthesis pending."""

    device: DeviceConfig


def default_device() -> DeviceConfig:
    """Load four declared, unverified carrying presets and identity mounting."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("device.yaml").read_text("utf-8"))
    return DeviceConfig.model_validate_json(json.dumps(raw))


def load_device_project(path: Path | None = None) -> DeviceProject:
    """Load explicit YAML or add default handheld texting to the seated gait tour."""
    if path is not None:
        return load_config(path, DeviceProject)
    return DeviceProject(**load_gait_project().model_dump(), device=default_device())


def _rotation(rpy: Vector3) -> NDArray[np.float64]:
    roll, pitch, yaw = rpy
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy = math.sin(yaw), math.cos(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _matrix_tuple(matrix: NDArray[np.float64]) -> Matrix3:
    return cast(Matrix3, tuple(tuple(float(v) for v in row) for row in matrix))


def _euler(matrix: NDArray[np.float64]) -> Vector3:
    cosine = math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
    pitch = math.atan2(-float(matrix[2, 0]), cosine)
    if cosine <= 1e-12:
        return 0.0, pitch, math.atan2(-float(matrix[0, 1]), float(matrix[1, 1]))
    return (
        math.atan2(float(matrix[2, 1]), float(matrix[2, 2])),
        pitch,
        math.atan2(float(matrix[1, 0]), float(matrix[0, 0])),
    )


def _swing(body: GaitSample) -> tuple[float, float]:
    if body.step_phase is None:
        return 0.0, 0.0
    u = body.step_phase
    p = u * (1 - u)
    f = 64 * p**3
    first = 192 * p**2 * (1 - 2 * u)
    sine, cosine = math.sin(math.tau * u), math.cos(math.tau * u)
    return f * sine, (first * sine + math.tau * f * cosine) * body.cadence_hz


@dataclass(frozen=True, slots=True)
class DevicePlan:
    """Immutable orientation schedule composed over the original certified gait."""

    gait: GaitSchedule
    config: DeviceConfig
    _starts: tuple[float, ...]

    @property
    def duration_s(self) -> float:
        """Original gait horizon in seconds, with no retiming."""
        return self.gait.duration_s

    def at(self, time_s: float) -> DeviceSample:
        """Evaluate orientation and analytic device-frame angular velocity in SI units."""
        body = self.gait.at(time_s)
        index = bisect_right(self._starts, time_s) - 1
        mode = self.config.initial_mode
        source_mode: CarryingMode | None = None
        weight, weight_rate = 1.0, 0.0
        if index >= 0:
            event = self.config.events[index]
            mode = event.mode
            if time_s < event.time.value + event.duration.value:
                source_mode = (
                    self.config.initial_mode if index == 0 else self.config.events[index - 1].mode
                )
                u = (time_s - event.time.value) / event.duration.value
                v = min(u, 1 - u)
                weight = v**3 * (10 + v * (-15 + 6 * v))
                if u > 0.5:
                    weight = 1 - weight
                weight_rate = 30 * u**2 * (1 - u) ** 2 / event.duration.value
        target = self.config.pose(mode)
        source = target if source_mode is None else self.config.pose(source_mode)
        base: list[float] = []
        rates: list[float] = []
        for a, b in zip(source.attitude.rpy_rad, target.attitude.rpy_rad):
            delta = math.atan2(math.sin(b - a), math.cos(b - a))
            base.append(a + weight * delta)
            rates.append(weight_rate * delta)
        swing, swing_rate = _swing(body)
        for axis, a, b in (
            (0, source.roll_sway.value, target.roll_sway.value),
            (1, source.pitch_swing.value, target.pitch_swing.value),
        ):
            amplitude = a + weight * (b - a)
            base[axis] += amplitude * swing
            rates[axis] += weight_rate * (b - a) * swing + amplitude * swing_rate
        roll, pitch, yaw = base
        rd, pd, yd = rates
        yd += body.yaw_rate_radps
        if not all(math.isfinite(v) for v in (*base, rd, pd, yd)):
            raise PlanningError("Device angular state is not representable; rescale parameters")
        mount = _rotation(self.config.mounting_misalignment.rpy_rad)
        relative = _rotation((roll, pitch, yaw)) @ mount
        rotation = _rotation((0.0, 0.0, body.heading_rad)) @ relative
        omega = np.array(
            [
                rd - yd * math.sin(pitch),
                pd * math.cos(roll) + yd * math.sin(roll) * math.cos(pitch),
                -pd * math.sin(roll) + yd * math.cos(roll) * math.cos(pitch),
            ]
        )
        device_omega = mount.T @ omega
        if not np.all(np.isfinite(device_omega)):
            raise PlanningError("Device angular velocity overflows; rescale parameters")
        return DeviceSample(
            body=body,
            carrying_mode=mode,
            transition_from=source_mode,
            transition_fraction=weight,
            rotation_device_to_body=_matrix_tuple(relative),
            rotation_device_to_enu=_matrix_tuple(rotation),
            attitude_enu_rpy_rad=_euler(rotation),
            angular_velocity_device_radps=cast(Vector3, tuple(float(v) for v in device_omega)),
        )

    def samples(self) -> Iterator[DeviceSample]:
        """Stream the gait sample grid; mode events retain their exact absolute times."""
        rate = self.gait.posture.motion.config.sample_rate.value
        ticks = self.duration_s * rate
        if not math.isfinite(ticks):
            raise PlanningError("duration * sample_rate overflows; reduce duration or rate")
        for index in range(math.floor(ticks) + 1):
            time_s = index / rate
            if time_s <= self.duration_s:
                yield self.at(time_s)


def schedule_device(gait: GaitSchedule, config: DeviceConfig) -> DevicePlan:
    """Validate event horizons and compose device orientation without changing gait."""
    if any(event.time.value + event.duration.value > gait.duration_s for event in config.events):
        raise PlanningError("Mode transition extends beyond the gait duration")
    return DevicePlan(gait, config, tuple(event.time.value for event in config.events))


def plan_device_motion(world: World, project: DeviceProject) -> DevicePlan:
    """Plan the original world/gait and compose declared carrying orientations."""
    prepared = GaitProject(**project.model_dump(exclude={"device"}))
    return schedule_device(plan_gait_motion(world, prepared), project.device)
