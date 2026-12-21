"""Bounded step-frequency forward acceleration on certified straight cruise spans."""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from dataclasses import dataclass, replace
from importlib.resources import files
from typing import Self

import yaml
from pydantic import model_validator

from thesisim.core.config import ConfigModel
from thesisim.core.provenance import PhysicalParameter
from thesisim.pedestrian.gait import GaitPlan
from thesisim.pedestrian.posture import PosturePlan
from thesisim.truth.gait import GaitSample, StepEvent
from thesisim.world.materials import quantity

_FIRST = 192 / (25 * math.sqrt(5))


class ForwardConfig(ConfigModel):
    """Declared displacement, relative speed and added tangential acceleration limits."""

    enabled: bool = True
    displacement: PhysicalParameter
    speed_fraction: PhysicalParameter
    acceleration: PhysicalParameter

    @model_validator(mode="after")
    def valid_limits(self) -> Self:
        """Require SI bounds and a relative speed deviation strictly below one."""
        quantity(self.displacement, "m")
        fraction = quantity(self.speed_fraction, "1")
        if fraction >= 1:
            raise ValueError("Forward speed_fraction must lie in [0, 1)")
        quantity(self.acceleration, "m/s^2", positive=True)
        return self


def default_forward() -> ForwardConfig:
    """Load unverified engineering bounds for optional forward gait modulation."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("forward.yaml").read_text("utf-8"))
    return ForwardConfig.model_validate_json(json.dumps(raw))


@dataclass(frozen=True, slots=True)
class ForwardWindow:
    """One complete straight-cruise step and its effective clock displacement (seconds)."""

    start_s: float
    end_s: float
    amplitude_s: float


def scale_gait_sample(
    sample: GaitSample, time_s: float, rate: float, acceleration: float
) -> GaitSample:
    """Apply the exact chain rule for a monotone source clock, preserving physical frames."""
    if time_s == sample.time_s and rate == 1 and acceleration == 0:
        return sample
    return GaitSample(
        **{
            **sample.model_dump(),
            "time_s": time_s,
            "velocity_enu_mps": tuple(v * rate for v in sample.velocity_enu_mps),
            "acceleration_enu_mps2": tuple(
                a * rate * rate + v * acceleration
                for a, v in zip(sample.acceleration_enu_mps2, sample.velocity_enu_mps)
            ),
            "yaw_rate_radps": sample.yaw_rate_radps * rate,
            "centerline_yaw_rate_radps": sample.centerline_yaw_rate_radps * rate,
            "cadence_hz": sample.cadence_hz * rate,
        }
    )


@dataclass(frozen=True, slots=True)
class ForwardPlan:
    """Monotone within-step time warp; exactly the same path, step events and duration.

    Modulation is suppressed near acceleration/braking, curves, door slowdowns,
    dwells and chair transfers. Reductions in vertical/sway amplitude reserve
    their existing derivative ceilings for the increased instantaneous cadence.
    """

    base: GaitPlan
    windows: tuple[ForwardWindow, ...]
    _starts: tuple[float, ...]

    @property
    def duration_s(self) -> float:
        """Unchanged source duration."""
        return self.base.duration_s

    @property
    def posture(self) -> PosturePlan:
        """Original posture geometry and schedule."""
        return self.base.posture

    @property
    def steps(self) -> tuple[StepEvent, ...]:
        """Unchanged completions; the clock warp vanishes at every step boundary."""
        return self.base.steps

    def at(self, time_s: float) -> GaitSample:
        """Evaluate exact body position, velocity and acceleration under the source clock."""
        sample = self.base.at(time_s)  # Validate the time even when no window applies.
        index = bisect_right(self._starts, time_s) - 1
        if index < 0 or time_s >= self.windows[index].end_s:
            return sample
        window = self.windows[index]
        duration = window.end_s - window.start_s
        u = (time_s - window.start_s) / duration
        p = u * (1 - u)
        f, first, second = 64 * p**3, 192 * p**2 * (1 - 2 * u), 384 * p * (1 - 5 * p)
        source = min(window.end_s, time_s + window.amplitude_s * f)
        rate = 1 + window.amplitude_s * first / duration
        acceleration = window.amplitude_s * second / duration**2
        return scale_gait_sample(self.base.at(source), time_s, rate, acceleration)


def schedule_forward(gait: GaitPlan, config: ForwardConfig) -> ForwardPlan:
    """Certify complete cruise-step windows and reserve vertical/yaw derivative bounds.

    The source clock is tau=t+A*64*u^3*(1-u)^3. Its derivative is positive;
    endpoints and first two derivatives match the unchanged clock. Original
    path membership is therefore preserved continuously, not by sampling.
    """
    if not config.enabled or config.displacement.value == 0 or config.speed_fraction.value == 0:
        return ForwardPlan(gait, (), ())
    motion = gait.posture.motion.config
    speed = motion.nominal_speed.value
    epsilon = min(
        config.speed_fraction.value,
        motion.maximum_speed.value / speed - 1,
        1 - motion.minimum_speed.value / speed,
    )
    if epsilon <= 0:
        return ForwardPlan(gait, (), ())
    bound = min(config.acceleration.value, motion.acceleration.value, motion.deceleration.value)
    windows = []
    starts = {leg.leg_index: leg.start_s for leg in gait.legs}
    for step in gait.steps:
        start, end = starts[step.leg_index], step.time_s
        starts[step.leg_index] = end
        spans = [s for s in gait.posture.intervals if s.end_s > start and s.start_s < end]
        eligible = bool(spans)
        for span in spans:
            state = gait.posture.at((max(start, span.start_s) + min(end, span.end_s)) / 2)
            eligible &= (
                state.posture == "upright"
                and state.motion_phase == "cruising"
                and state.yaw_rate_radps == 0
                and math.isclose(math.hypot(*state.velocity_enu_mps[:2]), speed, abs_tol=1e-12)
            )
        if eligible:
            duration = end - start
            amplitude = min(
                config.displacement.value / speed,
                epsilon * duration / _FIRST,
                bound * duration * duration / (24 * speed),
            )
            if amplitude > 0:
                windows.append(ForwardWindow(start, end, amplitude))
    if not windows:
        return ForwardPlan(gait, (), ())
    max_speed = speed * (1 + epsilon)
    max_acceleration = max(motion.acceleration.value, motion.deceleration.value, bound)
    legs = []
    for leg in gait.legs:
        cadence = max_speed / leg.step_length_m
        vertical = min(
            leg.vertical_amplitude_m,
            gait.config.vertical_speed_limit.value / (_FIRST * cadence),
            gait.config.vertical_acceleration_limit.value
            / (24 * cadence**2 + _FIRST * max_acceleration / leg.step_length_m),
        )
        heading = min(
            leg.heading_amplitude_rad,
            gait.config.sway_rate_limit.value / ((_FIRST + math.tau) * cadence),
        )
        legs.append(replace(leg, vertical_amplitude_m=vertical, heading_amplitude_rad=heading))
    base = replace(gait, legs=tuple(legs))
    return ForwardPlan(base, tuple(windows), tuple(w.start_s for w in windows))
