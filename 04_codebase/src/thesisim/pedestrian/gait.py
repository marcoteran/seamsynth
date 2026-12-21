"""Distance-based idealized steps and bounded vertical/body-yaw gait signals.

This E0 model preserves certified planar kinematics exactly. Physical defaults
are unverified assumptions; no calibrated biomechanics or sensor fidelity is
claimed. Forward gait modulation and device dynamics remain separate work.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Protocol, Self

import yaml
from pydantic import Field, model_validator

from thesisim.core.config import ConfigModel, load_config
from thesisim.core.errors import PlanningError
from thesisim.core.provenance import PhysicalParameter
from thesisim.pedestrian.posture import (
    PosturePlan,
    PostureProject,
    load_posture_project,
    plan_posture_motion,
)
from thesisim.truth.gait import GaitSample, StepEvent
from thesisim.world.composition import World
from thesisim.world.materials import quantity

_MOVING = frozenset(("accelerating", "cruising", "braking"))
_FIRST_BOUND = 192 / (25 * math.sqrt(5))
_SECOND_BOUND = 24.0


class GaitConfig(ConfigModel):
    """Provenance-bearing SI limits; amplitudes are upper bounds, not target peaks."""

    body_height: PhysicalParameter
    step_length_ratio: PhysicalParameter
    vertical_amplitude: PhysicalParameter
    vertical_speed_limit: PhysicalParameter
    vertical_acceleration_limit: PhysicalParameter
    heading_amplitude: PhysicalParameter
    sway_rate_limit: PhysicalParameter
    max_step_events: int = Field(default=100000, ge=1, le=1000000)

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Reject incompatible units, nonphysical signs and unrepresentable step lengths."""
        quantity(self.body_height, "m", positive=True)
        ratio = quantity(self.step_length_ratio, "1", positive=True)
        if ratio > 1:
            raise ValueError("step_length_ratio must be in (0, 1]")
        quantity(self.vertical_amplitude, "m")
        quantity(self.vertical_speed_limit, "m/s", positive=True)
        quantity(self.vertical_acceleration_limit, "m/s^2", positive=True)
        heading = quantity(self.heading_amplitude, "rad")
        if heading > math.pi:
            raise ValueError("heading_amplitude must be in [0, pi] radians")
        quantity(self.sway_rate_limit, "rad/s", positive=True)
        if not math.isfinite(self.nominal_step_length_m) or self.nominal_step_length_m <= 0:
            raise ValueError("Nominal step length must be finite and positive; rescale parameters")
        return self

    @property
    def nominal_step_length_m(self) -> float:
        """Declared stature times ratio in meters, before fitting whole steps to each leg."""
        return self.body_height.value * self.step_length_ratio.value


class GaitProject(PostureProject):
    """Opt-in schema-1 gait/posture project; no phone, sensor or full truth export."""

    gait: GaitConfig


class GaitSchedule(Protocol):
    """Read-only composition interface for gait, modulation and replay layers."""

    @property
    def duration_s(self) -> float:
        """Duration in simulation seconds."""
        ...

    @property
    def posture(self) -> PosturePlan:
        """Original certified geometry and posture metadata."""
        ...

    @property
    def steps(self) -> tuple[StepEvent, ...]:
        """Timestamped step completions in the schedule's clock."""
        ...

    def at(self, time_s: float) -> GaitSample:
        """Evaluate a finite time on the schedule."""
        ...


def default_gait() -> GaitConfig:
    """Load declared, unverified physical assumptions from presets/gait.yaml."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("gait.yaml").read_text("utf-8"))
    return GaitConfig.model_validate_json(json.dumps(raw))


def load_gait_project(path: Path | None = None) -> GaitProject:
    """Load explicit YAML or extend the default chair-supported tour without mutation."""
    if path is not None:
        return load_config(path, GaitProject)
    return GaitProject(**load_posture_project().model_dump(), gait=default_gait())


@dataclass(frozen=True, slots=True)
class GaitLeg:
    """Positive POI leg and its effective step/lift/sway parameters (m, s, rad).

    leg_index retains the original route index, including intervening zero legs.
    step_count equal steps span [start_distance_m, end_distance_m]. Amplitudes
    are conservative effective ceilings after applying derivative bounds.
    """

    leg_index: int
    start_distance_m: float
    end_distance_m: float
    start_s: float
    end_s: float
    step_count: int
    step_length_m: float
    vertical_amplitude_m: float
    heading_amplitude_rad: float


@dataclass(frozen=True, slots=True)
class _Travel:
    start_s: float
    end_s: float
    start_m: float
    end_m: float


def _wave(u: float) -> tuple[float, float, float, float, float]:
    # f, df/du, d2f/du2, h, dh/du; factored expressions avoid endpoint cancellation.
    product = u * (1 - u)
    f = 64 * product**3
    first = 192 * product**2 * (1 - 2 * u)
    second = 384 * product * (1 - 5 * product)
    sine, cosine = math.sin(math.tau * u), math.cos(math.tau * u)
    return f, first, second, f * sine, first * sine + math.tau * f * cosine


@dataclass(frozen=True, slots=True)
class GaitPlan:
    """Immutable synthetic gait composition; construct with schedule_gait.

    Steps are immutable events independent of the sample grid. Position remains
    in the posture plan's original planar collision domain, including named chair
    support. Height changes only while walking; no lateral or forward modulation.
    """

    posture: PosturePlan
    config: GaitConfig
    legs: tuple[GaitLeg, ...]
    steps: tuple[StepEvent, ...]
    _time_ends: tuple[float, ...]

    @property
    def duration_s(self) -> float:
        """Unchanged posture duration in absolute simulation seconds."""
        return self.posture.duration_s

    def at(self, time_s: float) -> GaitSample:
        """Evaluate analytic ENU state at finite seconds in [0, duration_s].

        Added vertical velocity/acceleration are exact chain-rule derivatives.
        Added yaw rate is bounded separately from the unchanged centerline rate.
        Outside moving phases, return original posture kinematics and no gait.
        """
        base = self.posture.at(time_s)
        original = {
            **base.model_dump(),
            "centerline_heading_rad": base.heading_rad,
            "centerline_yaw_rate_radps": base.yaw_rate_radps,
        }
        if base.posture != "upright" or base.motion_phase not in _MOVING:
            return GaitSample(**original)
        index = bisect_right(self._time_ends, time_s)
        if index == len(self.legs):
            # The shifted source clock can round onto a moving boundary state.
            return GaitSample(**original)
        leg = self.legs[index]
        distance = min(
            leg.end_distance_m - leg.start_distance_m,
            max(0.0, base.route_distance_m - leg.start_distance_m),
        )
        cycles = distance / leg.step_length_m
        u = cycles - math.floor(cycles)
        f, first, second, sway, sway_first = _wave(u)
        vx, vy, _ = base.velocity_enu_mps
        ax, ay, _ = base.acceleration_enu_mps2
        speed = math.hypot(vx, vy)
        tangential = ax * math.cos(base.heading_rad) + ay * math.sin(base.heading_rad)
        cadence = speed / leg.step_length_m
        cadence_rate = tangential / leg.step_length_m
        amplitude = leg.vertical_amplitude_m
        z = amplitude * f
        vz = amplitude * first * cadence
        az = amplitude * (second * cadence * cadence + first * cadence_rate)
        yaw = leg.heading_amplitude_rad * sway
        yaw_rate = leg.heading_amplitude_rad * sway_first * cadence
        heading = base.heading_rad + yaw
        return GaitSample(
            **{
                **original,
                "position_enu_m": (*base.position_enu_m[:2], base.position_enu_m[2] + z),
                "velocity_enu_mps": (vx, vy, vz),
                "acceleration_enu_mps2": (ax, ay, az),
                "heading_rad": base.heading_rad
                if yaw == 0.0
                else math.atan2(math.sin(heading), math.cos(heading)),
                "yaw_rate_radps": base.yaw_rate_radps + yaw_rate,
            },
            leg_index=leg.leg_index,
            step_phase=u,
            step_length_m=leg.step_length_m,
            cadence_hz=cadence,
            vertical_offset_m=z,
            heading_sway_rad=yaw,
        )

    def samples(self) -> Iterator[GaitSample]:
        """Stream regular index/rate samples, separately from exact step events."""
        rate = self.posture.motion.config.sample_rate.value
        ticks = self.duration_s * rate
        if not math.isfinite(ticks):
            raise PlanningError("duration * sample_rate overflows; reduce duration or rate")
        for index in range(math.floor(ticks) + 1):
            time_s = index / rate
            if time_s <= self.duration_s:
                yield self.at(time_s)


def _event_time(posture: PosturePlan, span: _Travel, target: float) -> float:
    if target <= span.start_m:
        return span.start_s
    if target >= span.end_m:
        return span.end_s
    low, high = span.start_s, span.end_s
    # Bracketed inversion stops at floating-point resolution, never at sample ticks.
    for _ in range(80):
        mid = low + (high - low) / 2
        if mid == low or mid == high:
            break
        if posture.at(mid).route_distance_m < target:
            low = mid
        else:
            high = mid
    if abs(posture.at(high).route_distance_m - target) > max(1e-10, 16 * math.ulp(target)):
        raise PlanningError("Step event time cannot resolve its arclength; rescale the route")
    return high


def schedule_gait(posture: PosturePlan, config: GaitConfig) -> GaitPlan:
    """Compose steps, vertical lift and yaw sway on a certified posture plan.

    Equal steps fill each positive POI leg. The last step completes exactly at
    arrival; stationary/zero-length legs create no events. Configured amplitudes
    are reduced as needed to enforce derivative limits using motion ceilings.
    max_step_events is a resource guard; invalid/extreme resolutions fail closed.
    No input is mutated and no output file or sensor measurement is written.
    """
    bounds: list[tuple[int, float, float]] = []
    distance = 0.0
    for index, leg in enumerate(posture.motion.path.legs):
        start = distance
        for piece in leg.pieces:
            distance += piece.length_m
        if leg.pieces:
            if not math.isfinite(distance) or distance <= start:
                raise PlanningError("Gait leg arclength is not representable; rescale the route")
            bounds.append((index, start, distance))
    ends = tuple(b[2] for b in bounds)
    travels: list[list[_Travel]] = [[] for _ in bounds]
    for item in posture.intervals:
        if item.posture != "upright":
            continue
        mid = posture.at(item.start_s + (item.end_s - item.start_s) / 2)
        if mid.motion_phase not in _MOVING:
            continue
        index = bisect_right(ends, mid.route_distance_m)
        if index == len(bounds):
            raise PlanningError("Walking interval cannot resolve a gait leg; rescale the route")
        start_m = posture.at(item.start_s).route_distance_m
        end_m = posture.at(item.end_s).route_distance_m
        if end_m <= start_m:
            raise PlanningError("Walking interval has no representable gait distance")
        travels[index].append(_Travel(item.start_s, item.end_s, start_m, end_m))

    legs: list[GaitLeg] = []
    events: list[StepEvent] = []
    motion = posture.motion.config
    max_speed = motion.nominal_speed.value
    max_acceleration = max(motion.acceleration.value, motion.deceleration.value)
    for (index, start, end), spans in zip(bounds, travels):
        if not spans:
            raise PlanningError(f"Gait leg {index} has no moving interval")
        ratio = (end - start) / config.nominal_step_length_m
        if not math.isfinite(ratio) or ratio > config.max_step_events - len(events):
            raise PlanningError("Gait exceeds max_step_events; increase step length or the limit")
        count = max(1, math.ceil(ratio))
        step_length = (end - start) / count
        rate = max_speed / step_length
        speed_factor = _FIRST_BOUND * rate
        acceleration_factor = (
            _SECOND_BOUND * rate * rate + _FIRST_BOUND * max_acceleration / step_length
        )
        sway_factor = (_FIRST_BOUND + math.tau) * rate
        if not all(
            math.isfinite(v) and v > 0 for v in (speed_factor, acceleration_factor, sway_factor)
        ):
            raise PlanningError("Gait derivative limits are not representable; rescale parameters")
        vertical = min(
            config.vertical_amplitude.value,
            config.vertical_speed_limit.value / speed_factor,
            config.vertical_acceleration_limit.value / acceleration_factor,
        )
        heading = min(config.heading_amplitude.value, config.sway_rate_limit.value / sway_factor)
        legs.append(
            GaitLeg(
                index,
                start,
                end,
                spans[0].start_s,
                spans[-1].end_s,
                count,
                step_length,
                vertical,
                heading,
            )
        )
        span_ends = tuple(s.end_m for s in spans)
        for number in range(1, count + 1):
            target = end if number == count else start + (end - start) * (number / count)
            span_index = min(bisect_left(span_ends, target), len(spans) - 1)
            time_s = (
                spans[-1].end_s
                if number == count
                else _event_time(posture, spans[span_index], target)
            )
            if time_s <= (events[-1].time_s if events else 0.0):
                raise PlanningError("Step event times are not distinct; rescale parameters")
            state = posture.at(time_s)
            events.append(
                StepEvent(
                    index=len(events) + 1,
                    leg_index=index,
                    time_s=time_s,
                    route_distance_m=target,
                    step_length_m=step_length,
                    position_enu_m=state.position_enu_m[:2],
                )
            )
    return GaitPlan(posture, config, tuple(legs), tuple(events), tuple(leg.end_s for leg in legs))


def plan_gait_motion(world: World, project: GaitProject) -> GaitPlan:
    """Plan certified door/posture motion, then add the declared gait assumptions."""
    prepared = PostureProject(**project.model_dump(exclude={"gait"}))
    return schedule_gait(plan_posture_motion(world, prepared), project.gait)
