"""Saved speed commands with analytic clock ramps and deterministic prefix replay."""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from dataclasses import dataclass
from importlib.resources import files
from typing import Literal, Self

import yaml
from pydantic import Field, model_validator

from thesisim.core.config import ConfigModel
from thesisim.core.errors import PlanningError
from thesisim.core.provenance import PhysicalParameter
from thesisim.core.rng import RandomStreams
from thesisim.pedestrian.forward import scale_gait_sample
from thesisim.pedestrian.gait import GaitSchedule
from thesisim.pedestrian.posture import PosturePlan
from thesisim.truth.gait import GaitSample, StepEvent
from thesisim.world.materials import quantity


class ControlEvent(ConfigModel):
    """Saved absolute-time nominal walking-speed command with SI provenance."""

    time: PhysicalParameter
    speed: PhysicalParameter
    kind: Literal["set_speed"] = "set_speed"

    @model_validator(mode="after")
    def valid_event(self) -> Self:
        """Require nonnegative seconds and positive meters/second."""
        quantity(self.time, "s")
        quantity(self.speed, "m/s", positive=True)
        return self


class ControlConfig(ConfigModel):
    """Ordered speed commands and optional seeded bounded nominal-speed variation."""

    minimum_transition_duration: PhysicalParameter
    variation_fraction: PhysicalParameter
    variation_interval: PhysicalParameter
    events: tuple[ControlEvent, ...] = Field(default=(), max_length=10000)

    @model_validator(mode="after")
    def valid_timeline(self) -> Self:
        """Reject duplicate/disordered times and incompatible physical units."""
        quantity(self.minimum_transition_duration, "s", positive=True)
        if quantity(self.variation_fraction, "1") > 0.1:
            raise ValueError("variation_fraction must lie in [0, 0.1]")
        quantity(self.variation_interval, "s", positive=True)
        if any(b.time.value <= a.time.value for a, b in zip(self.events, self.events[1:])):
            raise ValueError("Speed control times must be strictly increasing")
        return self


def default_controls() -> ControlConfig:
    """Load unverified ramp assumptions; random variation defaults to disabled."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("controls.yaml").read_text("utf-8"))
    return ControlConfig.model_validate_json(json.dumps(raw))


@dataclass(frozen=True, slots=True)
class AppliedControl:
    """Requested/effective nominal speeds, including explicitly labeled generated variation."""

    time_s: float
    requested_speed_mps: float
    effective_speed_mps: float
    origin: Literal["user", "variation"]


@dataclass(frozen=True, slots=True)
class _ClockSpan:
    start_s: float
    end_s: float
    source_start_s: float
    source_end_s: float
    rate_start: float
    rate_target: float
    ramp_duration_s: float

    def clock(self, time_s: float) -> tuple[float, float, float]:
        elapsed = max(0.0, time_s - self.start_s)
        d = self.ramp_duration_s
        if d == 0 or elapsed >= d:
            advance = (self.rate_start + self.rate_target) * d / 2 + self.rate_target * (
                elapsed - d
            )
            rate, acceleration = self.rate_target, 0.0
        else:
            u = elapsed / d
            q = u**3 * (10 + u * (-15 + 6 * u))
            integral = u**4 * (2.5 + u * (-3 + u))
            delta = self.rate_target - self.rate_start
            advance = self.rate_start * elapsed + delta * d * integral
            rate = self.rate_start + delta * q
            acceleration = delta * 30 * u**2 * (1 - u) ** 2 / d
        return self.source_start_s + advance, rate, acceleration


@dataclass(frozen=True, slots=True)
class ControlledPlan:
    """Monotone analytic replay clock; stationary posture/dwell durations remain unchanged."""

    base: GaitSchedule
    spans: tuple[_ClockSpan, ...]
    controls: tuple[AppliedControl, ...]
    steps: tuple[StepEvent, ...]
    _ends: tuple[float, ...]

    @property
    def duration_s(self) -> float:
        """Actual controlled horizon, including unchanged stationary dwell durations."""
        return self._ends[-1] if self._ends else 0.0

    @property
    def posture(self) -> PosturePlan:
        """Original geometry; interval times remain in the source clock."""
        return self.base.posture

    def output_time(self, source_time_s: float) -> float:
        """Invert a source instant locally, independently of later command/horizon changes."""
        if not math.isfinite(source_time_s) or not 0 <= source_time_s <= self.base.duration_s:
            raise PlanningError("Source time outside the replay horizon")
        if not self.spans:
            return 0.0
        ends = tuple(span.source_end_s for span in self.spans)
        span = self.spans[min(bisect_left(ends, source_time_s), len(self.spans) - 1)]
        return (
            span.start_s
            if source_time_s <= span.source_start_s
            else min(span.end_s, _end_time(span, source_time_s))
        )

    def at(self, time_s: float) -> GaitSample:
        """Evaluate replay with an identical prefix through each command's exact timestamp."""
        if not math.isfinite(time_s) or not 0 <= time_s <= self.duration_s:
            raise PlanningError(f"Control time must be in [0, {self.duration_s}]")
        if not self.spans:
            return self.base.at(0)
        index = min(bisect_left(self._ends, time_s), len(self.spans) - 1)
        span = self.spans[index]
        source, rate, acceleration = span.clock(time_s)
        source = min(span.source_end_s, max(span.source_start_s, source))
        sample = scale_gait_sample(self.base.at(source), time_s, rate, acceleration)
        if sample.step_phase is not None:
            ax, ay, _ = sample.acceleration_enu_mps2
            tangential = ax * math.cos(sample.centerline_heading_rad) + ay * math.sin(
                sample.centerline_heading_rad
            )
            phase = (
                "accelerating"
                if tangential > 1e-10
                else ("braking" if tangential < -1e-10 else "cruising")
            )
            sample = sample.model_copy(update={"motion_phase": phase})
        return sample


def _end_time(span: _ClockSpan, source_end: float) -> float:
    low = span.start_s
    high = (
        low
        + (source_end - span.source_start_s) / min(span.rate_start, span.rate_target)
        + span.ramp_duration_s
    )
    if not math.isfinite(high) or high <= low:
        raise PlanningError("Control duration is not representable; rescale parameters")
    for _ in range(85):
        middle = low + (high - low) / 2
        if middle == low or middle == high:
            break
        if span.clock(middle)[0] < source_end:
            low = middle
        else:
            high = middle
    return high


def schedule_controls(
    base: GaitSchedule,
    config: ControlConfig,
    *,
    nominal_speed: float,
    minimum_speed: float,
    maximum_speed: float,
    effective_minimum: float,
    effective_maximum: float,
    clock_acceleration_limit: float,
    seed: int,
) -> ControlledPlan:
    """Schedule saved commands on a source plan with pre-reserved derivative headroom.

    Source construction is handled by pedestrian.project. The fixed source plan
    is independent of future events, so appending a command cannot alter its
    prefix. Ramps are quintic in clock rate; their derivative obeys the supplied
    limit. Commands during stationary intervals update the next walking target.
    """
    if (
        not all(
            math.isfinite(v) and v > 0
            for v in (
                nominal_speed,
                minimum_speed,
                maximum_speed,
                effective_minimum,
                effective_maximum,
                clock_acceleration_limit,
            )
        )
        or not minimum_speed <= effective_minimum <= effective_maximum <= maximum_speed
    ):
        raise PlanningError("Incompatible control speed/derivative bounds")
    if any(not minimum_speed <= e.speed.value <= maximum_speed for e in config.events):
        raise PlanningError("Speed control outside configured walking command bounds")
    events: list[tuple[float, Literal["user", "variation"], float]] = [
        (e.time.value, "user", e.speed.value) for e in config.events
    ]
    if config.variation_fraction.value:
        horizon = base.duration_s * max(1.0, nominal_speed / effective_minimum)
        count = math.floor(horizon / config.variation_interval.value)
        if count > 10000:
            raise PlanningError("Speed variation exceeds 10000 events")
        rng = RandomStreams(seed).generator("pedestrian/speed_variation")
        events.extend(
            (i * config.variation_interval.value, "variation", float(rng.uniform(-1, 1)))
            for i in range(1, count + 1)
        )
    # A simultaneous manual command takes precedence over the variation tick.
    events.sort(key=lambda e: (e[0], e[1] == "user"))
    cursor, time = 0, 0.0
    commanded = nominal_speed
    effective = min(effective_maximum, max(effective_minimum, commanded))
    previous_rate = effective / nominal_speed
    previous_walking = False
    spans: list[_ClockSpan] = []
    applied: list[AppliedControl] = []
    for interval in base.posture.intervals:
        source = interval.start_s
        middle = base.posture.at((interval.start_s + interval.end_s) / 2)
        walking = middle.posture == "upright" and middle.motion_phase in (
            "accelerating",
            "cruising",
            "braking",
        )
        while source < interval.end_s:
            while cursor < len(events) and events[cursor][0] <= time:
                event_time, origin, value = events[cursor]
                if origin == "user":
                    commanded = value
                    requested = value
                else:
                    requested = commanded * (1 + value * config.variation_fraction.value)
                effective = min(effective_maximum, max(effective_minimum, requested))
                applied.append(AppliedControl(event_time, requested, effective, origin))
                cursor += 1
            target = effective / nominal_speed if walking else 1.0
            # Slow source curves/door passages settle at the configured walking
            # floor; approaching that floor remains a bounded transient.
            if walking and middle.motion_phase == "cruising":
                source_speed = math.hypot(*middle.velocity_enu_mps[:2])
                target = max(target, minimum_speed / source_speed)
            rate = previous_rate if walking and previous_walking else target
            ramp = (
                max(
                    config.minimum_transition_duration.value,
                    1.875 * abs(target - rate) / clock_acceleration_limit,
                )
                if target != rate
                else 0.0
            )
            provisional = _ClockSpan(time, time, source, interval.end_s, rate, target, ramp)
            end = _end_time(provisional, interval.end_s)
            next_event = events[cursor][0] if cursor < len(events) else math.inf
            if next_event < end:
                end = next_event
                source_end, previous_rate, _ = provisional.clock(end)
            else:
                source_end = interval.end_s
                _, previous_rate, _ = provisional.clock(end)
            if end <= time or source_end <= source:
                raise PlanningError("Control interval has no representable progress")
            spans.append(_ClockSpan(time, end, source, source_end, rate, target, ramp))
            source, time = source_end, end
            previous_walking = walking
    if any(e.time.value >= time for e in config.events):
        raise PlanningError("Control event must precede the trajectory's final instant")
    steps = []
    source_ends = tuple(s.source_end_s for s in spans)
    for step in base.steps:
        span = spans[min(bisect_left(source_ends, step.time_s), len(spans) - 1)]
        event_time = (
            _end_time(span, step.time_s) if step.time_s > span.source_start_s else span.start_s
        )
        steps.append(step.model_copy(update={"time_s": event_time}))
    return ControlledPlan(
        base, tuple(spans), tuple(applied), tuple(steps), tuple(s.end_s for s in spans)
    )
