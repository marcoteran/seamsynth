"""Analytic speed profiles, POI turns and dwells on certified ENU line/arc paths.

This is deterministic centerline kinematics, not gait, seating, sensor synthesis
or a full truth log. Every POI is conservatively reached at zero speed. Physical
bounds are unverified assumptions loaded from a provenance-bearing preset.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Self

import yaml
from pydantic import model_validator
from shapely import Point
from shapely.geometry.base import BaseGeometry

from thesisim.core.config import ConfigModel, load_config
from thesisim.core.errors import PlanningError
from thesisim.core.provenance import PhysicalParameter
from thesisim.pedestrian.smoothing import (
    CurvePiece,
    SmoothRoute,
    SmoothRouteProject,
    load_smooth_project,
)
from thesisim.truth.kinematics import KinematicSample, MotionPhase
from thesisim.world.geometry import Coordinate
from thesisim.world.materials import quantity

PieceSpeedCaps = tuple[tuple[float | None, ...], ...]


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class MotionConfig(ConfigModel):
    """Centerline bounds with SI units and explicit provenance for every default.

    minimum_speed/maximum_speed bound the nominal cruise command, not continuous
    start/stop transients. Acceleration/deceleration are tangential bounds;
    lateral_acceleration separately bounds v² |curvature|. Initial heading is
    ENU yaw in [-pi, pi]. sample_rate controls observation ticks, not integration.
    """

    nominal_speed: PhysicalParameter
    minimum_speed: PhysicalParameter
    maximum_speed: PhysicalParameter
    acceleration: PhysicalParameter
    deceleration: PhysicalParameter
    lateral_acceleration: PhysicalParameter
    turn_rate: PhysicalParameter
    initial_heading: PhysicalParameter
    sample_rate: PhysicalParameter

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Reject incompatible bounds, wrong units and nonpositive physical rates."""
        for parameter in (self.nominal_speed, self.minimum_speed, self.maximum_speed):
            quantity(parameter, "m/s", positive=True)
        if not self.minimum_speed.value <= self.nominal_speed.value <= self.maximum_speed.value:
            raise ValueError("nominal_speed must lie between minimum_speed and maximum_speed")
        for parameter in (self.acceleration, self.deceleration, self.lateral_acceleration):
            quantity(parameter, "m/s^2", positive=True)
        quantity(self.turn_rate, "rad/s", positive=True)
        quantity(self.sample_rate, "Hz", positive=True)
        if self.initial_heading.unit != "rad" or abs(self.initial_heading.value) > math.pi:
            raise ValueError("initial_heading must use rad in [-pi, pi], ENU yaw")
        return self


class MotionProject(SmoothRouteProject):
    """S1 world/route/smoothing plus centerline timing; no sensors or live controls."""

    motion: MotionConfig


def default_motion() -> MotionConfig:
    """Load unverified engineering assumptions from presets/motion.yaml."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("motion.yaml").read_text("utf-8"))
    return MotionConfig.model_validate_json(json.dumps(raw))


def load_motion_project(path: Path | None = None) -> MotionProject:
    """Load explicit schema-1 YAML or derive the shipped world, tour and motion config."""
    if path is not None:
        return load_config(path, MotionProject)
    return MotionProject(**load_smooth_project().model_dump(), motion=default_motion())


@dataclass(frozen=True, slots=True)
class _Span:
    start_s: float
    end_s: float
    path_start_m: float
    position: Coordinate
    heading: float
    phase: MotionPhase
    waypoint_id: str | None
    piece: CurvePiece | None = None
    piece_start_m: float = 0.0
    speed: float = 0.0
    acceleration: float = 0.0
    turn_rate: float = 0.0

    def at(self, time_s: float) -> KinematicSample:
        dt = time_s - self.start_s
        if self.piece is None:
            return KinematicSample(
                time_s=time_s,
                path_distance_m=self.path_start_m,
                position_enu_m=self.position,
                velocity_enu_mps=(0.0, 0.0),
                acceleration_enu_mps2=(0.0, 0.0),
                speed_mps=0.0,
                heading_rad=_wrap(self.heading + self.turn_rate * dt),
                yaw_rate_radps=self.turn_rate,
                phase=self.phase,
                waypoint_id=self.waypoint_id,
            )
        distance = self.speed * dt + 0.5 * self.acceleration * dt * dt
        # Only evaluation roundoff can reach beyond an analytically bounded phase.
        local = min(self.piece.length_m, max(0.0, self.piece_start_m + distance))
        geometry = self.piece.at(local)
        assert geometry.yaw_rad is not None
        yaw = geometry.yaw_rad
        speed = max(0.0, self.speed + self.acceleration * dt)
        normal = speed * speed * geometry.curvature_per_m
        return KinematicSample(
            time_s=time_s,
            path_distance_m=self.path_start_m + distance,
            position_enu_m=geometry.position,
            velocity_enu_mps=(speed * math.cos(yaw), speed * math.sin(yaw)),
            acceleration_enu_mps2=(
                self.acceleration * math.cos(yaw) - normal * math.sin(yaw),
                self.acceleration * math.sin(yaw) + normal * math.cos(yaw),
            ),
            speed_mps=speed,
            heading_rad=yaw,
            yaw_rate_radps=speed * geometry.curvature_per_m,
            phase=self.phase,
        )


@dataclass(frozen=True, slots=True)
class MotionInterval:
    """Read-only analytic phase bounds in seconds, with optional stationary POI ID.

    Intervals are half-open [start_s, end_s); the terminal instant is queried
    separately. This metadata supports composition without sampling for events.
    """

    start_s: float
    end_s: float
    phase: MotionPhase
    waypoint_id: str | None


@dataclass(frozen=True, slots=True)
class MotionPlan:
    """Immutable analytic S3 schedule; construct with schedule_motion for certification.

    The scheduler validates the supplied body-center domain and path certificates.
    Geometry and timing remain separate; at() returns firewalled centerline truth.
    Reproducibility is local to the recorded numerical stack, not a cross-machine
    bit identity claim. Complete truth/Parquet and live control replay are pending.
    """

    path: SmoothRoute
    config: MotionConfig
    _spans: tuple[_Span, ...]
    _ends: tuple[float, ...]
    _final_heading: float

    @property
    def duration_s(self) -> float:
        """Total seconds including every configured dwell and stationary turn."""
        return self._ends[-1] if self._ends else 0.0

    @property
    def phase_count(self) -> int:
        """Number of nonzero-duration analytic intervals, not a sample count."""
        return len(self._spans)

    @property
    def intervals(self) -> tuple[MotionInterval, ...]:
        """Return immutable time/phase metadata; no schedule mutation or resampling."""
        return tuple(
            MotionInterval(s.start_s, s.end_s, s.phase, s.waypoint_id) for s in self._spans
        )

    def at(self, time_s: float) -> KinematicSample:
        """Evaluate a finite absolute time in [0, duration_s], in seconds.

        Boundaries choose the following phase. The exact terminal state is at
        the last POI, at rest with final dwell/arrival yaw and full path distance.
        """
        if not math.isfinite(time_s) or not 0 <= time_s <= self.duration_s:
            raise PlanningError(f"Motion time must be finite and in [0, {self.duration_s}] seconds")
        if time_s == self.duration_s:
            return KinematicSample(
                time_s=time_s,
                path_distance_m=self.path.length_m,
                position_enu_m=self.path.route.waypoints[-1].position,
                velocity_enu_mps=(0.0, 0.0),
                acceleration_enu_mps2=(0.0, 0.0),
                speed_mps=0.0,
                heading_rad=self._final_heading,
                yaw_rate_radps=0.0,
                phase="rest",
                waypoint_id=self.path.route.waypoints[-1].id,
            )
        return self._spans[bisect_right(self._ends, time_s)].at(time_s)

    def samples(self) -> Iterator[KinematicSample]:
        """Yield ticks i / sample_rate through duration, without accumulated clock drift.

        A non-grid terminal instant is not appended; use at(duration_s) for it.
        Samples stream lazily and cannot change the underlying analytic schedule.
        """
        rate = self.config.sample_rate.value
        ticks = self.duration_s * rate
        if not math.isfinite(ticks):
            raise PlanningError("duration * sample_rate overflows; reduce duration or sample_rate")
        for index in range(math.floor(ticks) + 1):
            time_s = index / rate
            if time_s <= self.duration_s:
                yield self.at(time_s)


def _piece_caps(
    pieces: tuple[CurvePiece, ...],
    config: MotionConfig,
    limits: tuple[float | None, ...] | None = None,
) -> list[float]:
    caps = []
    for index, piece in enumerate(pieces):
        cap = config.nominal_speed.value
        if piece.radius_m is not None:
            cap = min(
                cap,
                config.turn_rate.value * piece.radius_m,
                math.sqrt(config.lateral_acceleration.value * piece.radius_m),
            )
        if limits is not None and limits[index] is not None:
            limit = limits[index]
            assert limit is not None
            cap = min(cap, limit)
        if cap < config.minimum_speed.value:
            raise PlanningError(
                f"Curve steady speed cap {cap:.6g} m/s is below minimum_speed; "
                "increase curve radius or revise explicit motion limits"
            )
        caps.append(cap)
    return caps


def _boundary_speeds(
    pieces: tuple[CurvePiece, ...], caps: list[float], config: MotionConfig
) -> list[float]:
    speeds = [0.0] + [min(a, b) for a, b in zip(caps, caps[1:])] + [0.0]
    for i, piece in enumerate(pieces):
        reachable = math.sqrt(speeds[i] ** 2 + 2 * config.acceleration.value * piece.length_m)
        speeds[i + 1] = min(speeds[i + 1], reachable)
    for i in range(len(pieces) - 1, -1, -1):
        reachable = math.sqrt(
            speeds[i + 1] ** 2 + 2 * config.deceleration.value * pieces[i].length_m
        )
        speeds[i] = min(speeds[i], reachable)
    return speeds


def _profile(
    piece: CurvePiece, start: float, end: float, cap: float, config: MotionConfig
) -> tuple[tuple[float, float, float, float, MotionPhase], ...]:
    """Return (distance, initial_speed, final_speed, acceleration, phase) tuples."""
    a, b, length = config.acceleration.value, config.deceleration.value, piece.length_m
    reachable = math.sqrt((2 * a * b * length + b * start**2 + a * end**2) / (a + b))
    if not math.isfinite(reachable):
        raise PlanningError("Motion peak exceeds finite arithmetic; rescale distance or limits")
    peak = max(start, end, min(cap, reachable))
    up = max(0.0, (peak**2 - start**2) / (2 * a))
    down = max(0.0, (peak**2 - end**2) / (2 * b))
    cruise = max(0.0, length - up - down) if reachable > cap else 0.0
    if not all(math.isfinite(x) for x in (peak, up, down, cruise)) or peak <= 0:
        raise PlanningError("Motion profile exceeds finite arithmetic; rescale distance or limits")
    if not math.isclose(up + cruise + down, length, rel_tol=1e-10, abs_tol=1e-12):
        raise PlanningError("Motion phase distances do not match curve length; rescale inputs")
    return (
        (up, start, peak, a, "accelerating"),
        (cruise, peak, peak, 0.0, "cruising"),
        (down, peak, end, -b, "braking"),
    )


def schedule_motion(
    path: SmoothRoute,
    free_space: BaseGeometry,
    config: MotionConfig,
    *,
    speed_caps: PieceSpeedCaps | None = None,
) -> MotionPlan:
    """Re-certify geometry and build an analytic, bounded centerline schedule.

    Args:
        path: Smooth POI legs in ENU meters; every POI is reached at zero speed.
        free_space: Validated body-center polygon (already includes obstacle inflation).
        config: Provenance-bearing SI limits; no hidden physiological constants.
        speed_caps: Optional derived m/s limits aligned to legs/pieces. None
            entries leave the original cap unchanged. Provenance belongs to the
            producing project config; bounds apply over entire curve pieces.

    Raises:
        PlanningError: Invalid domain, collision, incompatible limits or nonfinite timing.
    """
    try:
        if speed_caps is not None:
            if len(speed_caps) != len(path.legs) or any(
                len(caps) != len(leg.pieces) for caps, leg in zip(speed_caps, path.legs)
            ):
                raise PlanningError("speed_caps must match every route leg and curve piece")
            if any(
                cap is not None and (isinstance(cap, bool) or not math.isfinite(cap) or cap <= 0)
                for caps in speed_caps
                for cap in caps
            ):
                raise PlanningError("speed_caps entries must be finite positive m/s or None")
        return _schedule_motion(path, free_space, config, speed_caps)
    except (ArithmeticError, ValueError) as exc:
        raise PlanningError(
            f"Motion arithmetic failed; rescale distance/time/limits: {exc}"
        ) from exc


def _schedule_motion(
    path: SmoothRoute,
    free_space: BaseGeometry,
    config: MotionConfig,
    speed_caps: PieceSpeedCaps | None,
) -> MotionPlan:
    if (
        free_space.is_empty
        or not free_space.is_valid
        or free_space.geom_type not in ("Polygon", "MultiPolygon")
    ):
        raise PlanningError("Motion requires a valid polygonal body-center free space")
    for stop in path.route.waypoints:
        if not free_space.covers(Point(stop.position)):
            raise PlanningError(f"Motion waypoint {stop.id} is outside body-center free space")
    for i, leg in enumerate(path.legs):
        for piece in leg.pieces:
            if not free_space.covers(piece.certificate()):
                raise PlanningError(f"Motion leg {i}: whole-curve certificate leaves free space")

    spans: list[_Span] = []
    clock = 0.0
    distance = 0.0
    heading = config.initial_heading.value

    def append(span: _Span) -> None:
        nonlocal clock
        if not math.isfinite(span.end_s) or span.end_s <= clock:
            raise PlanningError("Motion duration is not representable; rescale time or limits")
        spans.append(span)
        clock = span.end_s

    def turn(position: Coordinate, target: float, stop_id: str) -> None:
        nonlocal heading
        angle = _wrap(target - heading)
        if angle != 0.0:
            duration = abs(angle) / config.turn_rate.value
            # A sub-ULP yaw adjustment has no representable duration at this time.
            if clock + duration > clock:
                append(
                    _Span(
                        clock,
                        clock + duration,
                        distance,
                        position,
                        heading,
                        "turning",
                        stop_id,
                        turn_rate=math.copysign(config.turn_rate.value, angle),
                    )
                )
        heading = target

    for i, stop in enumerate(path.route.waypoints):
        if stop.dwell_heading is not None:
            turn(stop.position, stop.dwell_heading.value, stop.id)
        if stop.dwell is not None and stop.dwell.value > 0:
            append(
                _Span(
                    clock,
                    clock + stop.dwell.value,
                    distance,
                    stop.position,
                    heading,
                    "dwell",
                    stop.id,
                )
            )
        if i == len(path.legs) or not path.legs[i].pieces:
            continue
        pieces = path.legs[i].pieces
        tangent = pieces[0].at(0.0).yaw_rad
        assert tangent is not None
        turn(stop.position, tangent, stop.id)
        caps = _piece_caps(pieces, config, None if speed_caps is None else speed_caps[i])
        speeds = _boundary_speeds(pieces, caps, config)
        for j, piece in enumerate(pieces):
            local = 0.0
            for length, speed, final_speed, acceleration, phase in _profile(
                piece, speeds[j], speeds[j + 1], caps[j], config
            ):
                if length == 0:
                    continue
                duration = 2 * length / (speed + final_speed)
                if clock + duration == clock:
                    # Floating-point boundary-speed arithmetic can create a
                    # phase shorter than one ULP of absolute time. Preserve its
                    # arclength bookkeeping without inventing a finite time step.
                    if length > 1e-12 * max(1.0, piece.length_m):
                        raise PlanningError(
                            "Motion phase is not representable; rescale time or limits"
                        )
                    local += length
                    continue
                append(
                    _Span(
                        clock,
                        clock + duration,
                        distance + local,
                        piece.start,
                        0.0,
                        phase,
                        None,
                        piece=piece,
                        piece_start_m=local,
                        speed=speed,
                        acceleration=acceleration,
                    )
                )
                local += length
            distance += piece.length_m
        final = pieces[-1].at(pieces[-1].length_m).yaw_rad
        assert final is not None
        heading = final
    return MotionPlan(path, config, tuple(spans), tuple(s.end_s for s in spans), heading)
