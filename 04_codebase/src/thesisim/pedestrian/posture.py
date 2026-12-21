"""Explicit chair support and analytic posture composition over bounded walking.

Only the referenced chair is support during its certified stationary/transfer
sequence. It remains nonwalkable for route planning. All physical defaults are
unverified assumptions; this is not an articulated or calibrated biomechanical model.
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
from shapely import LineString, Point

from thesisim.core.config import ConfigModel, load_config
from thesisim.core.errors import PlanningError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.pedestrian.doors import DoorMotionProject, load_door_project, plan_door_motion
from thesisim.pedestrian.motion import MotionConfig, MotionPlan
from thesisim.pedestrian.route import RouteConfig, Waypoint
from thesisim.truth.posture import Posture, PostureSample
from thesisim.world.composition import World, compose_world, validate_world
from thesisim.world.geometry import Coordinate, FloorPlan, Identifier, free_space
from thesisim.world.materials import quantity

Vector3 = tuple[float, float, float]


class SeatVisit(ConfigModel):
    """A POI's explicit support chair, center position (ENU m), and fixed body yaw.

    start_seated is permitted only at the first POI. Dwell duration comes from
    the referenced waypoint. The final POI, if a seat visit, ends seated.
    """

    waypoint_id: Identifier
    building_id: Identifier
    chair_id: Identifier
    position: Coordinate
    heading: PhysicalParameter
    start_seated: bool = False

    @model_validator(mode="after")
    def valid_heading(self) -> Self:
        """Require finite ENU yaw in radians, zero east and CCW positive."""
        if self.heading.unit != "rad" or abs(self.heading.value) > math.pi:
            raise ValueError("Seat heading must use rad in [-pi, pi], ENU yaw")
        return self


class PostureConfig(ConfigModel):
    """Uncalibrated body-reference heights and bounds with SI provenance."""

    standing_height: PhysicalParameter
    seated_height: PhysicalParameter
    minimum_transition_duration: PhysicalParameter
    transfer_speed: PhysicalParameter
    transfer_acceleration: PhysicalParameter
    vertical_speed: PhysicalParameter
    vertical_acceleration: PhysicalParameter
    visits: tuple[SeatVisit, ...] = ()

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Reject wrong units, incompatible heights and duplicate seat visits."""
        for parameter in (self.standing_height, self.seated_height):
            quantity(parameter, "m", positive=True)
        if self.seated_height.value >= self.standing_height.value:
            raise ValueError("seated_height must be below standing_height")
        quantity(self.minimum_transition_duration, "s", positive=True)
        for parameter in (self.transfer_speed, self.vertical_speed):
            quantity(parameter, "m/s", positive=True)
        for parameter in (self.transfer_acceleration, self.vertical_acceleration):
            quantity(parameter, "m/s^2", positive=True)
        ids = [visit.waypoint_id for visit in self.visits]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate seat waypoint_id; use distinct POI visit IDs")
        return self


class PostureProject(DoorMotionProject):
    """Opt-in schema-1 posture and door-aware motion project, without gait/devices."""

    posture: PostureConfig


def default_posture() -> PostureConfig:
    """Load unverified SI assumptions, with no implicit seat attachments."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("posture.yaml").read_text("utf-8"))
    return PostureConfig.model_validate_json(json.dumps(raw))


def load_posture_project(path: Path | None = None) -> PostureProject:
    """Load explicit YAML or attach the default tour's named workstation chairs.

    The generated envelope records derived seat headings and matching initial
    heading. Existing route/world/motion/door loaders and presets are unchanged.
    Custom chair arrangements require explicit SeatVisit records.
    """
    if path is not None:
        return load_config(path, PostureProject)
    project = load_door_project()
    world = compose_world(project.world)
    visits = []
    provenance = Provenance(
        kind="declared_assumption",
        note="Default workstation chair center and heading derived from its access anchor.",
    )
    for index, stop in enumerate(project.route.waypoints):
        for building in world.buildings:
            access = next((p for p in building.access_points if p.id == stop.id), None)
            if access is None or access.kind != "workstation":
                continue
            chair_id = access.id.replace("-workstation-", "-chair-")
            chair = next(
                (s for s in building.solids if s.id == chair_id and s.kind == "chair"), None
            )
            if chair is None:
                raise PlanningError(f"Default seat needs {chair_id}; configure an explicit visit")
            center = chair.footprint.shape().centroid
            heading = math.atan2(center.y - stop.position[1], center.x - stop.position[0])
            visits.append(
                SeatVisit(
                    waypoint_id=stop.id,
                    building_id=building.id,
                    chair_id=chair_id,
                    position=(center.x, center.y),
                    heading=PhysicalParameter(value=heading, unit="rad", provenance=provenance),
                    start_seated=index == 0,
                )
            )
    posture = PostureConfig(**{**default_posture().model_dump(), "visits": tuple(visits)})
    motion = project.motion
    if visits and visits[0].start_seated:
        motion = MotionConfig(**{**motion.model_dump(), "initial_heading": visits[0].heading})
    return PostureProject(**{**project.model_dump(), "motion": motion}, posture=posture)


def _certify_visits(world: World, route: RouteConfig, config: PostureConfig) -> None:
    validate_world(world).require_valid()
    normal_domain = world.free_space()
    radius = world.config.office.body_radius.value
    for visit in config.visits:
        stop = next((s for s in route.waypoints if s.id == visit.waypoint_id), None)
        if stop is None or stop.dwell is None or stop.dwell.value <= 0:
            raise PlanningError(
                f"Seat {visit.waypoint_id}: requires an existing POI with positive dwell"
            )
        if visit.start_seated and stop.id != route.waypoints[0].id:
            raise PlanningError(f"Seat {stop.id}: start_seated is allowed only at the first POI")
        if not normal_domain.covers(Point(stop.position)):
            raise PlanningError(f"Seat {stop.id}: walking anchor is outside ordinary free space")
        building = next((b for b in world.buildings if b.id == visit.building_id), None)
        chair = (
            None
            if building is None
            else next(
                (s for s in building.solids if s.id == visit.chair_id and s.kind == "chair"), None
            )
        )
        if building is None or chair is None:
            raise PlanningError(
                f"Seat {stop.id}: unknown building/chair {visit.building_id}/{visit.chair_id}"
            )
        # Circumscribed disk matches the walking domain's conservative radius policy.
        body = Point(visit.position).buffer(radius / math.cos(math.pi / 64), quad_segs=16)
        if not chair.footprint.shape().covers(body):
            raise PlanningError(f"Seat {stop.id}: supported body disk must fit inside the chair")
        support_floor = FloorPlan(
            **{
                **building.model_dump(),
                "solids": tuple(s for s in building.solids if s.id != chair.id),
            }
        )
        domain = free_space(support_floor, radius)
        transfer = LineString((stop.position, visit.position))
        if transfer.length == 0 or not domain.covers(transfer):
            raise PlanningError(
                f"Seat {stop.id}: complete chair transfer is blocked by another obstacle"
            )


def _same_heading(a: float, b: float) -> bool:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b))) <= 1e-10


@dataclass(frozen=True, slots=True)
class PostureInterval:
    """Half-open analytic posture interval in seconds, with explicit support IDs."""

    start_s: float
    end_s: float
    posture: Posture
    waypoint_id: str | None
    building_id: str | None = None
    chair_id: str | None = None


@dataclass(frozen=True, slots=True)
class _Span:
    interval: PostureInterval
    source_start_s: float
    source_end_s: float
    route_distance_m: float
    start: Vector3
    end: Vector3
    heading: float

    def at(self, time_s: float, motion: MotionPlan) -> PostureSample:
        item = self.interval
        if item.posture == "upright":
            source_time = (
                time_s
                if self.source_start_s == item.start_s
                else self.source_start_s + (time_s - item.start_s)
            )
            source_time = (
                self.source_end_s if time_s == item.end_s else min(self.source_end_s, source_time)
            )
            state = motion.at(max(self.source_start_s, source_time))
            return PostureSample(
                time_s=time_s,
                route_distance_m=state.path_distance_m,
                position_enu_m=(*state.position_enu_m, self.start[2]),
                velocity_enu_mps=(*state.velocity_enu_mps, 0.0),
                acceleration_enu_mps2=(*state.acceleration_enu_mps2, 0.0),
                heading_rad=state.heading_rad,
                yaw_rate_radps=state.yaw_rate_radps,
                posture="upright",
                motion_phase=state.phase,
                dwell=state.phase == "dwell",
                waypoint_id=state.waypoint_id,
            )
        duration = item.end_s - item.start_s
        u = min(1.0, max(0.0, (time_s - item.start_s) / duration))
        v = min(u, 1.0 - u)
        q = v**3 * (10.0 + v * (-15.0 + 6.0 * v))
        if u > 0.5:
            q = 1.0 - q
        speed = 30 * u**2 * (1 - u) ** 2
        acceleration = 60 * u * (1 - u) * (1 - 2 * u)
        dx, dy, dz = (b - a for a, b in zip(self.start, self.end))
        return PostureSample(
            time_s=time_s,
            route_distance_m=self.route_distance_m,
            position_enu_m=(self.start[0] + dx * q, self.start[1] + dy * q, self.start[2] + dz * q),
            velocity_enu_mps=(dx * speed / duration, dy * speed / duration, dz * speed / duration),
            acceleration_enu_mps2=(
                dx * acceleration / duration / duration,
                dy * acceleration / duration / duration,
                dz * acceleration / duration / duration,
            ),
            heading_rad=self.heading,
            yaw_rate_radps=0.0,
            posture=item.posture,
            motion_phase=None,
            dwell=item.posture == "seated" and time_s < item.end_s,
            waypoint_id=item.waypoint_id,
            support_building_id=item.building_id,
            support_chair_id=item.chair_id,
        )


@dataclass(frozen=True, slots=True)
class PosturePlan:
    """Certified body-reference schedule; construct through schedule_posture.

    A chair-contact sample intentionally need not lie in walking free space;
    its named support domain was independently certified. All ordinary walking
    retains MotionPlan geometry/bounds. No gait, phone attitude or full truth log.
    """

    motion: MotionPlan
    config: PostureConfig
    _spans: tuple[_Span, ...]
    _ends: tuple[float, ...]

    @property
    def duration_s(self) -> float:
        """Total time in seconds, including full dwell and all posture transitions."""
        return self._ends[-1] if self._ends else 0.0

    @property
    def intervals(self) -> tuple[PostureInterval, ...]:
        """Immutable analytic interval metadata, independent of sampling rate."""
        return tuple(s.interval for s in self._spans)

    def at(self, time_s: float) -> PostureSample:
        """Evaluate finite seconds in [0, duration]; boundaries choose the next span."""
        if not math.isfinite(time_s) or not 0 <= time_s <= self.duration_s:
            raise PlanningError(f"Posture time must be finite and in [0, {self.duration_s}]")
        if self._spans:
            index = min(bisect_right(self._ends, time_s), len(self._spans) - 1)
            return self._spans[index].at(time_s, self.motion)
        # Zero-duration, stationary ordinary routes still have a defined terminal state.
        state = self.motion.at(0.0)
        return PostureSample(
            time_s=0.0,
            route_distance_m=state.path_distance_m,
            position_enu_m=(*state.position_enu_m, self.config.standing_height.value),
            velocity_enu_mps=(0.0, 0.0, 0.0),
            acceleration_enu_mps2=(0.0, 0.0, 0.0),
            heading_rad=state.heading_rad,
            yaw_rate_radps=0.0,
            posture="upright",
            motion_phase="rest",
            dwell=False,
            waypoint_id=state.waypoint_id,
        )

    def samples(self) -> Iterator[PostureSample]:
        """Stream regular i/rate ticks; query at(duration_s) for a non-grid endpoint."""
        rate = self.motion.config.sample_rate.value
        ticks = self.duration_s * rate
        if not math.isfinite(ticks):
            raise PlanningError("duration * sample_rate overflows; reduce duration or rate")
        for index in range(math.floor(ticks) + 1):
            time_s = index / rate
            if time_s <= self.duration_s:
                yield self.at(time_s)


def _duration(distance: float, speed: float, acceleration: float, minimum: float) -> float:
    result = max(
        minimum,
        (15 / 8) * distance / speed,
        math.sqrt((10 / math.sqrt(3)) * distance / acceleration),
    )
    if not math.isfinite(result) or result <= 0:
        raise PlanningError("Posture duration is not representable; rescale limits")
    return result


def schedule_posture(world: World, motion: MotionPlan, config: PostureConfig) -> PosturePlan:
    """Certify explicit seat supports and replace selected analytic dwell intervals.

    motion must have each seat's requested dwell heading already applied; use
    plan_posture_motion to prepare it from a PostureProject. Initial seated yaw
    must match motion.initial_heading. No caller config or geometry is mutated.
    """
    _certify_visits(world, motion.path.route, config)
    # The supplied plan must still be compatible with this world, including on
    # ordinary legs that have no seat. Do not trust a plan built for another map.
    domain = world.free_space()
    if any(not domain.covers(Point(s.position)) for s in motion.path.route.waypoints) or any(
        not domain.covers(piece.certificate()) for leg in motion.path.legs for piece in leg.pieces
    ):
        raise PlanningError("Posture motion path leaves this world's ordinary free space")
    visits = {v.waypoint_id: v for v in config.visits}
    seen: set[str] = set()
    spans: list[_Span] = []
    clock = 0.0
    standing, seated = config.standing_height.value, config.seated_height.value

    def add(
        duration: float,
        posture: Posture,
        start: Vector3,
        end: Vector3,
        source_start: float,
        source_end: float,
        distance: float,
        heading: float,
        stop_id: str | None,
        visit: SeatVisit | None = None,
    ) -> None:
        nonlocal clock
        end_time = clock + duration
        if not math.isfinite(end_time) or end_time <= clock:
            raise PlanningError("Posture interval is not representable; rescale time or limits")
        item = PostureInterval(
            clock,
            end_time,
            posture,
            stop_id,
            None if visit is None else visit.building_id,
            None if visit is None else visit.chair_id,
        )
        spans.append(_Span(item, source_start, source_end, distance, start, end, heading))
        clock = end_time

    for interval in motion.intervals:
        state = motion.at(interval.start_s)
        visit = visits.get(interval.waypoint_id or "") if interval.phase == "dwell" else None
        anchor = (*state.position_enu_m, standing)
        if visit is None:
            add(
                interval.end_s - interval.start_s,
                "upright",
                anchor,
                anchor,
                interval.start_s,
                interval.end_s,
                state.path_distance_m,
                state.heading_rad,
                interval.waypoint_id,
            )
            continue
        seen.add(visit.waypoint_id)
        if not _same_heading(state.heading_rad, visit.heading.value):
            raise PlanningError(
                f"Seat {visit.waypoint_id}: motion dwell heading differs from seat heading"
            )
        if visit.start_seated and interval.start_s != 0.0:
            raise PlanningError(
                "A seated start requires matching initial heading without a prior turn"
            )
        seat_up = (*visit.position, standing)
        seat_down = (*visit.position, seated)
        minimum = config.minimum_transition_duration.value
        transfer_time = _duration(
            math.dist(anchor, seat_up),
            config.transfer_speed.value,
            config.transfer_acceleration.value,
            minimum,
        )
        vertical_time = _duration(
            standing - seated,
            config.vertical_speed.value,
            config.vertical_acceleration.value,
            minimum,
        )

        def support(duration: float, kind: Posture, start: Vector3, end: Vector3) -> None:
            add(
                duration,
                kind,
                start,
                end,
                interval.start_s,
                interval.end_s,
                state.path_distance_m,
                visit.heading.value,
                visit.waypoint_id,
                visit,
            )

        if not visit.start_seated:
            support(transfer_time, "seat_transfer", anchor, seat_up)
            support(vertical_time, "sitting", seat_up, seat_down)
        support(interval.end_s - interval.start_s, "seated", seat_down, seat_down)
        if visit.waypoint_id != motion.path.route.waypoints[-1].id:
            support(vertical_time, "rising", seat_down, seat_up)
            support(transfer_time, "seat_transfer", seat_up, anchor)
    if seen != set(visits):
        raise PlanningError("Seat visits do not resolve to positive analytic dwell intervals")
    return PosturePlan(motion, config, tuple(spans), tuple(s.interval.end_s for s in spans))


def plan_posture_motion(world: World, project: PostureProject) -> PosturePlan:
    """Plan door-aware walking with explicit seat headings, then compose posture.

    A pre-existing contradictory dwell heading is rejected. The initial heading
    is never silently changed here; load_posture_project records the derived
    default explicitly. No output files, sensor streams or evidence are produced.
    """
    _certify_visits(world, project.route, project.posture)
    visits = {v.waypoint_id: v for v in project.posture.visits}
    stops = []
    for stop in project.route.waypoints:
        visit = visits.get(stop.id)
        if visit is not None:
            if stop.dwell_heading is not None and not _same_heading(
                stop.dwell_heading.value, visit.heading.value
            ):
                raise PlanningError(f"Seat {stop.id}: conflicting explicit dwell heading")
            if visit.start_seated and not _same_heading(
                project.motion.initial_heading.value, visit.heading.value
            ):
                raise PlanningError("Seated initial_heading must match the seat heading")
            stop = Waypoint(**{**stop.model_dump(), "dwell_heading": visit.heading})
        stops.append(stop)
    prepared = DoorMotionProject(
        **{**project.model_dump(exclude={"posture"}), "route": RouteConfig(waypoints=tuple(stops))}
    )
    _, motion = plan_door_motion(world, prepared)
    return schedule_posture(world, motion, project.posture)
