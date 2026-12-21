"""Map labels and exact two-sided door crossings over a certified device plan."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from shapely import LineString, Point
from shapely.geometry.base import BaseGeometry

from thesisim.core.errors import PlanningError
from thesisim.pedestrian.device import DevicePlan, DeviceProject, plan_device_motion
from thesisim.pedestrian.controls import ControlledPlan
from thesisim.pedestrian.gait import GaitSchedule
from thesisim.pedestrian.doors import DoorPortal, world_portals
from thesisim.pedestrian.smoothing import CurvePiece, SmoothRoute
from thesisim.truth.trajectory import DoorCrossing, TrajectorySample
from thesisim.world.composition import World


@dataclass(frozen=True, slots=True)
class _Region:
    id: str
    shape: BaseGeometry


@dataclass(frozen=True, slots=True)
class TrajectoryPlan:
    """Semantic truth with separate sample-grid-independent events; no sensors."""

    device: DevicePlan
    crossings: tuple[DoorCrossing, ...]
    _buildings: tuple[_Region, ...]
    _rooms: tuple[tuple[str, _Region], ...]
    _zones: tuple[_Region, ...]
    _transition_labels: tuple[tuple[str, str], ...]

    @property
    def duration_s(self) -> float:
        """Simulation horizon in seconds, unchanged from the device schedule."""
        return self.device.duration_s

    def at(self, time_s: float) -> TrajectorySample:
        """Evaluate synthetic map membership and body/device state at absolute seconds."""
        state = self.device.at(time_s)
        body = state.body
        point = Point(body.position_enu_m[:2])
        building = next((b.id for b in self._buildings if b.shape.covers(point)), None)
        room = next((r.id for b, r in self._rooms if b == building and r.shape.covers(point)), None)
        zones = tuple(z.id for z in self._zones if z.shape.covers(point))
        context = next((label for id, label in self._transition_labels if id in zones), None)
        context = context or (f"indoor_{building}" if building else "outdoor")
        activity = body.posture if body.posture != "upright" else body.motion_phase or "stationary"
        return TrajectorySample(
            device=state,
            building_id=building,
            room_id=room,
            zone_ids=zones,
            segment_label=context,
            activity_label=activity,
            horizontal_speed_mps=math.hypot(*body.velocity_enu_mps[:2]),
        )

    def samples(self) -> Iterator[TrajectorySample]:
        """Yield the regular configured grid without snapping events to ticks."""
        rate = self.device.gait.posture.motion.config.sample_rate.value
        ticks = self.duration_s * rate
        if not math.isfinite(ticks):
            raise PlanningError("duration * sample_rate overflows")
        for index in range(math.floor(ticks) + 1):
            time = index / rate
            if time <= self.duration_s:
                yield self.at(time)


def _contacts(path: SmoothRoute, portal: DoorPortal) -> list[tuple[float, Literal[-1, 1]]]:
    pieces: list[tuple[float, CurvePiece]] = []
    distance = 0.0
    for leg in path.legs:
        for piece in leg.pieces:
            pieces.append((distance, piece))
            distance += piece.length_m
    candidates: list[tuple[float, Literal[-1, 1]]] = []
    for index, (offset, piece) in enumerate(pieces):
        if piece.corner is not None:
            if piece.certificate().intersects(portal.line()):
                raise PlanningError("Door crossing requires the certified straight portal approach")
            continue
        if not LineString((piece.start, piece.end)).intersects(portal.line()):
            continue
        a, b = portal.side(piece.start), portal.side(piece.end)
        if abs(a) <= 1e-10 and abs(b) <= 1e-10:
            raise PlanningError("Travel along a door plane is ambiguous")
        fraction = a / (a - b)
        if not -1e-10 <= fraction <= 1 + 1e-10:
            continue
        fraction = min(1.0, max(0.0, fraction))
        before = (
            a
            if abs(a) > 1e-10
            else next(
                (
                    portal.side(p.start)
                    for _, p in reversed(pieces[:index])
                    if abs(portal.side(p.start)) > 1e-10
                ),
                None,
            )
        )
        after = (
            b
            if abs(b) > 1e-10
            else next(
                (
                    portal.side(p.end)
                    for _, p in pieces[index + 1 :]
                    if abs(portal.side(p.end)) > 1e-10
                ),
                None,
            )
        )
        if before is None or after is None or before * after >= 0:
            continue
        at_distance = offset + fraction * piece.length_m
        if candidates and abs(candidates[-1][0] - at_distance) <= 1e-8:
            continue
        candidates.append((at_distance, 1 if after > before else -1))
    return candidates


def _distance_time(gait: GaitSchedule, target: float, *, departure: bool) -> float:
    if isinstance(gait, ControlledPlan):
        return gait.output_time(_distance_time(gait.base, target, departure=departure))
    low, high = 0.0, gait.duration_s
    for _ in range(90):
        middle = low + (high - low) / 2
        if middle == low or middle == high:
            break
        value = gait.at(middle).route_distance_m
        if value < target or (departure and value == target):
            low = middle
        else:
            high = middle
    result = low if departure else high
    if abs(gait.at(result).route_distance_m - target) > max(1e-8, 32 * math.ulp(target)):
        raise PlanningError("Door crossing time cannot resolve path distance")
    return result


def _time_at_distance(plan: DevicePlan, target: float, *, departure: bool) -> float:
    return _distance_time(plan.gait, target, departure=departure)


def schedule_trajectory(world: World, device: DevicePlan) -> TrajectoryPlan:
    """Add stable semantic regions and two-sided crossing times to device truth."""
    domain = world.free_space()
    if any(
        not domain.covers(piece.certificate())
        for leg in device.gait.posture.motion.path.legs
        for piece in leg.pieces
    ):
        raise PlanningError("Trajectory geometry does not fit the supplied world's walking space")
    pending = []
    for portal in world_portals(world):
        for distance, direction in _contacts(device.gait.posture.motion.path, portal):
            time = _time_at_distance(device, distance, departure=False)
            departure = max(time, _time_at_distance(device, distance, departure=True))
            position = device.gait.at(time).position_enu_m[:2]
            pending.append((time, portal.key, departure, distance, direction, position))
    crossings = tuple(
        DoorCrossing(
            index=i,
            time_s=time,
            departure_time_s=departure,
            building_id=key[0],
            door_id=key[1],
            route_distance_m=distance,
            direction=direction,
            position_enu_m=position,
        )
        for i, (time, key, departure, distance, direction, position) in enumerate(
            sorted(pending), 1
        )
    )
    zones = [z for b in world.buildings for z in b.zones]
    zones.extend(world.outdoor.zones)
    zones.extend(world.transition_zones)
    if len({z.id for z in zones}) != len(zones):
        raise PlanningError("Semantic zone IDs must be unique across the world")
    return TrajectoryPlan(
        device,
        crossings,
        tuple(
            _Region(b.id, b.footprint.shape()) for b in sorted(world.buildings, key=lambda b: b.id)
        ),
        tuple(
            (b.id, _Region(r.id, r.footprint.shape()))
            for b in sorted(world.buildings, key=lambda b: b.id)
            for r in sorted(b.rooms, key=lambda r: r.id)
        ),
        tuple(_Region(z.id, z.footprint.shape()) for z in sorted(zones, key=lambda z: z.id)),
        tuple(
            (
                z.id,
                next(
                    (tag for tag in z.tags if tag.startswith("transition_")), z.id.replace("-", "_")
                ),
            )
            for z in sorted(world.transition_zones, key=lambda z: z.id)
        ),
    )


def plan_trajectory(world: World, project: DeviceProject) -> TrajectoryPlan:
    """Plan the configured body/device trajectory and add map/event truth."""
    from thesisim.pedestrian.project import PedestrianProject, plan_pedestrian

    if isinstance(project, PedestrianProject):
        return plan_pedestrian(world, project)
    return schedule_trajectory(world, plan_device_motion(world, project))
