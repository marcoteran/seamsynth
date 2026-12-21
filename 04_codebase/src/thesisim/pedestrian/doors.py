"""Opt-in door-centered routing and conservative door-neighborhood speed limits.

Geometry is local ENU meters. Original POIs remain fixed, and injected passage
constraints create no dwell stops. Every final curve is certified against the
original body-center domain. This is E0 engineering, not crossing truth or gait.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Self

import yaml
from pydantic import Field, model_validator
from shapely import LineString, Point
from shapely.geometry.base import BaseGeometry

from thesisim.core.config import ConfigModel, load_config
from thesisim.core.errors import PlanningError
from thesisim.core.provenance import PhysicalParameter
from thesisim.pedestrian.motion import (
    MotionPlan,
    MotionProject,
    PieceSpeedCaps,
    load_motion_project,
    schedule_motion,
)
from thesisim.pedestrian.navigation import NavigationMesh
from thesisim.pedestrian.route import RouteConfig
from thesisim.pedestrian.smoothing import (
    SmoothLeg,
    SmoothRoute,
    SmoothingConfig,
    _shortcut,
    smooth_polyline,
)
from thesisim.world.composition import World, validate_world
from thesisim.world.geometry import Coordinate, Identifier
from thesisim.world.materials import quantity

_TOL = 1e-8  # Local-meter geometry tolerance, not a physical clearance allowance.


class DoorConfig(ConfigModel):
    """Provenance-bearing door approach distance, neighborhood and speed bound."""

    approach_offset: PhysicalParameter
    slowdown_distance: PhysicalParameter
    speed_limit: PhysicalParameter

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Require positive SI values; compatibility with motion is checked at scheduling."""
        quantity(self.approach_offset, "m", positive=True)
        quantity(self.slowdown_distance, "m", positive=True)
        quantity(self.speed_limit, "m/s", positive=True)
        return self


class DoorMotionProject(MotionProject):
    """Opt-in schema-1 door-aware world/route/timing config; original loaders unchanged."""

    doors: DoorConfig


class DoorPortal(ConfigModel):
    """Derived open-door center, unit wall normal, and aperture width in ENU meters.

    Normal sign follows the oriented parent wall, not an indoor/outdoor label.
    The portal never changes walkability: the supplied free-space domain governs.
    """

    building_id: Identifier
    door_id: Identifier
    center: Coordinate
    normal: Coordinate
    width_m: float = Field(gt=0)

    @model_validator(mode="after")
    def unit_normal(self) -> Self:
        """Reject non-unit direction vectors rather than silently rescale them."""
        if not math.isclose(math.hypot(*self.normal), 1.0, abs_tol=1e-12, rel_tol=1e-12):
            raise ValueError("Door normal must be a unit ENU vector")
        return self

    @property
    def key(self) -> tuple[str, str]:
        """Building-qualified identity, allowing repeated local IDs in different floors."""
        return self.building_id, self.door_id

    def side(self, point: Coordinate) -> float:
        """Signed distance from the infinite door plane, in meters."""
        return sum((point[i] - self.center[i]) * self.normal[i] for i in (0, 1))

    def line(self) -> LineString:
        """Finite aperture centerline, parallel to its parent wall."""
        dx, dy = -self.normal[1] * self.width_m / 2, self.normal[0] * self.width_m / 2
        return LineString(
            ((self.center[0] - dx, self.center[1] - dy), (self.center[0] + dx, self.center[1] + dy))
        )


class DoorRoute(ConfigModel):
    """Certified smooth route and geometrically derived speed caps (m/s).

    contacts_by_leg lists portals crossed or reached at a leg endpoint, in order.
    Contacts are not timestamped events, nor proof of a full two-sided crossing.
    """

    path: SmoothRoute
    doors: DoorConfig
    portals: tuple[DoorPortal, ...]
    contacts_by_leg: tuple[tuple[tuple[str, str], ...], ...]
    speed_caps: PieceSpeedCaps

    @model_validator(mode="after")
    def aligned(self) -> Self:
        """Require per-leg metadata and per-piece limits with resolvable identities."""
        keys = [p.key for p in self.portals]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate building/door portal identity")
        if len(self.contacts_by_leg) != len(self.path.legs) or len(self.speed_caps) != len(
            self.path.legs
        ):
            raise ValueError("Door metadata must align with every route leg")
        for leg, contacts, caps in zip(self.path.legs, self.contacts_by_leg, self.speed_caps):
            if len(caps) != len(leg.pieces) or any(key not in keys for key in contacts):
                raise ValueError("Door contacts and speed caps must resolve to this route")
            if any(cap is not None and cap != self.doors.speed_limit.value for cap in caps):
                raise ValueError("Derived door caps must equal the configured speed_limit")
        return self


def default_doors() -> DoorConfig:
    """Load unverified declared assumptions from presets/doors.yaml."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("doors.yaml").read_text("utf-8"))
    return DoorConfig.model_validate_json(json.dumps(raw))


def load_door_project(path: Path | None = None) -> DoorMotionProject:
    """Load explicit YAML or derive the shipped world/tour with opt-in door handling."""
    if path is not None:
        return load_config(path, DoorMotionProject)
    return DoorMotionProject(**load_motion_project().model_dump(), doors=default_doors())


def world_portals(world: World) -> tuple[DoorPortal, ...]:
    """Derive stable open-door portals from validated physical walls and apertures."""
    validate_world(world).require_valid()
    portals = []
    for building in world.buildings:
        walls = {w.id: w for w in building.walls}
        for door in building.apertures:
            if door.kind != "door" or door.state != "open":
                continue
            wall = walls[door.wall_id]
            dx, dy = wall.end[0] - wall.start[0], wall.end[1] - wall.start[1]
            length = math.hypot(dx, dy)
            portals.append(
                DoorPortal(
                    building_id=building.id,
                    door_id=door.id,
                    center=door.center,
                    normal=(-dy / length, dx / length),
                    width_m=door.width.value,
                )
            )
    return tuple(sorted(portals, key=lambda p: p.key))


@dataclass(frozen=True)
class _Contact:
    progress: float
    portal: DoorPortal
    point: Coordinate
    before: float | None
    after: float | None


def _contacts(points: tuple[Coordinate, ...], portal: DoorPortal) -> list[_Contact]:
    result: list[_Contact] = []
    sides = [portal.side(p) for p in points]
    for i, (a, b) in enumerate(zip(points, points[1:])):
        da, db = sides[i], sides[i + 1]
        if abs(da) <= _TOL and abs(db) <= _TOL:
            if portal.line().intersects(LineString((a, b))):
                raise PlanningError(f"Door {portal.key}: travel along door plane is ambiguous")
            continue
        fraction = da / (da - db) if da != db else -1.0
        if not 0 <= fraction <= 1:
            continue
        point = (a[0] + fraction * (b[0] - a[0]), a[1] + fraction * (b[1] - a[1]))
        if portal.line().distance(Point(point)) > _TOL:
            continue
        progress = i + fraction
        if result and abs(result[-1].progress - progress) <= 1e-12:
            continue
        before = next(
            (sides[j] for j in range(i, -1, -1) if j < progress and abs(sides[j]) > _TOL), None
        )
        after = next(
            (sides[j] for j in range(i + 1, len(points)) if j > progress and abs(sides[j]) > _TOL),
            None,
        )
        if before is not None and after is not None and before * after > 0:
            continue  # Tangential touch without passing through the plane.
        result.append(_Contact(progress, portal, point, before, after))
    return result


def _all_contacts(
    points: tuple[Coordinate, ...], portals: tuple[DoorPortal, ...]
) -> list[_Contact]:
    return sorted(
        (c for p in portals for c in _contacts(points, p)), key=lambda c: (c.progress, c.portal.key)
    )


def _guide(
    points: tuple[Coordinate, ...], hits: list[_Contact], config: DoorConfig
) -> tuple[Coordinate, ...]:
    guide = [points[0]]
    for index, contact in enumerate(hits):
        center, normal = contact.portal.center, contact.portal.normal
        if (contact.before is None or contact.after is None) and math.dist(
            contact.point, center
        ) > _TOL:
            raise PlanningError(
                f"Door {contact.portal.key}: move the door-plane waypoint to its center"
            )
        previous = points[0] if index == 0 else hits[index - 1].portal.center
        following = points[-1] if index + 1 == len(hits) else hits[index + 1].portal.center
        for is_exit, side, neighbor in (
            (False, contact.before, previous),
            (True, contact.after, following),
        ):
            if is_exit:
                guide.append(center)
            if side is not None:
                offset = min(config.approach_offset.value, 0.4 * math.dist(center, neighbor))
                if offset <= _TOL:
                    raise PlanningError(
                        f"Door {contact.portal.key}: insufficient distance between constraints"
                    )
                sign = math.copysign(1.0, side)
                anchor = (
                    center[0] + sign * offset * normal[0],
                    center[1] + sign * offset * normal[1],
                )
                guide.append(anchor)
    guide.append(points[-1])
    return tuple(p for i, p in enumerate(guide) if i == 0 or p != guide[i - 1])


def _certify(leg: SmoothLeg, portals: tuple[DoorPortal, ...]) -> tuple[tuple[str, str], ...]:
    for piece in leg.pieces:
        if piece.corner is not None:
            for portal in portals:
                if piece.certificate().intersects(portal.line()):
                    raise PlanningError(
                        f"Door {portal.key}: arc hull touches opening; revise approach constraints"
                    )
    points = (leg.start,) + tuple(piece.end for piece in leg.pieces)
    contacts = _all_contacts(points, portals)
    for contact in contacts:
        if math.dist(contact.point, contact.portal.center) > _TOL:
            raise PlanningError(
                f"Door {contact.portal.key}: final route crosses off-center; add explicit POIs"
            )
        index = min(math.floor(contact.progress), len(points) - 2)
        dx = points[index + 1][0] - points[index][0]
        dy = points[index + 1][1] - points[index][1]
        normal = contact.portal.normal
        if abs(dx * normal[1] - dy * normal[0]) > 1e-7 * math.hypot(dx, dy):
            raise PlanningError(
                f"Door {contact.portal.key}: passage is not aligned with the wall normal"
            )
    return tuple(c.portal.key for c in contacts)


def center_door_route(
    free_space: BaseGeometry,
    route: RouteConfig,
    smoothing: SmoothingConfig,
    config: DoorConfig,
    portals: tuple[DoorPortal, ...],
) -> DoorRoute:
    """Plan fixed POIs through door-normal constraints in validated body-center space.

    All inputs use ENU meters; doors never open or change obstacles here. The
    complete path is re-certified after smoothing, with conservative rejection
    of arcs whose hulls touch openings. Original route and configs are immutable.
    """
    if (
        free_space.is_empty
        or not free_space.is_valid
        or free_space.geom_type not in ("Polygon", "MultiPolygon")
    ):
        raise PlanningError("Door routing requires valid polygonal body-center free space")
    if len({p.key for p in portals}) != len(portals):
        raise PlanningError("Duplicate building/door portal identity")
    portals = tuple(sorted(portals, key=lambda p: p.key))
    mesh = NavigationMesh.build(free_space.buffer(-smoothing.clearance.value))
    shortcut_domain = free_space.buffer(-smoothing.clearance.value / 2)
    legs: list[SmoothLeg] = []
    contacts = []
    limits: list[tuple[float | None, ...]] = []
    for start, end in zip(route.waypoints, route.waypoints[1:]):
        try:
            raw = _shortcut(mesh.path(start.position, end.position), shortcut_domain)
            planned_contacts = _all_contacts(raw, portals)
            guide = _guide(raw, planned_contacts, config)
            points = [guide[0]]
            for a, b in zip(guide, guide[1:]):
                points.extend(_shortcut(mesh.path(a, b), shortcut_domain)[1:])
            leg = smooth_polyline(tuple(points), free_space, smoothing)
            keys = _certify(leg, portals)
            if keys != tuple(c.portal.key for c in planned_contacts):
                raise PlanningError(
                    "Door contact sequence changed during smoothing; add explicit POIs"
                )
            near = [p for p in portals if p.key in keys]
            caps = tuple(
                config.speed_limit.value
                if any(
                    piece.certificate().distance(p.line()) <= config.slowdown_distance.value
                    for p in near
                )
                else None
                for piece in leg.pieces
            )
            legs.append(leg)
            contacts.append(keys)
            limits.append(caps)
        except (PlanningError, ValueError) as exc:
            raise PlanningError(f"Door route leg {start.id} -> {end.id}: {exc}") from exc
    return DoorRoute(
        path=SmoothRoute(route=route, smoothing=smoothing, legs=tuple(legs)),
        doors=config,
        portals=portals,
        contacts_by_leg=tuple(contacts),
        speed_caps=tuple(limits),
    )


def plan_door_motion(world: World, project: DoorMotionProject) -> tuple[DoorRoute, MotionPlan]:
    """Validate the world, center its route at doors and schedule bounded centerline motion.

    The world may be an edited scene; it must carry the same world configuration
    as the project. Physical scene geometry is used, never rebuilt silently.
    """
    if world.config != project.world:
        raise PlanningError("Door motion world config must match the project")
    portals = world_portals(world)
    free = world.free_space()
    route = center_door_route(free, project.route, project.smoothing, project.doors, portals)
    motion = schedule_motion(route.path, free, project.motion, speed_caps=route.speed_caps)
    return route, motion
