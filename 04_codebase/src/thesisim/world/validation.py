"""Explain floor-plan topology and body-clearance failures without changing geometry."""

from __future__ import annotations

import math
from collections import Counter
from itertools import combinations

from shapely import union_all

from thesisim.core.config import ConfigModel
from thesisim.core.errors import GeometryError
from thesisim.world.geometry import (
    AccessPoint,
    Aperture,
    Coordinate,
    FloorPlan,
    Room,
    Solid,
    Wall,
    Zone,
    aperture_line,
    contains_position,
    free_space,
    obstacles,
    polygon_components,
)
from thesisim.world.materials import MaterialCatalog


class GeometryIssue(ConfigModel):
    """One validation error: stable code, involved IDs and ENU-meter highlight point."""

    code: str
    element_ids: tuple[str, ...]
    position: Coordinate | None
    message: str


class ValidationReport(ConfigModel):
    """Immutable floor report; counts are geometric, not estimator performance."""

    plan_id: str
    issues: tuple[GeometryIssue, ...]
    free_area_m2: float
    connected_components: int

    @property
    def valid(self) -> bool:
        """Whether all requested floor-level validation checks passed."""
        return not self.issues

    def require_valid(self) -> None:
        """Raise one actionable GeometryError listing all offending elements."""
        if self.issues:
            detail = "; ".join(
                f"{item.code} {item.element_ids}: {item.message}" for item in self.issues
            )
            raise GeometryError(f"Floor {self.plan_id}: {detail}")


def validate_floorplan(
    plan: FloorPlan, materials: MaterialCatalog, body_radius_m: float
) -> ValidationReport:
    """Validate dimensions, materials, openings, overlap, access and room reachability.

    Args:
        plan: Immutable floor geometry in local ENU meters.
        materials: Explicit catalog; unknown material names fail validation.
        body_radius_m: Positive circular body radius in meters, no implicit default.

    Returns:
        Report including element IDs, coordinates and correction suggestions.
        Every workstation/POI must share a connected free-space component with
        the first entrance access point. Each room must have accessible free area.
        An open exterior door/opening is required, but outdoor adjacency is M1b.
    """
    if not math.isfinite(body_radius_m) or body_radius_m <= 0:
        raise GeometryError("body_radius_m must be finite and positive for validation")
    issues: list[GeometryIssue] = []

    def fail(code: str, ids: tuple[str, ...], point: Coordinate | None, message: str) -> None:
        issues.append(GeometryIssue(code=code, element_ids=ids, position=point, message=message))

    elements: tuple[Wall | Aperture | Solid | Room | Zone | AccessPoint, ...] = (
        *plan.walls,
        *plan.apertures,
        *plan.solids,
        *plan.rooms,
        *plan.zones,
        *plan.access_points,
    )
    duplicates = tuple(
        sorted(key for key, count in Counter(e.id for e in elements).items() if count > 1)
    )
    if duplicates:
        fail("duplicate_id", duplicates, None, "Assign a unique ID to every element")
        return ValidationReport(
            plan_id=plan.id, issues=tuple(issues), free_area_m2=0.0, connected_components=0
        )
    wall_by_id = {wall.id: wall for wall in plan.walls}
    known = {material.name for material in materials.materials}
    material_elements: tuple[Wall | Aperture | Solid, ...] = (
        *plan.walls,
        *plan.apertures,
        *plan.solids,
    )
    for item in material_elements:
        if item.material not in known:
            fail("unknown_material", (item.id,), None, f"Add or select material {item.material!r}")
    footprint = plan.footprint.shape()
    tolerance = 1e-8  # Geometry comparison tolerance in meters, not a physical preset.
    for wall in plan.walls:
        if not footprint.buffer(tolerance).covers(wall.line()):
            fail(
                "wall_outside", (wall.id,), wall.start, "Place the wall centerline inside the floor"
            )
    invalid_parent = False
    exterior_open = False
    for aperture in plan.apertures:
        parent = wall_by_id.get(aperture.wall_id)
        if parent is None:
            invalid_parent = True
            fail(
                "unknown_wall",
                (aperture.id,),
                aperture.center,
                f"Select an existing wall, not {aperture.wall_id!r}",
            )
            continue
        line = aperture_line(aperture, parent)
        if not parent.line().buffer(tolerance, cap_style="flat").covers(line):
            fail(
                "aperture_off_wall",
                (aperture.id, parent.id),
                aperture.center,
                "Center the aperture on the wall and keep its full width within the segment",
            )
        if aperture.walkable and footprint.boundary.buffer(tolerance).covers(line):
            exterior_open = True
        if aperture.walkable and aperture.width.value <= 2 * body_radius_m:
            fail(
                "aperture_clearance",
                (aperture.id,),
                aperture.center,
                "Increase opening width beyond the pedestrian diameter",
            )
    if not exterior_open:
        fail(
            "no_exterior_opening",
            (plan.id,),
            None,
            "Provide an open door/opening on the exterior boundary",
        )
    if invalid_parent:
        return ValidationReport(
            plan_id=plan.id, issues=tuple(issues), free_area_m2=0.0, connected_components=0
        )
    for first, second in combinations(plan.apertures, 2):
        if first.wall_id == second.wall_id:
            wall = wall_by_id[first.wall_id]
            if (
                aperture_line(first, wall).intersection(aperture_line(second, wall)).length
                > tolerance
            ):
                fail(
                    "overlapping_apertures",
                    (first.id, second.id),
                    first.center,
                    "Separate overlapping door/window/opening spans",
                )
    geometry = obstacles(plan)
    solid_ids = {solid.id for solid in plan.solids}
    barriers = union_all([shape for id_, shape in geometry.items() if id_ not in solid_ids])
    for solid in plan.solids:
        shape = solid.footprint.shape()
        point = shape.representative_point()
        location = (float(point.x), float(point.y))
        if not footprint.covers(shape):
            fail("solid_outside", (solid.id,), location, "Move furniture/column inside the floor")
        if shape.intersection(barriers).area > tolerance**2:
            touching = tuple(
                key
                for key, barrier in geometry.items()
                if key not in solid_ids and shape.intersection(barrier).area > tolerance**2
            )
            fail(
                "solid_wall_overlap",
                (solid.id, *touching),
                location,
                "Separate furniture/column from walls, windows and closed doors",
            )
    for solid_a, solid_b in combinations(plan.solids, 2):
        if solid_a.footprint.shape().intersection(solid_b.footprint.shape()).area > tolerance**2:
            point = solid_a.footprint.shape().representative_point()
            fail(
                "solid_overlap",
                (solid_a.id, solid_b.id),
                (float(point.x), float(point.y)),
                "Move or resize overlapping furniture/columns",
            )
    for room_a, room_b in combinations(plan.rooms, 2):
        if room_a.footprint.shape().intersection(room_b.footprint.shape()).area > tolerance**2:
            fail("room_overlap", (room_a.id, room_b.id), None, "Separate semantic room footprints")
    free = free_space(plan, body_radius_m)
    components = polygon_components(free)
    entries = [item for item in plan.access_points if item.kind == "entrance"]
    if not entries:
        fail(
            "no_entrance_point", (plan.id,), None, "Add a reachable interior entrance access point"
        )
    root = next(
        (part for part in components if entries and contains_position(part, entries[0].position)),
        None,
    )
    all_obstacles = union_all(list(geometry.values()))
    for access in plan.access_points:
        if root is None or not contains_position(root, access.position):
            fail(
                "unreachable_access",
                (access.id,),
                access.position,
                "Move the point into entrance-connected free space or remove the blockage",
            )
        if access.clearance is not None:
            clearance = access.clearance.shape()
            if (
                not footprint.covers(clearance)
                or clearance.intersection(all_obstacles).area > tolerance**2
            ):
                fail(
                    "clearance_blocked",
                    (access.id,),
                    access.position,
                    "Keep the declared circulation polygon inside the floor and free of obstacles",
                )
    for room in plan.rooms:
        shape = room.footprint.shape()
        point = shape.representative_point()
        location = (float(point.x), float(point.y))
        if not footprint.covers(shape):
            fail("room_outside", (room.id,), location, "Fit the room inside the floor footprint")
        if root is None or shape.intersection(root).area <= tolerance**2:
            fail("unreachable_room", (room.id,), location, "Provide a body-clear route to the room")
    return ValidationReport(
        plan_id=plan.id,
        issues=tuple(issues),
        free_area_m2=float(free.area),
        connected_components=len(components),
    )
