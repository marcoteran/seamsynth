"""Serializable local-ENU primitives and body-radius free-space construction."""

from __future__ import annotations

import math
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator
from shapely import LineString, MultiPolygon, Point, Polygon, union_all
from shapely.geometry.base import BaseGeometry

from thesisim.core.config import ConfigModel
from thesisim.core.errors import GeometryError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.world.materials import quantity

Coordinate = tuple[float, float]
Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")]


class Polygon2(ConfigModel):
    """Simple polygon exterior/holes in local ENU meters, with design provenance.

    Rings may be unclosed; Shapely closes them. No automatic topology repair
    is allowed because repairing a self-intersection can change the walkable map.
    """

    exterior: tuple[Coordinate, ...] = Field(min_length=3)
    holes: tuple[tuple[Coordinate, ...], ...] = ()
    provenance: Provenance

    @model_validator(mode="after")
    def valid_polygon(self) -> Self:
        """Reject self-intersections, collapsed rings and misplaced holes."""
        from shapely.validation import explain_validity

        if any(len(ring) < 3 for ring in self.holes):
            raise ValueError("Polygon holes need at least three vertices")
        polygon = self.shape()
        if not polygon.is_valid or polygon.is_empty or polygon.area <= 0:
            raise ValueError(
                f"Invalid ENU polygon: {explain_validity(polygon)}; correct its vertices"
            )
        return self

    def shape(self) -> Polygon:
        """Return a new Shapely polygon in ENU meters (area in square meters)."""
        return Polygon(self.exterior, self.holes)


class Wall(ConfigModel):
    """Wall centerline, thickness in meters and named RF material."""

    id: Identifier
    start: Coordinate
    end: Coordinate
    thickness: PhysicalParameter
    material: Identifier

    @model_validator(mode="after")
    def valid_wall(self) -> Self:
        """Reject zero-length centerlines and nonpositive/wrong-unit thickness."""
        quantity(self.thickness, "m", positive=True)
        if self.start == self.end:
            raise ValueError(f"Wall {self.id}: start and end must differ")
        return self

    def line(self) -> LineString:
        """Return the wall centerline in ENU meters."""
        return LineString((self.start, self.end))


class Aperture(ConfigModel):
    """Door, window or opening centered on a parent wall, width in meters.

    Windows always block walking. Only doors have state; locked/closed block.
    The width is the geometric opening, not a door-leaf swing simulation.
    """

    id: Identifier
    wall_id: Identifier
    kind: Literal["door", "window", "opening"]
    center: Coordinate
    width: PhysicalParameter
    material: Identifier
    state: Literal["open", "closed", "locked"] | None = None

    @model_validator(mode="after")
    def valid_aperture(self) -> Self:
        """Require explicit door state and prohibit state for windows/openings."""
        quantity(self.width, "m", positive=True)
        if (self.kind == "door") != (self.state is not None):
            raise ValueError("Only doors require state=open/closed/locked; other kinds omit state")
        return self

    @property
    def walkable(self) -> bool:
        """Whether the aperture admits a pedestrian, before body-clearance checks."""
        return self.kind == "opening" or (self.kind == "door" and self.state == "open")


class Solid(ConfigModel):
    """Nonwalkable furniture/column polygon, RF material and dipole moment magnitude.

    Moment uses A m2; its physical plausibility is not established by this type.
    M3 will define the vector orientation and field calculation.
    """

    id: Identifier
    kind: Literal[
        "desk",
        "chair",
        "meeting_table",
        "cabinet",
        "metal_shelving",
        "sofa",
        "kitchen_counter",
        "plant",
        "printer",
        "server_rack",
        "refrigerator",
        "column",
    ]
    footprint: Polygon2
    material: Identifier
    magnetic_moment: PhysicalParameter
    walkable: Literal[False] = False

    @model_validator(mode="after")
    def valid_moment(self) -> Self:
        """Reject negative magnetic moments and incorrect SI units."""
        quantity(self.magnetic_moment, "A m2")
        return self


class Room(ConfigModel):
    """Named semantic floor area; the free-space layer determines walking access."""

    id: Identifier
    name: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    footprint: Polygon2


class Zone(ConfigModel):
    """Semantic polygon in ENU meters; overlapping tags do not imply sensor truth access."""

    id: Identifier
    footprint: Polygon2
    tags: tuple[str, ...] = Field(min_length=1)


class AccessPoint(ConfigModel):
    """Required reachable point, optionally with a minimum-clearance polygon.

    Position is ENU meters. An entrance point is placed inside the building,
    not on its footprint boundary. Workstation points are beside chairs, never
    inside nonwalkable furniture. Clearance polygons specify circulation space.
    """

    id: Identifier
    position: Coordinate
    kind: Literal["entrance", "workstation", "poi"]
    clearance: Polygon2 | None = None


class FloorPlan(ConfigModel):
    """Immutable physical floor plan in one ENU frame; no sensor/truth fields.

    Cross-element validation is explicit via validate_floorplan, which returns
    element IDs and coordinates for UI highlighting rather than repairing data.
    """

    id: Identifier
    footprint: Polygon2
    walls: tuple[Wall, ...] = ()
    apertures: tuple[Aperture, ...] = ()
    solids: tuple[Solid, ...] = ()
    rooms: tuple[Room, ...] = ()
    zones: tuple[Zone, ...] = ()
    access_points: tuple[AccessPoint, ...] = ()


def aperture_line(aperture: Aperture, wall: Wall) -> LineString:
    """Return an aperture centerline parallel to its parent wall, in ENU meters."""
    dx, dy = wall.end[0] - wall.start[0], wall.end[1] - wall.start[1]
    scale = aperture.width.value / (2 * math.hypot(dx, dy))
    x, y = aperture.center
    return LineString(((x - dx * scale, y - dy * scale), (x + dx * scale, y + dy * scale)))


def obstacles(plan: FloorPlan) -> dict[str, BaseGeometry]:
    """Build wall pieces, windows, closed doors and solids in square-meter geometry.

    All aperture cuts preserve their own material identities. Unknown parent
    walls raise GeometryError; validate cross-element geometry before routing.
    """
    walls = {wall.id: wall for wall in plan.walls}
    result: dict[str, BaseGeometry] = {}
    cuts: dict[str, list[BaseGeometry]] = {wall.id: [] for wall in plan.walls}
    for aperture in plan.apertures:
        if aperture.wall_id not in walls:
            raise GeometryError(f"{aperture.id}: unknown wall {aperture.wall_id}")
        wall = walls[aperture.wall_id]
        line = aperture_line(aperture, wall)
        # Cut slightly beyond wall faces: numerical tolerance, not a physical gap.
        cuts[wall.id].append(line.buffer(wall.thickness.value / 2 + 1e-9, cap_style="flat"))
        if not aperture.walkable:
            result[aperture.id] = line.buffer(wall.thickness.value / 2, cap_style="flat")
    for wall in plan.walls:
        result[wall.id] = (
            wall.line()
            .buffer(wall.thickness.value / 2, cap_style="flat")
            .difference(union_all(cuts[wall.id]))
        )
    for solid in plan.solids:
        result[solid.id] = solid.footprint.shape()
    return result


def free_space(plan: FloorPlan, body_radius_m: float) -> BaseGeometry:
    """Conservatively erode floor limits and inflate obstacles for a circular body.

    Args:
        plan: Cross-element-validated floor geometry in ENU meters.
        body_radius_m: Nonnegative body radius in meters, finite (no hidden default).

    Returns:
        Polygon/MultiPolygon/empty geometry for legal body-center positions.
        Numerical arc approximation is circumscribed, never less than the radius.
    """
    if not math.isfinite(body_radius_m) or body_radius_m < 0:
        raise GeometryError("body_radius_m must be finite and nonnegative")
    segments = 16
    radius = body_radius_m / math.cos(math.pi / (4 * segments))
    blocked = union_all(list(obstacles(plan).values()))
    return (
        plan.footprint.shape()
        .buffer(-radius, quad_segs=segments)
        .difference(blocked.buffer(radius, quad_segs=segments))
    )


def polygon_components(geometry: BaseGeometry) -> tuple[Polygon, ...]:
    """Return nonempty polygon components for connectivity tests (no coordinate snapping)."""
    if geometry.is_empty:
        return ()
    if isinstance(geometry, Polygon):
        return (geometry,)
    if isinstance(geometry, MultiPolygon):
        return tuple(geometry.geoms)
    raise GeometryError(f"Expected polygonal free space, got {geometry.geom_type}")


def contains_position(geometry: BaseGeometry, position: Coordinate) -> bool:
    """Test inclusion of an ENU body-center point, including a legal boundary."""
    return bool(geometry.covers(Point(position)))
