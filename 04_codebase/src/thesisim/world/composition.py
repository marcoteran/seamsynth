"""Composition and validation of two offices joined only by sidewalk/crosswalk space."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal, Self

from pydantic import Field, model_validator
from shapely import Point, union_all
from shapely.geometry.base import BaseGeometry

from thesisim.core.config import ConfigModel, ProjectConfig, Seed
from thesisim.core.errors import GeometryError
from thesisim.world.geodesy import GeodesyPreset
from thesisim.world.geometry import (
    Coordinate,
    FloorPlan,
    Polygon2,
    Zone,
    aperture_line,
    obstacles,
    polygon_components,
)
from thesisim.world.materials import MaterialCatalog
from thesisim.world.office_generator import OfficeConfig, generate_office, rectangle
from thesisim.world.outdoor import Outdoor, StreetConfig, generate_street
from thesisim.world.validation import GeometryIssue, ValidationReport, validate_floorplan


BuildingId = Literal["A", "B"]


def _unset(value: object) -> bool:
    return value is None


class FloorPlanOverrides(ConfigModel):
    """Explicit floor plans that replace the generated office of a building (M9-FP).

    Each plan is in its building's *local* frame, the frame ``generate_office`` uses
    (meters, entrance wall on y = 0, interior toward +y); ``compose_world`` then places it
    exactly like a generated floor, so building B is reflected and translated by the
    street geometry. An unset building keeps the seeded office generator. Unset entries
    are omitted from every dump, so a project without overrides saves, hashes and replays
    byte-identically to a project written before this section existed (ADR-067).
    """

    a: FloorPlan | None = Field(default=None, exclude_if=_unset)
    b: FloorPlan | None = Field(default=None, exclude_if=_unset)

    @model_validator(mode="after")
    def valid_overrides(self) -> Self:
        """Require at least one plan and plan IDs equal to their building letter."""
        if self.a is None and self.b is None:
            raise ValueError("floor_plans needs a plan for building a or b; omit it otherwise")
        for letter, plan in (("A", self.a), ("B", self.b)):
            if plan is not None and plan.id != letter:
                raise ValueError(f"The floor plan of building {letter} must have id {letter!r}")
        return self

    def get(self, building: BuildingId) -> FloorPlan | None:
        """The override of ``building``, or ``None`` when it uses the generator."""
        return self.a if building == "A" else self.b


class WorldConfig(ConfigModel):
    """Complete M1 world specification, independent of simulation/truth/estimators.

    ``floor_plans`` (optional, M9-FP) replaces a generated office by an explicit plan.
    """

    office: OfficeConfig
    street: StreetConfig
    geodesy: GeodesyPreset
    materials: MaterialCatalog
    layout_seed_a: Seed
    layout_seed_b: Seed
    floor_plans: FloorPlanOverrides | None = Field(default=None, exclude_if=_unset)


class WorldProject(ProjectConfig):
    """Schema-1 project extended with a required world; remaining stages are not implemented."""

    world: WorldConfig


class World(ConfigModel):
    """Generated ENU scene; physical map data only, no time-varying truth state."""

    config: WorldConfig
    buildings: tuple[FloorPlan, ...]
    outdoor: Outdoor
    transition_zones: tuple[Zone, ...]

    def free_space(self) -> BaseGeometry:
        """Return conservative whole-world body-center space in ENU meters."""
        radius = self.config.office.body_radius.value / math.cos(math.pi / 64)
        base = union_all(
            [b.footprint.shape() for b in self.buildings]
            + [p.shape() for p in self.outdoor.walkable]
        )
        blocked = union_all(
            [shape for b in self.buildings for shape in obstacles(b).values()]
            + [n.footprint.shape() for n in self.outdoor.neighbors]
        )
        return base.buffer(-radius, quad_segs=16).difference(blocked.buffer(radius, quad_segs=16))


def transform_floor(plan: FloorPlan, transform: Callable[[Coordinate], Coordinate]) -> FloorPlan:
    """Apply a rigid coordinate transform to every physical/access polygon and segment.

    Caller supplies a distance-preserving ENU transform; generated B uses a
    reflection and translation. Result is fully reconstructed through validators.
    """

    def polygon(poly: Polygon2) -> Polygon2:
        return Polygon2(
            exterior=tuple(transform(p) for p in poly.exterior),
            holes=tuple(tuple(transform(p) for p in ring) for ring in poly.holes),
            provenance=poly.provenance,
        )

    return FloorPlan(
        id=plan.id,
        footprint=polygon(plan.footprint),
        walls=tuple(
            type(w)(**{**w.model_dump(), "start": transform(w.start), "end": transform(w.end)})
            for w in plan.walls
        ),
        apertures=tuple(
            type(a)(**{**a.model_dump(), "center": transform(a.center)}) for a in plan.apertures
        ),
        solids=tuple(
            type(s)(**{**s.model_dump(), "footprint": polygon(s.footprint)}) for s in plan.solids
        ),
        rooms=tuple(
            type(r)(**{**r.model_dump(), "footprint": polygon(r.footprint)}) for r in plan.rooms
        ),
        zones=tuple(
            type(z)(**{**z.model_dump(), "footprint": polygon(z.footprint)}) for z in plan.zones
        ),
        access_points=tuple(
            type(p)(
                **{
                    **p.model_dump(),
                    "position": transform(p.position),
                    "clearance": None if p.clearance is None else polygon(p.clearance),
                }
            )
            for p in plan.access_points
        ),
    )


def building_frame(
    config: WorldConfig, building: BuildingId
) -> tuple[Callable[[Coordinate], Coordinate], Callable[[Coordinate], Coordinate]]:
    """``(to_world, to_local)`` rigid maps of one building's local frame, in meters.

    A is placed as generated (identity); B is reflected about y = 0 and translated by
    the street's building offset and sidewalk/road separation. Both maps are exact
    inverses (the reflection is an involution).
    """
    if building == "A":
        return (lambda p: p), (lambda p: p)
    separation = 2 * config.street.sidewalk_width.value + config.street.road_width.value
    offset = config.street.building_offset.value
    return (
        lambda p: (p[0] + offset, -separation - p[1]),
        lambda p: (p[0] - offset, -separation - p[1]),
    )


def local_plan(config: WorldConfig, building: BuildingId) -> FloorPlan:
    """The building's floor plan in its local frame: the override, or the generated office."""
    override = None if config.floor_plans is None else config.floor_plans.get(building)
    if override is not None:
        return override
    seed = config.layout_seed_a if building == "A" else config.layout_seed_b
    return generate_office(config.office, seed, building, config.materials)


def compose_world(config: WorldConfig, *, validate: bool = True) -> World:
    """Generate (or take the explicit) A/B floors, street and transition bands; validate.

    ``validate=False`` is for editors only: it returns the composed geometry even when
    ``validate_world`` would report issues, so a half-drawn plan can be shown with its
    issues highlighted. Every simulation path keeps the default and refuses such a world.
    """
    a = local_plan(config, "A")
    b = transform_floor(local_plan(config, "B"), building_frame(config, "B")[0])
    outdoor = generate_street(config.street, config.office.width.value)
    band = config.street.transition_width.value
    zones: list[Zone] = []
    for building in (a, b):
        door = next(
            (aperture for aperture in building.apertures if aperture.id.endswith("-entrance")),
            None,
        )
        if door is None:
            raise GeometryError(
                f"Building {building.id} needs an entrance door whose id ends with "
                "'-entrance' (it anchors the transition zone); add or rename one"
            )
        x, y = door.center
        zones.append(
            Zone(
                id=f"transition-{building.id}",
                tags=("entrance", f"transition_{building.id}"),
                footprint=rectangle(
                    x - band,
                    y - band,
                    2 * band,
                    2 * band,
                    config.street.transition_width.provenance,
                ),
            )
        )
    world = World(config=config, buildings=(a, b), outdoor=outdoor, transition_zones=tuple(zones))
    if validate:
        validate_world(world).require_valid()
    return world


def validate_world(world: World) -> ValidationReport:
    """Check whole-world collisions, road exclusion and exterior-door/workstation connectivity."""
    issues: list[GeometryIssue] = []
    radius = world.config.office.body_radius.value
    for building in world.buildings:
        issues.extend(validate_floorplan(building, world.config.materials, radius).issues)
    if issues:
        return ValidationReport(
            plan_id="world", issues=tuple(issues), free_area_m2=0.0, connected_components=0
        )
    if len(world.buildings) != 2:
        raise GeometryError("World requires exactly two buildings A and B")
    a, b = world.buildings
    outdoor_zones = {zone.id: zone for zone in world.outdoor.zones}
    if len(outdoor_zones) != len(world.outdoor.zones):
        issues.append(
            GeometryIssue(
                code="duplicate_zone",
                element_ids=(),
                position=None,
                message="Outdoor zone IDs must be unique",
            )
        )
    for quality in world.outdoor.quality_zones:
        if outdoor_zones.get(quality.zone.id) != quality.zone:
            issues.append(
                GeometryIssue(
                    code="quality_zone_mismatch",
                    element_ids=(quality.zone.id,),
                    position=None,
                    message="Keep quality and semantic zone geometry identical",
                )
            )
    if a.id == b.id:
        issues.append(
            GeometryIssue(
                code="duplicate_building",
                element_ids=(a.id,),
                position=None,
                message="Building IDs must be unique",
            )
        )
    if a.footprint.shape().intersection(b.footprint.shape()).area > 1e-10:
        issues.append(
            GeometryIssue(
                code="building_overlap",
                element_ids=(a.id, b.id),
                position=None,
                message="Increase building separation or change footprints",
            )
        )
    for neighbor in world.outdoor.neighbors:
        for building in world.buildings:
            if neighbor.footprint.shape().intersection(building.footprint.shape()).area > 1e-10:
                issues.append(
                    GeometryIssue(
                        code="neighbor_overlap",
                        element_ids=(neighbor.id, building.id),
                        position=None,
                        message="Move neighboring footprint off the office",
                    )
                )
    free = world.free_space()
    components = polygon_components(free)
    entries = [p for p in a.access_points if p.kind == "entrance"]
    connected = next(
        (p for p in components if entries and p.covers(Point(entries[0].position))), None
    )
    for building in world.buildings:
        for access in building.access_points:
            if connected is None or not connected.covers(Point(access.position)):
                issues.append(
                    GeometryIssue(
                        code="world_unreachable",
                        element_ids=(access.id,),
                        position=access.position,
                        message="Connect this access point through exterior doors and the crosswalk",
                    )
                )
        walls = {wall.id: wall for wall in building.walls}
        exterior = [
            door
            for door in building.apertures
            if door.walkable
            and building.footprint.shape()
            .boundary.buffer(1e-8)
            .covers(aperture_line(door, walls[door.wall_id]))
        ]
        if not any(
            connected is not None and connected.covers(Point(door.center)) for door in exterior
        ):
            issues.append(
                GeometryIssue(
                    code="exterior_disconnected",
                    element_ids=(building.id,),
                    position=None,
                    message="Connect an open exterior doorway to the outdoor walkable area",
                )
            )
    crosswalks = union_all(
        [z.footprint.shape() for z in world.outdoor.zones if "crosswalk" in z.tags]
    )
    forbidden_road = world.outdoor.road.shape().difference(crosswalks)
    if free.intersection(forbidden_road).area > 1e-10:
        issues.append(
            GeometryIssue(
                code="road_walkable",
                element_ids=("road",),
                position=None,
                message="Remove walkable geometry from road outside crosswalks",
            )
        )
    return ValidationReport(
        plan_id="world",
        issues=tuple(issues),
        free_area_m2=float(free.area),
        connected_components=len(components),
    )
