"""Editable POI routes and collision-certified polylines; not timestamped truth."""

from __future__ import annotations

import json
import math
from importlib.resources import files
from pathlib import Path
from typing import Self

import yaml
from pydantic import Field, model_validator
from shapely import LineString, Point

from thesisim.core.config import ConfigModel, load_config
from thesisim.core.errors import PlanningError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.pedestrian.navigation import NavigationMesh
from thesisim.world.composition import World, WorldProject, compose_world, validate_world
from thesisim.world.geometry import Coordinate, FloorPlan, Identifier, polygon_components
from thesisim.world.materials import quantity
from thesisim.world.project import load_world_project


class Waypoint(ConfigModel):
    """One ordered stop in local ENU meters, with optional dwell and ENU yaw.

    A missing dwell means no dwell, not a hidden positive physical default.
    Heading uses radians in [-pi, pi], zero east and counterclockwise positive.
    Position provenance describes the geometry derivation or the user's choice.
    """

    id: Identifier
    position: Coordinate
    provenance: Provenance
    dwell: PhysicalParameter | None = None
    dwell_heading: PhysicalParameter | None = None

    @model_validator(mode="after")
    def valid_units(self) -> Self:
        """Validate seconds/radians, nonnegative dwell and optional heading semantics."""
        if self.dwell is not None:
            quantity(self.dwell, "s")
        if self.dwell_heading is not None:
            if self.dwell_heading.unit != "rad" or abs(self.dwell_heading.value) > math.pi:
                raise ValueError("dwell_heading must use rad in [-pi, pi], ENU yaw")
            if self.dwell is None or self.dwell.value == 0:
                raise ValueError("dwell_heading requires a positive dwell in seconds")
        return self


class RouteConfig(ConfigModel):
    """Ordered immutable waypoint list; positions may repeat, IDs may not."""

    waypoints: tuple[Waypoint, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        """Reject ambiguous stop IDs; duplicates in position represent valid returns."""
        ids = [p.id for p in self.waypoints]
        if len(ids) != len(set(ids)):
            raise ValueError("Waypoint IDs must be unique; rename repeated visits")
        return self


class RouteProject(WorldProject):
    """Schema-1 S1 world and explicit route project; no simulated sensor/truth log."""

    route: RouteConfig


class RoutePreset(ConfigModel):
    """Dwell assumptions in seconds and provenance of the default geometry policy."""

    workstation_dwell: PhysicalParameter
    meeting_dwell: PhysicalParameter
    kitchenette_dwell: PhysicalParameter
    geometry_provenance: Provenance

    @model_validator(mode="after")
    def valid_dwells(self) -> Self:
        """Check all dwell units and signs without inventing physical defaults."""
        for parameter in (self.workstation_dwell, self.meeting_dwell, self.kitchenette_dwell):
            quantity(parameter, "s")
        return self


class PlannedLeg(ConfigModel):
    """Certified ENU polyline between two stop IDs; length in meters, no time base."""

    start_id: Identifier
    end_id: Identifier
    points: tuple[Coordinate, ...] = Field(min_length=1)
    length_m: float = Field(ge=0)


class PlannedRoute(ConfigModel):
    """Immutable planning product, not a sensor log or dynamic ground-truth state."""

    route: RouteConfig
    legs: tuple[PlannedLeg, ...]
    triangle_count: int = Field(ge=1)

    @property
    def length_m(self) -> float:
        """Total planned travel length in ENU meters, excluding stationary dwell."""
        return sum(leg.length_m for leg in self.legs)

    @property
    def dwell_s(self) -> float:
        """Configured dwell seconds, including first/final stops; not elapsed motion time."""
        return sum(p.dwell.value for p in self.route.waypoints if p.dwell is not None)


def default_route(world: World, preset: RoutePreset | None = None) -> RouteConfig:
    """Derive the A → canyon → crosswalk → B office tour from validated geometry.

    Named default-office room/door IDs must exist. Custom worlds can instead
    supply explicit RouteConfig waypoints. All derived points are checked in
    free space. Workstation poses are beside chairs, not a seated-body model.
    """
    validate_world(world).require_valid()
    if preset is None:
        raw = yaml.safe_load(files("thesisim.presets").joinpath("route.yaml").read_text("utf-8"))
        preset = RoutePreset.model_validate_json(json.dumps(raw))
    free = world.free_space()
    stops: list[Waypoint] = []

    def add(id_: str, position: Coordinate, dwell: PhysicalParameter | None = None) -> None:
        if not free.covers(Point(position)):
            raise PlanningError(
                f"Default stop {id_} at {position} is blocked; edit the route/world"
            )
        stops.append(
            Waypoint(id=id_, position=position, provenance=preset.geometry_provenance, dwell=dwell)
        )

    def door(building: FloorPlan, suffix: str, visit: str = "") -> None:
        id_ = f"{building.id}-{suffix}"
        aperture = next((a for a in building.apertures if a.id == id_ and a.walkable), None)
        if aperture is None:
            raise PlanningError(f"Default tour requires open door {id_}; provide a custom route")
        add(id_ + visit, aperture.center)

    def room(building: FloorPlan, kind: str, dwell: PhysicalParameter) -> None:
        area = next((r for r in building.rooms if r.kind == kind), None)
        if area is None:
            raise PlanningError(
                f"Default tour needs a {kind} room in {building.id}; provide a custom route"
            )
        candidates = polygon_components(area.footprint.shape().intersection(free))
        if not candidates:
            raise PlanningError(f"Room {area.id} has no body-center free area")
        # Largest component, normalized WKB breaks equal-area ties reproducibly.
        selected = sorted(candidates, key=lambda p: (-p.area, p.normalize().wkb))[0]
        point = selected.representative_point()
        add(f"{area.id}-visit", (point.x, point.y), dwell)

    def access(building: FloorPlan, kind: str, dwell: PhysicalParameter | None = None) -> None:
        point = next((p for p in building.access_points if p.kind == kind), None)
        if point is None:
            raise PlanningError(
                f"Default tour needs {kind} access in {building.id}; provide a custom route"
            )
        add(point.id, point.position, dwell)

    a, b = world.buildings
    access(a, "workstation", preset.workstation_dwell)
    door(a, "meeting-door")
    room(a, "meeting", preset.meeting_dwell)
    door(a, "meeting-door", "-return")
    door(a, "kitchenette-door")
    room(a, "kitchenette", preset.kitchenette_dwell)
    door(a, "kitchenette-door", "-return")
    door(a, "lobby-door")
    access(a, "entrance")
    door(a, "entrance")
    for tag in ("urban_canyon", "crosswalk"):
        zone = next((z for z in world.outdoor.zones if tag in z.tags), None)
        if zone is None:
            raise PlanningError(f"Default tour needs outdoor {tag}; provide a custom route")
        candidates = polygon_components(zone.footprint.shape().intersection(free))
        if not candidates:
            raise PlanningError(f"Default zone {zone.id} has no walkable body-center area")
        point = sorted(candidates, key=lambda p: (-p.area, p.normalize().wkb))[
            0
        ].representative_point()
        add(f"tour-{tag}", (point.x, point.y))
    door(b, "entrance")
    access(b, "entrance")
    door(b, "lobby-door")
    access(b, "workstation", preset.workstation_dwell)
    door(b, "meeting-door")
    room(b, "meeting", preset.meeting_dwell)
    return RouteConfig(waypoints=tuple(stops))


def plan_route(world: World, route: RouteConfig) -> PlannedRoute:
    """Validate the world, plan all ordered legs and certify every complete segment.

    Invalid waypoint messages include ID and coordinates for later GUI highlights.
    No path is returned on failure, no input is repaired or changed in place.
    """
    validate_world(world).require_valid()
    mesh = NavigationMesh.build(world.free_space())
    for stop in route.waypoints:
        try:
            mesh.locate(stop.position)
        except PlanningError as exc:
            raise PlanningError(f"Waypoint {stop.id}: {exc}") from exc
    legs: list[PlannedLeg] = []
    for start, end in zip(route.waypoints, route.waypoints[1:]):
        try:
            points = mesh.path(start.position, end.position)
        except PlanningError as exc:
            raise PlanningError(f"Route leg {start.id} → {end.id}: {exc}") from exc
        length = 0.0 if len(points) == 1 else float(LineString(points).length)
        legs.append(PlannedLeg(start_id=start.id, end_id=end.id, points=points, length_m=length))
    return PlannedRoute(route=route, legs=tuple(legs), triangle_count=len(mesh.triangles))


def load_route_project(path: Path | None = None) -> RouteProject:
    """Load an explicit full route YAML or derive the default from the shipped world.

    Use core.save_project to save the derived immutable config for later editing;
    no output is created by this loader. Geometry uses ENU meters throughout.
    """
    if path is not None:
        return load_config(path, RouteProject)
    project = load_world_project()
    world = compose_world(project.world)
    return RouteProject(**project.model_dump(), route=default_route(world))
