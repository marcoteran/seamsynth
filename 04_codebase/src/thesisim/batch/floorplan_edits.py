"""Free-form floor-plan edits for the World tab (M9 block 5, M9-FP, ADR-067); no Qt.

A building switches to free-form drawing by copying its generated office into the
optional ``world.floor_plans`` override (``start_free_form``); from then on walls,
doors, windows, openings and furniture are added, dragged, re-materialled and removed
here, and ``use_generator`` returns the building to the seeded office generator.

Every function takes a saved ``InertialProject`` and returns a new, fully revalidated
project, or raises ``ConfigError`` with a message the editor shows inline. Positions
and drag offsets are *world* ENU meters (what the map shows); the override is stored in
the building's local frame (``building_frame``), so building B stays reflected and
placed by the street exactly like a generated B. Schema errors reject an edit; cross-
element problems (overlaps, clearance, reachability) are left to ``world_check``, whose
issues the map overlays, because a half-drawn plan is legitimately invalid. Drawn
elements carry an explicit ``declared_assumption`` provenance: a drawing is a user
assumption, never a surveyed plan. Everything here is synthetic configuration (E0).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, get_args

from shapely import LineString, Point

from thesisim.batch import project_edits as edits
from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.sensors.project import InertialProject
from thesisim.world.composition import BuildingId, building_frame, local_plan, transform_floor
from thesisim.world.geometry import Coordinate, FloorPlan, Solid, aperture_line

BUILDINGS: tuple[BuildingId, ...] = ("A", "B")
APERTURE_KINDS = ("door", "window", "opening")
DOOR_STATES = ("open", "closed", "locked")
SOLID_KINDS: tuple[str, ...] = get_args(Solid.model_fields["kind"].annotation)
"""Furniture and column kinds of the schema (``Solid.kind``), in schema order."""
WALL_PICK_M = 0.5
"""Largest distance [m] from a wall centerline at which a click places an aperture."""
DRAW_NOTE = "Drawn in the thesisim GUI floor-plan editor (user assumption, not a surveyed plan)."
ElementKind = Literal["wall", "aperture", "solid", "access_point", "room", "zone"]


def _provenance(note: str = DRAW_NOTE) -> Provenance:
    return Provenance(kind="declared_assumption", note=note)


def _quantity(value: float, unit: str, what: str, *, positive: bool = True) -> dict[str, Any]:
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        sign = "positive" if positive else "nonnegative"
        raise ConfigError(f"{what} must be a finite {sign} number of {unit}")
    return PhysicalParameter(value=float(value), unit=unit, provenance=_provenance()).model_dump()


def _finite(point: Coordinate) -> Coordinate:
    x, y = float(point[0]), float(point[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ConfigError("Positions must be finite ENU coordinates in meters")
    return x, y


def _building(building: str) -> BuildingId:
    if building not in BUILDINGS:
        raise ConfigError(f"Unknown building {building!r}; choose A or B")
    return building


# ---------------------------------------------------------------------- frames and state
def is_free_form(project: InertialProject, building: str) -> bool:
    """Whether ``building`` uses an explicit drawn plan instead of the office generator."""
    overrides = project.world.floor_plans
    return overrides is not None and overrides.get(_building(building)) is not None


def to_world(project: InertialProject, building: str, point: Coordinate) -> Coordinate:
    """Map a point of the building's local frame to world ENU meters."""
    return building_frame(project.world, _building(building))[0](point)


def to_local(project: InertialProject, building: str, point: Coordinate) -> Coordinate:
    """Map a world ENU point [m] to the building's local frame."""
    return building_frame(project.world, _building(building))[1](_finite(point))


def world_plan(project: InertialProject, building: str) -> FloorPlan:
    """The building's current plan (drawn or generated) in world ENU meters."""
    b = _building(building)
    return transform_floor(local_plan(project.world, b), building_frame(project.world, b)[0])


def _set_plan(
    project: InertialProject, building: BuildingId, plan: FloorPlan | None
) -> InertialProject:
    raw = project.model_dump()
    overrides = dict(raw["world"].get("floor_plans") or {})
    key = building.lower()
    if plan is None:
        overrides.pop(key, None)
    else:
        overrides[key] = plan.model_dump()
    if overrides:
        raw["world"]["floor_plans"] = overrides
    else:
        raw["world"].pop("floor_plans", None)
    return edits._rebuild(raw)


def start_free_form(project: InertialProject, building: str) -> InertialProject:
    """Copy the generated office of ``building`` into an editable explicit plan.

    The composed world is unchanged by this edit alone (same geometry, same IDs, the
    generator's provenance kept); only the project now stores the plan explicitly.
    """
    b = _building(building)
    if is_free_form(project, b):
        raise ConfigError(f"Building {b} already uses a drawn floor plan")
    return _set_plan(project, b, local_plan(project.world, b))


def use_generator(project: InertialProject, building: str) -> InertialProject:
    """Discard the drawn plan of ``building``; the seeded office generator applies again."""
    b = _building(building)
    if not is_free_form(project, b):
        raise ConfigError(f"Building {b} already uses the office generator")
    return _set_plan(project, b, None)


def _edit_plan(
    project: InertialProject, building: str, change: Callable[[dict[str, Any]], None]
) -> InertialProject:
    """Apply ``change`` to the dump of the drawn plan (local frame) and revalidate."""
    b = _building(building)
    overrides = project.world.floor_plans
    plan = None if overrides is None else overrides.get(b)
    if plan is None:
        raise ConfigError(f"Switch building {b} to free-form drawing first")
    raw = plan.model_dump()
    change(raw)
    return _set_plan(project, b, edits._rebuild_as(FloorPlan, raw))


def _require_material(project: InertialProject, material: str) -> None:
    names = [m.name for m in project.world.materials.materials]
    if material not in names:
        raise ConfigError(f"Unknown material {material!r}; choose one of {names}")


def new_element_id(plan: FloorPlan, building: str, prefix: str) -> str:
    """Smallest unused ID ``<building>-<prefix>-<n>`` among every element of ``plan``."""
    used = {e.id for e in element_list(plan)}
    n = 1
    while f"{building}-{prefix}-{n}" in used:
        n += 1
    return f"{building}-{prefix}-{n}"


# ---------------------------------------------------------------------- listing and picking
@dataclass(frozen=True)
class Element:
    """One selectable element of a plan: ID, kind, a short label and an anchor point."""

    id: str
    kind: ElementKind
    label: str
    anchor: Coordinate


def element_list(plan: FloorPlan) -> list[Element]:
    """Every selectable element of ``plan`` with its anchor (in the plan's own frame)."""
    out: list[Element] = []
    for wall in plan.walls:
        mid = ((wall.start[0] + wall.end[0]) / 2, (wall.start[1] + wall.end[1]) / 2)
        out.append(
            Element(wall.id, "wall", f"wall {wall.material} {wall.thickness.value:g} m", mid)
        )
    for a in plan.apertures:
        state = f" {a.state}" if a.state else ""
        out.append(Element(a.id, "aperture", f"{a.kind}{state} {a.width.value:g} m", a.center))
    for s in plan.solids:
        c = s.footprint.shape().centroid
        out.append(Element(s.id, "solid", f"{s.kind} ({s.material})", (c.x, c.y)))
    for p in plan.access_points:
        out.append(Element(p.id, "access_point", f"access point ({p.kind})", p.position))
    for r in plan.rooms:
        c = r.footprint.shape().representative_point()
        out.append(Element(r.id, "room", f"room {r.name}", (c.x, c.y)))
    for z in plan.zones:
        c = z.footprint.shape().representative_point()
        out.append(Element(z.id, "zone", f"zone {','.join(z.tags)}", (c.x, c.y)))
    return out


def element_at(
    project: InertialProject, building: str, point: Coordinate, tolerance_m: float = 0.3
) -> str | None:
    """ID of the element under a world point: apertures, then furniture, access points
    and walls (rooms and zones are not picked on the map; select them in the list)."""
    plan = world_plan(project, building)
    p = Point(_finite(point))
    walls = {w.id: w for w in plan.walls}
    best: tuple[float, int, str] | None = None

    def consider(distance: float, rank: int, element_id: str) -> None:
        nonlocal best
        if distance <= tolerance_m and (best is None or (rank, distance) < (best[1], best[0])):
            best = (distance, rank, element_id)

    for a in plan.apertures:
        if a.wall_id in walls:
            consider(aperture_line(a, walls[a.wall_id]).distance(p), 0, a.id)
    for s in plan.solids:
        consider(s.footprint.shape().distance(p), 1, s.id)
    for ap in plan.access_points:
        consider(Point(ap.position).distance(p), 2, ap.id)
    for w in plan.walls:
        consider(max(0.0, w.line().distance(p) - w.thickness.value / 2), 3, w.id)
    return None if best is None else best[2]


def snap_point(
    project: InertialProject,
    building: str,
    point: Coordinate,
    *,
    grid_m: float = 0.0,
    vertex_tolerance_m: float = 0.0,
) -> Coordinate:
    """Snap a world point: to the nearest wall end within ``vertex_tolerance_m``, else to
    the building's local grid of pitch ``grid_m`` (0 disables either), in world meters."""
    x, y = _finite(point)
    if vertex_tolerance_m > 0:
        ends = [e for w in world_plan(project, building).walls for e in (w.start, w.end)]
        near = min(ends, key=lambda e: math.dist(e, (x, y)), default=None)
        if near is not None and math.dist(near, (x, y)) <= vertex_tolerance_m:
            return near
    if grid_m > 0:
        lx, ly = to_local(project, building, (x, y))
        snapped = (round(lx / grid_m) * grid_m, round(ly / grid_m) * grid_m)
        return to_world(project, building, snapped)
    return x, y


# ---------------------------------------------------------------------- drawing
def add_wall(
    project: InertialProject,
    building: str,
    start: Coordinate,
    end: Coordinate,
    *,
    thickness_m: float,
    material: str,
) -> InertialProject:
    """Add a wall between two world points with the given thickness [m] and material."""
    _require_material(project, material)
    a, b = to_local(project, building, start), to_local(project, building, end)
    if math.dist(a, b) < 1e-6:
        raise ConfigError("A wall needs two different end points")
    thickness = _quantity(thickness_m, "m", "Wall thickness")

    def change(raw: dict[str, Any]) -> None:
        plan = edits._rebuild_as(FloorPlan, raw)
        wall = {
            "id": new_element_id(plan, building, "wall"),
            "start": a,
            "end": b,
            "thickness": thickness,
            "material": material,
        }
        raw["walls"] = (*raw["walls"], wall)

    return _edit_plan(project, building, change)


def _project_on_wall(start: Coordinate, end: Coordinate, point: Coordinate) -> Coordinate:
    line = LineString((start, end))
    p = line.interpolate(line.project(Point(point)))
    return p.x, p.y


def add_aperture(
    project: InertialProject,
    building: str,
    kind: str,
    point: Coordinate,
    *,
    width_m: float,
    material: str,
    state: str | None = None,
) -> InertialProject:
    """Place a door, window or opening on the wall nearest to a world point.

    The center is the projection of the point onto that wall's centerline; the full width
    must fit inside the wall segment. Doors default to ``open``; other kinds have no state.

    Raises:
        ConfigError: no wall within ``WALL_PICK_M`` of the point, or the opening would
            run past the wall's end.
    """
    if kind not in APERTURE_KINDS:
        raise ConfigError(f"Aperture kind must be one of {APERTURE_KINDS}")
    if kind == "door":
        state = state or "open"
        if state not in DOOR_STATES:
            raise ConfigError(f"Door state must be one of {DOOR_STATES}")
    else:
        state = None
    _require_material(project, material)
    width = _quantity(width_m, "m", "Aperture width")
    local = to_local(project, building, point)
    plan = local_plan(project.world, _building(building))
    candidates = [(w.line().distance(Point(local)) - w.thickness.value / 2, w) for w in plan.walls]
    if not candidates or min(d for d, _ in candidates) > WALL_PICK_M:
        raise ConfigError(f"Click within {WALL_PICK_M:g} m of a wall to place a {kind}")
    wall = min(candidates, key=lambda c: c[0])[1]
    center = _project_on_wall(wall.start, wall.end, local)
    half = width_m / 2
    along = LineString((wall.start, wall.end)).project(Point(center))
    if along < half - 1e-9 or along > wall.line().length - half + 1e-9:
        raise ConfigError(
            f"The {width_m:g} m {kind} runs past an end of wall {wall.id}; "
            "click nearer the middle or reduce the width"
        )

    def change(raw: dict[str, Any]) -> None:
        aperture = {
            "id": new_element_id(plan, building, kind),
            "wall_id": wall.id,
            "kind": kind,
            "center": center,
            "width": width,
            "material": material,
            "state": state,
        }
        raw["apertures"] = (*raw["apertures"], aperture)

    return _edit_plan(project, building, change)


def add_solid(
    project: InertialProject,
    building: str,
    kind: str,
    center: Coordinate,
    *,
    width_m: float,
    depth_m: float,
    material: str,
    magnetic_moment_a_m2: float = 0.0,
) -> InertialProject:
    """Add a rectangular piece of furniture (or a column) centered on a world point.

    Width runs along the building's local x axis and depth along its local y axis. The
    magnetic moment [A m2] is a user assumption (0: no magnetic source).
    """
    if kind not in SOLID_KINDS:
        raise ConfigError(f"Furniture kind must be one of {SOLID_KINDS}")
    _require_material(project, material)
    w = _quantity(width_m, "m", "Furniture width")["value"]
    d = _quantity(depth_m, "m", "Furniture depth")["value"]
    moment = _quantity(magnetic_moment_a_m2, "A m2", "Magnetic moment", positive=False)
    cx, cy = to_local(project, building, center)
    ring = (
        (cx - w / 2, cy - d / 2),
        (cx + w / 2, cy - d / 2),
        (cx + w / 2, cy + d / 2),
        (cx - w / 2, cy + d / 2),
    )
    plan = local_plan(project.world, _building(building))

    def change(raw: dict[str, Any]) -> None:
        solid = {
            "id": new_element_id(plan, building, kind.replace("_", "-")),
            "kind": kind,
            "footprint": {"exterior": ring, "holes": (), "provenance": _provenance().model_dump()},
            "material": material,
            "magnetic_moment": moment,
        }
        raw["solids"] = (*raw["solids"], solid)

    return _edit_plan(project, building, change)


# ---------------------------------------------------------------------- editing
def _find(raw: dict[str, Any], element_id: str) -> tuple[str, int]:
    for section in ("walls", "apertures", "solids", "access_points", "rooms", "zones"):
        for index, item in enumerate(raw[section]):
            if item["id"] == element_id:
                return section, index
    raise ConfigError(f"No element {element_id!r} in this floor plan")


def move_element(
    project: InertialProject, building: str, element_id: str, delta: Coordinate
) -> InertialProject:
    """Drag an element by a world offset [m] (REQ-GUI-013 "drag").

    A wall carries its doors, windows and openings with it; an aperture slides along its
    own wall (its new center is the projection of the dragged center); furniture, access
    points, rooms and zones are translated rigidly.
    """
    dx, dy = _finite(delta)
    if dx == 0 and dy == 0:
        return project
    to_w, to_l = building_frame(project.world, _building(building))

    def shift(p: Coordinate) -> Coordinate:
        x, y = to_w((p[0], p[1]))
        return to_l((x + dx, y + dy))

    def shift_polygon(poly: dict[str, Any]) -> None:
        poly["exterior"] = tuple(shift(p) for p in poly["exterior"])
        poly["holes"] = tuple(tuple(shift(p) for p in ring) for ring in poly["holes"])
        poly["provenance"] = _provenance().model_dump()

    def change(raw: dict[str, Any]) -> None:
        section, index = _find(raw, element_id)
        item = raw[section][index]
        if section == "walls":
            item["start"], item["end"] = shift(item["start"]), shift(item["end"])
            for aperture in raw["apertures"]:
                if aperture["wall_id"] == element_id:
                    aperture["center"] = shift(aperture["center"])
        elif section == "apertures":
            wall = next((w for w in raw["walls"] if w["id"] == item["wall_id"]), None)
            if wall is None:
                raise ConfigError(f"{element_id} sits on a missing wall {item['wall_id']!r}")
            item["center"] = _project_on_wall(wall["start"], wall["end"], shift(item["center"]))
        elif section == "access_points":
            item["position"] = shift(item["position"])
            if item["clearance"] is not None:
                shift_polygon(item["clearance"])
        else:
            shift_polygon(item["footprint"])

    return _edit_plan(project, building, change)


def remove_element(project: InertialProject, building: str, element_id: str) -> InertialProject:
    """Delete an element; deleting a wall also deletes the apertures it carries."""

    def change(raw: dict[str, Any]) -> None:
        section, index = _find(raw, element_id)
        items = list(raw[section])
        del items[index]
        raw[section] = tuple(items)
        if section == "walls":
            raw["apertures"] = tuple(a for a in raw["apertures"] if a["wall_id"] != element_id)

    return _edit_plan(project, building, change)


def set_element_material(
    project: InertialProject, building: str, element_id: str, material: str
) -> InertialProject:
    """Assign a catalog material to a wall, aperture or piece of furniture."""
    _require_material(project, material)

    def change(raw: dict[str, Any]) -> None:
        section, index = _find(raw, element_id)
        if section not in ("walls", "apertures", "solids"):
            raise ConfigError(f"{element_id} has no material (only walls, openings, furniture)")
        raw[section][index]["material"] = material

    return _edit_plan(project, building, change)


def set_door_state(
    project: InertialProject, building: str, element_id: str, state: str
) -> InertialProject:
    """Open, close or lock a door of a drawn plan."""
    if state not in DOOR_STATES:
        raise ConfigError(f"Door state must be one of {DOOR_STATES}")

    def change(raw: dict[str, Any]) -> None:
        section, index = _find(raw, element_id)
        if section != "apertures" or raw[section][index]["kind"] != "door":
            raise ConfigError(f"{element_id} is not a door")
        raw[section][index]["state"] = state

    return _edit_plan(project, building, change)


# ---------------------------------------------------------------------- materials table
MATERIAL_FIELDS = ("loss_24", "loss_5", "reflection_magnitude")
"""Editable scalar columns of the materials table (dB, dB, dimensionless amplitude)."""


def material_path(project: InertialProject, name: str, field: str) -> edits.Path:
    """Path of one material scalar, for ``project_edits.set_parameter``."""
    if field not in MATERIAL_FIELDS:
        raise ConfigError(f"{field!r} is not an editable material column")
    for index, material in enumerate(project.world.materials.materials):
        if material.name == name:
            return ("world", "materials", "materials", index, field)
    raise ConfigError(f"No material {name!r} in the catalog")
