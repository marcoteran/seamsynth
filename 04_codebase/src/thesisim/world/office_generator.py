"""Config-driven office packing with mandatory collision/clearance validation."""

from __future__ import annotations

import json
import math
from importlib.resources import files
from typing import Literal, Self

import yaml
from pydantic import Field, model_validator

from thesisim.core.config import ConfigModel
from thesisim.core.errors import GeometryError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.rng import RandomStreams
from thesisim.world.geometry import (
    AccessPoint,
    Aperture,
    Coordinate,
    FloorPlan,
    Polygon2,
    Room,
    Solid,
    Wall,
)
from thesisim.world.materials import MaterialCatalog, quantity
from thesisim.world.validation import validate_floorplan


class RoomProgram(ConfigModel):
    """Requested support-room dimensions in meters; ID/kind determine furniture."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    kind: Literal["meeting", "manager", "kitchenette", "restroom", "storage"]
    width: PhysicalParameter
    depth: PhysicalParameter


class OfficeConfig(ConfigModel):
    """Office program; all physical scalar defaults are declared in office.yaml."""

    occupants: int = Field(ge=1, le=200)
    desk_layout: Literal["clusters", "rows", "benching"]
    furniture_set: tuple[
        Literal["desk", "chair", "meeting_table", "kitchen_counter", "refrigerator", "server_rack"],
        ...,
    ]
    width: PhysicalParameter
    depth: PhysicalParameter
    exterior_thickness: PhysicalParameter
    interior_thickness: PhysicalParameter
    corridor_width: PhysicalParameter
    body_radius: PhysicalParameter
    entrance_width: PhysicalParameter
    interior_door_width: PhysicalParameter
    restroom_door_width: PhysicalParameter
    window_width: PhysicalParameter
    window_spacing: PhysicalParameter
    desk_width: PhysicalParameter
    desk_depth: PhysicalParameter
    chair_size: PhysicalParameter
    circulation: PhysicalParameter
    lobby_width: PhysicalParameter
    lobby_depth: PhysicalParameter
    column_spacing: PhysicalParameter
    column_width: PhysicalParameter
    table_width: PhysicalParameter
    table_depth: PhysicalParameter
    counter_width: PhysicalParameter
    counter_depth: PhysicalParameter
    refrigerator_size: PhysicalParameter
    rack_size: PhysicalParameter
    placement_jitter: PhysicalParameter
    metal_moment: PhysicalParameter
    column_moment: PhysicalParameter
    nonmetal_moment: PhysicalParameter
    room_program: tuple[RoomProgram, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def physical_units(self) -> Self:
        """Check SI units, positive dimensions and unique program IDs."""
        for name in type(self).model_fields:
            value = getattr(self, name)
            if isinstance(value, PhysicalParameter):
                quantity(
                    value,
                    "A m2" if name.endswith("moment") else "m",
                    positive=not name.endswith("moment") and name != "placement_jitter",
                )
        ids = [room.id for room in self.room_program]
        if not {"desk", "chair"}.issubset(self.furniture_set):
            raise ValueError("furniture_set must include desk and chair for each workstation")
        if len(set(self.furniture_set)) != len(self.furniture_set):
            raise ValueError("furniture_set must not contain duplicates")
        if len(set(ids)) != len(ids):
            raise ValueError("Room-program IDs must be unique")
        for room in self.room_program:
            quantity(room.width, "m", positive=True)
            quantity(room.depth, "m", positive=True)
        return self


def default_office_config() -> OfficeConfig:
    """Load the editable 12-occupant assumption preset, with no global state."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("office.yaml").read_text("utf-8"))
    return OfficeConfig.model_validate_json(json.dumps(raw))


def rectangle(x: float, y: float, width: float, depth: float, provenance: Provenance) -> Polygon2:
    """Create an axis-aligned ENU-meter rectangle; reject nonpositive dimensions."""
    if width <= 0 or depth <= 0:
        raise GeometryError(f"Nonpositive rectangle at ({x}, {y}): {width} by {depth} m")
    return Polygon2(
        exterior=((x, y), (x + width, y), (x + width, y + depth), (x, y + depth)),
        provenance=provenance,
    )


def generate_office(
    config: OfficeConfig, seed: int, building_id: str, materials: MaterialCatalog
) -> FloorPlan:
    """Generate one validated floor in local ENU meters, entrance on y=0.

    Returns:
        Deterministic floor plan with workstation access/circulation polygons.

    Raises:
        GeometryError: Program does not fit or any body-clearance/overlap check fails.
    """
    c = config
    w, h, r = c.width.value, c.depth.value, c.body_radius.value
    wt, it = c.exterior_thickness.value, c.interior_thickness.value
    lobby_w, lobby_d = c.lobby_width.value, c.lobby_depth.value
    room_depth = max(room.depth.value for room in c.room_program)
    room_y = h - room_depth
    corridor_y = room_y - c.corridor_width.value
    workspace_w = w - lobby_w
    if workspace_w <= 2 * c.desk_width.value + 2 * r or corridor_y <= lobby_d:
        raise GeometryError(
            f"{building_id}: office program cannot fit {w} x {h} m; enlarge footprint or reduce room program"
        )
    if c.corridor_width.value <= 2 * r + it:
        raise GeometryError(
            f"{building_id}: corridor width does not clear the pedestrian diameter and wall"
        )
    provenance = c.width.provenance
    room_width_scale = min(1.0, w / sum(room.width.value for room in c.room_program))
    walls: list[Wall] = []
    apertures: list[Aperture] = []
    solids: list[Solid] = []
    rooms: list[Room] = []
    access: list[AccessPoint] = []
    rng = RandomStreams(seed).generator(f"office/{building_id}")

    def id_(name: str) -> str:
        return f"{building_id}-{name}"

    def poly(x: float, y: float, width: float, depth: float) -> Polygon2:
        return rectangle(x, y, width, depth, provenance)

    def wall(
        name: str,
        start: Coordinate,
        end: Coordinate,
        *,
        exterior: bool = False,
        material: str = "drywall",
    ) -> None:
        walls.append(
            Wall(
                id=id_(name),
                start=start,
                end=end,
                thickness=c.exterior_thickness if exterior else c.interior_thickness,
                material="concrete" if exterior else material,
            )
        )

    def door(
        name: str, parent: str, center: Coordinate, width: PhysicalParameter, material: str = "wood"
    ) -> None:
        apertures.append(
            Aperture(
                id=id_(name),
                wall_id=id_(parent),
                kind="door",
                center=center,
                width=width,
                material=material,
                state="open",
            )
        )

    def solid(
        name: str, kind: str, x: float, y: float, width: float, depth: float, material: str = "wood"
    ) -> None:
        if kind != "column" and kind not in c.furniture_set:
            return
        moment = (
            c.column_moment
            if kind == "column"
            else c.metal_moment
            if material == "metal"
            else c.nonmetal_moment
        )
        solids.append(
            Solid.model_validate(
                dict(
                    id=id_(name),
                    kind=kind,
                    footprint=poly(x, y, width, depth),
                    material=material,
                    magnetic_moment=moment,
                )
            )
        )

    for name, start, end in [
        ("south", (0.0, 0.0), (w, 0.0)),
        ("east", (w, 0.0), (w, h)),
        ("north", (0.0, h), (w, h)),
        ("west", (0.0, 0.0), (0.0, h)),
    ]:
        wall(name, start, end, exterior=True)
    entrance_x = w - lobby_w / 2
    door("entrance", "south", (entrance_x, 0.0), c.entrance_width, "glass")
    wall("lobby-west", (workspace_w, 0.0), (workspace_w, lobby_d))
    wall("lobby-north", (workspace_w, lobby_d), (w, lobby_d))
    door("lobby-door", "lobby-north", (entrance_x, lobby_d), c.interior_door_width)
    rooms.append(
        Room(
            id=id_("lobby"),
            name="Lobby / reception",
            kind="lobby",
            footprint=poly(workspace_w, 0, lobby_w, lobby_d),
        )
    )
    rooms.append(
        Room(
            id=id_("corridor"),
            name="Main corridor",
            kind="corridor",
            footprint=poly(0, corridor_y, w, c.corridor_width.value),
        )
    )
    workspace = Polygon2(
        exterior=(
            (0.0, 0.0),
            (workspace_w, 0.0),
            (workspace_w, lobby_d),
            (w, lobby_d),
            (w, corridor_y),
            (0.0, corridor_y),
        ),
        provenance=provenance,
    )
    rooms.append(
        Room(id=id_("workspace"), name="Open workspace", kind="workspace", footprint=workspace)
    )
    access.append(
        AccessPoint(id=id_("entry-access"), kind="entrance", position=(entrance_x, lobby_d / 2))
    )

    # Support rooms share side partitions; shorter rooms have a rear partition.
    x = 0.0
    for index, room in enumerate(c.room_program):
        rw, rd = room.width.value * room_width_scale, room.depth.value
        wall(
            f"{room.id}-front",
            (x, room_y),
            (x + rw, room_y),
            material="glass" if room.kind == "meeting" else "drywall",
        )
        rooms.append(
            Room(
                id=id_(room.id),
                name=room.id.replace("_", " ").title(),
                kind=room.kind,
                footprint=poly(x, room_y, rw, rd),
            )
        )
        door(
            f"{room.id}-door",
            f"{room.id}-front",
            (x + rw / 2, room_y),
            c.restroom_door_width if room.kind == "restroom" else c.interior_door_width,
        )
        next_depth = (
            c.room_program[index + 1].depth.value if index + 1 < len(c.room_program) else rd
        )
        if x + rw < w:
            wall(f"{room.id}-side", (x + rw, room_y), (x + rw, room_y + max(rd, next_depth)))
        if room_y + rd < h:
            wall(f"{room.id}-rear", (x, room_y + rd), (x + rw, room_y + rd))
        margin = wt + r
        if room.kind == "meeting":
            tw, td, chair = c.table_width.value, c.table_depth.value, c.chair_size.value
            tx, ty = x + (rw - tw) / 2, room_y + it / 2 + 2 * r + chair + c.placement_jitter.value
            solid(f"{room.id}-table", "meeting_table", tx, ty, tw, td)
            for side in (0, 1):
                for k in range(3):
                    cx = tx + k * (tw - chair) / 2
                    solid(
                        f"{room.id}-chair-{side}-{k}",
                        "chair",
                        cx,
                        ty - chair if side == 0 else ty + td,
                        chair,
                        chair,
                    )
        elif room.kind == "manager":
            dw, dd, chair = c.desk_width.value, c.desk_depth.value, c.chair_size.value
            tx, ty = x + (rw - dw) / 2, room_y + rd - margin - dd
            solid(f"{room.id}-desk", "desk", tx, ty, dw, dd)
            solid(f"{room.id}-chair", "chair", x + (rw - chair) / 2, ty - chair, chair, chair)
        elif room.kind == "kitchenette":
            cw, cd, fridge = c.counter_width.value, c.counter_depth.value, c.refrigerator_size.value
            solid(f"{room.id}-counter", "kitchen_counter", x + it, room_y + rd - it - cd, cw, cd)
            solid(
                f"{room.id}-fridge",
                "refrigerator",
                x + rw - it - fridge,
                room_y + rd - it - fridge,
                fridge,
                fridge,
                "metal",
            )
        elif room.kind == "storage":
            size = c.rack_size.value
            for k in range(2):
                solid(
                    f"{room.id}-rack-{k}",
                    "server_rack",
                    x + it + k * (size + it),
                    room_y + rd - it - size,
                    size,
                    size,
                    "metal",
                )
        x += rw

    dw, dd, chair, circulation = (
        c.desk_width.value,
        c.desk_depth.value,
        c.chair_size.value,
        c.circulation.value,
    )
    if c.desk_layout == "clusters":
        groups = math.ceil(c.occupants / 4)
        gap = (workspace_w - groups * 2 * dw) / (groups + 1)
        if gap <= 2 * r + wt / 2 + c.placement_jitter.value:
            raise GeometryError(
                f"{building_id}: workstation clusters do not fit; enlarge workspace or reduce occupants"
            )
        origins = [
            (
                gap
                + group * (2 * dw + gap)
                + float(rng.uniform(-c.placement_jitter.value, c.placement_jitter.value)),
                wt / 2 + circulation + chair + c.placement_jitter.value,
            )
            for group in range(groups)
        ]
        positions = [
            (
                origins[i // 4][0] + (i % 2) * dw,
                origins[i // 4][1] + ((i % 4) // 2) * dd,
                (i % 4) // 2 == 0,
            )
            for i in range(c.occupants)
        ]
    else:
        columns = math.ceil(c.occupants / 2)
        gap = (workspace_w - columns * dw) / (columns + 1) if c.desk_layout == "rows" else 0.0
        if columns * dw + 2 * (wt / 2 + r) > workspace_w or gap < 0:
            raise GeometryError(f"{building_id}: desk rows/bench do not fit the workspace")
        x0 = gap if c.desk_layout == "rows" else (workspace_w - columns * dw) / 2
        y0 = wt / 2 + circulation + chair
        if c.desk_layout == "benching":
            positions = [
                (x0 + (i % columns) * (dw + gap), y0 + (i // columns) * dd, i < columns)
                for i in range(c.occupants)
            ]
        else:
            positions = [
                (
                    x0 + (i % columns) * (dw + gap),
                    y0 + (i // columns) * (dd + chair + circulation + c.placement_jitter.value),
                    True,
                )
                for i in range(c.occupants)
            ]
    for index, (dx, dy, faces_south) in enumerate(positions):
        cy = dy - chair if faces_south else dy + dd
        cx = dx + (dw - chair) / 2
        clearance_y = cy - circulation if faces_south else cy + chair
        solid(f"desk-{index + 1}", "desk", dx, dy, dw, dd)
        solid(f"chair-{index + 1}", "chair", cx, cy, chair, chair)
        access.append(
            AccessPoint(
                id=id_(f"workstation-{index + 1}"),
                kind="workstation",
                position=(dx + dw / 2, clearance_y + circulation / 2),
                clearance=poly(dx, clearance_y, dw, circulation),
            )
        )

    size, spacing = c.column_width.value, c.column_spacing.value
    for ix in range(1, math.ceil(w / spacing)):
        for iy in range(1, math.ceil(h / spacing)):
            px, py = ix * spacing, iy * spacing
            if px + size / 2 < w - wt / 2 and py + size / 2 < h - wt / 2:
                solid(
                    f"column-{ix}-{iy}",
                    "column",
                    px - size / 2,
                    py - size / 2,
                    size,
                    size,
                    "concrete",
                )
    for boundary in walls[:4]:
        length = boundary.line().length
        step = c.window_spacing.value
        for index in range(int(length / step)):
            distance = (index + 0.5) * step
            if distance + c.window_width.value / 2 >= length - wt:
                continue
            point = boundary.line().interpolate(distance)
            if (
                boundary.id == id_("south")
                and abs(point.x - entrance_x)
                < (c.entrance_width.value + c.window_width.value) / 2 + wt
            ):
                continue
            apertures.append(
                Aperture(
                    id=id_(f"window-{boundary.id}-{index}"),
                    wall_id=boundary.id,
                    kind="window",
                    center=(float(point.x), float(point.y)),
                    width=c.window_width,
                    material="glass",
                )
            )
    result = FloorPlan(
        id=building_id,
        footprint=poly(0, 0, w, h),
        walls=tuple(walls),
        apertures=tuple(apertures),
        solids=tuple(solids),
        rooms=tuple(rooms),
        access_points=tuple(access),
    )
    validate_floorplan(result, materials, r).require_valid()
    return result
