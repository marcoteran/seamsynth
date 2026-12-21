"""Validated, immutable edits of an inertial project for the GUI editors (M9); no Qt.

Every function takes a saved ``InertialProject`` and returns a *new*, fully revalidated
project, or raises ``ConfigError`` with a message the editor shows inline; the input is
never changed. The editors keep before/after snapshots of these results for undo/redo,
so an edit is exactly one project replacement. Edited scalars keep their unit and get an
explicit ``declared_assumption`` provenance that records the previous value: a GUI edit
is a user assumption, never a calibration or a verified source.

The checks (``world_check``, ``route_check``) only compose, validate and plan; they add
no numerics and never simulate sensors. Everything here is synthetic configuration (E0).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ValidationError

from thesisim.core.errors import ConfigError, ThesisimError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.pedestrian.route import PlannedRoute, plan_route
from thesisim.sensors.project import InertialProject
from thesisim.world.composition import World, compose_world, validate_world
from thesisim.world.geometry import Coordinate
from thesisim.world.outdoor import buffered_quality_zone
from thesisim.world.validation import GeometryIssue

Path = tuple[str | int, ...]
"""Location of a value inside ``InertialProject.model_dump()`` (keys and tuple indices)."""
P = TypeVar("P", bound=BaseModel)
"""A saved configuration model: the inertial project, or the studio's radio-map survey."""

CARRYING_MODES = ("handheld_texting", "swinging_hand", "trouser_pocket", "phone_call")
ZONE_FIELDS = (
    "sigma_scale",
    "bias_m",
    "outlier_probability",
    "availability_probability",
    "tau_s",
)
"""Editable stochastic descriptors of a custom GNSS quality zone (REQ-GNS-008/009)."""
ZONE_SCALE_RANGE = (0.2, 5.0)
"""Allowed factor of one resize of a custom zone polygon about its centroid."""
EDIT_NOTE = "Edited in the thesisim GUI (user assumption, not calibrated); previous value "


def _rebuild(raw: dict[str, Any]) -> InertialProject:
    """Revalidate a modified dump; schema errors become one readable ``ConfigError``."""
    return _rebuild_as(InertialProject, raw)


def _rebuild_as(cls: type[P], raw: dict[str, Any]) -> P:
    """``_rebuild`` for any saved configuration model (the generic helpers below)."""
    try:
        return cls(**raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first.get("loc", ())) or "project"
        raise ConfigError(f"Invalid edit ({where}): {first.get('msg', exc)}") from exc
    except ThesisimError as exc:
        raise ConfigError(f"Invalid edit: {exc}") from exc


def _node(raw: Any, path: Path) -> Any:
    node = raw
    for key in path:
        try:
            node = node[key]
        except (KeyError, IndexError, TypeError) as exc:
            raise ConfigError(f"No project value at {_label(path)}") from exc
    return node


def _label(path: Path) -> str:
    return ".".join(str(p) for p in path)


def _parameter(value: float, unit: str, previous: float | None, note: str = "") -> dict[str, Any]:
    text = note or EDIT_NOTE + ("none" if previous is None else f"{previous:g} {unit}") + "."
    return PhysicalParameter(
        value=value, unit=unit, provenance=Provenance(kind="declared_assumption", note=text)
    ).model_dump()


def get_parameter(project: BaseModel, path: Path) -> PhysicalParameter:
    """Return the ``PhysicalParameter`` stored at ``path``.

    Raises:
        ConfigError: if ``path`` does not name a physical parameter.
    """
    node = _node(project.model_dump(), path)
    if not isinstance(node, dict) or set(node) != {"value", "unit", "provenance"}:
        raise ConfigError(f"{_label(path)} is not a physical parameter")
    return PhysicalParameter(**node)


def parameter_fields(project: BaseModel, section: Path) -> list[tuple[str, Path]]:
    """Physical-parameter fields directly under ``section`` as ``(name, path)``, in order.

    Used to build generic forms (street and zone sizes, office generator, motion, gait,
    speed-control settings); nested lists are left to their dedicated editors.
    """
    node = _node(project.model_dump(), section)
    if not isinstance(node, dict):
        raise ConfigError(f"{_label(section)} is not a configuration section")
    return [
        (name, (*section, name))
        for name, value in node.items()
        if isinstance(value, dict) and set(value) == {"value", "unit", "provenance"}
    ]


def set_parameter(project: P, path: Path, value: float) -> P:
    """Replace the value of the parameter at ``path`` (unit kept, provenance recorded).

    Raises:
        ConfigError: if the value is not finite or the edited project is invalid (the
            message names the offending field).
    """
    if not math.isfinite(value):
        raise ConfigError(f"{_label(path)}: the value must be a finite number")
    old = get_parameter(project, path)
    if value == old.value:
        return project
    raw = project.model_dump()
    parent = _node(raw, path[:-1])
    parent[path[-1]] = _parameter(float(value), old.unit, old.value)
    return _rebuild_as(type(project), raw)


def set_flag(project: P, path: Path, value: bool) -> P:
    """Set a boolean switch such as ``world.street.rain_enabled`` or a sensor ``enabled``."""
    raw = project.model_dump()
    parent = _node(raw, path[:-1])
    if not isinstance(parent.get(path[-1]) if isinstance(parent, dict) else None, bool):
        raise ConfigError(f"{_label(path)} is not a switch")
    parent[path[-1]] = bool(value)
    return _rebuild_as(type(project), raw)


def set_choice(project: P, path: Path, value: str | int) -> P:
    """Set a literal or integer option (``device.initial_mode``, a layout seed, …)."""
    raw = project.model_dump()
    parent = _node(raw, path[:-1])
    if not isinstance(parent, dict) or path[-1] not in parent:
        raise ConfigError(f"No project value at {_label(path)}")
    if parent[path[-1]] == value:
        return project
    parent[path[-1]] = value
    return _rebuild_as(type(project), raw)


# ---------------------------------------------------------------------- world checks
@dataclass(frozen=True)
class WorldCheck:
    """Composed world (``None`` when composition fails) and its validation issues."""

    world: World | None
    issues: tuple[GeometryIssue, ...]
    message: str

    @property
    def valid(self) -> bool:
        """Whether the world composed and every validation check passed."""
        return self.world is not None and not self.issues


def world_check(project: InertialProject) -> WorldCheck:
    """Compose and validate the world; issues carry element IDs and highlight points.

    The world is composed without the built-in refusal (``validate=False``) so that an
    invalid but composable world (for example a half-drawn floor plan) is still drawn
    with its issues; ``valid`` stays ``False`` for it, and runs refuse it as before.
    """
    try:
        world = compose_world(project.world, validate=False)
        report = validate_world(world)
    except ThesisimError as exc:
        return WorldCheck(None, (), f"World cannot be composed: {exc}")
    if report.valid:
        return WorldCheck(world, (), "World valid")
    return WorldCheck(world, report.issues, f"World has {len(report.issues)} issue(s)")


# ---------------------------------------------------------------------- GNSS zones
def _gnss(raw: dict[str, Any]) -> dict[str, Any]:
    gnss = raw.get("gnss")
    if not isinstance(gnss, dict):
        raise ConfigError("Custom GNSS zones need an enabled GNSS sensor in the project")
    return gnss


def _zone_index(gnss: dict[str, Any], zone_id: str) -> int:
    for index, zone in enumerate(gnss["quality_zones"]):
        if zone["zone"]["id"] == zone_id:
            return index
    raise ConfigError(f"No custom GNSS zone {zone_id!r}")


def zone_ids(project: InertialProject) -> list[str]:
    """IDs of the custom GNSS zones saved in the project (street zones are in ``world``)."""
    return [] if project.gnss is None else [z.zone.id for z in project.gnss.quality_zones]


def add_buffer_zone(
    project: InertialProject,
    zone_id: str,
    anchor: Sequence[Coordinate],
    radius_m: float,
    kind: Literal["urban_canyon", "rain", "custom"] = "custom",
    *,
    sigma_scale: float = 2.0,
    bias_m: float = 0.0,
    outlier_probability: float = 0.0,
    availability_probability: float = 1.0,
    tau_s: float = 10.0,
) -> InertialProject:
    """Add a custom GNSS zone generated as a buffer of ``radius_m`` around ``anchor``.

    The zone is stored as an explicit polygon (``buffered_quality_zone``), so it replays
    without the anchor. The descriptor defaults are editor starting values, recorded as
    user assumptions; they are not calibrated GNSS degradations.
    """
    note = "Custom GNSS zone created in the thesisim GUI (user assumption, not calibrated)."

    def p(value: float, unit: str) -> PhysicalParameter:
        return PhysicalParameter(
            value=value, unit=unit, provenance=Provenance(kind="declared_assumption", note=note)
        )

    try:
        zone = buffered_quality_zone(
            zone_id,
            anchor,
            p(radius_m, "m"),
            kind,
            sigma_scale=p(sigma_scale, "1"),
            bias_m=p(bias_m, "m"),
            outlier_probability=p(outlier_probability, "1"),
            availability_probability=p(availability_probability, "1"),
            tau_s=p(tau_s, "s"),
        )
    except (ThesisimError, ValidationError, ValueError) as exc:
        raise ConfigError(f"Cannot create zone {zone_id!r}: {exc}") from exc
    raw = project.model_dump()
    gnss = _gnss(raw)
    if zone_id in zone_ids(project):
        raise ConfigError(f"A custom GNSS zone named {zone_id!r} already exists")
    gnss["quality_zones"] = (*gnss["quality_zones"], zone.model_dump())
    return _rebuild(raw)


def remove_zone(project: InertialProject, zone_id: str) -> InertialProject:
    """Remove one custom GNSS zone."""
    raw = project.model_dump()
    gnss = _gnss(raw)
    index = _zone_index(gnss, zone_id)
    zones = list(gnss["quality_zones"])
    del zones[index]
    gnss["quality_zones"] = tuple(zones)
    return _rebuild(raw)


def resize_zone(project: InertialProject, zone_id: str, factor: float) -> InertialProject:
    """Scale a custom zone polygon about its vertex centroid by ``factor`` (REQ-GNS-009).

    Raises:
        ConfigError: if ``factor`` lies outside ``ZONE_SCALE_RANGE``.
    """
    low, high = ZONE_SCALE_RANGE
    if not (math.isfinite(factor) and low <= factor <= high):
        raise ConfigError(f"Zone resize factor must lie in [{low:g}, {high:g}]")
    raw = project.model_dump()
    gnss = _gnss(raw)
    zone = gnss["quality_zones"][_zone_index(gnss, zone_id)]["zone"]
    ring = zone["footprint"]["exterior"]
    cx = sum(x for x, _ in ring) / len(ring)
    cy = sum(y for _, y in ring) / len(ring)

    def scale(points: Sequence[Coordinate]) -> tuple[Coordinate, ...]:
        return tuple((cx + factor * (x - cx), cy + factor * (y - cy)) for x, y in points)

    zone["footprint"]["exterior"] = scale(ring)
    zone["footprint"]["holes"] = tuple(scale(h) for h in zone["footprint"]["holes"])
    zone["footprint"]["provenance"] = Provenance(
        kind="declared_assumption",
        note=f"Custom GNSS zone resized by {factor:g} in the thesisim GUI (user assumption).",
    ).model_dump()
    return _rebuild(raw)


def zone_parameter_path(project: InertialProject, zone_id: str, name: str) -> Path:
    """Path of one stochastic descriptor of a custom zone, for ``set_parameter``."""
    if name not in ZONE_FIELDS:
        raise ConfigError(f"{name!r} is not an editable zone descriptor")
    raw = project.model_dump()
    return ("gnss", "quality_zones", _zone_index(_gnss(raw), zone_id), name)


# ---------------------------------------------------------------------- route
def _waypoints(raw: dict[str, Any]) -> list[dict[str, Any]]:
    return list(raw["route"]["waypoints"])


def _waypoint_index(waypoints: list[dict[str, Any]], waypoint_id: str) -> int:
    for index, waypoint in enumerate(waypoints):
        if waypoint["id"] == waypoint_id:
            return index
    raise ConfigError(f"No waypoint {waypoint_id!r}")


def _set_waypoints(raw: dict[str, Any], waypoints: list[dict[str, Any]]) -> InertialProject:
    raw["route"]["waypoints"] = tuple(waypoints)
    return _rebuild(raw)


def _finite_point(position: Coordinate) -> Coordinate:
    x, y = (float(v) for v in position)
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ConfigError("Waypoint coordinates must be finite ENU meters")
    return (x, y)


def new_waypoint_id(project: InertialProject) -> str:
    """First free ``wp-<n>`` identifier."""
    used = {w.id for w in project.route.waypoints}
    n = 1
    while f"wp-{n}" in used:
        n += 1
    return f"wp-{n}"


def add_waypoint(
    project: InertialProject,
    position: Coordinate,
    index: int | None = None,
    waypoint_id: str | None = None,
) -> InertialProject:
    """Insert a waypoint (no dwell) at ``index`` (``None``: append before nothing, at the end)."""
    raw = project.model_dump()
    waypoints = _waypoints(raw)
    wid = waypoint_id or new_waypoint_id(project)
    point = Provenance(kind="declared_assumption", note="Waypoint placed in the thesisim GUI.")
    entry = {
        "id": wid,
        "position": _finite_point(position),
        "provenance": point.model_dump(),
        "dwell": None,
        "dwell_heading": None,
    }
    at = len(waypoints) if index is None else index
    if not 0 <= at <= len(waypoints):
        raise ConfigError(f"Waypoint index {at} is outside 0..{len(waypoints)}")
    waypoints.insert(at, entry)
    return _set_waypoints(raw, waypoints)


def move_waypoint(
    project: InertialProject, waypoint_id: str, position: Coordinate
) -> InertialProject:
    """Move one waypoint to a new ENU position (route validity is ``route_check``'s job)."""
    raw = project.model_dump()
    waypoints = _waypoints(raw)
    index = _waypoint_index(waypoints, waypoint_id)
    waypoints[index] = {
        **waypoints[index],
        "position": _finite_point(position),
        "provenance": Provenance(
            kind="declared_assumption", note="Waypoint moved in the thesisim GUI."
        ).model_dump(),
    }
    return _set_waypoints(raw, waypoints)


def delete_waypoint(project: InertialProject, waypoint_id: str) -> InertialProject:
    """Delete one waypoint; a route keeps at least two."""
    raw = project.model_dump()
    waypoints = _waypoints(raw)
    if len(waypoints) <= 2:
        raise ConfigError("A route needs at least two waypoints")
    del waypoints[_waypoint_index(waypoints, waypoint_id)]
    return _set_waypoints(raw, waypoints)


def reorder_waypoint(project: InertialProject, waypoint_id: str, new_index: int) -> InertialProject:
    """Move one waypoint to position ``new_index`` of the ordered list."""
    raw = project.model_dump()
    waypoints = _waypoints(raw)
    if not 0 <= new_index < len(waypoints):
        raise ConfigError(f"Waypoint index {new_index} is outside 0..{len(waypoints) - 1}")
    entry = waypoints.pop(_waypoint_index(waypoints, waypoint_id))
    waypoints.insert(new_index, entry)
    return _set_waypoints(raw, waypoints)


def set_dwell(project: InertialProject, waypoint_id: str, seconds: float) -> InertialProject:
    """Set a waypoint dwell in s; ``0`` removes it (and its dwell heading)."""
    if not (math.isfinite(seconds) and seconds >= 0):
        raise ConfigError("Dwell must be a finite number of seconds >= 0")
    raw = project.model_dump()
    waypoints = _waypoints(raw)
    index = _waypoint_index(waypoints, waypoint_id)
    old = waypoints[index]["dwell"]
    previous = None if old is None else float(old["value"])
    if seconds == 0:
        waypoints[index] = {**waypoints[index], "dwell": None, "dwell_heading": None}
    else:
        waypoints[index] = {**waypoints[index], "dwell": _parameter(seconds, "s", previous)}
    return _set_waypoints(raw, waypoints)


@dataclass(frozen=True)
class RouteCheck:
    """Planning result of the edited route; ``waypoint_id`` names the offending stop."""

    planned: PlannedRoute | None
    message: str
    waypoint_id: str | None = None

    @property
    def valid(self) -> bool:
        """Whether every leg was planned and certified."""
        return self.planned is not None


def route_check(project: InertialProject, world: World | None = None) -> RouteCheck:
    """Plan the route on the composed world; failures are returned, never raised."""
    if world is None:
        check = world_check(project)
        if not check.valid or check.world is None:
            return RouteCheck(None, f"Route not planned: {check.message}")
        world = check.world
    try:
        planned = plan_route(world, project.route)
    except ThesisimError as exc:
        text = str(exc)
        offending = next(
            (
                w.id
                for w in project.route.waypoints
                if text.startswith(f"Waypoint {w.id}:") or f" {w.id} →" in text
            ),
            None,
        )
        return RouteCheck(None, text, offending)
    return RouteCheck(
        planned,
        f"Route valid: {len(planned.legs)} legs, {planned.length_m:.1f} m walked, "
        f"{planned.dwell_s:.0f} s dwell",
    )


# ---------------------------------------------------------------------- pedestrian
def add_mode_change(
    project: InertialProject, time_s: float, duration_s: float, mode: str
) -> InertialProject:
    """Insert a carrying-mode change into the device timeline (kept in time order)."""
    if mode not in CARRYING_MODES:
        raise ConfigError(f"Unknown carrying mode {mode!r}")
    raw = project.model_dump()
    events = list(raw["device"]["events"])
    note = "Carrying-mode change scheduled in the thesisim GUI (user assumption)."
    events.append(
        {
            "time": _parameter(time_s, "s", None, note),
            "duration": _parameter(duration_s, "s", None, note),
            "mode": mode,
        }
    )
    events.sort(key=lambda e: float(e["time"]["value"]))
    raw["device"]["events"] = tuple(events)
    return _rebuild(raw)


def remove_mode_change(project: InertialProject, index: int) -> InertialProject:
    """Remove the ``index``-th carrying-mode change."""
    raw = project.model_dump()
    events = list(raw["device"]["events"])
    if not 0 <= index < len(events):
        raise ConfigError(f"No carrying-mode change #{index}")
    del events[index]
    raw["device"]["events"] = tuple(events)
    return _rebuild(raw)


def remove_speed_command(project: InertialProject, index: int) -> InertialProject:
    """Remove the ``index``-th saved walking-speed command (speed profile editor)."""
    raw = project.model_dump()
    events = list(raw["controls"]["events"])
    if not 0 <= index < len(events):
        raise ConfigError(f"No speed command #{index}")
    del events[index]
    raw["controls"]["events"] = tuple(events)
    return _rebuild(raw)


# ---------------------------------------------------------------------- sensors (M9 block 2)
FAULT_MODES = ("hard", "degrade", "intermittent", "stuck", "bias_jump", "outlier_burst")
"""Fault modes of ``thesisim.sensors.faults.FaultRule`` (REQ-GUI-015 script editor)."""


@dataclass(frozen=True)
class SensorEntry:
    """One configured sensor of the Sensors tab: switch, settings section and fault target."""

    id: str
    """Fault ``sensor_id`` (instrument kind, ``gnss``, ``wifi``, ``ble``, ``step_detector``,
    ``pdr``)."""
    enabled: bool
    enabled_path: Path
    sections: tuple[Path, ...]
    """Configuration sections whose direct physical parameters the tab shows as forms."""


def sensor_entries(project: InertialProject) -> list[SensorEntry]:
    """Configured sensors in a fixed order, each with its enable switch and forms.

    Optional sensors (barometer, VIO, UWB, context) and plugin sensors keep their own
    YAML sections and are not listed; the tab says so (declared limitation).
    """
    out: list[SensorEntry] = []
    for i, instrument in enumerate(project.instruments):
        out.append(
            SensorEntry(
                instrument.kind,
                instrument.clock.enabled,
                ("instruments", i, "clock", "enabled"),
                (("instruments", i, "clock"),),
            )
        )
    if project.steps is not None:
        out.append(
            SensorEntry("step_detector", project.steps.enabled, ("steps", "enabled"), (("steps",),))
        )
    if project.pdr is not None:
        out.append(SensorEntry("pdr", project.pdr.enabled, ("pdr", "enabled"), (("pdr",),)))
    if project.radio is not None:
        out.append(
            SensorEntry(
                "wifi",
                project.radio.wifi.clock.enabled,
                ("radio", "wifi", "clock", "enabled"),
                (("radio", "wifi", "clock"), ("radio", "wifi")),
            )
        )
        out.append(
            SensorEntry(
                "ble", project.radio.ble.enabled, ("radio", "ble", "enabled"), (("radio", "ble"),)
            )
        )
    if project.gnss is not None:
        out.append(
            SensorEntry(
                "gnss",
                project.gnss.clock.enabled,
                ("gnss", "clock", "enabled"),
                (("gnss", "clock"), ("gnss",)),
            )
        )
    return out


def set_sensor_enabled(project: InertialProject, sensor_id: str, enabled: bool) -> InertialProject:
    """Enable or disable one listed sensor; dependency rules (PDR needs steps and a
    gyroscope, steps need an accelerometer) are the schema's and are reported inline."""
    for entry in sensor_entries(project):
        if entry.id == sensor_id:
            return set_flag(project, entry.enabled_path, enabled)
    raise ConfigError(f"No configured sensor {sensor_id!r}")


def new_fault_id(project: InertialProject) -> str:
    """Next free ``fault-N`` identifier."""
    used = {r.id for r in project.faults}
    n = 1
    while f"fault-{n}" in used:
        n += 1
    return f"fault-{n}"


def _fault_quantity(value: float, unit: str) -> dict[str, Any]:
    return _parameter(
        float(value), unit, None, "Fault scripted in the thesisim GUI (user assumption)."
    )


def add_fault(
    project: InertialProject,
    sensor_id: str,
    mode: str,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    zones: Sequence[str] = (),
    channel_id: str | None = None,
    parameter: float | None = None,
    vector: Sequence[float] = (),
    vector_unit: str = "",
) -> InertialProject:
    """Append one time- and/or zone-based fault rule (REQ-GUI-015 fault script editor).

    ``degrade`` takes a sigma scale >= 1 and ``intermittent`` a report probability <= 1
    (``parameter``, dimensionless); ``bias_jump`` and ``outlier_burst`` take a single-unit
    ``vector``. Every other check is the schema's, reported as one ``ConfigError``.
    """
    if mode not in FAULT_MODES:
        raise ConfigError(f"Unknown fault mode {mode!r}")
    unknown = set(zones) - set(fault_zone_choices(project, sensor_id))
    if unknown:
        raise ConfigError(f"Unknown zone(s) for a {sensor_id} fault: {', '.join(sorted(unknown))}")
    if (start_s is None) != (end_s is None):
        raise ConfigError("A fault time window needs both start and end")
    for v in (start_s, end_s, parameter, *vector):
        if v is not None and not math.isfinite(v):
            raise ConfigError("Fault values must be finite numbers")
    rule: dict[str, Any] = {
        "id": new_fault_id(project),
        "sensor_id": sensor_id,
        "channel_id": channel_id,
        "mode": mode,
        "start": None if start_s is None else _fault_quantity(start_s, "s"),
        "end": None if end_s is None else _fault_quantity(end_s, "s"),
        "zones": tuple(zones),
        "parameter": None if parameter is None else _fault_quantity(parameter, "1"),
        "vector": tuple(_fault_quantity(v, vector_unit) for v in vector),
    }
    raw = project.model_dump()
    raw["faults"] = (*raw["faults"], rule)
    return _rebuild(raw)


def remove_fault(project: InertialProject, fault_id: str) -> InertialProject:
    """Remove the fault rule ``fault_id``."""
    raw = project.model_dump()
    faults = [r for r in raw["faults"] if r["id"] != fault_id]
    if len(faults) == len(raw["faults"]):
        raise ConfigError(f"No fault rule {fault_id!r}")
    raw["faults"] = tuple(faults)
    return _rebuild(raw)


def set_fault_window(
    project: InertialProject, fault_id: str, start_s: float, end_s: float
) -> InertialProject:
    """Move or resize the time window of a timed fault rule (timeline editing)."""
    raw = project.model_dump()
    for rule in raw["faults"]:
        if rule["id"] == fault_id:
            if rule["start"] is None:
                raise ConfigError(f"Fault {fault_id} is zone-based and has no time window")
            for key, value in (("start", start_s), ("end", end_s)):
                if not math.isfinite(value):
                    raise ConfigError("Fault values must be finite numbers")
                rule[key] = _parameter(float(value), "s", float(rule[key]["value"]))
            return _rebuild(raw)
    raise ConfigError(f"No fault rule {fault_id!r}")


@dataclass(frozen=True)
class FaultSpan:
    """One bar of the fault timeline preview; ``start``/``end`` are ``None`` for a rule that
    applies whenever the pedestrian is inside one of ``zones``."""

    fault_id: str
    sensor_id: str
    mode: str
    start_s: float | None
    end_s: float | None
    zones: tuple[str, ...]

    @property
    def label(self) -> str:
        """Short text shown next to the bar."""
        where = f" in {', '.join(self.zones)}" if self.zones else ""
        return f"{self.fault_id}: {self.mode}{where}"


def fault_timeline(project: InertialProject) -> list[FaultSpan]:
    """Fault rules as timeline spans, ordered by sensor then start (configuration only:
    zone-based rules are not resolved against a trajectory, nothing is simulated)."""
    spans = [
        FaultSpan(
            r.id,
            r.sensor_id,
            r.mode,
            None if r.start is None else float(r.start.value),
            None if r.end is None else float(r.end.value),
            tuple(r.zones),
        )
        for r in project.faults
    ]
    return sorted(spans, key=lambda s: (s.sensor_id, -1.0 if s.start_s is None else s.start_s))


def fault_zone_choices(
    project: InertialProject, sensor_id: str, world: World | None = None
) -> list[str]:
    """World zone IDs a fault of ``sensor_id`` may reference (GNSS also its custom quality
    zones), the set the synthesis checks before it writes; empty if the world fails."""
    if world is None:
        try:
            world = compose_world(project.world)
        except ThesisimError:
            return []
    ids = (
        {z.id for z in world.outdoor.zones}
        | {z.id for z in world.transition_zones}
        | {z.id for b in world.buildings for z in b.zones}
    )
    if sensor_id == "gnss" and project.gnss is not None:
        ids |= {z.zone.id for z in project.gnss.quality_zones}
    return sorted(ids)
