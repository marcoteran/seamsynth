"""M12 headless survey edits behind the Radio Map Studio's transmitter editor; no Qt.

Extends ``thesisim.batch.radiomap_edits`` (M9) with the per-transmitter table editor and
plan-view drag (REQ-RMP-004, REQ-RF-003), the device-model selector (REQ-RMP-006), the
optional GNSS quality column (REQ-RMP-019) and ambient access points outside the buildings
(REQ-RF-015). Every function takes the studio's ``RadioMapProject`` and returns a new, fully
revalidated survey (placement included) or raises ``ConfigError`` with a readable message;
the input is never changed, so the studio's undo stack holds plain before/after snapshots.

Editing a transmitter of a building that uses a generated strategy first *freezes* that
building: its current generated radios become an explicit ``manual`` placement with the same
identities and positions (so the placed radios, and every hash derived from them, stay the
same until a value actually changes). ``use_generated`` goes back to a generated strategy.
Edited values carry a ``declared_assumption`` provenance that records the previous value: a
GUI edit is a user assumption, never a calibration. Everything is synthetic E0.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ValidationError
from shapely import union_all

from thesisim.batch import project_edits as edits
from thesisim.batch import radiomap_edits as studio
from thesisim.core.errors import ConfigError, ThesisimError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.gnss.receiver import GnssConfig, default_gnss
from thesisim.radiomap.project import RadioMapProject, SurveyDevice
from thesisim.rf.config import Transmitter
from thesisim.rf.placement import _radio, place_transmitters
from thesisim.rf.propagation import make_propagation
from thesisim.rf.stochastic import ReceiverProfile, legacy_uji_receiver
from thesisim.world.composition import World
from thesisim.world.geometry import free_space

Technology = Literal["ble", "wifi"]
TECHNOLOGIES: tuple[Technology, ...] = ("ble", "wifi")
BANDS = ("2.4GHz", "5GHz")
DEFAULT_WIFI_CHANNEL = {"2.4GHz": 1, "5GHz": 36}
"""Channel given to a Wi-Fi radio whose band is switched (the placement defaults)."""
AMBIENT_PREFIX = "ambient"
"""ID prefix of ambient radios added in the studio (``ambient_wifi_000``, ...)."""


@dataclass(frozen=True)
class FieldInfo:
    """Meaning, unit and accepted range of one editable transmitter field (tooltips)."""

    label: str
    unit: str
    low: float | None
    high: float | None
    meaning: str
    low_exclusive: bool = False

    def range_text(self) -> str:
        """Human-readable accepted range, or that any finite value is accepted."""
        if self.low is None or self.high is None:
            return "any finite value"
        above = "above " if self.low_exclusive else ""
        return f"{above}{self.low:g} to {self.high:g} {self.unit}"


FIELDS: dict[str, FieldInfo] = {
    "east": FieldInfo("East", "m", None, None, "ENU east coordinate of the antenna"),
    "north": FieldInfo("North", "m", None, None, "ENU north coordinate of the antenna"),
    "up": FieldInfo(
        "Up",
        "m",
        0.0,
        50.0,
        "Mounting height above the local ENU origin (enters the slant range)",
        low_exclusive=True,
    ),
    "reference_rss": FieldInfo(
        "RSS at d0",
        "dBm",
        -120.0,
        0.0,
        "Calibrated RSS at the reference distance d0 (1 m by default); includes transmit "
        "power and antenna gain and drives the mean RSS",
    ),
    "transmit_power": FieldInfo(
        "Tx power",
        "dBm",
        -40.0,
        30.0,
        "Transmit power, kept as metadata; never added to the calibrated RSS at d0",
    ),
    "interval": FieldInfo(
        "Interval", "s", 0.001, 60.0, "BLE advertising interval or Wi-Fi beacon interval"
    ),
}
"""Editable numeric fields. The ranges are input guards of the studio editor, not physical,
regulatory or device limits (the schema validators still apply)."""


@dataclass(frozen=True)
class EditorRow:
    """One transmitter as the studio's editor table shows it (ENU meters)."""

    id: str
    building_id: str | None
    technology: str
    band: str
    channels: tuple[int, ...]
    east_m: float
    north_m: float
    up_m: float
    reference_rss: PhysicalParameter
    transmit_power: PhysicalParameter
    interval: PhysicalParameter
    position_provenance: Provenance
    enabled: bool
    manual: bool
    """Whether the radio is explicit in the survey (manual building, ambient or disabled)."""


# ---------------------------------------------------------------------- internals
def _transmitter(raw: dict[str, Any]) -> Transmitter:
    try:
        return Transmitter(**raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first.get("loc", ())) or "transmitter"
        raise ConfigError(f"Invalid transmitter ({where}): {first.get('msg', exc)}") from exc


_WORLDS: dict[str, World] = {}
_WORLD_CACHE_SIZE = 4


def survey_world(survey: RadioMapProject) -> World:
    """``radiomap_edits.survey_world`` with a small cache keyed by the world configuration.

    Composition is deterministic in the (immutable) world configuration, so reusing the
    composed world of an identical configuration changes no result; it only avoids
    recomposing the same world for every table edit.
    """
    key = survey.world.model_dump_json()
    world = _WORLDS.get(key)
    if world is None:
        world = studio.survey_world(survey)
        if len(_WORLDS) >= _WORLD_CACHE_SIZE:
            _WORLDS.clear()
        _WORLDS[key] = world
    return world


def placed(survey: RadioMapProject) -> tuple[Transmitter, ...]:
    """The survey's active radios (deterministic M3 placement); ``ConfigError`` if invalid."""
    world = survey_world(survey)
    try:
        return place_transmitters(world, survey.radios, make_propagation(survey.propagation))
    except ThesisimError as exc:
        raise ConfigError(f"Placement failed: {exc}") from exc


def _checked(new: RadioMapProject, old: RadioMapProject) -> RadioMapProject:
    if new == old:
        return old
    if not placed(new):
        raise ConfigError("The survey needs at least one transmitter")
    return new


def is_manual(survey: RadioMapProject, building_id: str) -> bool:
    """Whether the building's radios are explicit (``manual`` placement)."""
    return studio.effective_placement(survey, building_id).strategy == "manual"


def _location(survey: RadioMapProject, tx_id: str) -> tuple[str, str | None, Transmitter]:
    for tx in survey.disabled_transmitters:
        if tx.id == tx_id:
            return "disabled", tx.building_id, tx
    for tx in survey.radios.ambient:
        if tx.id == tx_id:
            return "ambient", None, tx
    for tx in placed(survey):
        if tx.id == tx_id and tx.building_id is not None:
            return "building", tx.building_id, tx
    raise ConfigError(f"Unknown transmitter {tx_id!r}")


def _write_building(
    survey: RadioMapProject, building_id: str, radios: Sequence[Transmitter]
) -> RadioMapProject:
    changes = {
        "strategy": "manual",
        "manual": tuple(tx.model_dump() for tx in radios),
        "ble_count": sum(tx.technology == "ble" for tx in radios),
        "wifi_count": sum(tx.technology == "wifi" for tx in radios),
    }
    return studio._set_placement(survey, building_id, changes)


def _raw_set(survey: RadioMapProject, key: str, radios: Sequence[Transmitter]) -> RadioMapProject:
    raw = survey.model_dump()
    dumped = tuple(tx.model_dump() for tx in radios)
    if key == "ambient":
        raw["radios"]["ambient"] = dumped
    else:
        raw["disabled_transmitters"] = dumped
    return studio._rebuild(raw)


def _edit_note(previous: str) -> Provenance:
    return Provenance(kind="declared_assumption", note=edits.EDIT_NOTE + previous + ".")


def _parameter(value: float, old: PhysicalParameter) -> dict[str, Any]:
    return edits._parameter(float(value), old.unit, old.value)


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ConfigError(f"{name}: the value must be a finite number")
    return float(value)


def _in_range(value: float, name: str) -> float:
    info = FIELDS[name]
    value = _finite(value, info.label)
    below = info.low is not None and (value <= info.low if info.low_exclusive else value < info.low)
    if below or (info.high is not None and value > info.high):
        raise ConfigError(f"{info.label} must be in {info.range_text()} (got {value:g})")
    return value


def _replace(
    survey: RadioMapProject, tx_id: str, change: Callable[[Transmitter], dict[str, Any]]
) -> RadioMapProject:
    """Apply ``change`` (a field dict) to one transmitter wherever the survey stores it."""
    kind, building, tx = _location(survey, tx_id)
    fields = change(tx)
    raw = tx.model_dump()
    if all(raw.get(k) == v for k, v in fields.items()):
        return survey  # no value changes: no edit (and no freeze)
    new_tx = _transmitter(raw | fields)
    if kind == "building":
        assert building is not None
        frozen = freeze_manual(survey, building)
        radios = [
            new_tx if r.id == tx_id else r
            for r in studio.effective_placement(frozen, building).manual
        ]
        return _checked(_write_building(frozen, building, radios), survey)
    stored = survey.radios.ambient if kind == "ambient" else survey.disabled_transmitters
    radios = [new_tx if r.id == tx_id else r for r in stored]
    return _checked(_raw_set(survey, kind, radios), survey)


# ---------------------------------------------------------------------- table rows
def editor_rows(survey: RadioMapProject) -> list[EditorRow]:
    """Active radios in placement order, then the disabled ones (the editor table)."""

    def row(tx: Transmitter, enabled: bool, manual: bool) -> EditorRow:
        return EditorRow(
            tx.id,
            tx.building_id,
            tx.technology,
            tx.band,
            tx.channels,
            *tx.position_enu_m,
            tx.reference_rss,
            tx.transmit_power,
            tx.interval,
            tx.position_provenance,
            enabled,
            manual,
        )

    rows = [
        row(tx, True, tx.building_id is None or is_manual(survey, tx.building_id))
        for tx in placed(survey)
    ]
    return rows + [row(tx, False, True) for tx in survey.disabled_transmitters]


# ---------------------------------------------------------------------- placement mode
def freeze_manual(survey: RadioMapProject, building_id: str) -> RadioMapProject:
    """Turn a building's generated radios into an explicit ``manual`` placement.

    Identities, positions and parameters are copied unchanged, so the placed radios are
    the same; only the survey document now lists them (and their counts) explicitly.
    """
    if building_id not in {b.id for b in survey_world(survey).buildings}:
        raise ConfigError(f"Unknown building {building_id!r}")
    if is_manual(survey, building_id):
        return survey
    radios = [tx for tx in placed(survey) if tx.building_id == building_id]
    return _write_building(survey, building_id, radios)


def use_generated(survey: RadioMapProject, building_id: str, strategy: str) -> RadioMapProject:
    """Drop a building's explicit radios and place its current counts with ``strategy``."""
    if strategy not in studio.STRATEGIES:
        raise ConfigError(f"Unknown generated strategy {strategy!r}")
    if not is_manual(survey, building_id):
        return studio.set_building_strategy(survey, building_id, strategy)
    new = studio._set_placement(survey, building_id, {"strategy": strategy, "manual": ()})
    return _checked(new, survey)


# ---------------------------------------------------------------------- field edits
def move_transmitter(
    survey: RadioMapProject, tx_id: str, east_m: float, north_m: float, *, snap_m: float = 0.0
) -> RadioMapProject:
    """Move one radio horizontally (plan-view drag); its mounting height is kept.

    Args:
        survey: Studio survey.
        tx_id: Transmitter ID.
        east_m: New ENU east coordinate (m).
        north_m: New ENU north coordinate (m).
        snap_m: Optional grid pitch (m) the position is rounded to; 0 disables snapping.

    Raises:
        ConfigError: unknown radio, non-finite position, a building radio dragged outside
            its building or an ambient radio dragged into one.
    """
    east, north = _finite(east_m, "East"), _finite(north_m, "North")
    snap = _finite(snap_m, "Snap grid")
    if snap < 0:
        raise ConfigError("Snap grid must be zero (off) or positive")
    if snap > 0:
        east, north = round(east / snap) * snap, round(north / snap) * snap
    _, _, tx = _location(survey, tx_id)
    return set_position(survey, tx_id, east, north, tx.position_enu_m[2])


def set_position(
    survey: RadioMapProject, tx_id: str, east_m: float, north_m: float, up_m: float
) -> RadioMapProject:
    """Set one radio's ENU position (m); building radios must stay inside their building."""
    east, north = _finite(east_m, "East"), _finite(north_m, "North")
    up = _in_range(up_m, "up")

    def change(tx: Transmitter) -> dict[str, Any]:
        if tx.position_enu_m == (east, north, up):
            return {}
        e, n, u = tx.position_enu_m
        return {
            "position_enu_m": (east, north, up),
            "position_provenance": _edit_note(f"({e:g}, {n:g}, {u:g}) m").model_dump(),
        }

    return _replace(survey, tx_id, change)


def set_power(survey: RadioMapProject, tx_id: str, field: str, value_dbm: float) -> RadioMapProject:
    """Set ``reference_rss`` (calibrated RSS at d0) or ``transmit_power`` (metadata), dBm."""
    if field not in ("reference_rss", "transmit_power"):
        raise ConfigError(f"{field!r} is not a power field")
    value = _in_range(value_dbm, field)

    def change(tx: Transmitter) -> dict[str, Any]:
        old: PhysicalParameter = getattr(tx, field)
        return {} if old.value == value else {field: _parameter(value, old)}

    return _replace(survey, tx_id, change)


def set_interval(survey: RadioMapProject, tx_id: str, seconds: float) -> RadioMapProject:
    """Set the BLE advertising or Wi-Fi beacon interval (s)."""
    value = _in_range(seconds, "interval")

    def change(tx: Transmitter) -> dict[str, Any]:
        old = tx.interval
        return {} if old.value == value else {"interval": _parameter(value, old)}

    return _replace(survey, tx_id, change)


def parse_channels(text: str) -> tuple[int, ...]:
    """Parse ``"37, 38, 39"`` into channel numbers (``ConfigError`` when malformed)."""
    parts = [p for p in re.split(r"[,\s;]+", text.strip()) if p]
    if not parts or not all(re.fullmatch(r"\d+", p) for p in parts):
        raise ConfigError(f"Channels must be comma-separated integers, got {text!r}")
    return tuple(int(p) for p in parts)


def set_channels(survey: RadioMapProject, tx_id: str, channels: Sequence[int]) -> RadioMapProject:
    """Set the radio channels (BLE: a subset of 37/38/39; Wi-Fi: one channel of its band)."""
    values = tuple(int(c) for c in channels)
    return _replace(survey, tx_id, lambda tx: {"channels": values})


def set_band(survey: RadioMapProject, tx_id: str, band: str) -> RadioMapProject:
    """Switch a Wi-Fi radio between 2.4 GHz and 5 GHz (its channel becomes 1 or 36)."""
    if band not in BANDS:
        raise ConfigError(f"Unknown band {band!r}; use one of {', '.join(BANDS)}")

    def change(tx: Transmitter) -> dict[str, Any]:
        if tx.band == band:
            return {}
        if tx.technology == "ble":
            raise ConfigError("BLE radios use the 2.4GHz advertising channels 37/38/39")
        return {"band": band, "channels": (DEFAULT_WIFI_CHANNEL[band],)}

    return _replace(survey, tx_id, change)


# ---------------------------------------------------------------------- add / remove


def set_enabled(survey: RadioMapProject, tx_id: str, enabled: bool) -> RadioMapProject:
    """Switch one radio off (kept in ``disabled_transmitters``) or back on.

    A disabled building radio leaves its building's explicit placement (the count drops by
    one); enabling it puts it back unchanged. At least one radio must stay active.
    """
    kind, building, tx = _location(survey, tx_id)
    if (kind != "disabled") == bool(enabled):
        return survey
    if not enabled:
        removed = _remove(survey, kind, building, tx_id)
        return _checked(_raw_set(removed, "disabled", (*removed.disabled_transmitters, tx)), survey)
    rest = [r for r in survey.disabled_transmitters if r.id != tx_id]
    new = _raw_set(survey, "disabled", rest)
    if tx.building_id is None:
        new = _raw_set(new, "ambient", (*new.radios.ambient, tx))
    else:
        frozen = freeze_manual(new, tx.building_id)
        radios = [*studio.effective_placement(frozen, tx.building_id).manual, tx]
        new = _write_building(frozen, tx.building_id, radios)
    return _checked(new, survey)


def _remove(
    survey: RadioMapProject, kind: str, building: str | None, tx_id: str
) -> RadioMapProject:
    if kind == "building":
        assert building is not None
        frozen = freeze_manual(survey, building)
        radios = [r for r in studio.effective_placement(frozen, building).manual if r.id != tx_id]
        return _write_building(frozen, building, radios)
    stored = survey.radios.ambient if kind == "ambient" else survey.disabled_transmitters
    return _raw_set(survey, kind, [r for r in stored if r.id != tx_id])


def remove_transmitter(survey: RadioMapProject, tx_id: str) -> RadioMapProject:
    """Delete one radio (active or disabled); at least one radio must stay active."""
    kind, building, _ = _location(survey, tx_id)
    return _checked(_remove(survey, kind, building, tx_id), survey)


def _next_index(survey: RadioMapProject, prefix: str) -> int:
    known = [tx.id for tx in (*placed(survey), *survey.disabled_transmitters)]
    pattern = re.compile(rf"{re.escape(prefix)}_(\d+)")
    used = [int(m.group(1)) for i in known if (m := pattern.fullmatch(i))]
    return max(used, default=-1) + 1


def add_transmitter(
    survey: RadioMapProject, building_id: str | None, technology: str
) -> RadioMapProject:
    """Add one radio with the building's placement defaults (``None``: an ambient radio).

    A building radio starts at a body-clear point inside the building and switches the
    building to an explicit placement; an ambient radio (REQ-RF-015) starts outdoors,
    outside every building footprint, with ``ambient`` mounting and no building. IDs,
    BSSIDs and BLE identities follow the generated naming (``<building>_<tech>_<NNN>``).
    Drag the new radio on the plan view to place it.
    """
    if technology not in TECHNOLOGIES:
        raise ConfigError(f"Unknown technology {technology!r}; use ble or wifi")
    tech: Technology = "ble" if technology == "ble" else "wifi"
    world = survey_world(survey)
    if building_id is None:
        config = survey.radios.default
        outside = world.free_space().difference(
            union_all([b.footprint.shape() for b in world.buildings])
        )
        if outside.is_empty:
            raise ConfigError("No outdoor space for an ambient radio")
        point = outside.representative_point()
        index = _next_index(survey, f"{AMBIENT_PREFIX}_{tech}")
        base = _radio(config, AMBIENT_PREFIX, tech, index, (point.x, point.y))
        tx = _transmitter(
            base.model_dump()
            | {
                "building_id": None,
                "mounting": "ambient",
                "position_provenance": Provenance(
                    kind="declared_assumption",
                    note="Ambient radio added in the thesisim GUI (user assumption).",
                ).model_dump(),
            }
        )
        return _checked(_raw_set(survey, "ambient", (*survey.radios.ambient, tx)), survey)
    building = next((b for b in world.buildings if b.id == building_id), None)
    if building is None:
        raise ConfigError(f"Unknown building {building_id!r}")
    frozen = freeze_manual(survey, building_id)
    config = studio.effective_placement(frozen, building_id)
    space = free_space(building, world.config.office.body_radius.value)
    if space.is_empty:
        raise ConfigError(f"No free space in building {building_id}")
    point = space.representative_point()
    index = _next_index(frozen, f"{building_id}_{tech}")
    base = _radio(config, building_id, tech, index, (point.x, point.y))
    tx = _transmitter(
        base.model_dump()
        | {
            "position_provenance": Provenance(
                kind="declared_assumption",
                note="Radio added in the thesisim GUI (user assumption).",
            ).model_dump()
        }
    )
    radios = [*config.manual, tx]
    return _checked(_write_building(frozen, building_id, radios), survey)


# ---------------------------------------------------------------------- devices
DEVICE_PRESETS: dict[str, str] = {
    "declared_phone": "Declared receiver profile of the survey's radio section "
    "(uncalibrated assumption; no real phone model)",
    "uji_legacy_floor": "The same profile with the historical -104 dBm Wi-Fi floor of "
    "EXP-ML-07 (thesis corpus, unverified; no device calibration)",
}
"""Survey device models the studio offers (REQ-RMP-006), built from the shipped receiver
profiles: the survey's own receiver and the legacy UJI-derived floor preset."""


def device_receiver(survey: RadioMapProject, device_id: str) -> ReceiverProfile:
    """Receiver profile of a preset device model for this survey."""
    if device_id == "declared_phone":
        return survey.receiver
    if device_id == "uji_legacy_floor":
        floor = legacy_uji_receiver().wifi_sensitivity
        return ReceiverProfile(**(survey.receiver.model_dump() | {"wifi_sensitivity": floor}))
    raise ConfigError(f"Unknown device preset {device_id!r}")


def device_choices(survey: RadioMapProject) -> tuple[str, ...]:
    """Preset device models, then any other device the survey YAML declares."""
    extra = tuple(d.id for d in survey.collection.devices if d.id not in DEVICE_PRESETS)
    return (*DEVICE_PRESETS, *extra)


def set_devices(survey: RadioMapProject, device_ids: Sequence[str]) -> RadioMapProject:
    """Select the simulated device models (one or several, in the order of the choices).

    A kept device keeps its receiver; a newly selected preset gets ``device_receiver``.
    """
    choices = device_choices(survey)
    unknown = set(device_ids) - set(choices)
    if unknown:
        raise ConfigError(f"Unknown device model(s): {sorted(unknown)}")
    if not device_ids:
        raise ConfigError("Select at least one device model")
    if set(device_ids) == {d.id for d in survey.collection.devices}:
        return survey
    current = {d.id: d for d in survey.collection.devices}
    devices = [
        current[i] if i in current else SurveyDevice(id=i, receiver=device_receiver(survey, i))
        for i in choices
        if i in device_ids
    ]
    raw = survey.model_dump()
    raw["collection"]["devices"] = tuple(d.model_dump() for d in devices)
    return studio._rebuild(raw)


# ---------------------------------------------------------------------- GNSS column
def set_gnss_column(
    survey: RadioMapProject, on: bool, config: GnssConfig | None = None
) -> RadioMapProject:
    """Request (or drop) the optional GNSS availability/quality columns (REQ-RMP-019).

    Off by default; ``config`` defaults to the shipped GNSS receiver assumptions. The world's
    own GNSS quality zones always apply (they belong to the copied world).
    """
    if bool(on) == (survey.gnss_quality is not None):
        return survey
    raw = survey.model_dump()
    raw["gnss_quality"] = (config or default_gnss()).model_dump() if on else None
    return studio._rebuild(raw)
