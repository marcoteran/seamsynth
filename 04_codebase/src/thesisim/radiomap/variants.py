"""Immutable session worlds and transmitter identities; no calibration or adjudication."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from pydantic import model_validator
from shapely import Point

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.pedestrian.smoothing import SmoothRoute
from thesisim.rf.config import Transmitter
from thesisim.world.composition import World, validate_world
from thesisim.world.geometry import FloorPlan, Identifier, Solid

if TYPE_CHECKING:
    from thesisim.radiomap.design import SurveyPoint
    from thesisim.radiomap.project import SurveySession


class RadioReplacement(ConfigModel):
    """Retire one baseline radio and introduce a distinct synthetic identity."""

    old_id: Identifier
    new: Transmitter

    @model_validator(mode="after")
    def distinct_identity(self) -> Self:
        """Reusing a column would silently merge two different physical radios."""
        if self.old_id == self.new.id:
            raise ValueError("A replacement must introduce a distinct transmitter ID")
        return self


class FurnitureChange(ConfigModel):
    """Replace/delete an existing solid or add a new one; structural columns excluded.

    Replacement polygons, materials and moments carry their own config provenance.
    object_id=None adds an object; replacement=None removes object_id. Changing a
    furniture position uses a complete replacement Solid, not mutation of the base.
    """

    building_id: Identifier
    object_id: Identifier | None = None
    replacement: Solid | None = None

    @model_validator(mode="after")
    def nonempty_change(self) -> Self:
        """A named replacement preserves object identity; insertion needs a new ID."""
        if self.object_id is None and self.replacement is None:
            raise ValueError("Furniture change needs an existing object or an inserted solid")
        if self.replacement is not None:
            if self.replacement.kind == "column":
                raise ValueError("Session furniture changes cannot alter structural columns")
            if self.object_id is not None and self.replacement.id != self.object_id:
                raise ValueError("Furniture replacement must retain its object ID")
        return self


@dataclass(frozen=True)
class SessionVariant:
    """Resolved immutable world and deployed/active identities for one session."""

    config: SurveySession
    world: World
    deployed_ids: frozenset[str]
    active_ids: frozenset[str]


def session_world(base: World, changes: tuple[FurnitureChange, ...]) -> World:
    """Reconstruct and validate all geometry; preserve the base and its config."""
    if not changes:
        return base
    buildings = {b.id: b for b in base.buildings}
    targets: set[tuple[str, str]] = set()
    for change in changes:
        if change.building_id not in buildings:
            raise ConfigError(f"Unknown furniture building {change.building_id}")
        building = buildings[change.building_id]
        solids = {obj.id: obj for obj in building.solids}
        identifier = change.object_id or (change.replacement.id if change.replacement else "")
        key = change.building_id, identifier
        if key in targets:
            raise ConfigError("Each furniture object may be changed only once per session")
        targets.add(key)
        if change.object_id is not None:
            if change.object_id not in solids:
                raise ConfigError(f"Unknown furniture object {change.object_id}")
            if solids[change.object_id].kind == "column":
                raise ConfigError("Session furniture changes cannot remove structural columns")
            if change.replacement is None:
                del solids[change.object_id]
        elif identifier in solids:
            raise ConfigError("Furniture insertion collides with an existing object ID")
        if change.replacement is not None:
            solids[identifier] = change.replacement
        buildings[building.id] = FloorPlan(
            **(building.model_dump() | {"solids": tuple(solids.values())})
        )
    world = World(
        **(base.model_dump() | {"buildings": tuple(buildings[b.id] for b in base.buildings)})
    )
    report = validate_world(world)
    if not report.valid:
        raise ConfigError(
            "Invalid session furniture geometry: "
            + "; ".join(f"{issue.code}: {issue.message}" for issue in report.issues)
        )
    return world


def realize_sessions(
    base: World, baseline: tuple[Transmitter, ...], sessions: tuple[SurveySession, ...]
) -> tuple[tuple[Transmitter, ...], tuple[SessionVariant, ...]]:
    """Keep a stable union of physical identities and explicit per-session activity.

    Sessions are independent variants of the same baseline, not cumulative edits.
    An identical replacement may be deployed in multiple sessions. A reused ID
    with different config or a reused wireless identity is rejected globally.
    """
    original = {tx.id: tx for tx in baseline}
    union = dict(original)
    variants = []
    for session in sessions:
        replaced = [entry.old_id for entry in session.replacements]
        if len(set(replaced)) != len(replaced) or set(replaced) - original.keys():
            raise ConfigError("Each replacement must target one distinct baseline transmitter")
        new_ids = [entry.new.id for entry in session.replacements]
        if len(set(new_ids)) != len(new_ids) or set(new_ids) & original.keys():
            raise ConfigError(
                "Replacement transmitter IDs must be distinct from baseline and peers"
            )
        for entry in session.replacements:
            if entry.new.id in union and union[entry.new.id] != entry.new:
                raise ConfigError("A replacement ID has conflicting configurations across sessions")
            union[entry.new.id] = entry.new
        deployed = (original.keys() - set(replaced)) | set(new_ids)
        if (
            set(session.failed_transmitters)
            | session.power_offsets.keys()
            | session.power_drift_rates.keys()
        ) - deployed:
            raise ConfigError("Session references an unknown or retired transmitter")
        world = session_world(base, session.furniture_changes)
        for identifier in deployed:
            tx = union[identifier]
            containing = {
                b.id
                for b in world.buildings
                if b.footprint.shape().covers(Point(tx.position_enu_m[:2]))
            }
            if (tx.building_id is None and containing) or (
                tx.building_id is not None and tx.building_id not in containing
            ):
                raise ConfigError(
                    "Session transmitter position conflicts with its building identity"
                )
        variants.append(
            SessionVariant(
                session,
                world,
                frozenset(deployed),
                frozenset(deployed - set(session.failed_transmitters)),
            )
        )
    identities = []
    for tx in union.values():
        identities.append(
            (
                tx.technology,
                tx.bssid.lower() if tx.bssid else (tx.uuid or "").lower(),
                tx.major,
                tx.minor,
            )
        )
    if len(set(identities)) != len(identities):
        raise ConfigError("Replacement must introduce a distinct wireless identity")
    return tuple(union.values()), tuple(variants)


def validate_captures(
    variant: SessionVariant, points: tuple[SurveyPoint, ...], path: SmoothRoute | None
) -> None:
    """Reject blocked samples and certify entire walk pieces, including between ticks."""
    free = variant.world.free_space()
    if any(not free.covers(Point(p.position_enu_m[:2])) for p in points):
        raise ConfigError(
            f"Session {variant.config.id}: furniture blocks a survey capture; revise the design"
        )
    if path is not None:
        if any(not free.covers(Point(w.position)) for w in path.route.waypoints) or any(
            not free.covers(piece.certificate()) for leg in path.legs for piece in leg.pieces
        ):
            raise ConfigError(
                f"Session {variant.config.id}: furniture blocks the continuous walk between captures"
            )


def power_shift(session: SurveySession, transmitter_id: str, elapsed_s: float) -> float:
    """Offset + declared linear drift in dB, relative to the session start clock."""
    if not math.isfinite(elapsed_s) or elapsed_s < 0:
        raise ConfigError("Session elapsed time must be finite and nonnegative")
    offset = session.power_offsets.get(transmitter_id)
    rate = session.power_drift_rates.get(transmitter_id)
    value = (offset.value if offset else 0.0) + (rate.value * elapsed_s if rate else 0.0)
    if not math.isfinite(value):
        raise ConfigError("Session power drift overflows; reduce the rate or duration")
    return value
