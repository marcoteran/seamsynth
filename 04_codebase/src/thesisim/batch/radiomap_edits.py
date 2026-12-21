"""Validated, immutable edits of a radio-map survey for the Radio Map Studio (M9); no Qt.

The studio edits its own S2 survey configuration, a ``RadioMapProject`` (the file the CLI
runs with ``thesisim radiomap generate <file>``), separate from the inertial run project by
design (spec §6.13 item 5: "distinct from the World tab"). ``survey_from_project`` copies
the run project's world, seeds, magnetic field and saved radio layout into it; the copy
goes one way only (ADR-064). Every edit returns a new, fully revalidated survey or raises
``ConfigError`` with a message the tab shows inline. Edited scalars get an explicit
``declared_assumption`` provenance through ``project_edits``.

Generation, QA maps and the data card are the M3 headless products
(``thesisim.radiomap``); nothing here trains a model, calibrates a channel or produces
evidence. Every dataset is synthetic E0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import yaml
from pydantic import ValidationError

from thesisim.batch import project_edits as edits
from thesisim.core.errors import ConfigError, OutputExistsError, ThesisimError
from thesisim.core.rng import RandomStreams
from thesisim.radiomap.design import reference_points
from thesisim.radiomap.project import RadioMapProject, as_walk_project, load_radiomap_project
from thesisim.rf.config import PropagationConfig
from thesisim.rf.placement import PlacementConfig, place_transmitters
from thesisim.rf.propagation import make_propagation
from thesisim.sensors.project import InertialProject
from thesisim.truth.device import CarryingMode
from thesisim.world.composition import World, compose_world

Strategy = Literal["corners", "uniform_grid", "max_coverage", "min_gdop"]
STRATEGIES: tuple[Strategy, ...] = get_args(Strategy)
"""Generated placement strategies; ``manual`` radios stay in YAML (KNOWN_LIMITATIONS)."""
PROPAGATION_MODELS: tuple[str, ...] = get_args(PropagationConfig.model_fields["model"].annotation)
NOISE_SWITCHES = (
    "shadowing_enabled",
    "fading_enabled",
    "temporal_enabled",
    "body_enabled",
    "detection_enabled",
)
"""Independent stochastic toggles of ``RFNoiseConfig`` (REQ-RMP; synthesis only)."""
SurveyMethod = Literal["grid", "random", "walk_survey"]
SURVEY_METHODS: tuple[SurveyMethod, ...] = get_args(SurveyMethod)
"""``custom`` point imports stay in YAML/CLI (``radiomap.design.import_points``)."""
SplitMethod = Literal["spatial_block", "reference_point", "device", "session"]
SPLIT_METHODS: tuple[SplitMethod, ...] = get_args(SplitMethod)
CARRYING_MODES: tuple[CarryingMode, ...] = get_args(CarryingMode)
MAX_HEADINGS = 16
"""Upper bound of the evenly spaced heading count offered by the studio form."""
DEFAULT_MAX_ROWS = 2_000_000
"""``write_radiomap`` default row cap, shown and editable in the studio."""
SHARED_KEYS = (
    "schema_version",
    "project_name",
    "run_seed",
    "survey_seed",
    "batch_master_seed",
    "presentation",
    "world",
    "magnetic",
)
"""Top-level run-project values copied into the survey by ``survey_from_project``."""
RADIO_KEYS = ("radios", "propagation", "rf_noise", "receiver")
"""The saved radio section copied when the run project has one (``InertialProject.radio``)."""
STUDIO_DEVICE = "declared_phone"
"""Survey device whose receiver follows the copied receiver profile."""


def _rebuild(raw: dict[str, Any]) -> RadioMapProject:
    try:
        return RadioMapProject(**raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first.get("loc", ())) or "survey"
        raise ConfigError(f"Invalid edit ({where}): {first.get('msg', exc)}") from exc
    except ThesisimError as exc:
        raise ConfigError(f"Invalid edit: {exc}") from exc


def default_survey() -> RadioMapProject:
    """The shipped S2 defaults (four BLE plus four Wi-Fi radios per building, 1 m grid)."""
    return load_radiomap_project()


def survey_from_project(
    project: InertialProject, base: RadioMapProject | None = None
) -> RadioMapProject:
    """Copy the run project's world, seeds, magnetic field and radio section into a survey.

    Survey design, collection axes, split and walking settings come from ``base`` (or the
    shipped defaults). The receiver of the ``declared_phone`` survey device follows the
    copied receiver profile, as ``load_radiomap_project`` composes it.
    """
    survey = base if base is not None else default_survey()
    raw = survey.model_dump()
    source = project.model_dump()
    for key in SHARED_KEYS:
        raw[key] = source[key]
    if project.radio is not None:
        for key in RADIO_KEYS:
            raw[key] = source["radio"][key]
        for device in raw["collection"]["devices"]:
            if device["id"] == STUDIO_DEVICE:
                device["receiver"] = source["radio"]["receiver"]
    return _rebuild(raw)


def matches_project(survey: RadioMapProject, project: InertialProject) -> bool:
    """Whether the survey still holds the run project's world, seeds and radio section."""
    try:
        return survey_from_project(project, survey) == survey
    except ConfigError:
        return False


def survey_world(survey: RadioMapProject) -> World:
    """Compose the survey world (``ConfigError`` with the reason when it cannot)."""
    try:
        return compose_world(survey.world)
    except ThesisimError as exc:
        raise ConfigError(f"World cannot be composed: {exc}") from exc


def building_ids(survey: RadioMapProject) -> tuple[str, ...]:
    """Buildings of the survey world, in world order."""
    return tuple(b.id for b in survey_world(survey).buildings)


def effective_placement(survey: RadioMapProject, building_id: str) -> PlacementConfig:
    """The per-building override when one exists, else the shared default placement."""
    for entry in survey.radios.overrides:
        if entry.building_id == building_id:
            return entry.placement
    return survey.radios.default


def has_override(survey: RadioMapProject, building_id: str) -> bool:
    """Whether ``building_id`` has its own placement override."""
    return any(e.building_id == building_id for e in survey.radios.overrides)


def _set_placement(
    survey: RadioMapProject, building_id: str, changes: dict[str, Any]
) -> RadioMapProject:
    if building_id not in building_ids(survey):
        raise ConfigError(f"Unknown building {building_id!r}")
    current = effective_placement(survey, building_id).model_dump()
    placement = current | changes
    if placement == current:
        return survey
    raw = survey.model_dump()
    overrides = [o for o in raw["radios"]["overrides"] if o["building_id"] != building_id]
    if placement != raw["radios"]["default"]:  # back to the shared default: no override
        overrides.append({"building_id": building_id, "placement": placement})
    order = {b: i for i, b in enumerate(building_ids(survey))}
    raw["radios"]["overrides"] = tuple(sorted(overrides, key=lambda o: order[o["building_id"]]))
    return _rebuild(raw)


def set_building_counts(
    survey: RadioMapProject, building_id: str, ble: int, wifi: int
) -> RadioMapProject:
    """Set the BLE and Wi-Fi transmitter counts of one building (a placement override).

    Raises:
        ConfigError: unknown building, counts outside 0..128 or no transmitter at all in the
            survey (generation needs at least one).
    """
    if type(ble) is not int or type(wifi) is not int:
        raise ConfigError("Transmitter counts must be integers")
    new = _set_placement(survey, building_id, {"ble_count": ble, "wifi_count": wifi})
    if (
        new is not survey
        and not any(
            effective_placement(new, b).ble_count + effective_placement(new, b).wifi_count
            for b in building_ids(new)
        )
        and not new.radios.ambient
    ):
        raise ConfigError("The survey needs at least one transmitter")
    return new


def set_building_strategy(
    survey: RadioMapProject, building_id: str, strategy: str
) -> RadioMapProject:
    """Set the placement strategy of one building (generated strategies only)."""
    if strategy not in STRATEGIES:
        raise ConfigError(
            f"Strategy {strategy!r} is not offered in the studio (manual radios: edit the YAML)"
        )
    return _set_placement(survey, building_id, {"strategy": strategy})


def set_propagation_model(survey: RadioMapProject, model: str) -> RadioMapProject:
    """Select the mean propagation model (ITU-style only as the verified M3 backend)."""
    if model not in PROPAGATION_MODELS:
        raise ConfigError(f"Unknown propagation model {model!r}")
    return edits.set_choice(survey, ("propagation", "model"), model)


def set_noise_switch(survey: RadioMapProject, name: str, on: bool) -> RadioMapProject:
    """Toggle one stochastic component (shadowing, fading, temporal, body, detection)."""
    if name not in NOISE_SWITCHES:
        raise ConfigError(f"Unknown stochastic switch {name!r}")
    return edits.set_flag(survey, ("rf_noise", name), on)


def set_survey_method(survey: RadioMapProject, method: str) -> RadioMapProject:
    """Switch between a static grid, a static random design and a continuous walk.

    A walk needs a spatial-block, device or session split and replaces the static axes
    (one sample per point, one zero heading), as ``as_walk_project`` does; leaving the walk
    restores the shipped static axes (samples per point and headings).
    """
    if method not in SURVEY_METHODS:
        raise ConfigError(
            f"Survey method {method!r} is not offered in the studio (custom points: edit the YAML)"
        )
    if method == survey.survey.method:
        return survey
    if method == "walk_survey":
        return as_walk_project(survey)
    raw = survey.model_dump()
    raw["survey"]["method"] = method
    if survey.walking is not None:
        static = default_survey().collection
        raw["walking"] = None
        raw["collection"]["samples_per_point"] = static.samples_per_point
        raw["collection"]["headings"] = tuple(h.model_dump() for h in static.headings)
    return _rebuild(raw)


def set_random_count(survey: RadioMapProject, count: int) -> RadioMapProject:
    """Number of uniformly drawn reference points of a random design (1..10000)."""
    return edits.set_choice(survey, ("survey", "random_count"), int(count))


def set_samples_per_point(survey: RadioMapProject, count: int) -> RadioMapProject:
    """Repeated stationary captures per point/device/mode/heading/session burst."""
    return edits.set_choice(survey, ("collection", "samples_per_point"), int(count))


def set_heading_count(survey: RadioMapProject, count: int) -> RadioMapProject:
    """Evenly spaced capture headings ``2πk/count`` (k = 0..count-1)."""
    if type(count) is not int or not 1 <= count <= MAX_HEADINGS:
        raise ConfigError(f"Heading count must be an integer in 1..{MAX_HEADINGS}")
    if len(survey.collection.headings) == count and all(
        math.isclose(h.value, 2 * math.pi * k / count)
        for k, h in enumerate(survey.collection.headings)
    ):
        return survey
    raw = survey.model_dump()
    unit = survey.collection.headings[0].unit
    raw["collection"]["headings"] = tuple(
        edits._parameter(
            2 * math.pi * k / count,
            unit,
            None,
            f"Edited in the thesisim GUI: {count} evenly spaced headings (user assumption).",
        )
        for k in range(count)
    )
    return _rebuild(raw)


def set_carrying_modes(survey: RadioMapProject, modes: tuple[str, ...]) -> RadioMapProject:
    """Carrying poses captured at every point (nonempty, unique, in canonical order)."""
    unknown = set(modes) - set(CARRYING_MODES)
    if unknown:
        raise ConfigError(f"Unknown carrying mode(s): {sorted(unknown)}")
    if not modes:
        raise ConfigError("Select at least one carrying mode")
    ordered = [m for m in CARRYING_MODES if m in modes]
    if tuple(ordered) == survey.collection.carrying_modes:
        return survey
    raw = survey.model_dump()
    raw["collection"]["carrying_modes"] = tuple(ordered)
    return _rebuild(raw)


def set_split_method(survey: RadioMapProject, method: str) -> RadioMapProject:
    """Generalization target of the train/validation/test split (no row shuffling)."""
    if method not in SPLIT_METHODS:
        raise ConfigError(f"Unknown split method {method!r}")
    return edits.set_choice(survey, ("split", "method"), method)


def set_survey_seed(survey: RadioMapProject, seed: int) -> RadioMapProject:
    """The survey's own random stream seed (independent of the run seed)."""
    return edits.set_choice(survey, ("survey_seed",), int(seed))


# ---------------------------------------------------------------------- previews
@dataclass(frozen=True)
class TransmitterRow:
    """One placed transmitter as the studio table shows it (ENU meters)."""

    id: str
    building_id: str | None
    technology: str
    band: str
    channels: str
    east_m: float
    north_m: float
    up_m: float
    mounting: str


def transmitter_table(survey: RadioMapProject) -> list[TransmitterRow]:
    """Place the survey's transmitters (deterministic M3 placement) for the table preview."""
    world = survey_world(survey)
    try:
        radios = place_transmitters(world, survey.radios, make_propagation(survey.propagation))
    except ThesisimError as exc:
        raise ConfigError(f"Placement failed: {exc}") from exc
    return [
        TransmitterRow(
            tx.id,
            tx.building_id,
            tx.technology,
            tx.band,
            ",".join(str(c) for c in tx.channels),
            *tx.position_enu_m,
            tx.mounting,
        )
        for tx in radios
    ]


@dataclass(frozen=True)
class SurveySize:
    """Reference points and rows a static design will generate (``None`` for a walk)."""

    points: int | None
    rows: int | None
    message: str


def survey_size(survey: RadioMapProject) -> SurveySize:
    """Count the reference points and rows of a static survey before generating it."""
    if survey.walking is not None:
        return SurveySize(None, None, "Continuous walk: rows follow the planned trajectory")
    try:
        points = len(
            reference_points(survey_world(survey), survey.survey, RandomStreams(survey.survey_seed))
        )
    except ThesisimError as exc:
        return SurveySize(None, None, f"✗ {exc}")
    c = survey.collection
    rows = (
        points
        * c.samples_per_point
        * len(c.headings)
        * len(c.carrying_modes)
        * len(c.devices)
        * len(c.sessions)
    )
    return SurveySize(points, rows, f"{points} reference points → {rows} fingerprint rows")


# ---------------------------------------------------------------------- files
def save_survey(survey: RadioMapProject, path: Path, *, overwrite: bool = False) -> None:
    """Write the survey YAML (loads with ``load_radiomap_project`` and the CLI)."""
    content = yaml.safe_dump(survey.model_dump(mode="json"), sort_keys=True, allow_unicode=True)
    try:
        with path.open("w" if overwrite else "x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    except FileExistsError as exc:
        raise OutputExistsError(f"{path} exists; choose another path or confirm overwrite") from exc


def load_survey(path: Path) -> RadioMapProject:
    """Load a saved survey YAML."""
    return load_radiomap_project(path)


def generate(survey: RadioMapProject, output_root: Path, max_rows: int = DEFAULT_MAX_ROWS) -> Path:
    """Write one synthetic radio-map bundle (``thesisim.radiomap.generate.write_radiomap``)."""
    from thesisim.radiomap.generate import write_radiomap

    return write_radiomap(survey, output_root=output_root, max_rows=max_rows)


@dataclass(frozen=True)
class QaMaps:
    """Baseline point maps of a generated bundle (``qa/maps.npz``)."""

    position_enu_m: np.ndarray
    layers: dict[str, np.ndarray]
    transmitter_ids: tuple[str, ...]


QA_LAYERS = {
    "coverage_count": "Transmitters above sensitivity",
    "best_server_index": "Best detected server (index)",
    "geometric_dop": "Unit-range horizontal GDOP",
    "magnetic_magnitude_ut": "Magnetic magnitude (µT)",
}
"""QA heatmaps of the studio and their labels (the M3 QA product, deterministic means)."""


def read_qa(bundle: Path) -> QaMaps:
    """Read the QA point maps written with a bundle."""
    path = bundle / "qa" / "maps.npz"
    if not path.is_file():
        raise ConfigError(f"No QA maps in {bundle}")
    with np.load(path) as data:
        return QaMaps(
            np.asarray(data["position_enu_m"], dtype=float),
            {k: np.asarray(data[k], dtype=float) for k in QA_LAYERS},
            tuple(str(t) for t in data["transmitter_ids"]),
        )


def bundle_world(bundle: Path) -> World:
    """Compose the world saved with a bundle (``project.thesisim.yaml``) for its QA map."""
    return survey_world(load_survey(bundle / "project.thesisim.yaml"))


def read_data_card(bundle: Path) -> str:
    """The bundle's data card text (``data_card.yaml``)."""
    path = bundle / "data_card.yaml"
    if not path.is_file():
        raise ConfigError(f"No data card in {bundle}")
    return path.read_text(encoding="utf-8")


def export_files(bundle: Path) -> list[str]:
    """Relative paths of the UJI/Tampere-style compatibility exports of a bundle."""
    root = bundle / "exports"
    return sorted(p.relative_to(bundle).as_posix() for p in root.rglob("*") if p.is_file())
