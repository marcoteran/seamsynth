"""Batch sweep definitions, design generators and the run plan (M10, REQ-BAT-002/003); no Qt.

A sweep names a *base* (the three run documents of ``run_single``: inertial project, model
run, estimation roster), a list of *factors* with their *levels* and a *design*:

- ``full_factorial``: every combination of levels (factor order is the nesting order, the
  last factor varies fastest);
- ``one_at_a_time``: the baseline point (each factor at its ``baseline`` level, by default
  its first level), then, factor by factor, every other level with all remaining factors at
  their baselines;
- ``latin_hypercube``: ``n_points`` points over the level *indices*: each factor's unit
  interval is cut into ``n_points`` strata, permuted and sampled once per stratum with a
  stream derived from the batch master seed, then mapped to a level index.

A factor addresses one target document (``sensors`` = ``InertialProject``, ``models`` =
``ModelRunProject``, ``estimation`` = ``EstimationProject``) and a dotted path inside its
JSON dump (integer segments index lists, e.g. ``filters.4.particles.particles``), or it
names an alias of :data:`ALIASES`. A ``PhysicalParameter`` node gets its ``value`` set and
its provenance replaced by ``declared_assumption`` with the note ``batch sweep level
<factor>=<level>``: a sweep level is a user assumption, never a calibration.

Seeds (common random numbers): replicate ``r`` uses the run seed
``RandomStreams(batch_master_seed).seed("batch/replicate/<r>")`` in **every** design point,
so runs of the same replicate are paired across design points as estimators are paired
within a run. The radio-map survey seed stays the base project's unless a factor targets
it; no derived run seed may equal a survey seed (the leakage guard's rule), which is
checked before any run starts.

Everything planned here is synthetic engineering configuration (evidence label E0).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np
import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from thesisim.core.config import ConfigModel, Seed, _UniqueKeyLoader, migrate_config
from thesisim.core.errors import ConfigError, ThesisimError
from thesisim.core.rng import RandomStreams

if TYPE_CHECKING:
    from thesisim.estimation.runner import EstimationProject
    from thesisim.models.runner import ModelRunProject
    from thesisim.sensors.project import InertialProject

Level = bool | int | float | str
"""One factor level: a YAML scalar (boolean, integer, finite float or non-empty string)."""
Target = Literal["sensors", "models", "estimation"]
TARGETS: tuple[Target, ...] = ("sensors", "models", "estimation")
DesignKind = Literal["full_factorial", "one_at_a_time", "latin_hypercube"]
MAX_DESIGN_POINTS = 100_000
"""Upper bound of the design size (protects against an accidental combinatorial explosion)."""
SEED_RULE = (
    "common random numbers: replicate r uses RandomStreams(batch_master_seed)"
    '.seed("batch/replicate/<r>") as run_seed in every design point; the survey seed is the '
    "base project's unless a factor targets it, and no run seed may equal a survey seed"
)
"""Human-readable seed rule, copied into the batch index and the batch report."""
NAME_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$"
_PATH_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*(\.([A-Za-z_][A-Za-z0-9_]*|[0-9]+))*$"
_FORBIDDEN_ROOTS = {"schema_version", "run_seed", "batch_master_seed"}
"""Paths a factor may not address: the run seed is owned by the seed rule."""

Path_ = tuple[str | int, ...]
"""Parsed dotted path: keys and list indices."""


def _level_key(level: Level) -> tuple[str, str]:
    """Type-aware identity of a level (``1``, ``1.0`` and ``True`` stay distinct)."""
    return type(level).__name__, repr(level)


def level_text(level: Level) -> str:
    """Stable text of a level for notes, tables and messages."""
    if isinstance(level, bool):
        return "true" if level else "false"
    return str(level)


# ---------------------------------------------------------------------------- schema
class Factor(ConfigModel):
    """One swept factor: what it changes and the levels it takes.

    Exactly one addressing form is allowed: ``alias`` (a name of :data:`ALIASES`), or
    ``target`` plus ``path``. Levels keep their YAML type; a level written to a
    ``PhysicalParameter`` must be a finite number in that parameter's unit.
    """

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,47}$")
    alias: str | None = None
    target: Target | None = None
    path: str | None = Field(default=None, pattern=_PATH_PATTERN)
    levels: tuple[Level, ...] = Field(min_length=1, max_length=1000)
    baseline: Level | None = None
    """Level of the one-at-a-time baseline point; ``None`` selects the first level."""

    @model_validator(mode="after")
    def check_addressing(self) -> Self:
        """Require one addressing form, known aliases, distinct levels and a valid baseline."""
        by_path = self.target is not None or self.path is not None
        if self.alias is not None and by_path:
            raise ValueError("A factor uses either alias, or target and path, not both")
        if self.alias is None and (self.target is None or self.path is None):
            raise ValueError("A factor needs either alias, or both target and path")
        if self.alias is not None and self.alias not in ALIASES:
            raise ValueError(f"Unknown alias {self.alias!r}; known: {sorted(ALIASES)}")
        if self.path is not None:
            root = self.path.split(".")[0]
            if root in _FORBIDDEN_ROOTS:
                raise ValueError(f"{root} is owned by the batch seed rule and cannot be swept")
            if root == "survey_seed" and self.target != "sensors":
                raise ValueError("survey_seed can only be swept on the sensors document")
        keys = [_level_key(v) for v in self.levels]
        if len(set(keys)) != len(keys):
            raise ValueError("Factor levels must be distinct")
        if any(isinstance(v, str) and not v for v in self.levels):
            raise ValueError("String levels must not be empty")
        if self.baseline is not None and _level_key(self.baseline) not in keys:
            raise ValueError("baseline must be one of the levels")
        return self

    @property
    def baseline_index(self) -> int:
        """Index of the one-at-a-time baseline level."""
        if self.baseline is None:
            return 0
        return [_level_key(v) for v in self.levels].index(_level_key(self.baseline))

    @property
    def resolved_target(self) -> Target:
        """Target document of the factor (the alias's when addressed by alias)."""
        if self.alias is not None:
            return ALIASES[self.alias].target
        assert self.target is not None
        return self.target

    @property
    def description(self) -> str:
        """``alias <name>`` or ``<target>:<path>``, for tables."""
        return f"alias {self.alias}" if self.alias is not None else f"{self.target}:{self.path}"


class BaseDocuments(ConfigModel):
    """The documents every design point starts from; ``None`` selects the shipped default.

    ``sensors`` is an inertial project (``*.thesisim.yaml``; default
    ``default_sensor_suite()``), ``models`` a model-run YAML (default ``default_model_run()``)
    and ``estimation`` an estimation YAML (default ``default_estimation_project()``).
    Relative paths resolve against the sweep file's folder. ``duration_s`` simulates only
    that acquisition prefix [s] (``with_duration``); ``None`` keeps the project's own.
    """

    sensors: str | None = Field(default=None, min_length=1)
    models: str | None = Field(default=None, min_length=1)
    estimation: str | None = Field(default=None, min_length=1)
    duration_s: float | None = Field(default=None, gt=0.0, le=1e6)


class DesignConfig(ConfigModel):
    """Design kind; ``n_points`` is the Latin-hypercube size (and only allowed there)."""

    kind: DesignKind = "full_factorial"
    n_points: int | None = Field(default=None, ge=1, le=MAX_DESIGN_POINTS)

    @model_validator(mode="after")
    def check_points(self) -> Self:
        """Latin hypercube needs ``n_points``; the other designs derive their size."""
        if (self.kind == "latin_hypercube") != (self.n_points is not None):
            raise ValueError("n_points is required by, and only allowed for, latin_hypercube")
        return self


class SweepDefinition(ConfigModel):
    """A batch sweep (``*.sweep.yaml``): base documents, factors, design and log level.

    ``batch_master_seed`` overrides the base inertial project's ``batch_master_seed``
    (``ProjectConfig``); ``None`` keeps the project's. ``log_level: summary`` deletes the
    heavy per-step Parquet logs of the sensor, model and estimation bundles after scoring
    (manifests, hashes and the whole evaluation bundle stay); ``full`` keeps everything.
    """

    schema_version: Literal[1] = 1
    name: str = Field(pattern=NAME_PATTERN)
    description: str = Field(default="", max_length=2000)
    base: BaseDocuments = Field(default_factory=BaseDocuments)
    design: DesignConfig = Field(default_factory=DesignConfig)
    factors: tuple[Factor, ...] = Field(default=(), max_length=32)
    batch_master_seed: Seed | None = None
    log_level: Literal["summary", "full"] = "summary"

    @model_validator(mode="after")
    def check_factors(self) -> Self:
        """Unique factor names, a nonempty hypercube and a bounded design size."""
        names = [f.name for f in self.factors]
        if len(set(names)) != len(names):
            raise ValueError("Factor names must be unique")
        if self.design.kind == "latin_hypercube" and not self.factors:
            raise ValueError("latin_hypercube needs at least one factor")
        if self.design.kind == "full_factorial":
            size = math.prod(len(f.levels) for f in self.factors)
            if size > MAX_DESIGN_POINTS:
                raise ValueError(f"Full factorial has {size} points (> {MAX_DESIGN_POINTS})")
        return self


def load_sweep(path: Path) -> SweepDefinition:
    """Load a UTF-8 sweep YAML (duplicate keys refused) and resolve its base paths.

    Relative ``base`` paths become absolute against ``path``'s folder, so the returned
    definition does not depend on the working directory.

    Raises:
        ConfigError: unreadable file, invalid YAML or schema; the message names the path.
    """
    try:
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
        if not isinstance(raw, dict):
            raise ConfigError("A sweep must be a YAML mapping with schema_version: 1.")
        sweep = SweepDefinition.model_validate_json(json.dumps(migrate_config(raw)))
    except (OSError, UnicodeError, yaml.YAMLError, ValueError, TypeError, ConfigError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    return resolve_base_paths(sweep, path.resolve().parent)


def resolve_base_paths(sweep: SweepDefinition, folder: Path) -> SweepDefinition:
    """Return ``sweep`` with relative base document paths made absolute against ``folder``."""
    update: dict[str, str] = {}
    for key in ("sensors", "models", "estimation"):
        text = getattr(sweep.base, key)
        if text is not None and not Path(text).is_absolute():
            update[key] = str((folder / text).resolve())
    if not update:
        return sweep
    return sweep.model_copy(update=dict(base=sweep.base.model_copy(update=update)))


def save_sweep(sweep: SweepDefinition, path: Path) -> None:
    """Write ``sweep`` as YAML (keys sorted); the destination must not exist."""
    content = yaml.safe_dump(sweep.model_dump(mode="json"), sort_keys=True, allow_unicode=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


# ---------------------------------------------------------------------------- documents
@dataclass(frozen=True)
class RunDocuments:
    """The three ``run_single`` documents of one design point (run seed not yet set)."""

    sensors: InertialProject
    models: ModelRunProject
    estimation: EstimationProject

    def get(self, target: Target) -> BaseModel:
        """The document addressed by ``target``."""
        document: BaseModel = getattr(self, target)
        return document

    def replace(self, target: Target, document: BaseModel) -> RunDocuments:
        """A copy with ``target`` replaced (the document type is checked)."""
        from thesisim.estimation.runner import EstimationProject
        from thesisim.models.runner import ModelRunProject
        from thesisim.sensors.project import InertialProject

        if target == "sensors" and isinstance(document, InertialProject):
            return RunDocuments(document, self.models, self.estimation)
        if target == "models" and isinstance(document, ModelRunProject):
            return RunDocuments(self.sensors, document, self.estimation)
        if target == "estimation" and isinstance(document, EstimationProject):
            return RunDocuments(self.sensors, self.models, document)
        raise ConfigError(f"A {type(document).__name__} cannot replace the {target} document")

    def as_json(self) -> dict[str, str]:
        """Canonical JSON of each document (sorted keys), keyed by target."""
        return {
            t: json.dumps(self.get(t).model_dump(mode="json"), sort_keys=True, allow_nan=False)
            for t in TARGETS
        }


def _absolute_model_paths(raw: dict[str, Any], folder: Path) -> dict[str, Any]:
    """Make relative model-package and radio-map paths absolute against ``folder``.

    ``run_single`` resolves relative paths against each run's own output folder, which in a
    batch is a fresh directory, so relative paths would never resolve.
    """
    for spec in raw.get("models", []):
        for key in ("package", "radio_map"):
            text = spec.get(key)
            if isinstance(text, str) and not Path(text).is_absolute():
                spec[key] = str((folder / text).resolve())
    return raw


def load_base(sweep: SweepDefinition) -> RunDocuments:
    """Load (or default) and validate the base documents of ``sweep``.

    Raises:
        ConfigError: a base file is missing or invalid.
    """
    from thesisim.batch.single_run import with_duration
    from thesisim.estimation.runner import default_estimation_project, load_estimation_project
    from thesisim.models.runner import ModelRunProject, default_model_run, load_model_run
    from thesisim.sensors.project import load_inertial_project
    from thesisim.sensors.suite import default_sensor_suite

    base = sweep.base
    sensors = load_inertial_project(Path(base.sensors)) if base.sensors else default_sensor_suite()
    if base.duration_s is not None:
        sensors = with_duration(sensors, base.duration_s)
    if base.models:
        loaded = load_model_run(Path(base.models))
        raw = _absolute_model_paths(loaded.model_dump(mode="json"), Path(base.models).parent)
        models = ModelRunProject.model_validate_json(json.dumps(raw))
    else:
        models = default_model_run()
    estimation = (
        load_estimation_project(Path(base.estimation))
        if base.estimation
        else default_estimation_project()
    )
    return RunDocuments(sensors, models, estimation)


# ---------------------------------------------------------------------------- level edits
def parse_path(text: str) -> Path_:
    """``"filters.4.particles"`` → ``("filters", 4, "particles")``."""
    return tuple(int(p) if p.isdigit() else p for p in text.split("."))


def level_note(factor: str, level: Level) -> str:
    """Provenance note of a swept value: ``batch sweep level <factor>=<level>``."""
    return f"batch sweep level {factor}={level_text(level)}"


def _is_parameter(node: object) -> bool:
    return isinstance(node, dict) and set(node) == {"value", "unit", "provenance"}


def _assumption(note: str) -> dict[str, Any]:
    return dict(kind="declared_assumption", reference=None, note=note, verified=False)


def _revalidate(cls: type[BaseModel], raw: Any, where: str) -> BaseModel:
    try:
        return cls.model_validate_json(json.dumps(raw, allow_nan=False))
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first.get("loc", ())) or "document"
        raise ConfigError(f"{where}: invalid value ({loc}): {first.get('msg', exc)}") from exc
    except (ThesisimError, ValueError) as exc:
        raise ConfigError(f"{where}: {exc}") from exc


def set_path(document: BaseModel, path: Path_, level: Level, note: str) -> BaseModel:
    """Return ``document`` with the value at ``path`` set to ``level`` (fully revalidated).

    A ``PhysicalParameter`` node keeps its unit, takes ``level`` (a finite number) as its
    value and gets a ``declared_assumption`` provenance carrying ``note``. Any other node
    must be a scalar (or null) and is replaced by ``level`` as is.

    Raises:
        ConfigError: unknown path, non-scalar node, non-numeric level for a parameter, or a
            value the document's schema rejects.
    """
    raw = document.model_dump(mode="json")
    label = ".".join(str(p) for p in path)
    parent: Any = raw
    for key in path[:-1]:
        try:
            parent = parent[key]
        except (KeyError, IndexError, TypeError) as exc:
            raise ConfigError(f"No value at {label}") from exc
    last = path[-1]
    try:
        current = parent[last]
    except (KeyError, IndexError, TypeError) as exc:
        raise ConfigError(f"No value at {label}") from exc
    if _is_parameter(current):
        if isinstance(level, bool) or not isinstance(level, int | float):
            raise ConfigError(f"{label} is a physical parameter; the level must be a number")
        if not math.isfinite(level):
            raise ConfigError(f"{label}: the level must be finite")
        parent[last] = dict(value=float(level), unit=current["unit"], provenance=_assumption(note))
    elif isinstance(current, dict | list):
        raise ConfigError(f"{label} is a configuration section, not a single value")
    else:
        parent[last] = level
    return _revalidate(type(document), raw, label)


def _restamp(before: Any, after: Any, note: str) -> Any:
    """Copy of ``after`` whose rewritten physical parameters carry the batch provenance.

    A parameter counts as rewritten when its value *or* its provenance changed, so the GUI
    note a reused edit helper writes never reaches a batch document.
    """
    if _is_parameter(after):
        return {**after, "provenance": _assumption(note)} if before != after else after
    if isinstance(after, dict):
        return {
            k: _restamp(before.get(k) if isinstance(before, dict) else None, v, note)
            for k, v in after.items()
        }
    if isinstance(after, list):
        old = before if isinstance(before, list) else []
        return [_restamp(old[i] if i < len(old) else None, v, note) for i, v in enumerate(after)]
    return after


def _with_batch_provenance(before: BaseModel, after: BaseModel, note: str) -> BaseModel:
    """Re-record the provenance of every parameter a reused GUI edit helper changed."""
    raw = _restamp(before.model_dump(mode="json"), after.model_dump(mode="json"), note)
    return _revalidate(type(after), raw, "batch provenance")


# ---------------------------------------------------------------------------- aliases
AliasApply = Callable[[BaseModel, Level, str], BaseModel]


@dataclass(frozen=True)
class FactorAlias:
    """A named factor of the spec's example list mapped onto the existing project models."""

    name: str
    target: Target
    description: str
    apply: AliasApply
    path: str | None = None
    """Dotted path for path aliases; ``None`` for aliases that edit several values."""


def _path_alias(name: str, target: Target, path: str, description: str) -> FactorAlias:
    parsed = parse_path(path)

    def apply(document: BaseModel, level: Level, note: str) -> BaseModel:
        return set_path(document, parsed, level, note)

    return FactorAlias(name, target, description, apply, path)


def _positive_number(level: Level, what: str) -> float:
    if isinstance(level, bool) or not isinstance(level, int | float) or not level > 0:
        raise ConfigError(f"{what} must be a positive number")
    return float(level)


def _dummy_error_scale(document: BaseModel, level: Level, note: str) -> BaseModel:
    """Multiply every declared target error statistic of every dummy model by ``level``."""
    from thesisim.batch import run_edits
    from thesisim.models.dummy import STATISTICS
    from thesisim.models.runner import DummySpec, ModelRunProject

    scale = _positive_number(level, "dummy_error_scale")
    if not isinstance(document, ModelRunProject):
        raise ConfigError("dummy_error_scale targets the model-run document")
    edited: ModelRunProject = document
    touched = 0
    for spec in document.models:
        if not isinstance(spec, DummySpec) or spec.config.target is None:
            continue
        for statistic in STATISTICS:
            value = getattr(spec.config.target, statistic)
            if value is not None:
                edited = run_edits.set_dummy_target(
                    edited, spec.config.name, statistic, float(value.value) * scale
                )
                touched += 1
    if not touched:
        raise ConfigError("dummy_error_scale: no dummy model with declared target statistics")
    return _with_batch_provenance(document, edited, note)


def _particle_count(document: BaseModel, level: Level, note: str) -> BaseModel:
    """Set ``particles.particles`` of every map-constrained particle filter (``map_pf``)."""
    if isinstance(level, bool) or not isinstance(level, int):
        raise ConfigError("particle_count must be an integer")
    raw = document.model_dump(mode="json")
    indices = [i for i, f in enumerate(raw.get("filters", [])) if f.get("kind") == "map_pf"]
    if not indices:
        raise ConfigError("particle_count: the estimation roster has no map_pf filter")
    for index in indices:
        document = set_path(document, ("filters", index, "particles", "particles"), level, note)
    return document


def _policy_detector(document: BaseModel, level: Level, note: str) -> BaseModel:
    """Make every detector-driven policy read the enabled detector named ``level``."""
    from thesisim.batch import run_edits
    from thesisim.estimation.runner import EstimationProject

    del note  # policies hold no physical parameter
    if not isinstance(level, str):
        raise ConfigError("policy_detector must be a detector name")
    if not isinstance(document, EstimationProject):
        raise ConfigError("policy_detector targets the estimation document")
    edited = document
    users = [
        name
        for name in run_edits.enabled_names(document)
        if (run_edits.entry_config(document, name).get("policy") or {}).get("kind")
        in run_edits.DETECTOR_POLICIES
    ]
    if not users:
        raise ConfigError("policy_detector: no estimator uses a detector-driven policy")
    for name in users:
        kind = run_edits.entry_config(edited, name)["policy"]["kind"]
        edited = run_edits.set_policy(edited, name, kind, level)
    return edited


def _dropout_duration(document: BaseModel, level: Level, note: str) -> BaseModel:
    """Set ``end = start + level`` of every time-windowed hard/intermittent fault rule."""
    from thesisim.batch import project_edits
    from thesisim.sensors.project import InertialProject

    duration = _positive_number(level, "dropout_duration_s")
    if not isinstance(document, InertialProject):
        raise ConfigError("dropout_duration_s targets the sensors document")
    edited = document
    rules = [
        r
        for r in document.faults
        if r.mode in ("hard", "intermittent") and r.start is not None and r.end is not None
    ]
    if not rules:
        raise ConfigError(
            "dropout_duration_s: the base project scripts no time-windowed hard or "
            "intermittent fault rule; add one (Sensors tab or YAML) before sweeping it"
        )
    for rule in rules:
        assert rule.start is not None
        start = float(rule.start.value)
        edited = project_edits.set_fault_window(edited, rule.id, start, start + duration)
    return _with_batch_provenance(document, edited, note)


ALIASES: dict[str, FactorAlias] = {
    a.name: a
    for a in (
        _path_alias(
            "ble_beacons",
            "sensors",
            "radio.radios.default.ble_count",
            "BLE beacons per building (default placement; integer)",
        ),
        _path_alias(
            "wifi_access_points",
            "sensors",
            "radio.radios.default.wifi_count",
            "Wi-Fi access points per building (default placement; integer)",
        ),
        _path_alias(
            "placement_strategy",
            "sensors",
            "radio.radios.default.strategy",
            "Transmitter placement strategy (corners, uniform_grid, max_coverage, min_gdop)",
        ),
        _path_alias(
            "canyon_sigma_scale",
            "sensors",
            "world.street.canyon_sigma_scale",
            "GNSS sigma scale inside the street urban canyon (dimensionless)",
        ),
        _path_alias(
            "canyon_length_m",
            "sensors",
            "world.street.canyon_length",
            "Length of the street urban-canyon zone [m]",
        ),
        _path_alias("rain", "sensors", "world.street.rain_enabled", "Street rain on/off"),
        _path_alias(
            "walking_speed_mps",
            "sensors",
            "motion.nominal_speed",
            "Nominal walking speed [m/s]",
        ),
        _path_alias(
            "carrying_mode",
            "sensors",
            "device.initial_mode",
            "Initial carrying mode (handheld_texting, swinging_hand, trouser_pocket, phone_call)",
        ),
        FactorAlias(
            "dummy_error_scale",
            "models",
            "Multiplier of every declared target error statistic of every dummy model",
            _dummy_error_scale,
        ),
        FactorAlias(
            "particle_count",
            "estimation",
            "Particles of every map-constrained particle filter (map_pf; integer)",
            _particle_count,
        ),
        FactorAlias(
            "policy_detector",
            "estimation",
            "Context detector read by every detector-driven seamless policy",
            _policy_detector,
        ),
        FactorAlias(
            "dropout_duration_s",
            "sensors",
            "Duration [s] of every time-windowed hard/intermittent fault of the base project",
            _dropout_duration,
        ),
    )
}
"""Named factors for the spec's example list. Every alias edits values that already exist
in the project models; none invents a parameter. Not provided: the size of a custom GNSS
quality zone (a polygon, resized in the GUI, not a scalar), and any factor of a model
package or a radio-map survey (separate documents that a batch does not regenerate)."""


def apply_factor(documents: RunDocuments, factor: Factor, level: Level) -> RunDocuments:
    """Apply one factor level to its target document.

    Raises:
        ConfigError: naming the factor and level when the edit is invalid.
    """
    target = factor.resolved_target
    note = level_note(factor.name, level)
    document = documents.get(target)
    try:
        if factor.alias is not None:
            edited = ALIASES[factor.alias].apply(document, level, note)
        else:
            assert factor.path is not None
            edited = set_path(document, parse_path(factor.path), level, note)
    except ThesisimError as exc:
        raise ConfigError(f"Factor {factor.name}={level_text(level)}: {exc}") from exc
    return documents.replace(target, edited)


# ---------------------------------------------------------------------------- designs
DesignPoint = tuple[tuple[str, Level], ...]
"""One design point: ``(factor name, level)`` pairs in factor order."""


def full_factorial(factors: Sequence[Factor]) -> list[DesignPoint]:
    """Every level combination; the last factor varies fastest (one point if no factor)."""
    names = [f.name for f in factors]
    return [
        tuple(zip(names, combo, strict=True))
        for combo in itertools.product(*(f.levels for f in factors))
    ]


def one_at_a_time(factors: Sequence[Factor]) -> list[DesignPoint]:
    """Baseline point, then each factor's other levels with the rest at baseline."""
    baseline = [(f.name, f.levels[f.baseline_index]) for f in factors]
    points: list[DesignPoint] = [tuple(baseline)]
    for j, factor in enumerate(factors):
        for i, level in enumerate(factor.levels):
            if i == factor.baseline_index:
                continue
            point = list(baseline)
            point[j] = (factor.name, level)
            points.append(tuple(point))
    return points


def latin_hypercube(
    factors: Sequence[Factor], n_points: int, generator: np.random.Generator
) -> list[DesignPoint]:
    """``n_points`` Latin-hypercube points over level indices.

    For each factor (in order) the unit interval is split into ``n_points`` equal strata;
    a random permutation assigns strata to points and one uniform draw places each point
    inside its stratum; the value ``u`` maps to level index ``floor(u * n_levels)``. Points
    may repeat when a factor has fewer levels than ``n_points``.
    """
    if n_points < 1:
        raise ConfigError("n_points must be at least 1")
    columns: list[list[Level]] = []
    for factor in factors:
        u = (generator.permutation(n_points) + generator.random(n_points)) / n_points
        index = np.minimum((u * len(factor.levels)).astype(np.int64), len(factor.levels) - 1)
        columns.append([factor.levels[int(i)] for i in index])
    names = [f.name for f in factors]
    return [tuple((names[j], columns[j][k]) for j in range(len(factors))) for k in range(n_points)]


def master_seed(sweep: SweepDefinition, base: RunDocuments) -> int:
    """The batch master seed: the sweep override, else the base project's."""
    if sweep.batch_master_seed is not None:
        return sweep.batch_master_seed
    return int(base.sensors.batch_master_seed)


def design_points(sweep: SweepDefinition, master: int) -> list[DesignPoint]:
    """The design points of ``sweep`` (Latin hypercube seeded from ``master``)."""
    if sweep.design.kind == "full_factorial":
        return full_factorial(sweep.factors)
    if sweep.design.kind == "one_at_a_time":
        return one_at_a_time(sweep.factors)
    assert sweep.design.n_points is not None
    generator = RandomStreams(master).generator("batch/latin_hypercube")
    return latin_hypercube(sweep.factors, sweep.design.n_points, generator)


def replicate_seed(master: int, replicate: int) -> int:
    """Run seed of replicate ``replicate`` (the same in every design point)."""
    if replicate < 0:
        raise ConfigError("replicate must be >= 0")
    return RandomStreams(master).seed(f"batch/replicate/{replicate}")


# ---------------------------------------------------------------------------- plan
@dataclass(frozen=True)
class RunSpec:
    """One planned run.

    Attributes:
        run_id: ``dp<design point:03d>_r<replicate:04d>``, e.g. ``dp003_r0007``.
        index: Position in the execution order (replicate-major: every design point of
            replicate 0, then of replicate 1, ...), so a partial batch stays balanced.
        design_point: Index of the design point.
        levels: ``(factor, level)`` pairs of the design point.
        replicate: Replicate index (common random numbers across design points).
        seed: Run seed written into the inertial project.
    """

    run_id: str
    index: int
    design_point: int
    levels: DesignPoint
    replicate: int
    seed: int

    @property
    def level_map(self) -> dict[str, Level]:
        """Levels as a mapping ``factor -> level``."""
        return dict(self.levels)


def run_id(design_point: int, replicate: int) -> str:
    """Stable run identifier ``dp<NNN>_r<NNNN>``."""
    return f"dp{design_point:03d}_r{replicate:04d}"


@dataclass(frozen=True)
class BatchPlan:
    """A validated batch: base documents, per-point documents, seeds and the run list."""

    sweep: SweepDefinition
    base: RunDocuments
    master_seed: int
    points: tuple[DesignPoint, ...]
    documents: tuple[RunDocuments, ...]
    runs: tuple[RunSpec, ...]
    n_runs: int
    survey_seeds: tuple[int, ...]
    """Every survey seed the guard checked (projects and referenced radio maps)."""
    sweep_hash: str
    """Content hash of the sweep and its resolved base documents (resume identity)."""


def sweep_hash(sweep: SweepDefinition, base: RunDocuments) -> str:
    """SHA-256 of the sweep without its ``base`` block plus the base documents' content.

    The base block only says where the documents come from (and the acquisition prefix,
    which is already applied to the sensors document), so moving the base files keeps the
    hash; editing a document (or any other part of the sweep) changes it.
    """
    raw = sweep.model_dump(mode="json")
    raw.pop("base")
    payload = dict(sweep=raw, base={t: json.loads(s) for t, s in base.as_json().items()})
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _map_survey_seeds(documents: Sequence[RunDocuments]) -> set[int]:
    """Survey seeds of every radio map a matcher of ``documents`` reads (each read once)."""
    from thesisim.models.leakage import radiomap_identity
    from thesisim.models.runner import KnnSpec, MultilaterationSpec

    maps = sorted(
        {
            spec.radio_map
            for d in documents
            for spec in d.models.models
            if isinstance(spec, KnnSpec | MultilaterationSpec)
        }
    )
    return {int(radiomap_identity(Path(m)).survey_seed) for m in maps}


def prepare(sweep: SweepDefinition, n_runs: int, base: RunDocuments | None = None) -> BatchPlan:
    """Validate every design point and plan ``n_runs`` replicates per point.

    Every design point's documents are built (pydantic validation of all three) before
    anything runs; the seed guard then checks every replicate seed against every survey
    seed in use.

    Args:
        sweep: The sweep definition (base paths absolute, see :func:`load_sweep`).
        n_runs: Replicates per design point (>= 1). The batch has
            ``n_points * n_runs`` runs.
        base: Documents already in memory (the GUI's edited documents, a test fixture);
            when given, ``sweep.base`` is ignored entirely (``duration_s`` included).
            ``None`` loads them from ``sweep.base``.

    Raises:
        ConfigError: invalid ``n_runs``, a factor level the target schema rejects (the
            message names factor and level), or a run seed equal to a survey seed.
    """
    if isinstance(n_runs, bool) or not isinstance(n_runs, int) or n_runs < 1:
        raise ConfigError("n_runs must be a positive integer (replicates per design point)")
    base = base if base is not None else load_base(sweep)
    master = master_seed(sweep, base)
    points = design_points(sweep, master)
    factors = {f.name: f for f in sweep.factors}
    documents: list[RunDocuments] = []
    for point in points:
        docs = base
        for name, level in point:
            docs = apply_factor(docs, factors[name], level)
        documents.append(docs)
    surveys = {int(d.sensors.survey_seed) for d in documents} | _map_survey_seeds(documents)
    seeds = [replicate_seed(master, r) for r in range(n_runs)]
    if len(set(seeds)) != len(seeds):
        raise ConfigError("Two replicates derived the same run seed; choose another master seed")
    clash = sorted(set(seeds) & surveys)
    if clash:
        raise ConfigError(
            f"Derived run seed(s) {clash} equal a radio-map/survey seed; the leakage guard "
            "requires different seeds; change batch_master_seed or the survey seed"
        )
    runs = tuple(
        RunSpec(
            run_id=run_id(dp, r),
            index=r * len(points) + dp,
            design_point=dp,
            levels=points[dp],
            replicate=r,
            seed=seeds[r],
        )
        for r in range(n_runs)
        for dp in range(len(points))
    )
    return BatchPlan(
        sweep=sweep,
        base=base,
        master_seed=master,
        points=tuple(points),
        documents=tuple(documents),
        runs=runs,
        n_runs=n_runs,
        survey_seeds=tuple(sorted(surveys)),
        sweep_hash=sweep_hash(sweep, base),
    )


def plan_runs(sweep: SweepDefinition, n_runs: int) -> list[RunSpec]:
    """The validated run list of ``sweep`` with ``n_runs`` replicates per design point."""
    return list(prepare(sweep, n_runs).runs)


def levels_json(levels: DesignPoint) -> dict[str, Level]:
    """JSON-ready ``factor -> level`` mapping."""
    return {name: level for name, level in levels}


def describe_aliases() -> Mapping[str, str]:
    """``alias -> "target: description"`` for docs and CLI help."""
    return {n: f"{a.target}: {a.description}" for n, a in sorted(ALIASES.items())}
