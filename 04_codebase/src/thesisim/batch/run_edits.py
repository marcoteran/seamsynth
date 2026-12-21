"""Validated, immutable edits of the S4 run documents for the Models and Estimators tabs; no Qt.

A run uses three documents (ADR-065): the inertial project (S3), a model-run document
(``ModelRunProject``, the file ``thesisim models run`` reads) and an estimation document
(``EstimationProject``, the file ``thesisim estimate run`` reads). The Models and Estimators
tabs edit the last two; ``run_single`` consumes them, and each is saved as its own YAML.
Every function returns a new, fully revalidated document or raises ``ConfigError`` with a
message the tab shows inline; the input is never changed. Edited scalars get an explicit
``declared_assumption`` provenance through ``project_edits``.

The previews here (achieved error statistics of a dummy model, the RSS-encoding curve, the
leakage-guard status, the static roster check) only read configuration; nothing here trains
a model, runs an estimator or produces evidence. Everything is synthetic E0.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel
from thesisloc.preprocessing.rssi import encode_rssi

from thesisim.batch import project_edits as edits
from thesisim.core.errors import ConfigError, OutputExistsError, ThesisimError
from thesisim.estimation.interface import ORACLE_SUFFIX
from thesisim.estimation.policies import PolicyKind
from thesisim.estimation.runner import (
    EstimationProject,
    default_estimation_project,
    load_estimation_project,
)
from thesisim.models.card import load_model_card
from thesisim.models.dummy import (
    STATISTICS,
    TYPE_MODALITIES,
    DummyConfig,
    FittedErrorModel,
    default_dummies,
    fit_error_model,
    preset_block,
)
from thesisim.models.leakage import (
    LeakageFinding,
    RadioMapIdentity,
    RunContext,
    check_card,
    radiomap_identity,
    world_hash,
)
from thesisim.models.matchers import KnnConfig, MultilaterationConfig
from thesisim.models.preprocessing import RssEncoding
from thesisim.models.runner import (
    DummySpec,
    KnnSpec,
    ModelRunProject,
    MultilaterationSpec,
    PackageSpec,
    default_model_run,
    load_model_run,
)
from thesisim.sensors.project import InertialProject

FloatArray = NDArray[np.float64]
Document = ModelRunProject | EstimationProject

# ---------------------------------------------------------------------- documents


def save_document(document: BaseModel, path: Path, *, overwrite: bool = False) -> None:
    """Write a run document as YAML; an existing file needs ``overwrite=True``.

    A model-run document loads back with ``load_models``, an estimation document with
    ``load_estimation``.

    Raises:
        OutputExistsError: the destination exists and ``overwrite`` is false.
    """
    content = yaml.safe_dump(document.model_dump(mode="json"), sort_keys=True, allow_unicode=True)
    try:
        with path.open("w" if overwrite else "x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    except FileExistsError as exc:
        raise OutputExistsError(f"{path} exists; choose another path or confirm overwrite") from exc


def load_models(path: Path) -> ModelRunProject:
    """Load a model-run YAML (the CLI's ``thesisim models run`` file)."""
    return load_model_run(path)


def load_estimation(path: Path) -> EstimationProject:
    """Load an estimation YAML (the CLI's ``thesisim estimate run`` file)."""
    return load_estimation_project(path)


def _rebuild_models(raw: dict[str, Any]) -> ModelRunProject:
    return edits._rebuild_as(ModelRunProject, raw)


def _rebuild_estimation(raw: dict[str, Any]) -> EstimationProject:
    return edits._rebuild_as(EstimationProject, raw)


# ---------------------------------------------------------------------- models
ModelKind = Literal["dummy", "package", "knn", "multilateration"]
MATCHER_KINDS: tuple[Literal["knn", "multilateration"], ...] = ("knn", "multilateration")
DUMMY_TYPES: tuple[str, ...] = tuple(TYPE_MODALITIES)
"""Dummy types offered by the Models tab; ``dummy_custom`` stays in YAML (it needs explicit
modalities and availability rules)."""
TIMING_FIELDS = ("window_s", "rate_hz", "latency_s")
"""Plain-number timing fields shared by dummies and matchers (s, Hz, s)."""
FAMILIES = ("gaussian", "student_t", "gaussian_outlier")
ENCODINGS: tuple[str, ...] = get_args(RssEncoding.model_fields["encoding"].annotation)
ENCODING_FIELDS = ("sensitivity_floor_dbm", "below_floor_margin_db", "c_dbm", "alpha", "beta")
"""Editable numbers of an RSS encoding (dBm, dB, dBm, 1, 1)."""
ENCODING_PRESET = "exp_ml_07_encoding"
"""``presets/models.yaml`` block that supplies a missing ``c_dbm``, ``alpha`` or ``beta``
when the encoding kind changes (declared preset values, never invented)."""


@dataclass(frozen=True)
class ModelRow:
    """One model of the run document, as the Models tab lists it."""

    name: str
    kind: ModelKind
    label: str
    """``DUMMY (oracle-error-model)`` for dummies, the framework for packages, else the kind."""
    detail: str


def _model_name(spec: Any) -> str:
    if isinstance(spec, PackageSpec):
        try:
            card, _ = load_model_card(Path(spec.package))
        except ThesisimError:
            return Path(spec.package).name
        return card.name
    name: str = spec.config.name
    return name


def model_rows(document: ModelRunProject) -> list[ModelRow]:
    """Every model of ``document`` in run order."""
    rows: list[ModelRow] = []
    for spec in document.models:
        if isinstance(spec, DummySpec):
            target = spec.config.target.values() if spec.config.target is not None else {}
            detail = ", ".join(f"{k} {v:g} m" for k, v in target.items()) or "bias/covariance law"
            rows.append(ModelRow(spec.config.name, "dummy", "DUMMY (oracle-error-model)", detail))
        elif isinstance(spec, PackageSpec):
            label: str
            try:
                card, _ = load_model_card(Path(spec.package))
                label, detail = str(card.framework), f"{card.name} {card.version}; {spec.package}"
            except ThesisimError as exc:
                label, detail = "package (card not readable)", str(exc)
            rows.append(ModelRow(_model_name(spec), "package", label, detail))
        else:
            rows.append(
                ModelRow(spec.config.name, spec.kind, spec.kind, f"radio map {spec.radio_map}")
            )
    return rows


def _model_index(document: ModelRunProject, name: str) -> int:
    for index, spec in enumerate(document.models):
        if _model_name(spec) == name:
            return index
    raise ConfigError(f"No model named {name!r}")


def _unique(base: str, taken: Sequence[str], pattern_max: int = 64) -> str:
    if base not in taken:
        return base
    for n in range(2, 1000):
        candidate = f"{base[: pattern_max - 4]}_{n}"
        if candidate not in taken:
            return candidate
    raise ConfigError(f"No free name derived from {base!r}")


def model_names(document: ModelRunProject) -> list[str]:
    """Names of the document's models, in run order."""
    return [_model_name(spec) for spec in document.models]


def remove_model(document: ModelRunProject, name: str) -> ModelRunProject:
    """Remove one model; the run needs at least one (schema)."""
    raw = document.model_dump()
    index = _model_index(document, name)
    raw["models"] = (*raw["models"][:index], *raw["models"][index + 1 :])
    if not raw["models"]:
        raise ConfigError("A model run needs at least one model")
    return _rebuild_models(raw)


def add_dummy(document: ModelRunProject, dummy_type: str) -> ModelRunProject:
    """Append the default dummy of ``dummy_type`` (presets/models.yaml), renamed if taken."""
    presets = {d.type: d for d in default_dummies()}
    if dummy_type not in presets:
        raise ConfigError(f"No default dummy of type {dummy_type!r}; types: {sorted(presets)}")
    config = presets[dummy_type]
    name = _unique(config.name, model_names(document))
    raw = document.model_dump()
    spec = DummySpec(config=config.model_copy(update=dict(name=name)))
    raw["models"] = (*raw["models"], spec.model_dump())
    return _rebuild_models(raw)


def _dummy_path(document: ModelRunProject, name: str) -> edits.Path:
    index = _model_index(document, name)
    if not isinstance(document.models[index], DummySpec):
        raise ConfigError(f"{name} is not a dummy model")
    return ("models", index, "config")


def dummy_config(document: ModelRunProject, name: str) -> DummyConfig:
    """The configuration of the dummy model ``name``."""
    spec = document.models[_model_index(document, name)]
    if not isinstance(spec, DummySpec):
        raise ConfigError(f"{name} is not a dummy model")
    return spec.config


def set_dummy_target(
    document: ModelRunProject, name: str, statistic: str, value_m: float | None
) -> ModelRunProject:
    """Set (or, with ``None``, clear) one target error statistic of a dummy model [m]."""
    if statistic not in STATISTICS:
        raise ConfigError(f"Unknown statistic {statistic!r}; choose one of {STATISTICS}")
    path = _dummy_path(document, name)
    config = dummy_config(document, name)
    if config.target is None:
        raise ConfigError(f"{name} uses a bias/covariance law; edit it in the YAML")
    raw = document.model_dump()
    target = edits._node(raw, (*path, "target"))
    old = getattr(config.target, statistic)
    if value_m is None:
        target[statistic] = None
    else:
        if not np.isfinite(value_m) or value_m <= 0:
            raise ConfigError(f"{name}: the target {statistic} must be a positive length in m")
        previous = None if old is None else float(old.value)
        target[statistic] = edits._parameter(float(value_m), "m", previous)
    return _rebuild_models(raw)


def set_dummy_family(
    document: ModelRunProject,
    name: str,
    family: str,
    dof: float | None = None,
    outlier_probability: float | None = None,
    outlier_scale: float | None = None,
) -> ModelRunProject:
    """Choose the error-radius family; Student-t needs ``dof``, the mixture its two numbers."""
    if family not in FAMILIES:
        raise ConfigError(f"Unknown family {family!r}; choose one of {FAMILIES}")
    path = _dummy_path(document, name)
    raw = document.model_dump()
    edits._node(raw, path)["distribution"] = dict(
        family=family,
        dof=dof if family == "student_t" else None,
        outlier_probability=(outlier_probability or 0.0) if family == "gaussian_outlier" else 0.0,
        outlier_scale=(outlier_scale or 1.0) if family == "gaussian_outlier" else 1.0,
    )
    return _rebuild_models(raw)


def _config_path(document: ModelRunProject, name: str) -> edits.Path:
    index = _model_index(document, name)
    if isinstance(document.models[index], PackageSpec):
        raise ConfigError(f"{name} is a model package; its timing comes from its model card")
    return ("models", index, "config")


def set_model_timing(
    document: ModelRunProject, name: str, field: str, value: float
) -> ModelRunProject:
    """Set ``window_s``, ``rate_hz`` or ``latency_s`` of a dummy or matcher model."""
    if field not in TIMING_FIELDS:
        raise ConfigError(f"Unknown timing field {field!r}; choose one of {TIMING_FIELDS}")
    path = _config_path(document, name)
    raw = document.model_dump()
    node = edits._node(raw, path)
    if node[field] == value:
        return document
    node[field] = float(value)
    return _rebuild_models(raw)


def model_timing(document: ModelRunProject, name: str) -> dict[str, float]:
    """Current ``window_s``, ``rate_hz`` and ``latency_s`` of a dummy or matcher model."""
    node = edits._node(document.model_dump(), _config_path(document, name))
    return {field: float(node[field]) for field in TIMING_FIELDS}


def validation_table(document: ModelRunProject, name: str) -> FittedErrorModel:
    """Target versus achieved statistics of a dummy (analytic and Monte Carlo; REQ-MDL-043).

    This is the M5 ``fit_error_model`` report: the dummy is fitted from its declared targets
    and checked by a fixed-seed Monte Carlo sample; nothing is trained.
    """
    return fit_error_model(dummy_config(document, name))


def add_package(document: ModelRunProject, package: Path) -> ModelRunProject:
    """Append a pretrained model package after validating its model card (REQ-MDL-003).

    The path is stored absolute, so the document runs from any folder.

    Raises:
        ConfigError: the folder has no valid ``model_card.yaml`` or the name is taken.
    """
    folder = package.resolve()
    try:
        card, _ = load_model_card(folder)
    except ThesisimError as exc:
        raise ConfigError(f"Model package rejected: {exc}") from exc
    if card.name in model_names(document):
        raise ConfigError(f"A model named {card.name!r} is already in the run")
    raw = document.model_dump()
    raw["models"] = (*raw["models"], PackageSpec(package=str(folder)).model_dump())
    return _rebuild_models(raw)


def add_matcher(document: ModelRunProject, kind: str, radio_map: Path) -> ModelRunProject:
    """Append a kNN matcher or RSS multilateration over a radio-map bundle.

    The kNN matcher uses BLE and Wi-Fi with the ``exp_ml_07_encoding`` preset (as
    ``default_model_run``); multilateration uses the ``corpus_multilateration`` preset. The
    bundle's identity is verified first; the leakage guard runs again at run time.
    """
    if kind not in MATCHER_KINDS:
        raise ConfigError(f"Unknown matcher {kind!r}; choose one of {MATCHER_KINDS}")
    bundle = radio_map.resolve()
    try:
        radiomap_identity(bundle)
    except ThesisimError as exc:
        raise ConfigError(f"Not a radio-map bundle: {exc}") from exc
    taken = model_names(document)
    spec: KnnSpec | MultilaterationSpec
    if kind == "knn":
        knn = default_model_run(radio_map=str(bundle)).models[-1]
        assert isinstance(knn, KnnSpec)
        config = knn.config.model_copy(update=dict(name=_unique(knn.config.name, taken)))
        spec = KnnSpec(radio_map=str(bundle), config=KnnConfig.model_validate(config))
    else:
        preset = preset_block("corpus_multilateration")
        if not isinstance(preset, dict):
            raise ConfigError("presets/models.yaml corpus_multilateration must be a mapping")
        config_m = MultilaterationConfig.model_validate(preset)
        spec = MultilaterationSpec(
            radio_map=str(bundle),
            config=config_m.model_copy(update=dict(name=_unique(config_m.name, taken))),
        )
    raw = document.model_dump()
    raw["models"] = (*raw["models"], spec.model_dump())
    return _rebuild_models(raw)


def _knn_path(document: ModelRunProject, name: str) -> edits.Path:
    index = _model_index(document, name)
    if not isinstance(document.models[index], KnnSpec):
        raise ConfigError(f"{name} has no RSS encoding (only kNN matchers do)")
    return ("models", index, "config", "encoding")


def encoding_of(document: ModelRunProject, name: str) -> RssEncoding:
    """The RSS encoding of the kNN matcher ``name``."""
    spec = document.models[_model_index(document, name)]
    if not isinstance(spec, KnnSpec):
        raise ConfigError(f"{name} has no RSS encoding (only kNN matchers do)")
    return spec.config.encoding


def set_encoding(
    document: ModelRunProject, name: str, field: str, value: float | str
) -> ModelRunProject:
    """Edit the RSS encoding of a kNN matcher: ``encoding`` (kind) or one of its numbers.

    Switching the kind fills a missing ``c_dbm``/``alpha``/``beta`` from the
    ``exp_ml_07_encoding`` preset, so no number is invented.
    """
    path = _knn_path(document, name)
    raw = document.model_dump()
    node = edits._node(raw, path)
    if field == "encoding":
        if value not in ENCODINGS:
            raise ConfigError(f"Unknown encoding {value!r}; choose one of {ENCODINGS}")
        preset = preset_block(ENCODING_PRESET)
        if not isinstance(preset, dict):
            raise ConfigError(f"presets/models.yaml {ENCODING_PRESET} must be a mapping")
        node["encoding"] = value
        for key in ("c_dbm", "alpha", "beta"):
            if node.get(key) is None:
                node[key] = preset[key]
    elif field in ENCODING_FIELDS:
        if not isinstance(value, int | float) or not np.isfinite(value):
            raise ConfigError(f"{field} must be a finite number")
        node[field] = float(value)
    else:
        raise ConfigError(f"Unknown encoding field {field!r}")
    if edits._node(document.model_dump(), path) == node:
        return document
    return _rebuild_models(raw)


PREVIEW_DBM: FloatArray = np.arange(-120.0, -19.0, 1.0)
"""RSS grid of the live preprocessing preview [dBm]."""


def encoding_preview(
    encoding: RssEncoding, dbm: FloatArray = PREVIEW_DBM
) -> tuple[FloatArray, FloatArray, float]:
    """Encoded value of every RSS level of ``dbm`` and of a missing reading (live preview).

    The values come from ``thesisloc.preprocessing.rssi.encode_rssi``, the same call the M5
    pipeline makes, so the preview is the encoding the matcher will apply.

    Returns:
        ``(dbm, encoded, missing_value)``.
    """
    values = np.asarray(dbm, dtype=np.float64)
    config = encoding.as_thesisloc()
    detected = np.asarray(
        encode_rssi(values[None, :], np.zeros((1, values.size), dtype=bool), config)[0],
        dtype=np.float64,
    )
    missing = np.asarray(
        encode_rssi(np.zeros((1, 1)), np.ones((1, 1), dtype=bool), config)[0],
        dtype=np.float64,
    )
    return values, detected, float(missing[0])


@dataclass(frozen=True)
class LeakageRow:
    """One leakage-guard result of the Models tab (REQ-MDL-050)."""

    model: str
    severity: Literal["ok", "warning", "error"]
    message: str


def _context(project: InertialProject) -> RunContext:
    raw = project.model_dump(mode="json")
    return RunContext(
        sensor_log_sha256="0" * 64,  # unknown before the run; that check repeats at run time
        run_seed=raw["run_seed"],
        survey_seed=raw["survey_seed"],
        world_hash=world_hash(raw["world"]),
    )


def leakage_status(document: ModelRunProject, project: InertialProject) -> list[LeakageRow]:
    """Leakage guard of every model against the run project's seeds and world.

    Matchers: an error when the radio map was surveyed with the run seed, a warning when it
    describes another world (``check_matcher_map``). Packages: the card checks
    (``check_card``) against the run's world and survey seed. Dummies read truth through the
    labelled oracle channel by design and are reported as such. The check against the sensor
    log's hash needs the finished S3 bundle and runs at run time.
    """
    context = _context(project)
    rows: list[LeakageRow] = []
    maps: list[RadioMapIdentity] = []
    for spec in document.models:
        if isinstance(spec, KnnSpec | MultilaterationSpec):
            name = spec.config.name
            try:
                identity = radiomap_identity(Path(spec.radio_map))
            except ThesisimError as exc:
                rows.append(LeakageRow(name, "error", f"Radio map not readable: {exc}"))
                continue
            maps.append(identity)
            if identity.survey_seed == context.run_seed:
                rows.append(
                    LeakageRow(
                        name,
                        "error",
                        f"Radio map {identity.dataset_id} was surveyed with the run seed "
                        f"{context.run_seed}; generate it with another survey seed",
                    )
                )
            elif identity.world_hash != context.world_hash:
                rows.append(
                    LeakageRow(name, "warning", f"Radio map {identity.dataset_id} is another world")
                )
            else:
                rows.append(LeakageRow(name, "ok", "Map survey seed differs from the run seed"))
        elif isinstance(spec, DummySpec):
            rows.append(
                LeakageRow(
                    spec.config.name,
                    "warning",
                    "DUMMY: generated from truth through the labelled oracle-error-model "
                    "channel (by design; never a method)",
                )
            )
    for spec in document.models:
        if isinstance(spec, PackageSpec):
            try:
                card, _ = load_model_card(Path(spec.package))
            except ThesisimError as exc:
                rows.append(LeakageRow(Path(spec.package).name, "error", str(exc)))
                continue
            findings: list[LeakageFinding] = check_card(card, context, maps)
            if findings:
                rows += [LeakageRow(card.name, f.severity, f.message) for f in findings]
            else:
                rows.append(LeakageRow(card.name, "ok", "Model card declares no overlap"))
    return rows


def model_document_from_default() -> ModelRunProject:
    """The section 7 default model run (four dummies), the Models tab's starting document."""
    return default_model_run()


# ---------------------------------------------------------------------- estimators
Family = Literal["reference", "detectors", "filters", "federated", "graphs", "thesis"]
FAMILY_ORDER: tuple[Family, ...] = (
    "reference",
    "detectors",
    "filters",
    "federated",
    "graphs",
    "thesis",
)
FAMILY_TITLES = {
    "reference": "Reference (pinned)",
    "detectors": "Context detectors",
    "filters": "Pedestrian filters",
    "federated": "Federated & MFKF",
    "graphs": "Factor graph",
    "thesis": "Thesis adapters",
}
POLICY_KINDS: tuple[str, ...] = get_args(PolicyKind)
DETECTOR_POLICIES = ("detector_switching", "soft_weighting")
LAYER_SWITCHES = ("gnss_layer", "model_layers")
"""Standalone layers of ``LayerConfig`` that the Estimators tab switches on and off."""


@dataclass(frozen=True)
class CatalogEntry:
    """A configured estimator the roster can enable: its family and saved configuration."""

    family: Family
    name: str
    config: dict[str, Any]


@dataclass(frozen=True)
class EstimatorRow:
    """One catalog entry as the Estimators tab lists it."""

    name: str
    family: Family
    kind: str
    enabled: bool
    oracle: bool
    """``[ORACLE]`` arm: uses true segment labels by design; an upper bound, never a method."""
    probes: int
    """Representation-probe twins this federated arm adds (illustration only, ADR-055)."""
    policy: str | None
    detector: str | None
    pinned: bool


def _entries(document: EstimationProject) -> list[CatalogEntry]:
    raw = document.model_dump()
    out = [CatalogEntry("reference", raw["reference"]["name"], raw["reference"])]
    for family in FAMILY_ORDER[1:]:
        out += [CatalogEntry(family, c["name"], c) for c in raw[family]]
    return out


def catalog(*documents: EstimationProject) -> list[CatalogEntry]:
    """Every estimator of the default roster, then those only in ``documents``.

    A disabled estimator stays in the catalog, so it can be enabled again with its own
    configuration (the tab keeps the catalog for the session).
    """
    seen: dict[str, CatalogEntry] = {}
    for document in (default_estimation_project(), *documents):
        for entry in _entries(document):
            seen.setdefault(entry.name, entry)
    return list(seen.values())


def extend_catalog(
    entries: Sequence[CatalogEntry], document: EstimationProject
) -> list[CatalogEntry]:
    """``entries`` plus every estimator of ``document`` they lack (a loaded file's own)."""
    names = {e.name for e in entries}
    return [*entries, *(e for e in _entries(document) if e.name not in names)]


def _count_probes(config: dict[str, Any]) -> int:
    return int(config.get("probe") is not None) + len(config.get("probes") or ())


def roster_rows(document: EstimationProject, entries: Sequence[CatalogEntry]) -> list[EstimatorRow]:
    """The catalog with each entry's state in ``document`` (its own configuration if enabled)."""
    current = {e.name: e for e in _entries(document)}
    rows: list[EstimatorRow] = []
    for entry in entries:
        config = current[entry.name].config if entry.name in current else entry.config
        policy = config.get("policy") or {}
        rows.append(
            EstimatorRow(
                name=entry.name,
                family=entry.family,
                kind=str(config.get("kind", "federated" if entry.family == "federated" else "")),
                enabled=entry.name in current,
                oracle=entry.name.endswith(ORACLE_SUFFIX),
                probes=_count_probes(config) if entry.family == "federated" else 0,
                policy=policy.get("kind") if entry.family != "detectors" else None,
                detector=policy.get("detector") if entry.family != "detectors" else None,
                pinned=entry.family == "reference",
            )
        )
    return rows


def _users_of_detector(document: EstimationProject, detector: str) -> list[str]:
    raw = document.model_dump()
    users = [
        c["name"]
        for family in ("filters", "federated", "graphs", "thesis")
        for c in raw[family]
        if (c.get("policy") or {}).get("detector") == detector
    ]
    if (raw["reference"].get("policy") or {}).get("detector") == detector:
        users.append(raw["reference"]["name"])
    return users


def set_estimator_enabled(
    document: EstimationProject,
    name: str,
    enabled: bool,
    entries: Sequence[CatalogEntry],
) -> EstimationProject:
    """Enable (from its catalog configuration) or disable one estimator or detector.

    The pinned reference PDR-EKF cannot be disabled, nor a detector that an enabled policy
    reads. An enabled entry goes back to its catalog position within its family.
    """
    entry = next((e for e in entries if e.name == name), None)
    if entry is None:
        raise ConfigError(f"No estimator named {name!r} in the catalog")
    if entry.family == "reference":
        raise ConfigError("The reference PDR-EKF is pinned: every run computes it (REQ-EST-007)")
    raw = document.model_dump()
    present = [c["name"] for c in raw[entry.family]]
    if enabled == (name in present):
        return document
    if not enabled:
        if entry.family == "detectors" and (users := _users_of_detector(document, name)):
            raise ConfigError(f"Detector {name} is read by {', '.join(users)}; change those first")
        raw[entry.family] = tuple(c for c in raw[entry.family] if c["name"] != name)
    else:
        order = [e.name for e in entries if e.family == entry.family]
        configs = {c["name"]: c for c in raw[entry.family]}
        configs[name] = entry.config
        raw[entry.family] = (
            *(configs[n] for n in order if n in configs),
            *(c for n, c in configs.items() if n not in order),
        )
    return _rebuild_estimation(raw)


def set_layer_switch(document: EstimationProject, switch: str, on: bool) -> EstimationProject:
    """Switch the standalone GNSS layer or the per-model layers on or off."""
    if switch not in LAYER_SWITCHES:
        raise ConfigError(f"Unknown layer switch {switch!r}; choose one of {LAYER_SWITCHES}")
    return edits.set_flag(document, ("layers", switch), on)


def _entry_path(document: EstimationProject, name: str) -> edits.Path:
    raw = document.model_dump()
    if raw["reference"]["name"] == name:
        return ("reference",)
    for family in FAMILY_ORDER[1:]:
        for index, config in enumerate(raw[family]):
            if config["name"] == name:
                return (family, index)
    raise ConfigError(f"No enabled estimator named {name!r}")


def enabled_names(document: EstimationProject) -> list[str]:
    """Names of the reference, the detectors and every estimator the document computes."""
    return [e.name for e in _entries(document)]


def entry_config(document: EstimationProject, name: str) -> dict[str, Any]:
    """Saved configuration of the enabled estimator or detector ``name``."""
    config: dict[str, Any] = edits._node(document.model_dump(), _entry_path(document, name))
    return config


def policy_choices(document: EstimationProject, name: str) -> tuple[str, ...]:
    """Seamless policies the selector offers for ``name`` (ADR-054 rules).

    ``[ORACLE]`` arms keep ``oracle_labels`` and only they may use it;
    ``observability_weighted`` belongs to the federated arm with that weighting; detectors
    have no policy.
    """
    path = _entry_path(document, name)
    if path[0] == "detectors":
        return ()
    if name.endswith(ORACLE_SUFFIX):
        return ("oracle_labels",)
    config = edits._node(document.model_dump(), path)
    if path[0] == "federated" and config.get("weighting") == "observability_weighted":
        return ("observability_weighted",)
    return tuple(k for k in POLICY_KINDS if k not in ("oracle_labels", "observability_weighted"))


def detector_names(document: EstimationProject) -> list[str]:
    """Enabled detectors (the sources of detector-driven policies)."""
    return [d.name for d in document.detectors]


def set_policy(
    document: EstimationProject, name: str, kind: str, detector: str | None = None
) -> EstimationProject:
    """Select the seamless policy of one estimator (REQ-EST-050 selector).

    Detector-driven policies read ``detector`` (default: the first enabled detector).
    """
    allowed = policy_choices(document, name)
    if kind not in allowed:
        raise ConfigError(f"{name}: policy {kind!r} is not allowed here; choose one of {allowed}")
    if kind in DETECTOR_POLICIES:
        names = detector_names(document)
        if not names:
            raise ConfigError(f"{name}: {kind} needs an enabled context detector")
        detector = detector or names[0]
        if detector not in names:
            raise ConfigError(f"{name}: unknown or disabled detector {detector!r}")
    else:
        detector = None
    raw = document.model_dump()
    config = edits._node(raw, _entry_path(document, name))
    old = dict(config.get("policy") or {})
    config["policy"] = old | dict(kind=kind, detector=detector)
    if config["policy"] == old:
        return document
    return _rebuild_estimation(raw)


def noise_section(document: EstimationProject, name: str) -> edits.Path | None:
    """Path of the declared noise block of ``name`` (``None`` when it has none)."""
    path = _entry_path(document, name)
    config = edits._node(document.model_dump(), path)
    return (*path, "noise") if isinstance(config.get("noise"), dict) else None


def estimation_check(
    document: EstimationProject, models: ModelRunProject | None = None
) -> tuple[list[str], list[str]]:
    """Static roster check before a run: ``(errors, warnings)``.

    Errors repeat the run-time rules of ``build_estimators`` that need no data (oracle
    naming, the observability pairing, known detectors, unique names). Warnings name
    absolute sources that no model of ``models`` produces (the filter then never sees them).
    """
    errors: list[str] = []
    warnings: list[str] = []
    raw = document.model_dump()
    detectors = {d["name"] for d in raw["detectors"]}
    configs = [raw["reference"], *(c for f in FAMILY_ORDER[2:] for c in raw[f])]
    names = [c["name"] for c in configs]
    if len(set(names)) != len(names):
        errors.append("Estimator names must be unique")
    if len(detectors) != len(raw["detectors"]):
        errors.append("Detector names must be unique")
    for config in configs:
        policy = config.get("policy") or {}
        kind, name = policy.get("kind", "always_all"), config["name"]
        if (kind == "oracle_labels") != name.endswith(ORACLE_SUFFIX):
            errors.append(f"{name}: oracle arms, and only they, end with {ORACLE_SUFFIX.strip()}")
        if kind in DETECTOR_POLICIES and policy.get("detector") not in detectors:
            errors.append(f"{name}: unknown or disabled detector {policy.get('detector')!r}")
    for config in raw["federated"]:
        policy_kind = (config.get("policy") or {}).get("kind")
        if (policy_kind == "observability_weighted") != (
            config["weighting"] == "observability_weighted"
        ):
            errors.append(
                f"{config['name']}: observability_weighted policy and weighting go together"
            )
    if models is not None:
        produced = {"gnss", "magnetometer", *model_names(models)}
        needed: set[str] = set(raw["layers"]["dead_reckoning_sources"])
        for config in configs:
            needed |= set(config.get("sources") or ())
        for config in raw["federated"]:
            for local in config["locals"]:
                needed |= set(local["channels"])
        missing = sorted(needed - produced)
        if missing:
            warnings.append(
                "No model of the run produces " + ", ".join(missing) + "; estimators that "
                "read them never receive those updates"
            )
    return errors, warnings


def _minimal() -> EstimationProject:
    raw = default_estimation_project().model_dump()
    raw["detectors"] = ()
    raw["filters"] = tuple(c for c in raw["filters"] if c["name"] in ("pdr_ekf", "complementary"))
    raw["federated"], raw["graphs"], raw["thesis"] = (), (), ()
    return _rebuild_estimation(raw)


def _no_oracle() -> EstimationProject:
    raw = default_estimation_project().model_dump()
    for family in FAMILY_ORDER[1:]:
        raw[family] = tuple(c for c in raw[family] if not c["name"].endswith(ORACLE_SUFFIX))
    return _rebuild_estimation(raw)


ESTIMATION_PRESETS: dict[str, Callable[[], EstimationProject]] = {
    "Default roster (section 7)": default_estimation_project,
    "Default without [ORACLE] arms": _no_oracle,
    "Minimal: reference, PDR-EKF, complementary": _minimal,
}
"""Roster presets of the Estimators tab; each is derived from the section 7 default."""


def roster_summary(document: EstimationProject) -> str:
    """One line: how many estimators of each family the run computes."""
    raw = document.model_dump()
    parts = [f"{len(raw[f])} {FAMILY_TITLES[f].lower()}" for f in FAMILY_ORDER[1:]]
    probes = sum(_count_probes(c) for c in raw["federated"])
    return (
        "reference PDR-EKF + " + ", ".join(parts) + (f" (+{probes} probe twins)" if probes else "")
    )


def documents_json(models: ModelRunProject, estimation: EstimationProject) -> str:
    """Canonical JSON of both documents (equality checks and change detection)."""
    return json.dumps(
        dict(models=models.model_dump(mode="json"), estimation=estimation.model_dump(mode="json")),
        sort_keys=True,
    )
