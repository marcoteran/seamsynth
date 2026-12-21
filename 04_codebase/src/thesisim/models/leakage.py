"""Leakage guard between radio-map surveys, model training data and the current run.

REQ-MDL-007 and REQ-MDL-021. Every finding is written to the run manifest. The rules:

- **Model cards (warning).** A model whose ``training_data_fingerprint`` names a radio map
  generated from the run's world and survey seed is flagged prominently. Such a map shares
  the run's static fields: the magnetic anomalies are drawn from the survey seed. A model
  trained on the run's own sensor log is flagged the same way.
- **Training-free matchers (error).** The radio map of a kNN matcher or multilateration
  model must come from a survey seed different from the run seed that synthesised the
  run's measurements. A map from the run's world and survey seed is the intended default.
- **Cards without a fingerprint** are reported as ``unknown_training_data``.

A clean guard is no statement about generalisation. Spatial correlation and a shared world
remain, and both are documented in the data card.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field

from thesisim.core.config import ConfigModel, Seed
from thesisim.core.errors import ConfigError, LeakageError
from thesisim.models.card import EXTERNAL_FRAMEWORKS, ModelCard
from thesisim.models.sensor_log import verified_artifact
from thesisim.world.composition import WorldConfig, compose_world

HEX64 = r"^[0-9a-f]{64}$"


class RunContext(ConfigModel):
    """What identifies the run whose sensor log the models read."""

    sensor_log_sha256: str = Field(pattern=HEX64)
    run_seed: Seed
    survey_seed: Seed
    world_hash: str = Field(pattern=HEX64)


class RadioMapIdentity(ConfigModel):
    """Identity of a published radio-map bundle (from its data card and manifest)."""

    dataset_id: str = Field(min_length=1)
    sha256: str = Field(pattern=HEX64)
    world_hash: str = Field(pattern=HEX64)
    survey_seed: Seed
    run_seed: Seed


class LeakageFinding(ConfigModel):
    """One guard result; ``error`` findings stop the run before any output is written."""

    model: str
    severity: Literal["warning", "error"]
    code: Literal[
        "training_map_shares_run_survey",
        "trained_on_run_sensor_log",
        "unknown_training_data",
        "matcher_map_other_world",
    ]
    message: str


def world_hash(world_config: dict[str, Any]) -> str:
    """SHA-256 of the composed world, exactly as radio-map data cards record it."""
    config = WorldConfig.model_validate_json(json.dumps(world_config))
    return hashlib.sha256(compose_world(config).model_dump_json().encode()).hexdigest()


def _yaml(path: Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a YAML mapping")
    return raw


def run_context(bundle: Path, sensor_log_sha256: str) -> RunContext:
    """Seeds and world hash of the sensor bundle's saved project."""
    project = _yaml(bundle / "project.thesisim.yaml")
    try:
        return RunContext(
            sensor_log_sha256=sensor_log_sha256,
            run_seed=project["run_seed"],
            survey_seed=project["survey_seed"],
            world_hash=world_hash(project["world"]),
        )
    except (KeyError, ValueError) as exc:
        raise ConfigError(f"{bundle}: saved project lacks seeds or world: {exc}") from exc


def radiomap_identity(bundle: Path) -> RadioMapIdentity:
    """Identity of a radio-map bundle after verifying its fingerprint table hash."""
    _, digest = verified_artifact(bundle, "fingerprints.parquet")
    card = _yaml(bundle / "data_card.yaml")
    try:
        return RadioMapIdentity(
            dataset_id=card["dataset_id"],
            sha256=digest,
            world_hash=card["world_hash"],
            survey_seed=card["survey_seed"],
            run_seed=card["run_seed"],
        )
    except (KeyError, ValueError) as exc:
        raise ConfigError(f"{bundle}: not a radio-map data card: {exc}") from exc


def check_card(
    card: ModelCard, context: RunContext, maps: Sequence[RadioMapIdentity] = ()
) -> list[LeakageFinding]:
    """Warnings for a model whose declared training data overlap the run."""
    shared = {
        m.sha256
        for m in maps
        if m.world_hash == context.world_hash and m.survey_seed == context.survey_seed
    }
    findings: list[LeakageFinding] = []
    if not card.training_data_fingerprint and card.framework in EXTERNAL_FRAMEWORKS:
        findings.append(
            LeakageFinding(
                model=card.name,
                severity="warning",
                code="unknown_training_data",
                message="The model card declares no training data; leakage cannot be checked",
            )
        )
    for dataset in card.training_data_fingerprint:
        if dataset.sha256 is not None and dataset.sha256 == context.sensor_log_sha256:
            findings.append(
                LeakageFinding(
                    model=card.name,
                    severity="warning",
                    code="trained_on_run_sensor_log",
                    message=f"LEAKAGE WARNING: {dataset.dataset_id} is this run's sensor log",
                )
            )
        same_survey = (
            dataset.world_hash == context.world_hash and dataset.survey_seed == context.survey_seed
        )
        if same_survey or (dataset.sha256 is not None and dataset.sha256 in shared):
            findings.append(
                LeakageFinding(
                    model=card.name,
                    severity="warning",
                    code="training_map_shares_run_survey",
                    message=(
                        f"LEAKAGE WARNING: training dataset {dataset.dataset_id} was surveyed "
                        "in the run's world with the run's survey seed"
                    ),
                )
            )
    return findings


def check_matcher_map(
    model: str, identity: RadioMapIdentity, context: RunContext
) -> list[LeakageFinding]:
    """Raise when a matcher's map shares the run seed; warn when it is another world."""
    if identity.survey_seed == context.run_seed:
        raise LeakageError(
            f"{model}: radio map {identity.dataset_id} was surveyed with the run seed "
            f"{context.run_seed}; generate the map with a different survey seed"
        )
    if identity.world_hash != context.world_hash:
        return [
            LeakageFinding(
                model=model,
                severity="warning",
                code="matcher_map_other_world",
                message=f"Radio map {identity.dataset_id} describes a different world",
            )
        ]
    return []
