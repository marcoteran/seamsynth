"""Versioned configuration foundations; physical models arrive in later milestones."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from thesisim.core.errors import ConfigError, OutputExistsError

SCHEMA_VERSION = 1
Seed = Annotated[int, Field(strict=True, ge=0, le=2**63 - 1)]


class ConfigModel(BaseModel):
    """Immutable config base: reject unknown fields, coercions and nonfinite floats."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class PresentationConfig(ConfigModel):
    """Display-only settings; playback rate is dimensionless and never changes physics."""

    playback_rate: float = Field(default=1.0, ge=0.1, le=16.0)
    theme: Literal["light", "dark"] = "light"


class ProjectConfig(ConfigModel):
    """M0 project envelope; seeds are dimensionless integers, not physical defaults.

    This schema intentionally cannot claim to describe a runnable world yet.
    World, sensor and estimator blocks are added with their milestone tests.
    """

    schema_version: Literal[1] = 1
    project_name: str = Field(default="default", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    run_seed: Seed = 20260917
    survey_seed: Seed = 20260918
    batch_master_seed: Seed = 20260919
    presentation: PresentationConfig = Field(default_factory=PresentationConfig)

    @field_validator("schema_version", mode="before")
    @classmethod
    def require_integer_version(cls, value: object) -> object:
        """Apply the YAML version type boundary to direct Python API calls too."""
        if type(value) is not int:
            raise ValueError("schema_version must be an integer, not a boolean or float")
        return value

    def computation_hash(self) -> str:
        """Return a SHA-256 hex digest excluding presentation-only settings."""
        payload = self.model_dump(mode="json", exclude={"presentation"})
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def migrate_config(raw: Mapping[str, object]) -> dict[str, object]:
    """Copy schema 1 input; reject versions without a defined migration.

    Args:
        raw: Parsed, dimensionless schema envelope. Never modified in place.

    Returns:
        An independent mapping ready for validation.

    Raises:
        ConfigError: Missing, noninteger, old or future schema version.
    """
    version = raw.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ConfigError(
            f"schema_version={version!r} is unsupported; use schema 1. "
            "No older released schema or migration exists; do not relabel an unknown file."
        )
    return deepcopy(dict(raw))


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.Node, deep: bool = False) -> dict[Any, Any]:
        if not isinstance(node, yaml.MappingNode):
            raise ConfigError("Expected a YAML mapping; use key: value entries.")
        self.flatten_mapping(node)
        result: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ConfigError("YAML config keys must be strings.")
            if key in result:
                raise ConfigError(f"Duplicate YAML key {key!r}; remove the duplicate entry.")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


T = TypeVar("T", bound=ProjectConfig)


def load_config(path: Path, model: type[T]) -> T:
    """Load UTF-8 YAML, reject duplicate keys, migrate and validate the project.

    Args:
        path: Project file path (no physical units or coordinate frame).

    Returns:
        A validated immutable project envelope.

    Raises:
        ConfigError: File, YAML or field validation failed; the message names the path.
    """
    try:
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
        if not isinstance(raw, dict):
            raise ConfigError("Project must be a YAML mapping with schema_version: 1.")
        # Pydantic rejects NaN/Infinity with an actionable field-level finite-number error.
        return model.model_validate_json(json.dumps(migrate_config(raw)))
    except (OSError, UnicodeError, yaml.YAMLError, ValueError, TypeError, ConfigError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def load_project(path: Path) -> ProjectConfig:
    """Load the original schema-1 envelope; use WorldProject for M1 world blocks."""
    return load_config(path, ProjectConfig)


def save_project(config: ProjectConfig, path: Path, *, overwrite: bool = False) -> None:
    """Save validated YAML; an existing file requires explicit overwrite permission.

    Args:
        config: Validated project; physical fields are not implemented in M0.
        path: Destination file. Its parent must exist.
        overwrite: Explicit user request to replace an existing project file.

    Raises:
        OutputExistsError: The destination exists without overwrite permission.
        ConfigError: The destination cannot be written.
    """
    content = yaml.safe_dump(config.model_dump(mode="json"), sort_keys=True, allow_unicode=True)
    try:
        with path.open("w" if overwrite else "x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    except FileExistsError as exc:
        raise OutputExistsError(
            f"{path} exists; choose another path or explicitly overwrite."
        ) from exc
    except OSError as exc:
        raise ConfigError(f"Cannot save {path}: {exc}") from exc
