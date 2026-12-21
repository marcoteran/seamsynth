"""Model cards: identity, inputs, preprocessing, output semantics, training fingerprint.

REQ-MDL-007. A card is the ``model_card.yaml`` of an external model package (or the
generated card of a built-in matcher or dummy). Expected error statistics are whatever the
model's author declares; thesisim does not check or endorse them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import Field, model_validator

from thesisim.core.config import ConfigModel, Seed, _UniqueKeyLoader
from thesisim.core.errors import ConfigError, ModelLoadError
from thesisim.models.artifacts import ArtifactRef
from thesisim.models.interface import InputSpec
from thesisim.models.preprocessing import PipelineConfig
from thesisim.models.sensor_log import sha256_file

Framework = Literal[
    "sklearn_joblib",
    "onnx",
    "torchscript",
    "thesisloc_autoencoder",
    "knn_matcher",
    "multilateration",
    "dummy",
]
EXTERNAL_FRAMEWORKS = frozenset({"sklearn_joblib", "onnx", "torchscript", "thesisloc_autoencoder"})
HEX64 = r"^[0-9a-f]{64}$"
MODEL_CARD = "model_card.yaml"


class TrainingDataset(ConfigModel):
    """One dataset the model was trained on, as identified by its data card or hash."""

    dataset_id: str = Field(min_length=1)
    sha256: str | None = Field(default=None, pattern=HEX64)
    world_hash: str | None = Field(default=None, pattern=HEX64)
    survey_seed: Seed | None = None


class ClassLevel(ConfigModel):
    """Labels of one classification head, in the model's index order."""

    level: str = Field(min_length=1)
    labels: tuple[str, ...] = Field(min_length=1)


class OutputSemantics(ConfigModel):
    """How raw model outputs become ENU metres: ``enu = mean + scale * raw``."""

    frame: Literal["enu"] = "enu"
    position_mean_m: tuple[float, float] = (0.0, 0.0)
    position_scale_m: tuple[float, float] = (1.0, 1.0)
    covariance: Literal["none", "reported"] = "none"
    class_levels: tuple[ClassLevel, ...] = ()

    @model_validator(mode="after")
    def positive_scale(self) -> Self:
        """Denormalisation scales must be positive; class levels unique."""
        if min(self.position_scale_m) <= 0:
            raise ValueError("position_scale_m must be positive")
        levels = [c.level for c in self.class_levels]
        if len(set(levels)) != len(levels):
            raise ValueError("Class levels must be unique")
        return self


class ExpectedError(ConfigModel):
    """Author-declared horizontal error statistics in metres (not verified here)."""

    mean_m: float | None = Field(default=None, ge=0)
    median_m: float | None = Field(default=None, ge=0)
    rmse_m: float | None = Field(default=None, ge=0)
    p75_m: float | None = Field(default=None, ge=0)
    p90_m: float | None = Field(default=None, ge=0)
    p95_m: float | None = Field(default=None, ge=0)
    source: str = Field(min_length=1)


class OnnxOptions(ConfigModel):
    """Graph input and output names; the first of each when omitted."""

    input_name: str | None = None
    output_name: str | None = None


class AutoencoderArchitecture(ConfigModel):
    """Constructor arguments of ``thesisloc.models.autoencoders.LocalizationAutoencoder``."""

    input_dim: int = Field(ge=1)
    latent_dim: int = Field(ge=1)
    hidden_dims: tuple[int, ...] = Field(min_length=1)
    model_type: Literal["dae", "stacked", "vae"]
    activation: Literal["relu", "gelu", "tanh"]
    dropout: float = Field(ge=0, lt=1)
    n_buildings: int = Field(ge=1)
    n_floors: int = Field(ge=1)


class ModelCard(ConfigModel):
    """Card of one position model; external frameworks need a hash-pinned artifact."""

    schema_version: Literal[1] = 1
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    version: str = Field(min_length=1, max_length=64)
    framework: Framework
    input: InputSpec
    preprocessing: PipelineConfig | None = None
    output: OutputSemantics = Field(default_factory=OutputSemantics)
    expected_error: ExpectedError | None = None
    training_data_fingerprint: tuple[TrainingDataset, ...] = ()
    reference_data: tuple[TrainingDataset, ...] = ()
    artifact: ArtifactRef | None = None
    onnx: OnnxOptions | None = None
    autoencoder: AutoencoderArchitecture | None = None
    description: str = Field(default="", max_length=2000)

    @model_validator(mode="after")
    def complete(self) -> Self:
        """Artifact and options match the framework; preprocessing matches the input spec."""
        external = self.framework in EXTERNAL_FRAMEWORKS
        if external != (self.artifact is not None):
            raise ValueError("External frameworks need exactly one artifact; built-ins none")
        if external and self.reference_data:
            raise ValueError("reference_data describes training-free matchers only")
        if not external and self.training_data_fingerprint:
            raise ValueError("Built-in matchers and dummies are never trained")
        if external and self.preprocessing is None:
            raise ValueError("External models need a declared preprocessing pipeline")
        if self.onnx is not None and self.framework != "onnx":
            raise ValueError("onnx options are only valid for the onnx framework")
        if (self.framework == "thesisloc_autoencoder") != (self.autoencoder is not None):
            raise ValueError("The thesis autoencoder needs its architecture, and only it")
        if self.preprocessing is not None:
            if self.preprocessing.transmitter_ids() != self.input.transmitter_ids:
                raise ValueError("input.transmitter_ids must equal the RSS block order")
            if set(self.preprocessing.modalities()) != set(self.input.modalities):
                raise ValueError("input.modalities must equal the modalities the blocks read")
        if self.autoencoder is not None and self.preprocessing is not None:
            pca = self.preprocessing.pca
            width = pca.n_components if pca else self.preprocessing.width()
            if width != self.autoencoder.input_dim:
                raise ValueError("Autoencoder input_dim must equal the final feature width")
        return self


def load_model_card(package: Path) -> tuple[ModelCard, str]:
    """Validate ``model_card.yaml`` of a package; return it with the card file's SHA-256."""
    path = package / MODEL_CARD
    try:
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
        if not isinstance(raw, dict):
            raise ConfigError("A model card must be a YAML mapping")
        card = ModelCard.model_validate_json(json.dumps(raw))
    except (OSError, UnicodeError, yaml.YAMLError, ValueError, TypeError, ConfigError) as exc:
        raise ModelLoadError(f"{path}: {exc}") from exc
    return card, sha256_file(path)


def save_model_card(card: ModelCard, path: Path) -> None:
    """Write a card as YAML without overwriting an existing file."""
    text = yaml.safe_dump(card.model_dump(mode="json"), sort_keys=True, allow_unicode=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
