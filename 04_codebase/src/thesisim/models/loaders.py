"""Loaders for externally trained position models (REQ-MDL-016..020).

thesisim never trains. A package is a directory holding ``model_card.yaml`` and the
hash-pinned files it names. The card fixes the framework, the preprocessing pipeline and
the output denormalisation ``enu = mean + scale * raw`` (``thesisloc`` ``denormalize_position``).

| framework | file | inference |
|---|---|---|
| ``sklearn_joblib`` | joblib pickle of an estimator with ``predict`` | ``predict(X)`` |
| ``onnx`` | ONNX graph | onnxruntime CPU, one thread |
| ``torchscript`` | TorchScript archive (optional ``torch``) | ``torch.jit.load``, inference mode |
| ``thesisloc_autoencoder`` | ``state_dict`` of ``LocalizationAutoencoder`` | ``predict_array`` |

None of these frameworks reports a covariance through this interface, so outputs carry
none (``covariance: reported`` is refused rather than invented). The autoencoder's
building/floor heads give arg-max classes without probabilities. Joblib and TorchScript
files run code while loading; see :mod:`thesisim.models.artifacts`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import numpy as np
from numpy.typing import NDArray
from thesisloc.metrics.ml_evaluation import denormalize_position

from thesisim.core.errors import ModelLoadError
from thesisim.models.card import ModelCard, load_model_card
from thesisim.models.interface import (
    ClassPrediction,
    Features,
    InputSpec,
    ModelOutput,
    PositionModel,
    SensorWindow,
)
from thesisim.models.preprocessing import Pipeline

LABELS = {
    "sklearn_joblib": "scikit-learn model",
    "onnx": "ONNX model",
    "torchscript": "TorchScript model",
    "thesisloc_autoencoder": "thesis autoencoder",
}


class PackagedModel(PositionModel):
    """A card-described external model; subclasses implement :meth:`raw_predict`."""

    def __init__(self, card: ModelCard, package: Path) -> None:
        if card.artifact is None or card.preprocessing is None:
            raise ModelLoadError(f"{card.name}: external models need an artifact and pipeline")
        if card.output.covariance == "reported":
            raise ModelLoadError(f"{card.name}: {card.framework} models report no covariance")
        self.card, self.package = card, package
        self.name, self.label = card.name, LABELS[card.framework]
        self.pipeline = Pipeline(card.preprocessing, card.input, package)
        self.artifact_path = card.artifact.resolve(package)
        self.mean = np.asarray(card.output.position_mean_m, dtype=np.float64)
        self.scale = np.asarray(card.output.position_scale_m, dtype=np.float64)

    def input_spec(self) -> InputSpec:
        return self.card.input

    def model_card(self) -> ModelCard:
        return self.card

    def preprocess(self, window: SensorWindow) -> Features:
        return self.pipeline.run(window)

    def raw_predict(
        self, features: NDArray[np.float32]
    ) -> tuple[NDArray[np.float64], tuple[ClassPrediction, ...]]:
        """Normalised (2,) position and optional class predictions for one sample."""
        raise NotImplementedError

    def predict(self, features: Features) -> ModelOutput:
        if not features.valid:
            return self.invalid(features, features.reason or "invalid features")
        raw, classes = self.raw_predict(features.vector[None, :])
        position = denormalize_position(raw, self.mean, self.scale)
        if position.shape != (2,) or not np.isfinite(position).all():
            return self.invalid(features, "model returned a non-finite or malformed position")
        return ModelOutput(
            model=self.name,
            label=self.label,
            time_s=features.time_s,
            report_time_s=features.time_s + self.card.input.latency_s,
            valid=True,
            position_enu_m=(float(position[0]), float(position[1])),
            predicted_classes=classes,
        )


def _position(array: Any) -> NDArray[np.float64]:
    values = np.asarray(array, dtype=np.float64)
    if values.shape != (1, 2):
        raise ModelLoadError(f"Model output must have shape (1, 2), got {values.shape}")
    row: NDArray[np.float64] = values[0]
    return row


class SklearnModel(PackagedModel):
    """A joblib-pickled scikit-learn regressor (``predict`` returns N x 2)."""

    def __init__(self, card: ModelCard, package: Path) -> None:
        super().__init__(card, package)
        self.estimator = joblib.load(self.artifact_path)
        if not callable(getattr(self.estimator, "predict", None)):
            raise ModelLoadError(f"{card.name}: the joblib object has no predict method")
        expected = getattr(self.estimator, "n_features_in_", None)
        if expected is not None and expected != self.pipeline.output_width():
            raise ModelLoadError(f"{card.name}: estimator expects {expected} features")

    def raw_predict(
        self, features: NDArray[np.float32]
    ) -> tuple[NDArray[np.float64], tuple[ClassPrediction, ...]]:
        return _position(self.estimator.predict(features)), ()


class OnnxModel(PackagedModel):
    """An ONNX graph run by onnxruntime on the CPU with one thread (deterministic)."""

    def __init__(self, card: ModelCard, package: Path) -> None:
        super().__init__(card, package)
        import onnxruntime as ort  # type: ignore[import-untyped]

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        try:
            self.session = ort.InferenceSession(
                str(self.artifact_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # onnxruntime raises its own exception types
            raise ModelLoadError(f"{card.name}: cannot load ONNX graph: {exc}") from exc
        names = card.onnx
        first_input = self.session.get_inputs()[0].name
        first_output = self.session.get_outputs()[0].name
        self.input_name = (names.input_name if names else None) or first_input
        self.output_name = (names.output_name if names else None) or first_output

    def raw_predict(
        self, features: NDArray[np.float32]
    ) -> tuple[NDArray[np.float64], tuple[ClassPrediction, ...]]:
        result = self.session.run([self.output_name], {self.input_name: features})
        return _position(result[0]), ()


class TorchScriptModel(PackagedModel):
    """A TorchScript module returning an N x 2 tensor; needs the optional ``torch``."""

    def __init__(self, card: ModelCard, package: Path) -> None:
        super().__init__(card, package)
        try:
            import torch
        except ImportError as exc:
            raise ModelLoadError("TorchScript models need the optional torch package") from exc
        self.torch = torch
        self.module = torch.jit.load(  # type: ignore[no-untyped-call]
            str(self.artifact_path), map_location="cpu"
        )
        self.module.eval()

    def raw_predict(
        self, features: NDArray[np.float32]
    ) -> tuple[NDArray[np.float64], tuple[ClassPrediction, ...]]:
        with self.torch.inference_mode():
            output = self.module(self.torch.from_numpy(np.ascontiguousarray(features)))
        return _position(output.cpu().numpy()), ()


class AutoencoderModel(PackagedModel):
    """``thesisloc`` ``LocalizationAutoencoder`` from a stored ``state_dict``."""

    def __init__(self, card: ModelCard, package: Path) -> None:
        super().__init__(card, package)
        try:
            import torch
            from thesisloc.models.autoencoders import LocalizationAutoencoder, predict_array
        except ImportError as exc:
            raise ModelLoadError("The thesis autoencoder needs the optional torch package") from exc
        arch = card.autoencoder
        assert arch is not None  # guaranteed by the card validator
        self.network = LocalizationAutoencoder(
            arch.input_dim,
            arch.latent_dim,
            list(arch.hidden_dims),
            arch.model_type,
            arch.activation,
            arch.dropout,
            arch.n_buildings,
            arch.n_floors,
        )
        state = torch.load(self.artifact_path, map_location="cpu", weights_only=True)
        try:
            self.network.load_state_dict(state, strict=True)
        except (RuntimeError, TypeError) as exc:
            raise ModelLoadError(f"{card.name}: state_dict does not fit the architecture") from exc
        self.predict_array = predict_array
        self.levels = {c.level: c.labels for c in card.output.class_levels}
        for level, count in (("building", arch.n_buildings), ("floor", arch.n_floors)):
            if level in self.levels and len(self.levels[level]) != count:
                raise ModelLoadError(f"{card.name}: {level} labels must number {count}")

    def raw_predict(
        self, features: NDArray[np.float32]
    ) -> tuple[NDArray[np.float64], tuple[ClassPrediction, ...]]:
        output = self.predict_array(self.network, features, 1)
        classes = tuple(
            ClassPrediction(level=level, label=self.levels[level][int(output[level][0])])
            for level in ("building", "floor")
            if level in self.levels
        )
        return _position(output["position"]), classes


LOADERS: dict[str, type[PackagedModel]] = {
    "sklearn_joblib": SklearnModel,
    "onnx": OnnxModel,
    "torchscript": TorchScriptModel,
    "thesisloc_autoencoder": AutoencoderModel,
}


def load_model(package: Path) -> tuple[PackagedModel, str]:
    """Load a package; returns the model and the SHA-256 of its card file."""
    card, card_sha = load_model_card(package)
    try:
        loader = LOADERS[card.framework]
    except KeyError as exc:
        raise ModelLoadError(f"{card.framework} is a built-in, not a packaged model") from exc
    return loader(card, package), card_sha
