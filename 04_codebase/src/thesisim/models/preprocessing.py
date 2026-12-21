"""Declarative, causal preprocessing pipelines that reuse ``thesisloc`` unchanged.

REQ-MDL-008..014. A pipeline is a fixed sequence:

1. feature blocks, concatenated in order:
   - RSS blocks: window aggregation, transmitter alignment, missing handling and
     ``thesisloc.preprocessing.rssi.encode_rssi``;
   - magnetic blocks: ``thesisloc.preprocessing.magnetic`` features, with optional wavelet
     denoising and smoothing applied to the causal window, keeping only the final sample;
2. optional conditioning with ``thesisloc.preprocessing.conditioning.Conditioner``. Its
   location and scale are stored in the model package;
3. optional PCA through ``thesisloc.preprocessing.pca.PCABaseline``, with a stored, already
   fitted model.

Nothing is fitted on run data, and no fitting helper is called. Every stage output is kept
in the :class:`~thesisim.models.interface.Features` trace for the headless preview; the GUI
preview is M9.

Magnetic orientation. The nine-column ``thesisloc`` input needs Android
azimuth/pitch/roll in degrees. They are computed from measurements only:
- gravity is the window mean of the accelerometer;
- the angles follow the ``SensorManager.getRotationMatrix`` and ``getOrientation``
  algorithm on that gravity and on each magnetometer sample.

The unchanged ``thesisloc`` vertical/horizontal formula is then applied. BLK-005
(open, human review) records that this historical formula does not equal the Android
up-vector projection. The ``vertical``, ``horizontal`` and ``orientation_invariant``
blocks therefore carry that flag. ``magnitude`` and ``raw_axes`` do not depend on the
convention.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import joblib  # type: ignore[import-untyped]
import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator
from thesisloc.preprocessing.conditioning import Conditioner, smooth_sequences
from thesisloc.preprocessing.magnetic import magnetic_features, wavelet_denoise_sequences
from thesisloc.preprocessing.pca import PCABaseline
from thesisloc.preprocessing.rssi import encode_rssi

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError, ModelLoadError
from thesisim.models.artifacts import ArtifactRef
from thesisim.models.interface import FloatArray, Features, InputSpec, SensorWindow, Stage

MAGNETIC_CONVENTION_FLAG = (
    "BLK-005: thesisloc historical vertical formula on Android getOrientation angles; "
    "not the Android up-vector projection (human review open)"
)
CONVENTION_DEPENDENT = frozenset({"vertical", "horizontal", "orientation_invariant"})
# Android SensorManager.getRotationMatrix returns false below this |E x A| (units uT*m/s2).
_MIN_HORIZONTAL_NORM = 0.1


class RssEncoding(ConfigModel):
    """Keys of ``thesisloc.preprocessing.rssi.encode_rssi`` (dBm, dB, dimensionless)."""

    encoding: Literal["sentinel", "powed", "exponential"]
    sensitivity_floor_dbm: float = Field(le=0)
    below_floor_margin_db: float = Field(ge=0)
    c_dbm: float | None = Field(default=None, lt=0)
    beta: float | None = Field(default=None, gt=0)
    alpha: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def complete(self) -> Self:
        """Powed needs c and beta; exponential needs c and alpha."""
        if self.encoding == "powed" and (self.c_dbm is None or self.beta is None):
            raise ValueError("powed encoding needs c_dbm and beta")
        if self.encoding == "exponential" and (self.c_dbm is None or self.alpha is None):
            raise ValueError("exponential encoding needs c_dbm and alpha")
        return self

    def as_thesisloc(self) -> dict[str, Any]:
        """The config mapping ``encode_rssi`` reads."""
        return {k: v for k, v in self.model_dump().items() if v is not None}


class RssBlock(ConfigModel):
    """One RSS feature block over the listed transmitters, in the model's column order.

    Aggregation over ``(t - window_s, t]`` (the input window when ``window_s`` is None):
    ``last`` report, arithmetic ``mean`` in dBm, or ``max``. Undetected transmitters are
    missing and are encoded by ``encode_rssi``, never as a sentinel inside the simulator.
    """

    kind: Literal["rss"] = "rss"
    name: str = Field(default="rss", pattern=r"^[a-z][a-z0-9_]*$")
    technologies: tuple[Literal["ble", "wifi"], ...] = Field(min_length=1)
    transmitter_ids: tuple[str, ...] = Field(min_length=1)
    aggregation: Literal["last", "mean", "max"] = "last"
    window_s: float | None = Field(default=None, gt=0)
    min_detected: int = Field(default=1, ge=0)
    encoding: RssEncoding

    @model_validator(mode="after")
    def unique(self) -> Self:
        """Unique transmitters and technologies; a minimum it can never meet is rejected."""
        if len(set(self.transmitter_ids)) != len(self.transmitter_ids):
            raise ValueError("RSS block transmitter IDs must be unique")
        if len(set(self.technologies)) != len(self.technologies):
            raise ValueError("RSS block technologies must be unique")
        if self.min_detected > len(self.transmitter_ids):
            raise ValueError("min_detected exceeds the number of transmitters")
        return self


class WaveletConfig(ConfigModel):
    """Keys of ``wavelet_denoise_sequences``; applied to the causal window only."""

    enabled: bool = True
    wavelet: str = Field(default="db4", pattern=r"^[a-z]+[0-9]*(\.[0-9]+)?$")
    level: int = Field(default=2, ge=1, le=8)
    threshold_scale: float = Field(default=1.0, gt=0)


class SmoothingConfig(ConfigModel):
    """Keys of ``smooth_sequences``; the final window sample uses past data only."""

    method: Literal["none", "moving_average", "savgol"]
    window_length: int = Field(default=1, ge=1, le=255)
    polyorder: int = Field(default=2, ge=0, le=10)


class MagneticBlock(ConfigModel):
    """Magnetic features of the last magnetometer report in the window (see module doc)."""

    kind: Literal["magnetic"] = "magnetic"
    name: str = Field(default="magnetic", pattern=r"^[a-z][a-z0-9_]*$")
    features: tuple[
        Literal["raw_axes", "magnitude", "horizontal", "vertical", "orientation_invariant"],
        ...,
    ] = Field(min_length=1)
    epsilon: float = Field(default=1e-8, gt=0)
    window_s: float | None = Field(default=None, gt=0)
    min_samples: int = Field(default=1, ge=1)
    wavelet: WaveletConfig | None = None
    smoothing: SmoothingConfig | None = None

    @model_validator(mode="after")
    def unique(self) -> Self:
        """Feature blocks appear once each."""
        if len(set(self.features)) != len(self.features):
            raise ValueError("Magnetic feature names must be unique")
        return self

    def width(self) -> int:
        """Number of feature columns this block produces."""
        sizes = {"raw_axes": 3, "orientation_invariant": 3}
        return sum(sizes.get(name, 1) for name in self.features)


Block = Annotated[RssBlock | MagneticBlock, Field(discriminator="kind")]


class ConditioningStage(ConfigModel):
    """``Conditioner`` mode; minmax/zscore read stored ``location``/``scale`` arrays."""

    mode: Literal["none", "per_sample_l2", "minmax", "zscore"]
    epsilon: float = Field(default=1e-8, gt=0)
    parameters: ArtifactRef | None = None

    @model_validator(mode="after")
    def stored(self) -> Self:
        """Fitted modes need stored parameters; parameter-free modes must not have them."""
        if (self.mode in ("minmax", "zscore")) != (self.parameters is not None):
            raise ValueError("minmax/zscore need stored parameters; none/per_sample_l2 do not")
        return self


class PcaStage(ConfigModel):
    """A stored, already fitted scikit-learn PCA (joblib) applied by ``PCABaseline``."""

    artifact: ArtifactRef
    n_components: int = Field(ge=1)
    whiten: bool = False


class PipelineConfig(ConfigModel):
    """Blocks, then optional conditioning, then optional PCA."""

    blocks: tuple[Block, ...] = Field(min_length=1)
    conditioning: ConditioningStage | None = None
    pca: PcaStage | None = None

    @model_validator(mode="after")
    def distinct(self) -> Self:
        """Block names name trace stages and must be unique."""
        names = [b.name for b in self.blocks]
        if len(set(names)) != len(names):
            raise ValueError("Pipeline block names must be unique")
        return self

    def transmitter_ids(self) -> tuple[str, ...]:
        """RSS columns in model order (concatenated RSS blocks)."""
        return tuple(t for b in self.blocks if isinstance(b, RssBlock) for t in b.transmitter_ids)

    def modalities(self) -> tuple[str, ...]:
        """Sensor modalities the blocks read, in first-use order."""
        seen: list[str] = []
        for block in self.blocks:
            kinds = (
                block.technologies if isinstance(block, RssBlock) else ("magnetic", "accelerometer")
            )
            seen += [k for k in kinds if k not in seen]
        return tuple(seen)

    def width(self) -> int:
        """Feature dimension before conditioning and PCA."""
        return sum(
            len(b.transmitter_ids) if isinstance(b, RssBlock) else b.width() for b in self.blocks
        )


def android_orientation_deg(gravity: FloatArray, geomagnetic: FloatArray) -> FloatArray | None:
    """Azimuth, pitch, roll in degrees from Android's getRotationMatrix/getOrientation.

    ``gravity`` and ``geomagnetic`` are device-frame vectors (right, top, screen-out).
    Returns None where Android's ``getRotationMatrix`` would return false.
    """
    a = np.asarray(gravity, dtype=np.float64)
    e = np.asarray(geomagnetic, dtype=np.float64)
    h = np.cross(e, a)
    norm_h = float(np.linalg.norm(h))
    norm_a = float(np.linalg.norm(a))
    if norm_h < _MIN_HORIZONTAL_NORM or norm_a == 0.0:
        return None
    h /= norm_h
    a = a / norm_a
    m = np.cross(a, h)
    r = np.array([h, m, a])
    azimuth = math.atan2(r[0, 1], r[1, 1])
    pitch = math.asin(max(-1.0, min(1.0, -r[2, 1])))
    roll = math.atan2(-r[2, 0], r[2, 2])
    return np.degrees(np.array([azimuth, pitch, roll]))


def _cut(times: FloatArray, start: float, end: float) -> slice:
    return slice(
        int(np.searchsorted(times, start, side="right")),
        int(np.searchsorted(times, end, side="right")),
    )


class Pipeline:
    """Runtime form of a :class:`PipelineConfig` with its stored parameters loaded."""

    def __init__(self, config: PipelineConfig, spec: InputSpec, package: Path | None) -> None:
        if config.transmitter_ids() != spec.transmitter_ids:
            raise ConfigError("InputSpec transmitter_ids must equal the RSS block order")
        self.config, self.spec = config, spec
        width = config.width()
        self.conditioner: Any = None
        if config.conditioning is not None:
            stage = config.conditioning
            location = scale = None
            if stage.parameters is not None:
                if package is None:
                    raise ModelLoadError("Stored conditioning parameters need a model package")
                with np.load(stage.parameters.resolve(package), allow_pickle=False) as stored:
                    location = np.asarray(stored["location"], dtype=np.float64)
                    scale = np.asarray(stored["scale"], dtype=np.float64)
                if location.shape != (width,) or scale.shape != (width,):
                    raise ModelLoadError(f"Conditioning parameters must have shape ({width},)")
                if not (np.isfinite(location).all() and np.isfinite(scale).all()):
                    raise ModelLoadError("Conditioning parameters must be finite")
                if (scale <= 0).any():
                    raise ModelLoadError("Conditioning scale must be positive")
            self.conditioner = Conditioner(stage.mode, stage.epsilon, location, scale)
        self.pca: Any = None
        if config.pca is not None:
            if package is None:
                raise ModelLoadError("A stored PCA needs a model package")
            fitted = joblib.load(config.pca.artifact.resolve(package))
            components = getattr(fitted, "components_", None)
            if (
                components is None
                or getattr(fitted, "n_features_in_", None) != width
                or components.shape[0] != config.pca.n_components
                or bool(getattr(fitted, "whiten", False)) != config.pca.whiten
            ):
                raise ModelLoadError("Stored PCA does not match the declared stage")
            self.pca = PCABaseline(
                config.pca.n_components, config.pca.whiten, "full", 0, model=fitted
            )

    def output_width(self) -> int:
        """Final feature dimension."""
        return self.config.pca.n_components if self.config.pca else self.config.width()

    def run(self, window: SensorWindow) -> Features:
        """Causal features at ``window.time_s``; invalid with a reason when unusable."""
        trace: list[Stage] = []
        parts: list[NDArray[np.float32]] = []
        for block in self.config.blocks:
            start = window.time_s - (block.window_s or self.spec.window_s)
            start = max(start, window.start_s)
            if isinstance(block, RssBlock):
                result = self._rss(block, window, start, trace)
            else:
                result = self._magnetic(block, window, start, trace)
            if isinstance(result, str):
                return Features(window.time_s, np.empty(0, np.float32), False, result, tuple(trace))
            parts.append(result)
        vector = np.concatenate(parts).astype(np.float32)
        if self.conditioner is not None:
            vector = self.conditioner.transform(vector[None, :])[0]
            trace.append(_stage("conditioned", vector))
        if self.pca is not None:
            vector = self.pca.transform(vector[None, :])[0]
            trace.append(_stage("pca", vector))
        if not np.isfinite(vector).all():
            return Features(
                window.time_s, np.empty(0, np.float32), False, "non-finite features", tuple(trace)
            )
        return Features(window.time_s, vector, True, None, tuple(trace))

    def _rss(
        self, block: RssBlock, window: SensorWindow, start: float, trace: list[Stage]
    ) -> NDArray[np.float32] | str:
        radio = window.radio
        rows = radio.select(
            np.isin(radio.technology, block.technologies) & (radio.report_time_s > start)
        )
        values = np.full(len(block.transmitter_ids), np.nan)
        for j, tx in enumerate(block.transmitter_ids):
            heard = rows.rssi_dbm[rows.transmitter_id == tx]
            if heard.size:
                values[j] = (
                    heard[-1]
                    if block.aggregation == "last"
                    else heard.mean()
                    if block.aggregation == "mean"
                    else heard.max()
                )
        missing = np.isnan(values)
        trace.append(Stage(f"{block.name}/aggregated_dbm", block.transmitter_ids, tuple(values)))
        if int((~missing).sum()) < block.min_detected:
            return f"{block.name}: {int((~missing).sum())} of {block.min_detected} transmitters"
        encoded = np.asarray(
            encode_rssi(
                np.where(missing, 0.0, values)[None, :],
                missing[None, :],
                block.encoding.as_thesisloc(),
            )[0],
            dtype=np.float32,
        )
        trace.append(Stage(f"{block.name}/encoded", block.transmitter_ids, _floats(encoded)))
        return encoded

    def _magnetic(
        self, block: MagneticBlock, window: SensorWindow, start: float, trace: list[Stage]
    ) -> NDArray[np.float32] | str:
        mag = window.magnetometer
        acc = window.accelerometer
        m = _cut(mag.report_time_s, start, window.time_s)
        a = _cut(acc.report_time_s, start, window.time_s)
        magnetic = mag.value[m]
        accel = acc.value[a]
        accel_times = acc.report_time_s[a]
        if len(magnetic) < block.min_samples or len(accel) == 0:
            return (
                f"{block.name}: {len(magnetic)} magnetometer and {len(accel)} accelerometer reports"
            )
        gravity = accel.mean(axis=0)
        rows = []
        for time, field in zip(mag.report_time_s[m], magnetic, strict=True):
            orientation = android_orientation_deg(gravity, field)
            if orientation is None:
                return f"{block.name}: degenerate gravity/geomagnetic geometry"
            index = max(int(np.searchsorted(accel_times, time, side="right")) - 1, 0)
            rows.append(np.concatenate((field, accel[index] - gravity, orientation)))
        raw = np.asarray(rows)
        trace.append(
            Stage(
                f"{block.name}/raw_last",
                ("mx", "my", "mz", "lax", "lay", "laz", "azimuth", "pitch", "roll"),
                _floats(raw[-1]),
            )
        )
        derived = magnetic_features(
            raw, {"features": list(block.features), "epsilon": block.epsilon}
        )
        ids = np.zeros(len(derived), dtype=np.int64)
        if block.wavelet is not None:
            derived = wavelet_denoise_sequences(derived, ids, block.wavelet.model_dump())
        if block.smoothing is not None:
            derived = smooth_sequences(derived, ids, block.smoothing.model_dump())
        final = np.asarray(derived[-1], dtype=np.float32)
        trace.append(Stage(f"{block.name}/features", _magnetic_labels(block), _floats(final)))
        return final


def _floats(values: NDArray[Any]) -> tuple[float, ...]:
    return tuple(float(v) for v in values)


def _stage(name: str, values: NDArray[Any]) -> Stage:
    return Stage(name, tuple(f"f{i}" for i in range(len(values))), _floats(values))


def _magnetic_labels(block: MagneticBlock) -> tuple[str, ...]:
    labels: list[str] = []
    for name in block.features:
        if name == "raw_axes":
            labels += ["mx", "my", "mz"]
        elif name == "orientation_invariant":
            labels += ["magnitude_oi", "horizontal_ratio", "vertical_ratio"]
        else:
            labels.append(name)
    return tuple(labels)
