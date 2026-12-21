"""S4 position-model contract: causal sensor windows in, typed position outputs out.

A model sees only a :class:`SensorWindow` built from the published sensor log, never truth.
Times are elapsed simulation seconds; positions are local ENU metres; RSSI is dBm and
magnetometer/accelerometer vectors are device axes (uT, m/s2). Outputs are E0 synthetic
engineering products and carry no claim about any estimator's accuracy.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator

from thesisim.core.config import ConfigModel

if TYPE_CHECKING:
    from thesisim.models.card import ModelCard

Modality = Literal["ble", "wifi", "magnetic", "accelerometer"]
RADIO_MODALITIES: tuple[Modality, ...] = ("ble", "wifi")
FloatArray = NDArray[np.float64]
StrArray = NDArray[np.str_]


class InputSpec(ConfigModel):
    """Declared modalities, transmitter order, causal window length and output rate.

    The window is ``(t - window_s, t]`` in report (receipt) time. Outputs are produced at
    ``k / rate_hz`` for ``k >= 1`` and reported ``latency_s`` later.
    """

    modalities: tuple[Modality, ...] = Field(min_length=1)
    transmitter_ids: tuple[str, ...] = ()
    window_s: float = Field(gt=0, le=600)
    rate_hz: float = Field(gt=0, le=100)
    latency_s: float = Field(default=0.0, ge=0, le=60)

    @model_validator(mode="after")
    def unique(self) -> Self:
        """Reject duplicated modalities or transmitters, which would alias feature columns."""
        if len(set(self.modalities)) != len(self.modalities):
            raise ValueError("InputSpec modalities must be unique")
        if len(set(self.transmitter_ids)) != len(self.transmitter_ids):
            raise ValueError("InputSpec transmitter_ids must be unique")
        if any(not t for t in self.transmitter_ids):
            raise ValueError("Transmitter IDs must be non-empty")
        return self


@dataclass(frozen=True, slots=True)
class RadioReports:
    """Received Wi-Fi/BLE reports in receipt order; undetected transmitters have no row."""

    report_time_s: FloatArray
    timestamp_s: FloatArray
    technology: StrArray
    transmitter_id: StrArray
    rssi_dbm: FloatArray

    def __len__(self) -> int:
        return int(self.report_time_s.size)

    def select(self, mask: NDArray[np.bool_]) -> RadioReports:
        """Rows where ``mask`` is true, keeping receipt order."""
        return RadioReports(
            self.report_time_s[mask],
            self.timestamp_s[mask],
            self.technology[mask],
            self.transmitter_id[mask],
            self.rssi_dbm[mask],
        )


@dataclass(frozen=True, slots=True)
class VectorReports:
    """Three-axis device-frame reports in receipt order (``value`` is N x 3)."""

    report_time_s: FloatArray
    timestamp_s: FloatArray
    value: FloatArray

    def __len__(self) -> int:
        return int(self.report_time_s.size)


@dataclass(frozen=True, slots=True)
class SensorWindow:
    """Every report received in ``(start_s, time_s]``; nothing later, nothing hidden."""

    time_s: float
    start_s: float
    radio: RadioReports
    magnetometer: VectorReports
    accelerometer: VectorReports

    def detected(self, technology: str) -> tuple[str, ...]:
        """Sorted distinct transmitters of one technology heard in the window."""
        ids = self.radio.transmitter_id[self.radio.technology == technology]
        return tuple(sorted({str(i) for i in ids}))


@dataclass(frozen=True, slots=True)
class Stage:
    """One named preprocessing stage output, for the headless preview trace."""

    name: str
    labels: tuple[str, ...]
    values: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Features:
    """Final feature vector at ``time_s`` plus every intermediate stage.

    ``valid`` is false when the window cannot support a prediction (``reason`` says why);
    the vector is then empty and no model is called.
    """

    time_s: float
    vector: NDArray[np.float32]
    valid: bool
    reason: str | None
    trace: tuple[Stage, ...]


class ClassProbabilities(ConfigModel):
    """Posterior over the classes of one level (building, room, zone or floor)."""

    level: str = Field(min_length=1)
    labels: tuple[str, ...] = Field(min_length=1)
    probabilities: tuple[float, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def normalised(self) -> Self:
        """One probability per label, nonnegative, summing to one."""
        if len(self.labels) != len(self.probabilities) or len(set(self.labels)) != len(self.labels):
            raise ValueError("Class labels must be unique with one probability each")
        if min(self.probabilities) < 0 or not math.isclose(
            sum(self.probabilities), 1.0, abs_tol=1e-9
        ):
            raise ValueError("Class probabilities must be nonnegative and sum to one")
        return self


class ClassPrediction(ConfigModel):
    """Predicted label of one level when the model gives no calibrated posterior."""

    level: str = Field(min_length=1)
    label: str = Field(min_length=1)


class ModelOutput(ConfigModel):
    """One model output at the window end ``time_s``, reported at ``report_time_s``.

    An invalid output has no position or covariance. Covariance is the model's *reported*
    2 x 2 ENU position covariance in m2, row-major, never an invented one.
    """

    model: str = Field(min_length=1)
    label: str = Field(min_length=1)
    time_s: float = Field(ge=0)
    report_time_s: float = Field(ge=0)
    valid: bool
    position_enu_m: tuple[float, float] | None = None
    covariance_m2: tuple[float, float, float, float] | None = None
    class_probabilities: tuple[ClassProbabilities, ...] = ()
    predicted_classes: tuple[ClassPrediction, ...] = ()
    confidence: float | None = Field(default=None, ge=0, le=1)
    reason: str | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        """Validity, position and covariance agree; covariance is symmetric PSD."""
        if self.report_time_s < self.time_s:
            raise ValueError("A model output cannot be reported before its window ends")
        if self.valid != (self.position_enu_m is not None):
            raise ValueError("Output position presence must match validity")
        if not self.valid and (self.covariance_m2 or self.class_probabilities):
            raise ValueError("Invalid outputs carry no covariance or class posterior")
        if self.covariance_m2 is not None:
            xx, xy, yx, yy = self.covariance_m2
            if not math.isclose(xy, yx, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError("Output covariance must be symmetric")
            if xx < 0 or yy < 0 or xx * yy - xy * yx < -1e-12 * max(1.0, xx * yy):
                raise ValueError("Output covariance must be positive semidefinite")
        return self


class PositionModel(ABC):
    """S4 plugin: preprocess a causal window, predict one output (REQ-MDL-001..005).

    Implementations never read truth. The only sanctioned exception is a declared dummy
    model, which receives errors through the oracle-error-model channel.
    """

    name: str
    label: str

    @abstractmethod
    def input_spec(self) -> InputSpec:
        """Modalities, transmitter order, window, rate and declared report latency."""

    @abstractmethod
    def preprocess(self, window: SensorWindow) -> Features:
        """Turn one causal window into features; no fitting on run data."""

    @abstractmethod
    def predict(self, features: Features) -> ModelOutput:
        """Predict at ``features.time_s``; reported ``input_spec().latency_s`` later."""

    @abstractmethod
    def model_card(self) -> ModelCard:
        """Identity, inputs, preprocessing, output semantics and training fingerprint."""

    def invalid(self, features: Features, reason: str) -> ModelOutput:
        """A typed no-output record for a window that cannot be used."""
        spec = self.input_spec()
        return ModelOutput(
            model=self.name,
            label=self.label,
            time_s=features.time_s,
            report_time_s=features.time_s + spec.latency_s,
            valid=False,
            reason=reason,
        )
