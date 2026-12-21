"""Causal peak detector driven exclusively by delivered accelerometer samples."""

from collections import deque
from dataclasses import dataclass
from importlib.resources import files
import json
import math
from typing import Self

from pydantic import Field, model_validator
import yaml

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.measurements import StepObservation, StepQuality, VectorObservation
from thesisim.core.provenance import PhysicalParameter
from thesisim.sensors.derived import DerivedOutputConfig
from thesisim.world.materials import quantity


class StepDetectorConfig(ConfigModel):
    """Magnitude filtering and peak thresholds, all with physical provenance.

    Receipt seconds, not jittered device timestamps, drive filtering/refractory.
    A maximum gap resets only the filter; the detected counter is cumulative.
    """

    enabled: bool = True
    baseline_time_constant: PhysicalParameter
    smoothing_time_constant: PhysicalParameter
    peak_threshold: PhysicalParameter
    minimum_prominence: PhysicalParameter
    refractory_interval: PhysicalParameter
    maximum_gap: PhysicalParameter
    latency: PhysicalParameter
    matching_tolerance: PhysicalParameter
    output: DerivedOutputConfig | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Reject nonphysical units and unbounded peak memory."""
        for p in (self.baseline_time_constant, self.refractory_interval, self.maximum_gap):
            quantity(p, "s", positive=True)
        for p in (self.smoothing_time_constant, self.latency, self.matching_tolerance):
            quantity(p, "s")
        for p in (self.peak_threshold, self.minimum_prominence):
            quantity(p, "m/s2", positive=True)
        if self.output is not None and self.output.clock.id != "step_detector":
            raise ValueError("Step output requires the step_detector clock")
        return self


def default_steps() -> StepDetectorConfig:
    """Load declared E0 assumptions; no detector calibration is claimed."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("steps.yaml").read_text("utf-8"))
    return StepDetectorConfig.model_validate_json(json.dumps(raw))


@dataclass(frozen=True, slots=True)
class _Sample:
    receipt_s: float
    timestamp_s: float
    signal: float


class StepDetector:
    """Constant-memory magnitude peak detector with one-sample confirmation.

    Baseline b <- b + (1-exp(-dt/tau_b))*(norm(a)-b); smooth norm(a)-b
    with tau_s (zero disables smoothing). Accept a strict rising, non-strict
    falling peak above threshold and prominence since the last accepted peak.
    The first point of a plateau is accepted. No terminal peak is extrapolated.
    """

    def __init__(self, config: StepDetectorConfig) -> None:
        self.config = config
        self.count = 0
        self.last_peak_receipt_s: float | None = None
        self._last_receipt: float | None = None
        self._baseline = 0.0
        self._filtered = 0.0
        self._valley = 0.0
        self._samples: deque[_Sample] = deque(maxlen=3)

    def sample(self, observation: VectorObservation) -> StepObservation | None:
        """Consume one received acceleration (m/s²); return a confirmed event or None.

        Reject other sensors and non-increasing receipts. Missing acquisitions
        must be omitted. A dropped source sample is never interpolated from truth.
        """
        if observation.sensor != "accelerometer":
            raise ConfigError("Step detector requires accelerometer observations")
        if not self.config.enabled:
            return None
        now = observation.report_time_s
        if self._last_receipt is not None and now <= self._last_receipt:
            raise ConfigError("Accelerometer receipts must be strictly increasing")
        magnitude = math.hypot(*observation.value)
        if not math.isfinite(magnitude):
            raise ConfigError("Accelerometer magnitude overflowed")
        dt = now - self._last_receipt if self._last_receipt is not None else None
        self._last_receipt = now
        if dt is None or dt > self.config.maximum_gap.value:
            self._samples.clear()
            self._baseline = magnitude
            self._filtered = self._valley = 0.0
        else:
            self._baseline += -math.expm1(-dt / self.config.baseline_time_constant.value) * (
                magnitude - self._baseline
            )
            tau = self.config.smoothing_time_constant.value
            alpha = -math.expm1(-dt / tau) if tau else 1.0
            self._filtered += alpha * (magnitude - self._baseline - self._filtered)
        self._samples.append(_Sample(now, observation.timestamp_s, self._filtered))
        if len(self._samples) < 3:
            self._valley = min(self._valley, self._filtered)
            return None
        left, peak, right = self._samples
        # Exclude the following sample from the prominence preceding this peak.
        self._valley = min(self._valley, left.signal)
        prominence = peak.signal - self._valley
        ready = (
            self.last_peak_receipt_s is None
            or peak.receipt_s - self.last_peak_receipt_s >= self.config.refractory_interval.value
        )
        if not (
            left.signal < peak.signal >= right.signal
            and peak.signal >= self.config.peak_threshold.value
            and prominence >= self.config.minimum_prominence.value
            and ready
        ):
            return None
        self.count += 1
        self.last_peak_receipt_s = peak.receipt_s
        self._valley = peak.signal
        return StepObservation(
            index=self.count - 1,
            timestamp_s=peak.timestamp_s,
            report_time_s=now + self.config.latency.value,
            step=StepQuality(count=self.count, prominence_mps2=prominence),
        )
