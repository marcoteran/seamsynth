"""Approximate gyro-heading PDR from delivered vector and detected-step observations."""

from importlib.resources import files
import json
import math
from typing import Self

import numpy as np
from pydantic import Field, model_validator
import yaml

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.measurements import (
    OdometryQuality,
    PdrObservation,
    StepObservation,
    VectorObservation,
)
from thesisim.core.provenance import PhysicalParameter
from thesisim.sensors.derived import DerivedOutputConfig
from thesisim.world.materials import quantity


class PdrConfig(ConfigModel):
    """Declared fourth-root length and gyro/estimated-vertical heading parameters."""

    enabled: bool = True
    length_coefficient: PhysicalParameter
    calibration_error: PhysicalParameter
    minimum_length: PhysicalParameter
    maximum_length: PhysicalParameter
    initial_heading: PhysicalParameter
    walking_heading_offset: PhysicalParameter
    tilt_time_constant: PhysicalParameter
    maximum_gap: PhysicalParameter
    latency: PhysicalParameter
    output: DerivedOutputConfig | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Reject wrong units and physically undefined scale/gap/length limits."""
        quantity(self.length_coefficient, "m/(m/s2)^0.25", positive=True)
        if self.calibration_error.unit != "1" or self.calibration_error.value <= -1:
            raise ValueError("PDR calibration error must be dimensionless and > -1")
        if quantity(self.maximum_length, "m", positive=True) < quantity(
            self.minimum_length, "m", positive=True
        ):
            raise ValueError("PDR maximum length must not be below minimum")
        if any(p.unit != "rad" for p in (self.initial_heading, self.walking_heading_offset)):
            raise ValueError("PDR heading parameters require radians")
        quantity(self.tilt_time_constant, "s", positive=True)
        quantity(self.maximum_gap, "s", positive=True)
        quantity(self.latency, "s", positive=True)
        if self.output is not None and self.output.clock.id != "pdr":
            raise ValueError("PDR output requires the pdr clock")
        return self


def default_pdr() -> PdrConfig:
    """Load unverified engineering assumptions; no empirical stride calibration."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("pdr.yaml").read_text("utf-8"))
    return PdrConfig.model_validate_json(json.dumps(raw))


class PdrOdometry:
    """Causal gyro projection and fourth-root measured-step length, no truth input.

    Specific force supplies an approximate up direction. Trapezoidal gyro
    integration uses receipt-clock dt. During gaps hold yaw and suppress output
    until fresh vectors arrive; do not bridge unseen motion. No magnetometer
    aiding, absolute position, true gait parameters or route-derived initial yaw.
    """

    def __init__(self, config: PdrConfig) -> None:
        self.config = config
        self.heading = math.remainder(config.initial_heading.value, math.tau)
        self._up: np.ndarray | None = None
        self._accel_time: float | None = None
        self._gyro_time: float | None = None
        self._rate: float | None = None
        self._last_key: tuple[float, str, int] | None = None
        self._last_step_count = 0
        self.count = 0

    def sample(self, observation: VectorObservation | StepObservation) -> PdrObservation | None:
        """Consume causal vectors/steps, returning displacement only on a fresh step."""
        if not self.config.enabled:
            return None
        key = (observation.report_time_s, observation.sensor, observation.index)
        if self._last_key is not None and key <= self._last_key:
            raise ConfigError("PDR inputs must follow unique receipt/sensor/index order")
        self._last_key = key
        now = observation.report_time_s
        gap = self.config.maximum_gap.value
        if isinstance(observation, VectorObservation):
            vector = np.asarray(observation.value)
            if observation.sensor == "accelerometer":
                norm = math.hypot(*observation.value)
                if norm == 0 or not math.isfinite(norm):
                    self._up = None
                    self._accel_time = None
                    return None
                unit = vector / norm
                dt = now - self._accel_time if self._accel_time is not None else None
                if self._up is None or dt is None or dt > gap:
                    self._up = unit
                else:
                    alpha = -math.expm1(-dt / self.config.tilt_time_constant.value)
                    self._up = self._up + alpha * (unit - self._up)
                    length = float(np.linalg.norm(self._up))
                    self._up = self._up / length if length > 1e-12 else unit
                self._accel_time = now
            elif observation.sensor == "gyroscope":
                rate = (
                    float(vector @ self._up)
                    if self._up is not None
                    and self._accel_time is not None
                    and now - self._accel_time <= gap
                    else None
                )
                if rate is not None and not math.isfinite(rate):
                    raise ConfigError("PDR projected angular rate overflowed")
                dt = now - self._gyro_time if self._gyro_time is not None else None
                if rate is not None and self._rate is not None and dt is not None and dt <= gap:
                    delta = (rate / 2 + self._rate / 2) * dt
                    if not math.isfinite(delta):
                        raise ConfigError("PDR heading increment overflowed")
                    self.heading = math.remainder(
                        self.heading + math.remainder(delta, math.tau), math.tau
                    )
                self._gyro_time, self._rate = now, rate
            return None
        if observation.step.count <= self._last_step_count:
            raise ConfigError("PDR source step counts must increase")
        self._last_step_count = observation.step.count
        if (
            self._gyro_time is None
            or now - self._gyro_time > gap
            or self._rate is None
            or self._accel_time is None
            or now - self._accel_time > gap
        ):
            return None
        length = (
            self.config.length_coefficient.value
            * observation.step.prominence_mps2**0.25
            * (1 + self.config.calibration_error.value)
        )
        if not math.isfinite(length):
            raise ConfigError("PDR step length overflowed; reduce coefficient/calibration")
        length = min(
            self.config.maximum_length.value, max(self.config.minimum_length.value, length)
        )
        heading = math.remainder(
            self.heading + math.remainder(self.config.walking_heading_offset.value, math.tau),
            math.tau,
        )
        self.count += 1
        if not now < now + self.config.latency.value < math.inf:
            raise ConfigError("PDR output latency must be representable after source receipt")
        return PdrObservation(
            index=self.count - 1,
            timestamp_s=observation.timestamp_s,
            report_time_s=now + self.config.latency.value,
            value=(length * math.cos(heading), length * math.sin(heading)),
            odometry=OdometryQuality(
                heading_rad=heading, step_length_m=length, step_count=observation.step.count
            ),
        )
