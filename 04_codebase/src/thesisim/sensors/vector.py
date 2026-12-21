"""Three-axis instruments: response, bias diffusion/instability, g-sensitivity, noise, ADC."""

from __future__ import annotations

from importlib.resources import files
import json
import math
from typing import Self

import numpy as np
from pydantic import Field, model_validator
import yaml

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.measurements import SENSOR_UNITS, SensorKind, VectorObservation
from thesisim.core.provenance import PhysicalParameter
from thesisim.core.rng import RandomStreams
from thesisim.sensors.clock import AcquisitionAttempt, SensorClock
from thesisim.sensors.faults import FaultLink, FaultReport, FaultRule

Parameter3 = tuple[PhysicalParameter, PhysicalParameter, PhysicalParameter]
MatrixParameters = tuple[Parameter3, Parameter3, Parameter3]
G_SENSITIVITY_UNIT = "(rad/s)/(m/s2)"


class VectorInstrumentConfig(ConfigModel):
    """All quantities carry provenance. Density convention: variance = density^2/dt.

    white_density units are output-unit * sqrt(s); bias_diffusion units are
    output-unit / sqrt(s). This defines the averaging/noise convention without
    claiming a manufacturer's one-sided spectral-density specification.
    Matrix includes scale/cross-axis response or magnetic soft-iron distortion;
    bias includes initial sensor offset or magnetic hard iron.

    Optional, absent by default so saved hashes and bytes are unchanged (ADR-047):
    ``bias_instability`` is the stationary per-axis sigma, in the output unit, of a
    first-order Gauss-Markov bias with ``bias_correlation_time`` in seconds; set
    both or neither. ``g_sensitivity`` (gyroscope only) maps device specific force in
    m/s2 to an additive angular-rate error, in (rad/s)/(m/s2).
    """

    kind: SensorKind
    clock: SensorClock
    response: MatrixParameters
    initial_bias: Parameter3
    white_density: Parameter3
    bias_diffusion: Parameter3
    saturation: Parameter3
    quantization: Parameter3
    bias_instability: Parameter3 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    bias_correlation_time: PhysicalParameter | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    g_sensitivity: MatrixParameters | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Reject inconsistent IDs, units, gains and nonpositive ADC ranges."""
        if self.clock.id != self.kind:
            raise ValueError("Instrument clock ID must match its kind")
        unit = SENSOR_UNITS[self.kind]
        for values, expected, bound in (
            (self.initial_bias, unit, None),
            (self.white_density, unit + " sqrt(s)", 0),
            (self.bias_diffusion, unit + "/sqrt(s)", 0),
            (self.saturation, unit, 1),
            (self.quantization, unit, 0),
            (tuple(v for row in self.response for v in row), "1", None),
        ):
            for value in values:
                if (
                    value.unit != expected
                    or (bound == 0 and value.value < 0)
                    or (bound == 1 and value.value <= 0)
                ):
                    raise ValueError(
                        f"Invalid instrument parameter; expected {expected} with valid sign"
                    )
        matrix = np.array([[v.value for v in row] for row in self.response])
        if abs(float(np.linalg.det(matrix))) < 1e-12:
            raise ValueError("Instrument response matrix must be nonsingular")
        if any(q.value > s.value for q, s in zip(self.quantization, self.saturation, strict=True)):
            raise ValueError("Quantization step must not exceed saturation magnitude")
        if any(
            q.value > 0 and not math.isfinite(s.value / q.value)
            for q, s in zip(self.quantization, self.saturation, strict=True)
        ):
            raise ValueError("Saturation/quantization ratio must be representable")
        if (self.bias_instability is None) != (self.bias_correlation_time is None):
            raise ValueError("Bias instability needs both its sigma and correlation time")
        if self.bias_instability is not None and self.bias_correlation_time is not None:
            if any(v.unit != unit or v.value < 0 for v in self.bias_instability):
                raise ValueError(f"Bias instability sigma must be nonnegative {unit}")
            tau = self.bias_correlation_time
            if tau.unit != "s" or tau.value <= 0:
                raise ValueError("Bias correlation time must be positive seconds")
        if self.g_sensitivity is not None:
            if self.kind != "gyroscope":
                raise ValueError("g-sensitivity applies to the gyroscope only")
            if any(v.unit != G_SENSITIVITY_UNIT for row in self.g_sensitivity for v in row):
                raise ValueError(f"g-sensitivity entries must be in {G_SENSITIVITY_UNIT}")
        return self


def with_vector_extensions(config: VectorInstrumentConfig) -> VectorInstrumentConfig:
    """Return ``config`` with the declared opt-in instability (and gyro g-sensitivity) preset.

    Values are uncalibrated E0 placeholders with ``declared_assumption`` provenance.
    """
    raw = yaml.safe_load(
        files("thesisim.presets").joinpath("vector_extensions.yaml").read_text("utf-8")
    )
    return VectorInstrumentConfig.model_validate_json(
        json.dumps(config.model_dump(mode="json") | raw[config.kind])
    )


class VectorInstrument:
    """State advances at every scheduled attempt, including lost observations.

    Initial bias is defined at simulation time zero. White noise uses the saved
    sample period, while bias diffusion uses actual elapsed acquisition time.
    The optional Gauss-Markov instability starts from its stationary law at time
    zero and uses the exact discretization over the elapsed time; it is a declared
    first-order surrogate, not a flicker (1/f) process. No articulated device lever
    arm is implied. Disabled options add no term and draw nothing.
    """

    def __init__(
        self, config: VectorInstrumentConfig, rules: tuple[FaultRule, ...], streams: RandomStreams
    ) -> None:
        self.config = config
        self.matrix = np.array([[v.value for v in row] for row in config.response])
        self.bias = np.array([v.value for v in config.initial_bias])
        self.white = np.array([v.value for v in config.white_density]) * math.sqrt(
            config.clock.rate.value
        )
        self.diffusion = np.array([v.value for v in config.bias_diffusion])
        self.limit = np.array([v.value for v in config.saturation])
        self.quantum = np.array([v.value for v in config.quantization])
        self.noise_rng = streams.generator(f"sensor/{config.kind}/white")
        self.bias_rng = streams.generator(f"sensor/{config.kind}/bias")
        self.instability: np.ndarray | None = None
        self.instability_sigma = np.zeros(3)
        self.instability_tau = 1.0
        if config.bias_instability is not None and config.bias_correlation_time is not None:
            self.instability_sigma = np.array([v.value for v in config.bias_instability])
            self.instability_tau = config.bias_correlation_time.value
            self.instability_rng = streams.generator(f"sensor/{config.kind}/bias_instability")
            self.instability = self.instability_sigma * self.instability_rng.normal(size=3)
        self.g_matrix = (
            np.array([[v.value for v in row] for row in config.g_sensitivity])
            if config.g_sensitivity is not None
            else None
        )
        self.faults = FaultLink(config.kind, "vector", 3, SENSOR_UNITS[config.kind], rules, streams)
        self.last_time: float | None = None
        self.last_index = -1

    @property
    def total_bias(self) -> np.ndarray:
        """Hidden additive bias for the synthesis audit: diffusion plus any instability."""
        return self.bias if self.instability is None else self.bias + self.instability

    def sample(
        self,
        event: AcquisitionAttempt,
        ideal: tuple[float, float, float],
        zones: frozenset[str] = frozenset(),
        specific_force: tuple[float, float, float] | None = None,
    ) -> tuple[VectorObservation | None, FaultReport]:
        """Return safe observation plus separate internal fault audit, never truth metadata.

        ``specific_force`` (device frame, m/s2) is required only with g-sensitivity.
        """
        time = event.acquisition_time_s
        if (
            event.sensor_id != self.config.kind
            or event.index != self.last_index + 1
            or not math.isfinite(time)
            or time < 0
            or (self.last_time is not None and time <= self.last_time)
        ):
            raise ConfigError("Instrument requires every consecutive attempt in acquisition order")
        value = np.asarray(ideal, dtype=np.float64)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ConfigError("Instrument ideal input must be a finite three-vector")
        dt = time - (self.last_time if self.last_time is not None else 0.0)
        self.bias += self.diffusion * math.sqrt(dt) * self.bias_rng.normal(size=3)
        nominal = self.matrix @ value + self.bias
        if self.instability is not None:
            phi = math.exp(-dt / self.instability_tau)
            draw = self.instability_rng.normal(size=3)
            self.instability = (
                phi * self.instability + self.instability_sigma * math.sqrt(1.0 - phi * phi) * draw
            )
            nominal = nominal + self.instability
        if self.g_matrix is not None:
            if specific_force is None:
                raise ConfigError("g-sensitivity requires the device specific force")
            force = np.asarray(specific_force, dtype=np.float64)
            if force.shape != (3,) or not np.isfinite(force).all():
                raise ConfigError("g-sensitivity requires a finite device specific force")
            nominal = nominal + self.g_matrix @ force
        noise = self.white * self.noise_rng.normal(size=3)
        audit = self.faults.sample(
            time, tuple(nominal), tuple(noise), zones=zones, available=not event.dropped
        )
        self.last_time, self.last_index = time, event.index
        if audit.value is None:
            return None, audit
        raw = np.asarray(audit.value)
        clipped = np.abs(raw) > self.limit
        output = np.clip(raw, -self.limit, self.limit)
        selected = self.quantum > 0
        output[selected] = self.quantum[selected] * np.rint(
            output[selected] / self.quantum[selected]
        )
        clipped |= np.abs(output) > self.limit
        output = np.clip(output, -self.limit, self.limit)
        return VectorObservation(
            sensor=self.config.kind,
            index=event.index,
            timestamp_s=event.timestamp_s,
            report_time_s=event.report_time_s,
            value=(float(output[0]), float(output[1]), float(output[2])),
            unit=SENSOR_UNITS[self.config.kind],
            clipped=(bool(clipped[0]), bool(clipped[1]), bool(clipped[2])),
        ), audit


def rotate_to_device(
    rotation: tuple[tuple[float, float, float], ...], vector: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Rotate ENU vector using an actual proper device-to-ENU rotation matrix."""
    matrix, value = np.asarray(rotation), np.asarray(vector)
    if (
        matrix.shape != (3, 3)
        or value.shape != (3,)
        or not np.isfinite(matrix).all()
        or not np.isfinite(value).all()
        or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-10, rtol=0)
        or not math.isclose(float(np.linalg.det(matrix)), 1.0, abs_tol=1e-10)
    ):
        raise ConfigError("Vector projection requires a finite vector and proper rotation")
    result = matrix.T @ value
    return float(result[0]), float(result[1]), float(result[2])


def specific_force(
    rotation: tuple[tuple[float, float, float], ...],
    acceleration_enu: tuple[float, float, float],
    gravity_mps2: float,
) -> tuple[float, float, float]:
    """R.T @ (a - g), with gravity directed down in ENU; resting upright reads +g."""
    if not math.isfinite(gravity_mps2) or gravity_mps2 <= 0:
        raise ConfigError("Gravity magnitude must be finite and positive")
    return rotate_to_device(
        rotation, (acceleration_enu[0], acceleration_enu[1], acceleration_enu[2] + gravity_mps2)
    )
