"""Provenance-bearing optional sensor configurations; every clock defaults off."""

import json
import math
from importlib.resources import files
from typing import Self

import yaml
from pydantic import Field, model_validator

from thesisim.core.config import ConfigModel
from thesisim.core.provenance import PhysicalParameter
from thesisim.sensors.clock import SensorClock
from thesisim.sensors.vector import Parameter3
from thesisim.world.geometry import Identifier
from thesisim.world.materials import quantity

CONTEXT_UNITS = {
    "ambient_light": "lux",
    "satellites_visible": "count",
    "mean_cn0": "dB-Hz",
    "cellular_rsrp": "dBm",
}


def signed(parameter: PhysicalParameter, unit: str) -> float:
    """Validate units while allowing negative offsets or coordinates."""
    if parameter.unit != unit:
        raise ValueError(f"Expected unit {unit}")
    return parameter.value


class ChannelConfig(ConfigModel):
    """Per-sample white standard deviation and scalar ADC, in one explicit unit."""

    sigma: PhysicalParameter
    quantum: PhysicalParameter
    minimum: PhysicalParameter
    maximum: PhysicalParameter

    @model_validator(mode="after")
    def valid_channel(self) -> Self:
        """Reject inconsistent units, impossible ranges and unrepresentable ADC steps."""
        unit = self.sigma.unit
        quantity(self.sigma, unit)
        q = quantity(self.quantum, unit)
        low, high = signed(self.minimum, unit), signed(self.maximum, unit)
        span = high - low
        if not math.isfinite(span) or span <= 0 or q > span:
            raise ValueError("ADC requires finite positive span and quantum <= span")
        if q and not math.isfinite(max(abs(low), abs(high)) / q):
            raise ValueError("ADC range/quantum must be representable")
        return self


class BarometerConfig(ConfigModel):
    """Fixed-floor pressure surrogate with weather and indoor pressure disturbances."""

    clock: SensorClock
    reference_pressure: PhysicalParameter
    reference_height: PhysicalParameter
    scale_height: PhysicalParameter
    floor_up: PhysicalParameter
    weather_drift: PhysicalParameter
    weather_diffusion: PhysicalParameter
    indoor_offset: PhysicalParameter
    channel: ChannelConfig

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Check pressure/height conventions and clock identity."""
        if self.clock.id != "barometer":
            raise ValueError("Barometer clock ID must be barometer")
        quantity(self.reference_pressure, "Pa", positive=True)
        quantity(self.scale_height, "m", positive=True)
        for p in (self.reference_height, self.floor_up):
            signed(p, "m")
        signed(self.weather_drift, "Pa/s")
        quantity(self.weather_diffusion, "Pa/sqrt(s)")
        signed(self.indoor_offset, "Pa")
        signed(self.channel.sigma, "Pa")
        if self.channel.minimum.value <= 0:
            raise ValueError("Barometer ADC pressure must be positive")
        return self


class VioConfig(ConfigModel):
    """Distance-dependent relative-pose error surrogate, without image synthesis."""

    clock: SensorClock
    initial_scale: PhysicalParameter
    log_scale_drift: PhysicalParameter
    initial_heading_error: PhysicalParameter
    heading_drift: PhysicalParameter
    translation: ChannelConfig
    heading: ChannelConfig
    low_texture_zones: tuple[str, ...] = ()
    low_texture_tags: tuple[str, ...] = ("low_texture",)

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Explicit units and physically representable relative outputs."""
        if self.clock.id != "vio":
            raise ValueError("VIO clock ID must be vio")
        quantity(self.initial_scale, "1", positive=True)
        signed(self.log_scale_drift, "1/m")
        signed(self.initial_heading_error, "rad")
        signed(self.heading_drift, "rad/m")
        signed(self.translation.sigma, "m")
        signed(self.heading.sigma, "rad")
        return self


class UwbAnchor(ConfigModel):
    """Saved infrastructure location, never included in a measured range row."""

    id: Identifier
    position: Parameter3

    @model_validator(mode="after")
    def valid_position(self) -> Self:
        """ENU meters, including signed coordinates."""
        for coordinate in self.position:
            signed(coordinate, "m")
        return self


class UwbConfig(ConfigModel):
    """Independent per-anchor range links with declared positive NLOS error."""

    clock: SensorClock
    anchors: tuple[UwbAnchor, ...] = Field(min_length=1, max_length=64)
    maximum_range: PhysicalParameter
    nlos_bias: PhysicalParameter
    nlos_spread: PhysicalParameter
    channel: ChannelConfig

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Reject duplicate anchors, wrong units and negative range/bias."""
        if self.clock.id != "uwb":
            raise ValueError("UWB clock ID must be uwb")
        if len({a.id for a in self.anchors}) != len(self.anchors):
            raise ValueError("UWB anchor IDs must be unique")
        quantity(self.maximum_range, "m", positive=True)
        quantity(self.nlos_bias, "m")
        quantity(self.nlos_spread, "m")
        signed(self.channel.sigma, "m")
        if self.channel.minimum.value < 0:
            raise ValueError("UWB ADC ranges must be nonnegative")
        return self


class ContextChannel(ConfigModel):
    """Noisy exposure-level proxy, not true environment membership."""

    id: str
    indoor: PhysicalParameter
    outdoor: PhysicalParameter
    channel: ChannelConfig

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Satellite counts are integer quantized; all four channels have fixed units."""
        if self.id not in CONTEXT_UNITS:
            raise ValueError("Unknown context channel")
        unit = CONTEXT_UNITS[self.id]
        for p in (self.indoor, self.outdoor, self.channel.sigma):
            signed(p, unit)
        if (
            self.id != "cellular_rsrp"
            and min(self.indoor.value, self.outdoor.value, self.channel.minimum.value) < 0
        ):
            raise ValueError("Context magnitude must be nonnegative")
        if self.id == "satellites_visible" and (
            self.channel.quantum.value != 1
            or not self.channel.minimum.value.is_integer()
            or not self.channel.maximum.value.is_integer()
        ):
            raise ValueError("Satellite count ADC requires unit quantum and integer bounds")
        return self


class ContextConfig(ConfigModel):
    """Four independent scalar channels sharing one reporting clock."""

    clock: SensorClock
    channels: tuple[ContextChannel, ...] = Field(min_length=4, max_length=4)

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Exactly one of each specified context channel."""
        if self.clock.id != "context" or {c.id for c in self.channels} != set(CONTEXT_UNITS):
            raise ValueError("Context requires its clock and four unique standard channels")
        return self


class OptionalSensorsConfig(ConfigModel):
    """Explicit opt-in block; each individual instrument has an independent flag."""

    barometer: BarometerConfig
    vio: VioConfig
    uwb: UwbConfig
    context: ContextConfig

    def channels(self, sensor: str) -> tuple[str, ...]:
        """Resolve fault targets without exposing synthesis internals."""
        return {
            "barometer": ("pressure",),
            "vio": ("translation", "heading"),
            "uwb": tuple(a.id for a in self.uwb.anchors),
            "context": tuple(c.id for c in self.context.channels),
        }.get(sensor, ())


def default_optional_sensors() -> OptionalSensorsConfig:
    """Load unverified declared assumptions; no sensor is enabled implicitly."""
    raw = yaml.safe_load(
        files("thesisim.presets").joinpath("optional_sensors.yaml").read_text("utf-8")
    )
    return OptionalSensorsConfig.model_validate_json(json.dumps(raw))
