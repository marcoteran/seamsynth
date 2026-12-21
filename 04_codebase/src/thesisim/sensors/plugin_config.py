"""Saved, explicitly selected clocked sensor extensions; no dynamic module imports."""

from typing import Self

from pydantic import Field, JsonValue, model_validator

from thesisim.core.config import ConfigModel
from thesisim.sensors.clock import SensorClock
from thesisim.sensors.optional_config import ChannelConfig
from thesisim.world.geometry import Identifier

NATIVE_SENSORS = frozenset(
    {
        "accelerometer",
        "gyroscope",
        "magnetometer",
        "gnss",
        "wifi",
        "ble",
        "step_detector",
        "pdr",
        "barometer",
        "vio",
        "uwb",
        "context",
    }
)


RESERVED_SENSOR_IDS = NATIVE_SENSORS | {
    "sensor_log",
    "truth_log",
    "synthesis_audit",
    "radio_audit",
    "step_audit",
    "optional_audit",
    "plugin_audit",
    "derived_output_audit",
}


class PluginChannelConfig(ConfigModel):
    """Observable channel identity, vector dimension and provenance-bearing noise/ADC."""

    id: Identifier
    dimension: int = Field(ge=1, le=3)
    instrument: ChannelConfig


class PluginSensorConfig(ConfigModel):
    """Base for custom physical sensor configs; subclasses add physical model parameters."""

    clock: SensorClock
    channels: tuple[PluginChannelConfig, ...] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def valid_identity(self) -> Self:
        """Reserve native output identities and reject ambiguous custom channel names."""
        if self.clock.id in RESERVED_SENSOR_IDS:
            raise ValueError("Extension sensor ID must not replace a native sensor")
        if len({c.id for c in self.channels}) != len(self.channels):
            raise ValueError("Extension channel IDs must be unique")
        return self


class PluginSelection(ConfigModel):
    """Registry name plus JSON config; validated against the selected model at build time."""

    plugin: Identifier
    sensor_id: Identifier
    config: dict[str, JsonValue]

    @model_validator(mode="after")
    def valid_selection(self) -> Self:
        """An extension cannot hijack an existing output file or clock identity."""
        if self.sensor_id in RESERVED_SENSOR_IDS:
            raise ValueError("Extension selection must use a distinct sensor ID")
        return self
