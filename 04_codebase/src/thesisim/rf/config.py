"""Validated, provenance-bearing RF contracts; no measured calibration is implied."""

from __future__ import annotations

import json
from importlib.resources import files
from typing import Literal, Self

import yaml
from pydantic import Field, model_validator

from thesisim.core.config import ConfigModel
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.world.geometry import Identifier
from thesisim.world.materials import quantity

Band = Literal["2.4GHz", "5GHz"]


def signed_quantity(parameter: PhysicalParameter, unit: str) -> float:
    """Read a signed finite parameter, rejecting implicit unit conversions."""
    if parameter.unit != unit:
        raise ValueError(f"Expected {unit}, got {parameter.unit}")
    return parameter.value


class Transmitter(ConfigModel):
    """One radio and one band, ENU meters, with explicit synthetic identifiers.

    RSS at reference distance includes transmit power and reference antenna gain;
    transmit_power is metadata and must not be added to that calibrated intercept.
    Position has design provenance. No MAC address denotes a real device.
    """

    id: Identifier
    building_id: Identifier | None
    technology: Literal["ble", "wifi"]
    position_enu_m: tuple[float, float, float]
    position_provenance: Provenance
    band: Band
    channels: tuple[int, ...] = Field(min_length=1)
    transmit_power: PhysicalParameter
    reference_rss: PhysicalParameter
    interval: PhysicalParameter
    mounting: Literal["wall", "ceiling", "ambient"]
    bssid: str | None = Field(default=None, pattern=r"^(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}$")
    ssid: str | None = None
    uuid: str | None = Field(
        default=None, pattern=r"^[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}$"
    )
    major: int | None = Field(default=None, ge=0, le=65535)
    minor: int | None = Field(default=None, ge=0, le=65535)
    antenna: Literal["isotropic", "cosine"] = "isotropic"
    antenna_heading: PhysicalParameter
    antenna_exponent: PhysicalParameter
    antenna_back_loss: PhysicalParameter

    @model_validator(mode="after")
    def valid_radio(self) -> Self:
        """Validate protocol fields and channel ranges, not regulatory authorization."""
        signed_quantity(self.transmit_power, "dBm")
        signed_quantity(self.reference_rss, "dBm")
        quantity(self.interval, "s", positive=True)
        signed_quantity(self.antenna_heading, "rad")
        quantity(self.antenna_exponent, "1")
        quantity(self.antenna_back_loss, "dB")
        if len(set(self.channels)) != len(self.channels):
            raise ValueError("Radio channels must be unique")
        if self.technology == "ble":
            if self.band != "2.4GHz" or not set(self.channels) <= {37, 38, 39}:
                raise ValueError("BLE requires 2.4GHz advertising channels 37/38/39")
            if None in (self.uuid, self.major, self.minor) or self.bssid or self.ssid:
                raise ValueError("BLE requires UUID/major/minor and no Wi-Fi identity")
        else:
            if (
                not self.bssid
                or not self.ssid
                or any(value is not None for value in (self.uuid, self.major, self.minor))
            ):
                raise ValueError("Wi-Fi requires BSSID/SSID and no BLE identity")
            valid = range(1, 15) if self.band == "2.4GHz" else range(32, 178)
            if len(self.channels) != 1 or self.channels[0] not in valid:
                raise ValueError("Wi-Fi requires one channel in the configured band")
        return self


class PropagationConfig(ConfigModel):
    """Native direct-path model parameters; distances use slant range in meters."""

    model: Literal["log_distance", "dual_slope", "multi_wall", "itu_p1238_style", "raytrace_2d"]
    reference_distance: PhysicalParameter
    exponent: PhysicalParameter
    breakpoint: PhysicalParameter
    far_exponent: PhysicalParameter
    saturation_loss: PhysicalParameter | None = None
    itu_environment: Literal["office", "corridor", "industrial", "conference"] = "office"
    itu_out_of_domain: Literal["error", "native_fallback"] = "error"

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Require positive distances/exponents and a breakpoint beyond reference."""
        quantity(self.reference_distance, "m", positive=True)
        quantity(self.breakpoint, "m", positive=True)
        quantity(self.exponent, "1", positive=True)
        quantity(self.far_exponent, "1", positive=True)
        if self.breakpoint.value < self.reference_distance.value:
            raise ValueError("breakpoint must be at least reference_distance")
        if self.saturation_loss is not None:
            quantity(self.saturation_loss, "dB", positive=True)
        return self


def default_propagation() -> PropagationConfig:
    """Load native multi-wall defaults, retaining corpus/assumption provenance."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("propagation.yaml").read_text("utf-8"))
    return PropagationConfig.model_validate_json(json.dumps(raw))
