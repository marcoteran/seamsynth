"""Independent RF random components and null-valued receiver reports (E0)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from importlib.resources import files
from typing import Self

import numpy as np
import yaml
from pydantic import model_validator

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter
from thesisim.core.rng import RandomStreams
from thesisim.rf.config import Transmitter, signed_quantity
from thesisim.rf.propagation import FloatArray
from thesisim.world.materials import quantity


class RFNoiseConfig(ConfigModel):
    """Independent toggles and physical parameters for synthesis, never inference."""

    shadowing_enabled: bool
    fading_enabled: bool
    temporal_enabled: bool
    body_enabled: bool
    detection_enabled: bool
    indoor_sigma: PhysicalParameter
    outdoor_sigma: PhysicalParameter
    indoor_correlation_length: PhysicalParameter
    outdoor_correlation_length: PhysicalParameter
    shadow_grid_spacing: PhysicalParameter
    rician_k: PhysicalParameter
    temporal_sigma: PhysicalParameter
    temporal_tau: PhysicalParameter
    texting_loss: PhysicalParameter
    swinging_loss: PhysicalParameter
    pocket_loss: PhysicalParameter
    call_loss: PhysicalParameter
    detection_scale: PhysicalParameter

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Enforce explicit dB, meter, second and linear K units."""
        for name in (
            "indoor_sigma",
            "outdoor_sigma",
            "temporal_sigma",
            "texting_loss",
            "swinging_loss",
            "pocket_loss",
            "call_loss",
        ):
            quantity(getattr(self, name), "dB")
        quantity(self.indoor_correlation_length, "m", positive=True)
        quantity(self.outdoor_correlation_length, "m", positive=True)
        quantity(self.shadow_grid_spacing, "m", positive=True)
        quantity(self.rician_k, "1")
        quantity(self.temporal_tau, "s", positive=True)
        quantity(self.detection_scale, "dB", positive=True)
        return self


class ReceiverProfile(ConfigModel):
    """Device RSS response: gain about 0 dBm, offset, floor, clipping and latency."""

    offset: PhysicalParameter
    gain: PhysicalParameter
    quantization: PhysicalParameter
    ble_sensitivity: PhysicalParameter
    wifi_sensitivity: PhysicalParameter
    saturation: PhysicalParameter
    latency: PhysicalParameter

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Sensitivity acts on device response before quantization and packet misses."""
        signed_quantity(self.offset, "dB")
        quantity(self.gain, "1", positive=True)
        quantity(self.quantization, "dB", positive=True)
        quantity(self.latency, "s")
        for p in (self.ble_sensitivity, self.wifi_sensitivity, self.saturation):
            signed_quantity(p, "dBm")
        if self.saturation.value < max(self.ble_sensitivity.value, self.wifi_sensitivity.value):
            raise ValueError("Receiver saturation must be above both sensitivity floors")
        return self


def default_noise() -> tuple[RFNoiseConfig, ReceiverProfile]:
    """Load explicit uncalibrated noise and receiver YAML, without a mutable cache."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("rf_noise.yaml").read_text("utf-8"))
    return (
        RFNoiseConfig.model_validate_json(json.dumps(raw["noise"])),
        ReceiverProfile.model_validate_json(json.dumps(raw["receiver"])),
    )


def legacy_uji_receiver() -> ReceiverProfile:
    """Explicit legacy -104 dBm Wi-Fi floor; no historical ML evidence rehabilitation."""
    raw = yaml.safe_load(
        files("thesisim.presets").joinpath("rf_uji_legacy.yaml").read_text("utf-8")
    )
    floor = PhysicalParameter.model_validate_json(json.dumps(raw["wifi_sensitivity"]))
    return ReceiverProfile(**{**default_noise()[1].model_dump(), "wifi_sensitivity": floor})


class ShadowGrid:
    """Unit Gaussian field with exact exp(-distance/length) covariance at grid nodes.

    Cholesky sampling uses no ad-hoc covariance jitter. Bilinear interpolation
    reduces variance between nodes; no exact exponential covariance is claimed
    off-grid. An explicit 1024-node guard bounds dense memory/time. The field is
    static and independent of query order; sigma is applied by the caller.
    """

    def __init__(
        self,
        bounds: tuple[float, float, float, float],
        spacing_m: float,
        length_m: float,
        rng: np.random.Generator,
    ) -> None:
        if (
            not all(math.isfinite(v) for v in (*bounds, spacing_m, length_m))
            or min(spacing_m, length_m) <= 0
        ):
            raise ConfigError("Shadow bounds/spacing/length must be finite with positive scales")
        xmin, ymin, xmax, ymax = bounds
        if xmax <= xmin or ymax <= ymin:
            raise ConfigError("Shadow field needs positive bounds")
        nx, ny = math.ceil((xmax - xmin) / spacing_m) + 1, math.ceil((ymax - ymin) / spacing_m) + 1
        if nx * ny > 1024:
            raise ConfigError("Shadow grid exceeds 1024 nodes; increase spacing")
        self.x = np.linspace(xmin, xmax, nx)
        self.y = np.linspace(ymin, ymax, ny)
        xx, yy = np.meshgrid(self.x, self.y)
        points = np.column_stack((xx.ravel(), yy.ravel()))
        distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        try:
            factor = np.linalg.cholesky(np.exp(-distances / length_m))
        except np.linalg.LinAlgError as exc:
            raise ConfigError(
                "Shadow covariance is numerically singular; revise grid/length"
            ) from exc
        self.values = (factor @ rng.normal(size=nx * ny)).reshape(ny, nx)
        for array in (self.x, self.y, self.values):
            array.setflags(write=False)

    def at(self, xy: FloatArray) -> FloatArray:
        """Interpolate finite N x 2 ENU positions; reject extrapolation."""
        points = np.asarray(xy, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ConfigError("Shadow query must be finite N x 2 ENU meters")
        if np.any(points < np.array([self.x[0], self.y[0]])) or np.any(
            points > np.array([self.x[-1], self.y[-1]])
        ):
            raise ConfigError("Shadow query outside configured field bounds")
        ix = np.clip(np.searchsorted(self.x, points[:, 0], side="right") - 1, 0, len(self.x) - 2)
        iy = np.clip(np.searchsorted(self.y, points[:, 1], side="right") - 1, 0, len(self.y) - 2)
        u = (points[:, 0] - self.x[ix]) / (self.x[ix + 1] - self.x[ix])
        v = (points[:, 1] - self.y[iy]) / (self.y[iy + 1] - self.y[iy])
        return np.asarray(
            (1 - u) * (1 - v) * self.values[iy, ix]
            + u * (1 - v) * self.values[iy, ix + 1]
            + (1 - u) * v * self.values[iy + 1, ix]
            + u * v * self.values[iy + 1, ix + 1],
            dtype=np.float64,
        )


def fading_db(rng: np.random.Generator, count: int, los: bool, k_linear: float) -> FloatArray:
    """Rician LOS or Rayleigh NLOS with mean *linear power* one; output in dB."""
    if type(count) is not int or count < 0 or not math.isfinite(k_linear) or k_linear < 0:
        raise ConfigError("Fading needs nonnegative integer count and finite linear K >= 0")
    if los:
        k = k_linear
        scale = 1 / math.sqrt(2 * (k + 1))
        real = math.sqrt(k / (k + 1)) + scale * rng.normal(size=count)
        imag = scale * rng.normal(size=count)
        power = real * real + imag * imag
    else:
        power = rng.exponential(size=count)
    return np.asarray(10 * np.log10(np.maximum(power, np.finfo(float).tiny)), dtype=np.float64)


class TemporalLink:
    """Stationary Gaussian AR(1) at irregular times, rho=exp(-dt/tau), in dB."""

    def __init__(self, sigma_db: float, tau_s: float, rng: np.random.Generator) -> None:
        if not math.isfinite(sigma_db) or not math.isfinite(tau_s) or sigma_db < 0 or tau_s <= 0:
            raise ConfigError("Temporal RF needs finite sigma >= 0 and tau > 0")
        self.sigma, self.tau, self.rng = sigma_db, tau_s, rng
        self.time: float | None = None
        self.value = 0.0

    def at(self, time_s: float) -> float:
        """Advance chronologically; repeated identical times return the same value."""
        if (
            not math.isfinite(time_s)
            or time_s < 0
            or (self.time is not None and time_s < self.time)
        ):
            raise ConfigError("RF link timestamps must be finite, nonnegative and nondecreasing")
        if self.time is None:
            self.value = float(self.rng.normal(0, self.sigma))
        elif time_s > self.time:
            rho = math.exp(-(time_s - self.time) / self.tau)
            self.value = rho * self.value + self.sigma * math.sqrt(
                -math.expm1(-2 * (time_s - self.time) / self.tau)
            ) * float(self.rng.normal())
        self.time = time_s
        return self.value


@dataclass(frozen=True, slots=True)
class RadioReport:
    """One attempted report, with null for undetected RSS; timestamps in seconds.

    device_dbm is the device response before quantization and clipping, so callers
    that inject faults can apply them before the receiver ADC (null when undetected).
    """

    time_s: float
    report_time_s: float
    rssi_dbm: float | None
    detection_probability: float
    device_dbm: float | None = None


class RadioLink:
    """One ordered transmitter/receiver/channel stream; toggles cannot reseed peers.

    Shadow fields are supplied per transmitter and shared across channels. BLE
    small-scale fading and packet draws are independent per advertising channel.
    Temporal state is per constructed link; use one instance per physical link.
    """

    def __init__(
        self,
        tx: Transmitter,
        receiver_id: str,
        channel: int,
        noise: RFNoiseConfig,
        profile: ReceiverProfile,
        streams: RandomStreams,
        shadow: ShadowGrid | None = None,
        outdoor_shadow: ShadowGrid | None = None,
    ) -> None:
        if channel not in tx.channels:
            raise ConfigError("Channel not configured on transmitter")
        key = f"rf/{tx.id}/{receiver_id}/{channel}"
        self.fading_rng = streams.generator(key + "/fading")
        self.detect_rng = streams.generator(key + "/detection")
        self.temporal = TemporalLink(
            noise.temporal_sigma.value,
            noise.temporal_tau.value,
            streams.generator(key + "/temporal"),
        )
        if noise.shadowing_enabled and (shadow is None or outdoor_shadow is None):
            raise ConfigError(
                "Enabled shadowing requires shared indoor and outdoor transmitter fields"
            )
        self.tx, self.noise, self.profile, self.shadow = tx, noise, profile, shadow
        self.outdoor_shadow = outdoor_shadow
        self.last_time: float | None = None
        self._shadow_key: tuple[float, float, bool] | None = None
        self._shadow_value = 0.0

    def sample(
        self,
        time_s: float,
        mean_dbm: float,
        rx_enu_m: tuple[float, float, float],
        heading_rad: float,
        carrying_mode: str,
        *,
        los: bool,
        indoor: bool,
    ) -> RadioReport:
        """Sample once per time/channel; sensitivity yields None, never a sentinel."""
        if (
            not all(math.isfinite(v) for v in (time_s, mean_dbm, *rx_enu_m, heading_rad))
            or time_s < 0
            or (self.last_time is not None and time_s <= self.last_time)
        ):
            raise ConfigError(
                "Radio samples need finite values and strictly increasing nonnegative time"
            )
        losses = {
            "handheld_texting": self.noise.texting_loss,
            "swinging_hand": self.noise.swinging_loss,
            "trouser_pocket": self.noise.pocket_loss,
            "phone_call": self.noise.call_loss,
        }
        if carrying_mode not in losses:
            raise ConfigError("Unknown RF carrying mode")
        value = mean_dbm
        if self.noise.shadowing_enabled:
            field = self.shadow if indoor else self.outdoor_shadow
            assert field is not None
            sigma = self.noise.indoor_sigma.value if indoor else self.noise.outdoor_sigma.value
            # The field is static: stationary bursts can reuse exact interpolation.
            # Height is irrelevant to this explicitly 2D field; environment is not.
            key = (rx_enu_m[0], rx_enu_m[1], indoor)
            if key != self._shadow_key:
                self._shadow_value = float(field.at(np.array([rx_enu_m[:2]]))[0])
                self._shadow_key = key
            value += sigma * self._shadow_value
        if self.noise.fading_enabled:
            value += float(fading_db(self.fading_rng, 1, los, self.noise.rician_k.value)[0])
        if self.noise.temporal_enabled:
            value += self.temporal.at(time_s)
        if self.noise.body_enabled:
            dx, dy = (
                self.tx.position_enu_m[0] - rx_enu_m[0],
                self.tx.position_enu_m[1] - rx_enu_m[1],
            )
            angle = math.atan2(dy, dx) - heading_rad
            value -= losses[carrying_mode].value * max(0.0, -math.cos(angle))
        value = self.profile.gain.value * value + self.profile.offset.value
        floor = (
            self.profile.ble_sensitivity.value
            if self.tx.technology == "ble"
            else self.profile.wifi_sensitivity.value
        )
        probability = 0.0 if value < floor else 1.0
        if probability and self.noise.detection_enabled:
            probability = 1 / (1 + math.exp(-(value - floor) / self.noise.detection_scale.value))
        detected = float(self.detect_rng.random()) < probability
        rssi = None
        if detected:
            step = self.profile.quantization.value
            rssi = min(
                self.profile.saturation.value, max(floor, float(np.rint(value / step) * step))
            )
        self.last_time = time_s
        return RadioReport(
            time_s,
            time_s + self.profile.latency.value,
            rssi,
            probability,
            value if detected else None,
        )

    def quantize(self, value_dbm: float) -> float:
        """Apply this receiver's RSSI quantization and floor/saturation clipping."""
        floor = (
            self.profile.ble_sensitivity.value
            if self.tx.technology == "ble"
            else self.profile.wifi_sensitivity.value
        )
        step = self.profile.quantization.value
        return min(
            self.profile.saturation.value, max(floor, float(np.rint(value_dbm / step) * step))
        )
