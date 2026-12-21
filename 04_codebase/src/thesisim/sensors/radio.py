"""Wi-Fi scan and BLE advertisement scanners over the M3 radio links (E0).

Scanners sample the existing propagation, shadowing, fading, temporal, body-loss
and detection models at packet times on the planned pedestrian trajectory. They
add only timing: Wi-Fi channel dwell and optional scan throttling, and BLE
advertising events, scanner duty cycle, packet loss and a report-rate cap.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from importlib.resources import files
from typing import Any, Literal, Self

import numpy as np
import yaml
from pydantic import Field, model_validator

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.measurements import RadioIdentity, RadioObservation
from thesisim.core.provenance import PhysicalParameter
from thesisim.core.rng import RandomStreams
from thesisim.rf.config import PropagationConfig, Transmitter, default_propagation
from thesisim.rf.placement import RadioLayout, default_layout, place_transmitters
from thesisim.rf.propagation import NativePropagation, make_propagation
from thesisim.rf.stochastic import (
    ReceiverProfile,
    RFNoiseConfig,
    RadioLink,
    ShadowGrid,
    default_noise,
)
from thesisim.sensors.clock import SensorClock, acquisition_schedule
from thesisim.sensors.faults import FaultLink, FaultRule
from thesisim.truth.trajectory import TrajectorySample
from thesisim.world.composition import World
from thesisim.world.materials import quantity

BLE_FREQUENCY_MHZ = {37: 2402.0, 38: 2426.0, 39: 2480.0}
RECEIVER_ID = "phone"


def channel_frequency_mhz(technology: str, channel: int) -> float:
    """Centre frequency for BLE advertising or Wi-Fi 2.4/5 GHz channel numbers."""
    if technology == "ble":
        if channel not in BLE_FREQUENCY_MHZ:
            raise ConfigError("BLE advertising channel must be 37, 38 or 39")
        return BLE_FREQUENCY_MHZ[channel]
    if 1 <= channel <= 13:
        return 2407.0 + 5 * channel
    if channel == 14:
        return 2484.0
    if 32 <= channel <= 177:
        return 5000.0 + 5 * channel
    raise ConfigError("Wi-Fi channel outside 2.4 GHz (1-14) and 5 GHz (32-177) numbering")


class WifiScannerConfig(ConfigModel):
    """Periodic scans that dwell on each listed channel in order, then report once."""

    clock: SensorClock
    channels: tuple[int, ...] = Field(min_length=1)
    channel_dwell: PhysicalParameter
    throttle: Literal["none", "android_throttle"] = "none"
    throttle_scans: int = Field(ge=1)
    throttle_window: PhysicalParameter

    @model_validator(mode="after")
    def valid_scan(self) -> Self:
        """Scans must not overlap; channels must be unique valid Wi-Fi numbers."""
        if self.clock.id != "wifi":
            raise ValueError("Wi-Fi scanner clock ID must be wifi")
        if len(set(self.channels)) != len(self.channels):
            raise ValueError("Wi-Fi scan channels must be unique")
        for channel in self.channels:
            try:
                channel_frequency_mhz("wifi", channel)
            except ConfigError as exc:
                raise ValueError(str(exc)) from exc
        dwell = quantity(self.channel_dwell, "s", positive=True)
        quantity(self.throttle_window, "s", positive=True)
        if len(self.channels) * dwell >= 1 / self.clock.rate.value:
            raise ValueError("Wi-Fi scan duration must be shorter than the scan period")
        return self


class BleScannerConfig(ConfigModel):
    """Advertisement-driven scanner: channel-cycling duty cycle and report-rate cap."""

    enabled: bool = True
    scan_window: PhysicalParameter
    scan_interval: PhysicalParameter
    scan_offset: PhysicalParameter
    latency: PhysicalParameter
    timestamp_jitter: PhysicalParameter
    packet_loss_probability: PhysicalParameter
    advertising_delay_max: PhysicalParameter
    channel_spacing: PhysicalParameter
    report_min_interval: PhysicalParameter

    @model_validator(mode="after")
    def valid_scanner(self) -> Self:
        """Explicit seconds/probability units and a window inside each interval."""
        window = quantity(self.scan_window, "s", positive=True)
        if window > quantity(self.scan_interval, "s", positive=True):
            raise ValueError("BLE scan window cannot exceed the scan interval")
        for name in (
            "scan_offset",
            "latency",
            "timestamp_jitter",
            "advertising_delay_max",
            "channel_spacing",
            "report_min_interval",
        ):
            quantity(getattr(self, name), "s")
        if quantity(self.packet_loss_probability, "1") > 1:
            raise ValueError("BLE packet loss probability must be in [0, 1]")
        return self


class RadioSensorConfig(ConfigModel):
    """Saved radio layout/propagation/noise/receiver plus both scanner settings."""

    radios: RadioLayout
    propagation: PropagationConfig
    rf_noise: RFNoiseConfig
    receiver: ReceiverProfile
    wifi: WifiScannerConfig
    ble: BleScannerConfig
    receiver_white_sigma: PhysicalParameter | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def valid_readout_noise(self) -> Self:
        """Optional separable RSS readout error in dB; native propagation is unchanged."""
        if self.receiver_white_sigma is not None:
            quantity(self.receiver_white_sigma, "dB")
        return self


def default_radio_readout_noise() -> PhysicalParameter:
    """Declared E0 white readout sigma, selected explicitly rather than enabled by default."""
    raw = yaml.safe_load(
        files("thesisim.presets").joinpath("derived_output.yaml").read_text("utf-8")
    )
    return PhysicalParameter.model_validate_json(json.dumps(raw["radio_receiver_white_sigma"]))


def default_radio_sensors() -> RadioSensorConfig:
    """Compose shipped RF presets with declared scanner timing; nothing is calibrated."""
    raw = yaml.safe_load(
        files("thesisim.presets").joinpath("radio_sensors.yaml").read_text("utf-8")
    )
    noise, receiver = default_noise()
    raw.update(
        radios=default_layout().model_dump(mode="json"),
        propagation=default_propagation().model_dump(mode="json"),
        rf_noise=noise.model_dump(mode="json"),
        receiver=receiver.model_dump(mode="json"),
    )
    return RadioSensorConfig.model_validate_json(json.dumps(raw))


@dataclass(frozen=True, slots=True)
class _Attempt:
    """One packet the receiver could hear: Wi-Fi beacon in a dwell or BLE PDU."""

    tx: Transmitter
    channel: int
    time_s: float
    scan_index: int


class RadioScanners:
    """Resolve transmitters once, then synthesize Wi-Fi and BLE reports for a plan.

    Every link, loss, phase and fault stream is named by transmitter, so adding,
    removing or reordering other transmitters or sensors leaves existing draws
    unchanged. Links are sampled for dropped and throttled scans too, then
    discarded, so clock loss does not shift later values.
    """

    def __init__(
        self,
        world: World,
        config: RadioSensorConfig,
        rules: tuple[FaultRule, ...],
        streams: RandomStreams,
    ) -> None:
        self.world, self.config, self.streams = world, config, streams
        self.model = make_propagation(config.propagation)
        self.native = NativePropagation(
            PropagationConfig(**(config.propagation.model_dump() | {"model": "multi_wall"}))
        )
        self.transmitters = tuple(
            sorted(place_transmitters(world, config.radios, self.model), key=lambda t: t.id)
        )
        ids: dict[str, set[str]] = {"wifi": set(), "ble": set()}
        for tx in self.transmitters:
            ids[tx.technology].add(tx.id)
        for rule in rules:
            if rule.sensor_id not in ("wifi", "ble"):
                continue
            if rule.mode == "degrade" and (
                config.receiver_white_sigma is None or config.receiver_white_sigma.value == 0
            ):
                raise ConfigError("Radio degrade requires nonzero separable receiver readout noise")
            if rule.channel_id is not None and rule.channel_id not in ids[rule.sensor_id]:
                raise ConfigError("Radio fault channel must name a transmitter of that technology")
            if rule.vector and (len(rule.vector) != 1 or rule.vector[0].unit != "dB"):
                raise ConfigError("Radio bias/outlier faults need one dB component")
        noise = config.rf_noise
        bounds = world.free_space().bounds
        self.links: dict[tuple[str, int], RadioLink] = {}
        self.faults: dict[str, FaultLink] = {}
        self.readout = {
            tx.id: streams.generator(f"radio/receiver_readout/{tx.id}") for tx in self.transmitters
        }
        for tx in self.transmitters:
            shadow: list[ShadowGrid | None] = [
                ShadowGrid(
                    bounds,
                    noise.shadow_grid_spacing.value,
                    length,
                    streams.generator(f"radio/shadow/{tx.id}/{environment}"),
                )
                if noise.shadowing_enabled
                else None
                for environment, length in (
                    ("indoor", noise.indoor_correlation_length.value),
                    ("outdoor", noise.outdoor_correlation_length.value),
                )
            ]
            for channel in tx.channels:
                self.links[tx.id, channel] = RadioLink(
                    tx, RECEIVER_ID, channel, noise, config.receiver, streams, *shadow
                )
            # Fault vectors are relative dB offsets on a dBm reading.
            self.faults[tx.id] = FaultLink(tx.technology, tx.id, 1, "dB", rules, streams)

    def _readout_noise(self, transmitter_id: str) -> tuple[float]:
        sigma = self.config.receiver_white_sigma
        return (
            (0.0,)
            if sigma is None
            else (float(self.readout[transmitter_id].normal()) * sigma.value,)
        )

    def identity(self, tx: Transmitter, channel: int) -> RadioIdentity:
        """Observable identity only: no position, building or reference RSS."""
        return RadioIdentity(
            technology=tx.technology,
            transmitter_id=tx.id,
            channel=channel,
            frequency_mhz=channel_frequency_mhz(tx.technology, channel),
            bssid=tx.bssid,
            ssid=tx.ssid,
            uuid=tx.uuid,
            major=tx.major,
            minor=tx.minor,
            tx_power_dbm=tx.transmit_power.value if tx.technology == "ble" else None,
        )

    def _environment(
        self, tx: Transmitter, times: list[float], state: Callable[[float], TrajectorySample]
    ) -> tuple[list[TrajectorySample], Any, list[bool]]:
        states = [state(t) for t in times]
        if not states:
            return [], np.empty(0), []
        points = np.array([s.device.body.position_enu_m for s in states])
        means = self.model.mean_rss_dbm(tx, points, self.world, tx.band)
        los = [
            not self.native.obstructions(
                tx, (float(p[0]), float(p[1]), float(p[2])), self.world, tx.band
            )
            for p in points
        ]
        return states, means, los

    def _sample(
        self, attempt: _Attempt, state: TrajectorySample, mean: float, los: bool
    ) -> tuple[float | None, float]:
        device = state.device
        report = self.links[attempt.tx.id, attempt.channel].sample(
            attempt.time_s,
            float(mean),
            device.body.position_enu_m,
            device.body.heading_rad,
            device.carrying_mode,
            los=los,
            indoor=state.building_id is not None,
        )
        return report.device_dbm, report.detection_probability

    def wifi(
        self,
        duration_s: float,
        state: Callable[[float], TrajectorySample],
        max_attempts: int,
    ) -> tuple[list[RadioObservation], list[dict[str, Any]]]:
        """Scan results reported at scan end plus latency; one row per heard AP."""
        c = self.config.wifi
        aps = [t for t in self.transmitters if t.technology == "wifi"]
        if not c.clock.enabled or not aps:
            return [], []
        dwell = c.channel_dwell.value
        phases = {
            tx.id: float(
                self.streams.generator(f"radio/wifi/{tx.id}/phase").uniform(0, tx.interval.value)
            )
            for tx in aps
        }
        attempts_by_ap: dict[str, list[_Attempt]] = {tx.id: [] for tx in aps}
        scans = list(
            acquisition_schedule((c.clock,), duration_s, self.streams, max_attempts=max_attempts)
        )
        beacons = 0
        for event in scans:
            start = event.acquisition_time_s
            for tx in aps:
                channel = tx.channels[0]
                if channel not in c.channels:
                    continue
                t0 = start + c.channels.index(channel) * dwell
                interval = tx.interval.value
                n = max(0, math.ceil((t0 - phases[tx.id]) / interval))
                while (t := phases[tx.id] + n * interval) < t0 + dwell and t <= duration_s:
                    attempts_by_ap[tx.id].append(_Attempt(tx, channel, t, event.index))
                    beacons += 1
                    n += 1
            if beacons > max_attempts:
                raise ConfigError("Wi-Fi beacon attempts exceed max_attempts")
        accepted: list[float] = []
        status: dict[int, str] = {}
        for event in scans:
            start = event.acquisition_time_s
            recent = [s for s in accepted if s > start - c.throttle_window.value]
            if event.dropped:
                status[event.index] = "dropped"
            elif c.throttle == "android_throttle" and len(recent) >= c.throttle_scans:
                status[event.index] = "throttled"
            else:
                status[event.index] = "scanned"
                accepted.append(start)
        by_index = {event.index: event for event in scans}
        observations: list[RadioObservation] = []
        audit: list[dict[str, Any]] = []
        for tx in aps:
            attempts = attempts_by_ap[tx.id]
            states, means, los = self._environment(tx, [a.time_s for a in attempts], state)
            rows: list[dict[str, Any]] = []
            heard: dict[int, tuple[float, int]] = {}
            per_scan: dict[int, list[int]] = {}
            for k, attempt in enumerate(attempts):
                value, probability = self._sample(attempt, states[k], means[k], los[k])
                if value is not None and status[attempt.scan_index] == "scanned":
                    heard[attempt.scan_index] = (value, k)  # The last heard beacon wins.
                row = self._audit_row("wifi", attempt, states[k], means[k], los[k], probability)
                row.update(detected=value is not None, scan_status=status[attempt.scan_index])
                rows.append(row)
                per_scan.setdefault(attempt.scan_index, []).append(k)
            for index, members in per_scan.items():
                event, hit = by_index[index], heard.get(index)
                fault = self.faults[tx.id].sample(
                    attempts[members[0]].time_s,
                    (hit[0] if hit else 0.0,),
                    self._readout_noise(tx.id),
                    zones=frozenset(states[members[0]].zone_ids),
                    available=hit is not None,
                )
                for k in members:
                    rows[k]["active_fault_ids"] = list(fault.active_rule_ids)
                    if self.config.receiver_white_sigma is not None:
                        rows[k]["receiver_noise_sigma_scale"] = fault.sigma_scale
                if hit is None or fault.value is None:
                    continue
                k = hit[1]
                rows[k]["reported"] = True
                end = event.acquisition_time_s + len(c.channels) * dwell
                observations.append(
                    RadioObservation(
                        sensor="wifi",
                        index=index,
                        timestamp_s=attempts[k].time_s
                        + (event.timestamp_s - event.acquisition_time_s),
                        report_time_s=end + c.clock.latency.value,
                        value=(self.links[tx.id, tx.channels[0]].quantize(fault.value[0]),),
                        radio=self.identity(tx, tx.channels[0]),
                    )
                )
            audit.extend(rows)
        observations.sort(key=lambda o: (o.report_time_s, o.index, o.radio.transmitter_id))
        return observations, audit

    def _listening(self, time_s: float, channel: int) -> bool:
        b = self.config.ble
        elapsed = time_s - b.scan_offset.value
        if elapsed < 0:
            return False
        cycle = math.floor(elapsed / b.scan_interval.value)
        phase = elapsed - cycle * b.scan_interval.value
        return phase < b.scan_window.value and channel == (37, 38, 39)[cycle % 3]

    def ble(
        self,
        duration_s: float,
        state: Callable[[float], TrajectorySample],
        max_attempts: int,
    ) -> tuple[list[RadioObservation], list[dict[str, Any]]]:
        """Per-advertisement reception while the scanner listens on that channel."""
        b = self.config.ble
        beacons = [t for t in self.transmitters if t.technology == "ble"]
        if not b.enabled or not beacons:
            return [], []
        delay, spacing = b.advertising_delay_max.value, b.channel_spacing.value
        bound = sum(
            (math.floor(duration_s / tx.interval.value) + 1) * len(tx.channels) for tx in beacons
        )
        if bound > max_attempts:
            raise ConfigError("BLE advertising attempts exceed max_attempts")
        reports: list[tuple[float, str, float, float, Transmitter, int]] = []
        audit: list[dict[str, Any]] = []
        for tx in beacons:
            if tx.interval.value <= delay + spacing * (len(tx.channels) - 1):
                raise ConfigError("BLE advertising interval must exceed one advertising event")
            rng = {
                name: self.streams.generator(f"radio/ble/{tx.id}/{name}")
                for name in ("phase", "delay", "loss", "timestamp")
            }
            attempts: list[_Attempt] = []
            start, event = float(rng["phase"].uniform(0, tx.interval.value)), 0
            while start <= duration_s:
                for offset, channel in enumerate(sorted(tx.channels)):
                    t = start + offset * spacing
                    if t <= duration_s and self._listening(t, channel):
                        attempts.append(_Attempt(tx, channel, t, event))
                start += tx.interval.value + float(rng["delay"].uniform(0, delay))
                event += 1
            states, means, los = self._environment(tx, [a.time_s for a in attempts], state)
            last_report: float | None = None
            for k, attempt in enumerate(attempts):
                value, probability = self._sample(attempt, states[k], means[k], los[k])
                lost = bool(rng["loss"].random() < b.packet_loss_probability.value)
                stamp = attempt.time_s + float(rng["timestamp"].uniform(-1.0, 1.0)) * (
                    b.timestamp_jitter.value
                )
                fault = self.faults[tx.id].sample(
                    attempt.time_s,
                    (value if value is not None else 0.0,),
                    self._readout_noise(tx.id),
                    zones=frozenset(states[k].zone_ids),
                    available=value is not None and not lost,
                )
                limited = (
                    fault.value is not None
                    and last_report is not None
                    and attempt.time_s - last_report < b.report_min_interval.value
                )
                row = self._audit_row("ble", attempt, states[k], means[k], los[k], probability)
                if self.config.receiver_white_sigma is not None:
                    row["receiver_noise_sigma_scale"] = fault.sigma_scale
                row.update(
                    detected=value is not None,
                    packet_lost=lost,
                    rate_limited=limited,
                    active_fault_ids=list(fault.active_rule_ids),
                )
                audit.append(row)
                if fault.value is None or limited:
                    continue
                last_report = attempt.time_s
                row["reported"] = True
                rssi = self.links[tx.id, attempt.channel].quantize(fault.value[0])
                reports.append(
                    (attempt.time_s + b.latency.value, tx.id, stamp, rssi, tx, attempt.channel)
                )
        reports.sort(key=lambda r: (r[0], r[1]))
        observations = [
            RadioObservation(
                sensor="ble",
                index=i,
                timestamp_s=stamp,
                report_time_s=report_time,
                value=(rssi,),
                radio=self.identity(tx, channel),
            )
            for i, (report_time, _, stamp, rssi, tx, channel) in enumerate(reports)
        ]
        return observations, audit

    def _audit_row(
        self,
        sensor: str,
        attempt: _Attempt,
        state: TrajectorySample,
        mean: float,
        los: bool,
        probability: float,
    ) -> dict[str, Any]:
        row = dict(
            sensor=sensor,
            scan_index=attempt.scan_index,
            transmitter_id=attempt.tx.id,
            channel=attempt.channel,
            acquisition_time_s=attempt.time_s,
            mean_rss_dbm=float(mean),
            los=bool(los),
            indoor=state.building_id is not None,
            zone_ids=list(state.zone_ids),
            detection_probability=float(probability),
            detected=False,
            packet_lost=False,
            rate_limited=False,
            scan_status=None,
            active_fault_ids=[],
            reported=False,
        )
        if self.config.receiver_white_sigma is not None:
            row["receiver_white_sigma_db"] = self.config.receiver_white_sigma.value
            row["receiver_noise_sigma_scale"] = 1.0
        return row
