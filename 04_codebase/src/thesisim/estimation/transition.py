"""Transition detectors over {indoor, transition, outdoor} (REQ-EST-043..047, ADR-054).

Features are measured only, on epochs ``k / rate`` with reports received in
``(t - window, t]``: GNSS validity, reported sigma, satellites in use and C/N0 of the
latest GNSS report; distinct BLE and Wi-Fi transmitters and their mean RSSI; the spread of
the magnetometer magnitude; the latest ambient-light context report, if that optional
sensor is enabled; and the latest GNSS NIS of a **pinned reference PDR-EKF** that runs
with ``always_all`` (never an estimator being configured, so there is no
estimator-detector feedback loop). Truth segment labels never enter a detector.

- ``thesis_hmm`` and ``thesis_threshold`` call ``thesisloc`` ``HmmSegmentDetector`` and
  ``ThresholdVotingDetector`` unchanged on ``DetectorFeatures`` built from those
  measurements (beacon count and mean power are BLE). The threshold detector has no
  posterior: its row carries a degenerate one-hot vote flagged ``posterior_kind =
  degenerate_vote``, never a calibrated probability.
- ``extended`` is a distinct naive-Bayes HMM forward filter over all features, with
  declared (uncalibrated) likelihood parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import Field
from thesisloc.simulation.transition_detector import (
    DetectorFeatures,
    HmmSegmentDetector,
    ThresholdVotingDetector,
)

from thesisim.core.config import ConfigModel
from thesisim.estimation.events import EstimationInputs, GnssEvent
from thesisim.estimation.interface import canonical_json
from thesisim.estimation.policies import DetectorSeries

STATES = ("indoor", "transition", "outdoor")
Triple = tuple[float, float, float]


class ExtendedLikelihoods(ConfigModel):
    """Declared per-state likelihood parameters (indoor, transition, outdoor); uncalibrated.

    Radio counts are not assumed indoor-only: in the default world both buildings face a
    narrow street, so beacons and access points are also received outdoors (ADR-054).
    """

    gnss_valid_probability: Triple = (0.05, 0.5, 0.95)
    satellites_mean: Triple = (4.0, 7.0, 10.0)
    satellites_sigma: float = Field(default=3.0, gt=0)
    cn0_mean_dbhz: Triple = (25.0, 32.0, 40.0)
    cn0_sigma_db: float = Field(default=6.0, gt=0)
    ble_rate: Triple = (6.0, 6.0, 5.0)
    wifi_rate: Triple = (5.0, 5.0, 4.0)
    ble_power_mean_dbm: Triple = (-72.0, -77.0, -84.0)
    power_sigma_db: float = Field(default=10.0, gt=0)
    log10_field_std_mean: Triple = (0.3, 0.0, -0.5)
    log10_field_std_sigma: float = Field(default=0.5, gt=0)
    log10_light_mean: Triple = (2.5, 3.0, 4.0)
    log10_light_sigma: float = Field(default=0.7, gt=0)
    high_nis_probability: Triple = (0.5, 0.6, 0.4)
    high_nis_threshold: float = Field(default=9.21, gt=0)


class DetectorConfig(ConfigModel):
    """One detector: kind, name, feature epochs and its parameters."""

    kind: Literal["thesis_hmm", "thesis_threshold", "extended"]
    name: str = Field(min_length=1)
    rate_hz: float = Field(default=1.0, gt=0, le=20)
    window_s: float = Field(default=2.0, gt=0, le=30)
    native: dict[str, Any] = Field(default_factory=dict)
    transition_matrix: tuple[Triple, Triple, Triple] = (
        (0.95, 0.05, 0.0),
        (0.025, 0.95, 0.025),
        (0.0, 0.05, 0.95),
    )
    initial: Triple = (1 / 3, 1 / 3, 1 / 3)
    likelihoods: ExtendedLikelihoods = Field(default_factory=ExtendedLikelihoods)


@dataclass(frozen=True, slots=True)
class Features:
    """Measured detector features at one epoch."""

    time_s: float
    gnss_valid: bool
    gnss_sigma_m: float | None
    satellites_in_use: int
    cn0_dbhz: float | None
    ble_count: int
    ble_mean_dbm: float | None
    wifi_count: int
    wifi_mean_dbm: float | None
    field_std_ut: float | None
    light_lux: float | None
    reference_nis: float | None

    def as_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def extract_features(
    inputs: EstimationInputs,
    rate_hz: float,
    window_s: float,
    reference_nis: list[tuple[float, float]],
) -> list[Features]:
    """Feature epochs from the verified inputs and the pinned reference NIS series."""
    gnss = [e for e in inputs.events if isinstance(e, GnssEvent)]
    gnss_t = np.asarray([e.time_s for e in gnss])
    radio = inputs.sensor_log.radio
    nis_t = np.asarray([t for t, _ in reference_nis])
    light = [(t, v) for t, ch, v in inputs.context if ch == "ambient_light"]
    light_t = np.asarray([t for t, _ in light])
    out: list[Features] = []
    count = int(math.floor(inputs.last_report_s * rate_hz + 1e-9))
    for k in range(1, count + 1):
        t = k / rate_hz
        start = t - window_s
        i = int(np.searchsorted(gnss_t, t, side="right")) - 1
        g = gnss[i] if i >= 0 and gnss_t[i] > start else None
        lo = int(np.searchsorted(radio.report_time_s, start, side="right"))
        hi = int(np.searchsorted(radio.report_time_s, t, side="right"))
        tech, ids, rssi = (
            radio.technology[lo:hi],
            radio.transmitter_id[lo:hi],
            radio.rssi_dbm[lo:hi],
        )

        def summary(name: str) -> tuple[int, float | None]:
            sel = tech == name
            if not sel.any():
                return 0, None
            return len(set(ids[sel].tolist())), float(rssi[sel].mean())

        ble_n, ble_mean = summary("ble")
        wifi_n, wifi_mean = summary("wifi")
        m = inputs.magnetometer.cut(start, t)
        field_std = float(np.linalg.norm(m, axis=1).std()) if len(m) >= 2 else None
        j = int(np.searchsorted(light_t, t, side="right")) - 1
        lux = light[j][1] if j >= 0 and light_t[j] > start else None
        n = int(np.searchsorted(nis_t, t, side="right")) - 1
        nis = reference_nis[n][1] if n >= 0 and nis_t[n] > start else None
        out.append(
            Features(
                time_s=t,
                gnss_valid=bool(g is not None and g.valid),
                gnss_sigma_m=g.sigma_m if g is not None and g.valid else None,
                satellites_in_use=g.satellites_in_use if g is not None else 0,
                cn0_dbhz=g.cn0_dbhz if g is not None and g.valid else None,
                ble_count=ble_n,
                ble_mean_dbm=ble_mean,
                wifi_count=wifi_n,
                wifi_mean_dbm=wifi_mean,
                field_std_ut=field_std,
                light_lux=lux,
                reference_nis=nis,
            )
        )
    return out


def _gauss(x: float, mean: float, sigma: float) -> float:
    d = (x - mean) / sigma
    return math.exp(-0.5 * d * d)


def _poisson(k: int, rate: float) -> float:
    rate = max(rate, 1e-6)
    k = min(k, 60)
    return math.exp(-rate) * rate**k / math.factorial(k)


class ExtendedDetector:
    """Naive-Bayes HMM forward filter over all measured features."""

    def __init__(self, config: DetectorConfig) -> None:
        self.pi = np.asarray(config.transition_matrix, dtype=float)
        if not np.allclose(self.pi.sum(axis=1), 1.0):
            raise ValueError("transition_matrix rows must sum to one")
        self.belief = np.asarray(config.initial, dtype=float)
        self.p = config.likelihoods

    def step(self, f: Features) -> tuple[str, Triple]:
        p = self.p
        like = np.ones(3)
        for j in range(3):
            v = p.gnss_valid_probability[j]
            like[j] *= max(v if f.gnss_valid else 1 - v, 1e-12)
            if f.gnss_valid:
                like[j] *= _gauss(f.satellites_in_use, p.satellites_mean[j], p.satellites_sigma)
                if f.cn0_dbhz is not None:
                    like[j] *= _gauss(f.cn0_dbhz, p.cn0_mean_dbhz[j], p.cn0_sigma_db)
            like[j] *= max(_poisson(f.ble_count, p.ble_rate[j]), 1e-300)
            like[j] *= max(_poisson(f.wifi_count, p.wifi_rate[j]), 1e-300)
            if f.ble_mean_dbm is not None:
                like[j] *= _gauss(f.ble_mean_dbm, p.ble_power_mean_dbm[j], p.power_sigma_db)
            if f.field_std_ut is not None and f.field_std_ut > 0:
                like[j] *= _gauss(
                    math.log10(f.field_std_ut), p.log10_field_std_mean[j], p.log10_field_std_sigma
                )
            if f.light_lux is not None and f.light_lux > 0:
                like[j] *= _gauss(
                    math.log10(f.light_lux), p.log10_light_mean[j], p.log10_light_sigma
                )
            if f.reference_nis is not None:
                high = p.high_nis_probability[j]
                like[j] *= high if f.reference_nis > p.high_nis_threshold else 1 - high
        posterior = (self.pi.T @ self.belief) * np.maximum(like, 1e-300)
        self.belief = posterior / posterior.sum()
        b = self.belief
        return STATES[int(np.argmax(b))], (float(b[0]), float(b[1]), float(b[2]))


def run_detector(config: DetectorConfig, features: list[Features]) -> list[dict[str, Any]]:
    """Detector output rows (one per feature epoch)."""
    rows: list[dict[str, Any]] = []
    native: Any = None
    if config.kind == "thesis_hmm":
        native = HmmSegmentDetector(dict(config.native))
    elif config.kind == "thesis_threshold":
        native = ThresholdVotingDetector(dict(config.native))
    extended = ExtendedDetector(config) if config.kind == "extended" else None
    for f in features:
        if extended is not None:
            label, posterior = extended.step(f)
            kind, confidence = "posterior", max(posterior)
        else:
            decision = native.step(
                DetectorFeatures(
                    gnss_valid=f.gnss_valid,
                    gnss_quality=float(f.gnss_sigma_m) if f.gnss_sigma_m is not None else 99.0,
                    rss_beacon_count=f.ble_count,
                    rss_mean_power_dbm=f.ble_mean_dbm if f.ble_mean_dbm is not None else -120.0,
                    innovation_stats={}
                    if f.reference_nis is None
                    else {"reference_ekf_nis": float(f.reference_nis)},
                )
            )
            label, confidence = str(decision.label), float(decision.confidence)
            if decision.probabilities is not None:
                posterior = tuple(float(v) for v in decision.probabilities)  # type: ignore[assignment]
                kind = "posterior"
            else:
                posterior = tuple(1.0 if s == label else 0.0 for s in STATES)  # type: ignore[assignment]
                kind = "degenerate_vote"
        rows.append(
            dict(
                detector=config.name,
                kind=config.kind,
                time_s=f.time_s,
                label=label,
                posterior=list(posterior),
                posterior_kind=kind,
                confidence=confidence,
                features=canonical_json(f.as_dict()),
            )
        )
    return rows


def series(rows: list[dict[str, Any]]) -> DetectorSeries:
    """Causal lookup of one detector's rows for the seamless policies."""
    return DetectorSeries(
        times=[r["time_s"] for r in rows],
        labels=[r["label"] for r in rows],
        posteriors=[
            (r["posterior"][0], r["posterior"][1], r["posterior"][2])
            if r["posterior_kind"] == "posterior"
            else None
            for r in rows
        ],
    )
