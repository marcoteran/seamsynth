"""Sensor synthesizers (simulation_architecture.md section 2.3).

Channels: GNSS (x,y [m]); BLE/Wi-Fi RSS [dBm] -> 2D pseudo-position (x,y [m])
per the Day 3 contract (no RSS-derived heading channel); IMU (theta_dot
[rad/s], v [m/s]); odometer (v [m/s], phi [rad]).

RSS convention fixed on Day 3 (decreasing with distance):

    RSS(d) = RSS(d0) - 10 n log10(d/d0) + shadowing,  n > 0

Out-of-coverage / below-sensitivity beacons produce NO measurement (mask 0);
-200-style sentinels never enter the estimator path (RES-006/007 discipline).
All noise magnitudes are declared config assumptions ([SOURCE REVIEW]: legacy
sigma values absent from corpus); the defaults here are placeholders for
smoke-testing only, not legacy values.

Day 7 status: working implementation (E0 code artifact). The magnetometer (D5)
and UWB (D6) synthesizers are implemented behind their config gates: they
produce measurements only when the scenario config declares a ``magnetometer``
/ ``uwb`` noise-profile block, so ungated scenarios are byte-identical to the
Day 6 behavior. UWB anchors are known map constants (ARCH-001 section 3.1);
UWB ranges are consumed by the factor-graph backend only (nonlinear h).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..utils.random import derive_child_seed

CHANNELS: tuple[str, ...] = ("gnss", "rss", "imu", "odometer")
GATED_CHANNELS: tuple[str, ...] = ("magnetometer", "uwb")  # D5 / D6 advisor gates


@dataclass
class MeasurementStep:
    """One synthesized measurement step.

    values: channel name -> measurement tuple (units per channel, above).
    available: channel name -> bool availability (the b_k mask entries);
    an unavailable channel has no entry in ``values``.
    meta: receiver-observable side information (reported GNSS sigma proxy,
    visible-beacon powers) used by the transition detector — never a
    ground-truth segment label (CON-004 oracle discipline).
    """

    time_s: float
    values: dict[str, tuple[float, ...]]
    available: dict[str, bool]
    meta: dict[str, float | int | tuple[float, ...]] = field(default_factory=dict)


def rss_log_distance_dbm(
    distance_m: float, rss_at_d0_dbm: float, d0_m: float, path_loss_exponent: float
) -> float:
    """Decreasing-with-distance log-distance RSS (Day 3 sign contract)."""
    if path_loss_exponent <= 0:
        raise ValueError("path_loss_exponent must be > 0 (Day 3 RSS convention)")
    d = max(float(distance_m), d0_m)
    return rss_at_d0_dbm - 10.0 * path_loss_exponent * math.log10(d / d0_m)


def invert_rss_to_distance_m(
    rss_dbm: float, rss_at_d0_dbm: float, d0_m: float, path_loss_exponent: float
) -> float:
    """Invert the log-distance model to a distance estimate."""
    return d0_m * 10.0 ** ((rss_at_d0_dbm - rss_dbm) / (10.0 * path_loss_exponent))


def multilaterate(
    beacon_positions: np.ndarray, distances_m: np.ndarray, max_iterations: int = 10
) -> np.ndarray:
    """Gauss-Newton 2D multilateration from range estimates (RSS front end).

    Initial guess = visible-beacon centroid; returns the least-squares
    position. Requires >= 3 beacons (caller enforces the mask otherwise).
    """
    position = beacon_positions.mean(axis=0)
    for _ in range(max_iterations):
        deltas = position - beacon_positions
        ranges = np.linalg.norm(deltas, axis=1)
        ranges = np.where(ranges < 1e-6, 1e-6, ranges)
        residuals = ranges - distances_m
        J = deltas / ranges[:, None]
        step, *_ = np.linalg.lstsq(J, -residuals, rcond=None)
        position = position + step
        if float(np.linalg.norm(step)) < 1e-8:
            break
    return position


def synthesize_measurements(truth, environment: dict, dropout, seed: int):
    """Synthesize the seeded measurement stream for all enabled channels.

    Inputs: ``truth`` (TrajectoryTruth), ``environment`` (config mapping with
    per-channel noise profiles, GNSS valid segments/quality factors, beacon
    positions), ``dropout`` (ScriptedDropout from missingness.script_masks),
    master ``seed`` (per-channel child streams). Output: list[MeasurementStep].

    Environment-driven availability uses the simulator's scene knowledge
    (GNSS invalid indoors, RSS coverage decays outdoors); runtime estimators
    and detectors only ever see the resulting measurements and masks.
    """
    gnss_cfg = environment.get("gnss", {})
    rss_cfg = environment.get("rss", {})
    imu_cfg = environment.get("imu", {})
    odo_cfg = environment.get("odometer", {})
    mag_cfg = environment.get("magnetometer")  # D5 gate: block present -> enabled
    uwb_cfg = environment.get("uwb")  # D6 gate: block present -> enabled
    beacons = np.asarray(environment.get("beacons", []), dtype=float)

    rng_names = CHANNELS + tuple(
        name for name, cfg in (("magnetometer", mag_cfg), ("uwb", uwb_cfg)) if cfg
    )
    rngs = {
        name: np.random.default_rng(derive_child_seed(seed, f"{name}-noise")) for name in rng_names
    }
    gnss_valid_segments = set(gnss_cfg.get("valid_segments", ("outdoor",)))
    gnss_validity_model = gnss_cfg.get("validity_model")
    gnss_validity_trace = (
        _stochastic_gnss_validity(truth.segments, gnss_validity_model, seed)
        if isinstance(gnss_validity_model, dict)
        else None
    )
    gnss_sigma = float(gnss_cfg.get("sigma_m", 2.0))
    gnss_segment_factor = {
        str(k): float(v) for k, v in gnss_cfg.get("segment_sigma_factor", {}).items()
    }
    rss0 = float(rss_cfg.get("rss_at_d0_dbm", -41.5))  # corpus-backed constant (EQ-004, E1)
    d0 = float(rss_cfg.get("d0_m", 1.0))
    ple = float(rss_cfg.get("path_loss_exponent", 2.0))  # corpus-backed (EQ-004, E1)
    shadowing_sigma = float(rss_cfg.get("shadowing_sigma_db", 2.0))
    sensitivity = float(rss_cfg.get("sensitivity_dbm", -95.0))
    rss_pos_sigma = float(rss_cfg.get("position_sigma_m", 3.0))
    min_beacons = int(rss_cfg.get("min_beacons", 3))
    imu_sigmas = (
        float(imu_cfg.get("theta_dot_sigma", 0.02)),
        float(imu_cfg.get("v_sigma", 0.1)),
    )
    odo_sigmas = (
        float(odo_cfg.get("v_sigma", 0.1)),
        float(odo_cfg.get("phi_sigma", 0.01)),
    )

    steps: list[MeasurementStep] = []
    for k, (state, segment) in enumerate(zip(truth.states, truth.segments)):
        time_s = k * truth.sampling_time_s
        x, y, _, theta_dot, v, phi = state
        script_mask = dropout.masks[k] if dropout is not None else {}
        degrade = dropout.degrade_factors[k] if dropout is not None else {}
        values: dict[str, tuple[float, ...]] = {}
        available: dict[str, bool] = {}
        meta: dict = {}

        # GNSS: environment availability from the scene, then script.
        env_gnss = (
            gnss_validity_trace[k]
            if gnss_validity_trace is not None
            else segment in gnss_valid_segments
        )
        gnss_ok = env_gnss and script_mask.get("gnss", True)
        gnss_noise = rngs["gnss"].standard_normal(size=2)
        available["gnss"] = gnss_ok
        if gnss_ok:
            sigma = gnss_sigma * gnss_segment_factor.get(segment, 1.0)
            sigma *= degrade.get("gnss", 1.0)
            values["gnss"] = (
                x + float(gnss_noise[0]) * sigma,
                y + float(gnss_noise[1]) * sigma,
            )
            meta["gnss_sigma_m"] = sigma  # receiver quality proxy (detector input)

        # RSS front end: per-beacon powers, sensitivity gating, multilateration.
        visible_positions: list[np.ndarray] = []
        visible_powers: list[float] = []
        rss_scripted_ok = script_mask.get("rss", True)
        rss_degrade_factor = degrade.get("rss", 1.0)
        if beacons.size:
            for beacon in beacons:
                d = math.hypot(x - beacon[0], y - beacon[1])
                power = rss_log_distance_dbm(d, rss0, d0, ple)
                shadowing_z = float(rngs["rss"].standard_normal())
                power += shadowing_z * shadowing_sigma * rss_degrade_factor
                if rss_scripted_ok and power >= sensitivity:
                    visible_positions.append(beacon)
                    visible_powers.append(power)
        meta["rss_beacon_count"] = len(visible_powers)
        if visible_powers:
            meta["rss_mean_power_dbm"] = float(np.mean(visible_powers))
        rss_ok = len(visible_powers) >= min_beacons
        available["rss"] = rss_ok
        if rss_ok:
            distances = np.array(
                [invert_rss_to_distance_m(p, rss0, d0, ple) for p in visible_powers]
            )
            position = multilaterate(np.asarray(visible_positions), distances)
            values["rss"] = (float(position[0]), float(position[1]))
            meta["rss_position_sigma_m"] = rss_pos_sigma * degrade.get("rss", 1.0)

        # Proprioceptive channels: always environment-available.
        imu_ok = script_mask.get("imu", True)
        imu_noise = rngs["imu"].standard_normal(size=2)
        available["imu"] = imu_ok
        if imu_ok:
            factor = degrade.get("imu", 1.0)
            values["imu"] = (
                theta_dot + float(imu_noise[0]) * imu_sigmas[0] * factor,
                v + float(imu_noise[1]) * imu_sigmas[1] * factor,
            )
        odo_ok = script_mask.get("odometer", True)
        odo_noise = rngs["odometer"].standard_normal(size=2)
        available["odometer"] = odo_ok
        if odo_ok:
            factor = degrade.get("odometer", 1.0)
            values["odometer"] = (
                v + float(odo_noise[0]) * odo_sigmas[0] * factor,
                phi + float(odo_noise[1]) * odo_sigmas[1] * factor,
            )

        # Magnetometer heading (D5 gate): theta + noise, wrapped to (-pi, pi].
        if mag_cfg:
            theta = state[2]
            mag_ok = script_mask.get("magnetometer", True)
            mag_noise = float(rngs["magnetometer"].standard_normal())
            available["magnetometer"] = mag_ok
            if mag_ok:
                sigma = float(mag_cfg.get("theta_sigma", 0.1))
                sigma *= degrade.get("magnetometer", 1.0)
                raw = theta + mag_noise * sigma
                values["magnetometer"] = (float((raw + math.pi) % (2.0 * math.pi) - math.pi),)

        # UWB anchor ranges (D6 gate): per-anchor Euclidean range + noise;
        # out-of-range anchors produce NO measurement (mask discipline).
        if uwb_cfg:
            anchors = np.asarray(uwb_cfg.get("anchors", []), dtype=float)
            max_range = float(uwb_cfg.get("max_range_m", 30.0))
            range_sigma = float(uwb_cfg.get("range_sigma_m", 0.3))
            range_sigma *= degrade.get("uwb", 1.0)
            uwb_scripted_ok = script_mask.get("uwb", True)
            ranges: list[float] = []
            anchor_indices: list[int] = []
            if anchors.size:
                for idx, anchor in enumerate(anchors):
                    range_noise = float(rngs["uwb"].standard_normal()) * range_sigma
                    d = math.hypot(x - anchor[0], y - anchor[1])
                    if uwb_scripted_ok and d <= max_range:
                        ranges.append(d + range_noise)
                        anchor_indices.append(idx)
            uwb_ok = len(ranges) > 0
            available["uwb"] = uwb_ok
            if uwb_ok:
                values["uwb"] = tuple(ranges)
                meta["uwb_anchor_indices"] = tuple(anchor_indices)

        steps.append(MeasurementStep(time_s=time_s, values=values, available=available, meta=meta))
    return steps


def _policy_segment_name(segment: str) -> str:
    """Map scoring-only generator labels to the three configured classes."""
    label = str(segment)
    if label.startswith("indoor"):
        return "indoor"
    if label.startswith("transition"):
        return "transition"
    if label.startswith("outdoor"):
        return "outdoor"
    return label


def _stochastic_gnss_validity(segments: list[str], config: dict, seed: int) -> list[bool]:
    """Generate a config-gated causal GNSS acquisition/loss trace.

    The generator may use the simulated scene label; detector and estimator
    inference receive only the resulting receiver-side fix/mask.  Named child
    randomness keeps all legacy channel streams byte-identical when this block
    is absent.
    """
    probabilities = {
        str(key): float(value)
        for key, value in dict(config.get("probability_by_segment", {})).items()
    }
    required = {"indoor", "transition", "outdoor"}
    if set(probabilities) != required:
        raise ValueError(
            "gnss validity_model.probability_by_segment must define exactly "
            "indoor, transition, outdoor"
        )
    if any(not 0.0 < value < 1.0 for value in probabilities.values()):
        raise ValueError("GNSS per-segment validity probabilities must lie in (0, 1)")
    acquisition_dwell = int(config.get("acquisition_dwell_steps", 1))
    loss_dwell = int(config.get("loss_dwell_steps", 1))
    if acquisition_dwell <= 0 or loss_dwell <= 0:
        raise ValueError("GNSS acquisition/loss dwell must be positive")

    rng = np.random.default_rng(derive_child_seed(seed, "gnss-validity"))
    current = bool(config.get("initial_valid", False))
    pending: bool | None = None
    pending_count = 0
    trace: list[bool] = []
    for raw_segment in segments:
        segment = _policy_segment_name(raw_segment)
        if segment not in probabilities:
            raise ValueError(f"GNSS validity model has no probability for {segment!r}")
        desired = bool(rng.random() < probabilities[segment])
        if desired == current:
            pending = None
            pending_count = 0
        elif pending == desired:
            pending_count += 1
        else:
            pending = desired
            pending_count = 1
        threshold = acquisition_dwell if desired else loss_dwell
        if desired != current and pending_count >= threshold:
            current = desired
            pending = None
            pending_count = 0
        trace.append(current)
    return trace
