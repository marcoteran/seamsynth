"""Transition detector (CON-004; simulation_architecture.md section 6).

The detector replaces the legacy oracle segment switch. It consumes
measurement-derived features ONLY — it never receives ground-truth segment
labels; those exist for scoring exclusively. Detector novelty is not claimed
(CON-004 boundary); both candidate designs are standard:

* ``HmmSegmentDetector`` (primary candidate, E0): discrete Bayesian/HMM
  forward filter over {indoor, transition, outdoor} with per-feature
  likelihoods (Bernoulli GNSS-validity, Poisson beacon-count) and
  dwell/hysteresis encoded in a diagonal-dominant transition matrix.
* ``ThresholdVotingDetector`` (ablation floor, E0): threshold voting with a
  consecutive-step hysteresis counter.

All parameters come from the detector config (EXP-DETECT-04 sensitivity-sweep
surface). Day 6 status: working implementations (E0 code artifacts; detection
quality is unevaluated — EXP-DETECT-04 scope).
"""

from __future__ import annotations

import abc
import math
from dataclasses import dataclass

DETECTOR_STATES: tuple[str, ...] = ("indoor", "transition", "outdoor")


@dataclass
class DetectorFeatures:
    """Measurement-derived features available to a detector at one step.

    gnss_valid: whether a GNSS fix was produced this step.
    gnss_quality: sigma proxy reported by the receiver model (unitless proxy).
    rss_beacon_count: number of visible RSS beacons.
    rss_mean_power_dbm: mean received power over visible beacons [dBm].
    innovation_stats: per-channel innovation statistics from the FIXED
        reference estimator (baseline EKF pinned in the detector config —
        never the estimator being configured; EXP-DETECT-04 decoupling rule).

    Deliberately contains no ground-truth segment label field.
    """

    gnss_valid: bool
    gnss_quality: float
    rss_beacon_count: int
    rss_mean_power_dbm: float
    innovation_stats: dict[str, float]


def features_from_step(step, nis: float | None = None) -> DetectorFeatures:
    """Build detector features from one MeasurementStep (receiver-side data).

    Uses only measurement-side fields (values/meta). ``nis`` optionally
    carries the pinned reference-EKF innovation statistic for this step
    (EXP-DETECT-04 wiring; the reference filter is fixed in the detector
    config and is never the estimator under configuration).
    """
    gnss_valid = "gnss" in step.values
    return DetectorFeatures(
        gnss_valid=gnss_valid,
        gnss_quality=float(step.meta.get("gnss_sigma_m", 99.0)) if gnss_valid else 99.0,
        rss_beacon_count=int(step.meta.get("rss_beacon_count", 0)),
        rss_mean_power_dbm=float(step.meta.get("rss_mean_power_dbm", -120.0)),
        innovation_stats={} if nis is None else {"reference_ekf_nis": float(nis)},
    )


@dataclass
class SegmentDecision:
    """Detector output with an optional calibrated three-class posterior."""

    label: str
    confidence: float
    probabilities: tuple[float, float, float] | None = None


class TransitionDetector(abc.ABC):
    """Detector interface: measurement-derived features in, decision out."""

    @abc.abstractmethod
    def step(self, features: DetectorFeatures) -> SegmentDecision:
        """Consume one feature step and emit the current segment decision."""


def _poisson_pmf(count: int, rate: float) -> float:
    rate = max(rate, 1e-6)
    k = min(int(count), 60)  # cap for factorial stability; counts are small
    return math.exp(-rate) * rate**k / math.factorial(k)


class HmmSegmentDetector(TransitionDetector):
    """Discrete Bayesian/HMM forward filter over the three segment states."""

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})
        self.transition = self.config.get(
            "transition_matrix",
            [[0.95, 0.05, 0.0], [0.025, 0.95, 0.025], [0.0, 0.05, 0.95]],
        )
        for row in self.transition:
            if len(row) != 3 or abs(sum(row) - 1.0) > 1e-9:
                raise ValueError("transition_matrix rows must be length 3 and sum to 1")
        # P(GNSS fix | state) and E[visible beacons | state]: config assumptions.
        self.gnss_valid_prob = self.config.get("gnss_valid_prob", [0.05, 0.5, 0.95])
        self.beacon_rate = self.config.get("beacon_rate", [4.0, 1.5, 0.2])
        # Feature subset (EXP-DETECT-04 sensitivity-sweep surface): which
        # per-feature likelihoods enter the posterior.
        self.features_used = tuple(self.config.get("features", ("gnss_valid", "beacon_count")))
        # Optional mean-power likelihood (Gaussian; config means [dBm] per state).
        self.power_mean_dbm = self.config.get("power_mean_dbm", [-55.0, -70.0, -90.0])
        self.power_sigma_db = float(self.config.get("power_sigma_db", 10.0))
        self.belief = list(self.config.get("initial_probs", [1 / 3, 1 / 3, 1 / 3]))

    def step(self, features: DetectorFeatures) -> SegmentDecision:
        predicted = [
            sum(self.belief[i] * self.transition[i][j] for i in range(3)) for j in range(3)
        ]
        posterior = []
        for j in range(3):
            likelihood = 1.0
            if "gnss_valid" in self.features_used:
                p_gnss = (
                    self.gnss_valid_prob[j] if features.gnss_valid else 1 - self.gnss_valid_prob[j]
                )
                likelihood *= max(p_gnss, 1e-12)
            if "beacon_count" in self.features_used:
                likelihood *= max(
                    _poisson_pmf(features.rss_beacon_count, self.beacon_rate[j]), 1e-300
                )
            if "mean_power" in self.features_used and features.rss_beacon_count > 0:
                dev = (features.rss_mean_power_dbm - self.power_mean_dbm[j]) / self.power_sigma_db
                likelihood *= max(math.exp(-0.5 * dev * dev), 1e-300)
            posterior.append(predicted[j] * likelihood)
        total = sum(posterior)
        self.belief = [p / total for p in posterior]
        best = max(range(3), key=lambda j: self.belief[j])
        return SegmentDecision(
            label=DETECTOR_STATES[best],
            confidence=self.belief[best],
            probabilities=tuple(float(value) for value in self.belief),
        )


class ThresholdVotingDetector(TransitionDetector):
    """Ablation floor: threshold voting with consecutive-step hysteresis."""

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})
        self.min_beacons = int(self.config.get("min_beacons", 2))
        self.dwell_steps = int(self.config.get("dwell_steps", 3))
        # Feature subset for the sweep: "both" (default), "gnss_only",
        # "beacons_only" (the missing vote then abstains -> transition-leaning).
        self.feature_subset = str(self.config.get("feature_subset", "both"))
        self._current = str(self.config.get("initial_label", "transition"))
        self._pending: str | None = None
        self._pending_count = 0

    def _vote(self, features: DetectorFeatures) -> str:
        indoor_vote = (
            self.feature_subset != "gnss_only" and features.rss_beacon_count >= self.min_beacons
        )
        outdoor_vote = self.feature_subset != "beacons_only" and features.gnss_valid
        if indoor_vote and not outdoor_vote:
            return "indoor"
        if outdoor_vote and not indoor_vote:
            return "outdoor"
        return "transition"

    def step(self, features: DetectorFeatures) -> SegmentDecision:
        vote = self._vote(features)
        if vote == self._current:
            self._pending, self._pending_count = None, 0
        elif vote == self._pending:
            self._pending_count += 1
            if self._pending_count >= self.dwell_steps:
                self._current = vote
                self._pending, self._pending_count = None, 0
        else:
            self._pending, self._pending_count = vote, 1
        confidence = 1.0 if self._pending is None else 0.5
        return SegmentDecision(label=self._current, confidence=confidence)
