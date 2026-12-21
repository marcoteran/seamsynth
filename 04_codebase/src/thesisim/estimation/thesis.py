"""Thesis estimators through unchanged adapters (REQ-EST-016..027, ADR-057).

Engineering approximation: the thesis six-state vehicle model ``x = [x, y, theta,
theta_dot, v, phi]`` is applied to a pedestrian; this is not the thesis's validated
setting. Classes are imported from their defining modules and called only through their
native interface:

- recursive filters: ``predict(dt_s)``, ``update(measurement, mask)``, ``current_step()``;
- the factor-graph solver: ``add_step(measurement, mask, time_s=t)``, ``solve()``.

:class:`ThesisAdapter` is pure plumbing: :meth:`ThesisAdapter.advance` makes exactly those
calls and returns the native ``EstimatorStep``. A regression test replays the recorded
calls on a fresh native object and requires bit-for-bit equality, so the adapter does not
alter the math. :class:`VehicleChannelMapper` gives the pedestrian meaning of each channel
on a fixed epoch grid ``k * dt`` (latest report in ``(t - dt, t]``):

- ``gnss`` <- latest valid GNSS fix; ``rss`` <- latest output of one selected model;
- ``imu`` <- (mean vertical gyro rate of the latest heading window, PDR speed = step
  lengths in the epoch / dt);
- ``odometer`` <- masked by default; with ``speed_channel: odometer`` it carries (PDR speed,
  phi = 0 pseudo-measurement) and ``imu`` is masked, so PDR speed is never counted twice;
- ``magnetometer`` <- latest undisturbed walking heading (BLK-005 flag; FKF-family filters
  consume it only with ``enable_magnetometer``).

Fixed-variance thesis channels cannot express a weight, so only admission policies
(``always_all``, ``detector_switching``, ``oracle_labels``) mask whole channels here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import Field
from thesisloc.factor_graphs.solver import SlidingWindowWnlsSolver
from thesisloc.filters.ekf import ExtendedKalmanFilter
from thesisloc.filters.federated_kf import (
    ConsistencyAnchoredFederatedKalmanFilter,
    FederatedKalmanFilter,
    ModifiedFederatedKalmanFilter,
)
from thesisloc.filters.imm_ekf import ImmEkf
from thesisloc.filters.pf import BootstrapParticleFilter
from thesisloc.filters.ukf import UnscentedKalmanFilter

from thesisim.core.config import ConfigModel
from thesisim.estimation.events import FixEvent, GnssEvent, HeadingEvent, StepEvent
from thesisim.estimation.interface import (
    EQ_BOUNDARY,
    VEHICLE_APPROXIMATION,
    Estimator,
    EstimatorOutput,
    EstimatorSpec,
    StateComponent,
)
from thesisim.estimation.pedestrian import BLK005
from thesisim.estimation.policies import ChannelPolicy, PolicyConfig

ThesisKind = Literal[
    "thesis_ekf",
    "thesis_ukf",
    "thesis_pf",
    "thesis_imm",
    "thesis_fkf",
    "thesis_mfkf",
    "thesis_cafkf",
    "thesis_fgo",
]
VEHICLE_STATE = (
    ("x", "m"),
    ("y", "m"),
    ("theta", "rad"),
    ("theta_dot", "rad/s"),
    ("v", "m/s"),
    ("phi", "rad"),
)
CHANNELS = ("gnss", "rss", "imu", "odometer", "magnetometer")


def build_native(
    kind: str, config: dict[str, Any], *, seed: int = 0, feedback: bool = False
) -> Any:
    """Construct one thesis estimator from its defining module with a native config dict."""
    if kind == "thesis_ekf":
        return ExtendedKalmanFilter(config)
    if kind == "thesis_ukf":
        return UnscentedKalmanFilter(config)
    if kind == "thesis_pf":
        return BootstrapParticleFilter(config, seed=seed)
    if kind == "thesis_imm":
        return ImmEkf(config)
    if kind == "thesis_fkf":
        return FederatedKalmanFilter(config, feedback=feedback)
    if kind == "thesis_mfkf":
        return ModifiedFederatedKalmanFilter(config, feedback=feedback)
    if kind == "thesis_cafkf":
        return ConsistencyAnchoredFederatedKalmanFilter(config, feedback=feedback)
    if kind == "thesis_fgo":
        return SlidingWindowWnlsSolver(config)
    raise ValueError(f"Unknown thesis estimator kind {kind!r}")


@dataclass
class ThesisAdapter:
    """Unchanged-math plumbing around one native thesis estimator."""

    native: Any
    record: bool = False
    calls: list[tuple[float, dict[str, tuple[float, ...]], dict[str, bool], float]] = field(
        default_factory=list
    )

    @property
    def is_solver(self) -> bool:
        """Whether the native object is the factor-graph solver."""
        return isinstance(self.native, SlidingWindowWnlsSolver)

    def advance(
        self,
        dt_s: float,
        measurement: dict[str, tuple[float, ...]],
        mask: dict[str, bool],
        time_s: float,
    ) -> Any:
        """One native step; returns the native ``EstimatorStep``."""
        if self.record:
            self.calls.append((dt_s, dict(measurement), dict(mask), time_s))
        if self.is_solver:
            self.native.add_step(measurement, mask, time_s=time_s)
            return self.native.solve()
        self.native.predict(dt_s)
        self.native.update(measurement, mask)
        return self.native.current_step()


class ThesisConfig(ConfigModel):
    """One thesis estimator: kind, native options, pedestrian mapping and initialisation."""

    kind: ThesisKind
    name: str = Field(min_length=1)
    epoch_s: float = Field(default=0.5, gt=0, le=10)
    rss_source: str | None = "dummy_ble_wifi"
    speed_channel: Literal["imu", "odometer"] = "imu"
    use_magnetometer: bool = True
    feedback: bool = False
    weighting_rule: Literal["unit_information", "fixed", "equal", "covariance_adaptive"] = (
        "unit_information"
    )
    native: dict[str, Any] = Field(default_factory=dict)
    p0_diagonal: tuple[float, float, float, float, float, float] = (4.0, 4.0, 0.5, 0.1, 1.0, 0.01)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)


class VehicleChannelMapper:
    """Pedestrian events -> thesis channel tuples per epoch (latest report in the epoch)."""

    def __init__(self, config: ThesisConfig) -> None:
        self.config = config
        self.gnss: tuple[float, float] | None = None
        self.rss: tuple[float, float] | None = None
        self.yaw_rate: float | None = None
        self.heading: float | None = None
        self.any_heading: float | None = None
        self.step_length = 0.0

    def observe(self, event: Any) -> None:
        if isinstance(event, GnssEvent) and event.position is not None:
            self.gnss = event.position
        elif isinstance(event, FixEvent) and event.source == self.config.rss_source:
            self.rss = event.position
        elif isinstance(event, StepEvent):
            self.step_length += event.length_m
        elif isinstance(event, HeadingEvent):
            if event.yaw_rate_radps is not None:
                self.yaw_rate = event.yaw_rate_radps
            if event.heading_rad is not None:
                self.any_heading = event.heading_rad
                if not event.disturbed and not event.dwelling:
                    self.heading = event.heading_rad

    def take(self) -> tuple[dict[str, tuple[float, ...]], dict[str, bool]]:
        """Measurement and mask of the epoch just closed; clears the epoch buffers."""
        speed = self.step_length / self.config.epoch_s
        m: dict[str, tuple[float, ...]] = {}
        if self.gnss is not None:
            m["gnss"] = self.gnss
        if self.rss is not None:
            m["rss"] = self.rss
        if self.yaw_rate is not None:
            if self.config.speed_channel == "imu":
                m["imu"] = (self.yaw_rate, speed)
            else:
                m["odometer"] = (speed, 0.0)
        if self.heading is not None and self.config.use_magnetometer:
            m["magnetometer"] = (self.heading,)
        mask = {ch: ch in m for ch in CHANNELS}
        self.gnss = self.rss = self.yaw_rate = self.heading = None
        self.step_length = 0.0
        return m, mask


class ThesisEstimator(Estimator):
    """A thesis estimator on the pedestrian event stream through :class:`ThesisAdapter`."""

    def __init__(
        self,
        config: ThesisConfig,
        policy: ChannelPolicy,
        label: str,
        seed: int,
        record: bool = False,
    ) -> None:
        if policy.config.kind not in ("always_all", "detector_switching", "oracle_labels"):
            raise ValueError(
                "Thesis adapters support admission policies only "
                "(always_all, detector_switching, oracle_labels)"
            )
        self.config, self.policy = config, policy
        self.name, self.label = config.name, label
        self.oracle = config.policy.kind == "oracle_labels"
        self.seed, self.record = seed, record
        self.mapper = VehicleChannelMapper(config)
        self.adapter: ThesisAdapter | None = None
        self.next_epoch = config.epoch_s
        self.diagnostic_rows: list[dict[str, Any]] = []

    def spec(self) -> EstimatorSpec:
        return EstimatorSpec(
            kind=self.config.kind,
            state=tuple(StateComponent(name=n, unit=u) for n, u in VEHICLE_STATE),
            process_model="thesisloc.models.vehicle (unchanged)",
            measurement_models=(
                ("gnss", "(x, y)"),
                ("rss", f"(x, y) from {self.config.rss_source}"),
                ("imu", "(theta_dot, v)"),
                ("odometer", "(v, phi)"),
                ("magnetometer", "theta"),
            ),
            channels=CHANNELS,
            output_rate="epoch",
            notes=(VEHICLE_APPROXIMATION, BLK005)
            + ((EQ_BOUNDARY,) if self.config.kind in ("thesis_mfkf", "thesis_cafkf") else ()),
        )

    def native_config(self, x0: tuple[float, ...]) -> dict[str, Any]:
        """Native config dict: declared options plus the measured initial state."""
        cfg = dict(self.config.native)
        cfg["x0"] = list(x0)
        cfg["P0"] = list(self.config.p0_diagonal)
        if self.config.kind in ("thesis_fkf", "thesis_mfkf", "thesis_cafkf"):
            cfg.setdefault("enable_magnetometer", self.config.use_magnetometer)
        if self.config.kind == "thesis_fkf":
            cfg.setdefault("weighting_rule", self.config.weighting_rule)
        if self.config.kind == "thesis_fgo":
            cfg.setdefault("sampling_time_s", self.config.epoch_s)
            cfg.setdefault("enable_magnetometer", self.config.use_magnetometer)
        return cfg

    def consume(self, event: Any) -> list[EstimatorOutput]:
        outputs: list[EstimatorOutput] = []
        while event.time_s > self.next_epoch:
            out = self._epoch(self.next_epoch)
            if out is not None:
                outputs.append(out)
            self.next_epoch += self.config.epoch_s
        self.mapper.observe(event)
        return outputs

    def finish(self) -> list[EstimatorOutput]:
        out = self._epoch(self.next_epoch)
        return [out] if out is not None else []

    def _epoch(self, t: float) -> EstimatorOutput | None:
        measurement, mask = self.mapper.take()
        decisions: dict[str, str | None] = {}
        for channel in ("gnss", "rss"):
            if mask.get(channel):
                weight, decision = self.policy.weight("gnss" if channel == "gnss" else "model", t)
                decisions[channel] = decision
                if weight <= 0:
                    mask[channel] = False
        if self.adapter is None:
            anchor = (
                measurement.get("gnss")
                if mask.get("gnss")
                else (measurement.get("rss") if mask.get("rss") else None)
            )
            if anchor is None:
                return None
            heading = self.mapper.any_heading or 0.0
            x0 = (float(anchor[0]), float(anchor[1]), heading, 0.0, 0.0, 0.0)
            native = build_native(
                self.config.kind,
                self.native_config(x0),
                seed=self.seed,
                feedback=self.config.feedback,
            )
            self.adapter = ThesisAdapter(native, record=self.record)
            if not self.adapter.is_solver:
                return self._output(t, native.current_step(), mask, decisions)
        step = self.adapter.advance(self.config.epoch_s, measurement, mask, t)
        return self._output(t, step, mask, decisions)

    def _output(
        self, t: float, step: Any, mask: dict[str, bool], decisions: dict[str, str | None]
    ) -> EstimatorOutput:
        x = step.estimate
        p = np.asarray(step.covariance, dtype=float)
        diag = dict(step.diagnostics)
        nis = diag.get("nis")
        dof = diag.get("nis_dof")
        active = tuple(diag.get("active_channels", ()) or (ch for ch, on in mask.items() if on))
        keep = {
            k: diag[k]
            for k in (
                "lambda",
                "D",
                "obs_rank",
                "gamma",
                "gamma_fallback_fixed_weights",
                "model_probs",
                "n_eff",
                "weighting_rule",
                "fusion_rule",
            )
            if k in diag
        }
        if decisions:
            keep["context_decision"] = decisions
        if mask.get("magnetometer"):
            keep["flag"] = BLK005
        keep["approximation"] = VEHICLE_APPROXIMATION
        if "lambda" in diag and isinstance(diag["lambda"], dict):
            gammas = diag.get("gamma", {}) or {}
            for lf, lam in sorted(diag["lambda"].items()):
                self.diagnostic_rows.append(
                    dict(
                        estimator=self.name,
                        representation="base",
                        time_s=t,
                        local=lf,
                        active=bool(any(mask.get(c) for c in _LF_CHANNELS.get(lf, ()))),
                        rank=int(diag.get("obs_rank", {}).get(lf, 0)),
                        D=[float(v) for v in diag.get("D", {}).get(lf, [])],
                        lambda_=float(lam),
                        gamma=float(gammas.get(lf, math.nan))
                        if isinstance(gammas, dict)
                        else math.nan,
                        fallback=bool(diag.get("gamma_fallback_fixed_weights", False)),
                        label=EQ_BOUNDARY,
                    )
                )
        return EstimatorOutput(
            estimator=self.name,
            label=self.label,
            time_s=t,
            position_enu_m=(float(x[0]), float(x[1])),
            covariance_m2=(float(p[0, 0]), float(p[0, 1]), float(p[1, 0]), float(p[1, 1])),
            state=tuple(float(v) for v in x),
            state_covariance=tuple(float(v) for v in p.ravel()),
            updates=active,
            nis=(("stack", float(nis), int(dof)),) if nis is not None and dof else (),
            diverged=bool(step.diverged),
            diagnostics=keep,
        )


# Disjoint fusion assignment of thesisloc.filters.federated_kf._partition (LF1-LF4).
_LF_CHANNELS = {
    "LF1": ("gnss",),
    "LF2": ("rss",),
    "LF3": ("imu", "odometer"),
    "LF4": ("magnetometer",),
}
