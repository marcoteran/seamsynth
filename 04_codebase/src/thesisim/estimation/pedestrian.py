"""Standalone layers and pedestrian-native filters (REQ-EST-008..015, 028..032, 034; ADR-052).

Standalone layers pass single sources through (GNSS fixes, each position model) or dead
reckon from the first absolute fix (pure PDR, pedometer distance along the magnetometer
heading, VIO-like odometry). The filters share the step model of
:mod:`thesisim.estimation.pedestrian_model`:

- ``pdr_ekf``: EKF predicted per detected step, updated by GNSS, model positions,
  magnetometer heading (disturbance-gated) and the zero-angular-rate update at dwell;
- ``pdr_ukf``: the unscented variant of the same model;
- ``pdr_imm``: an IMM over standing / walking-straight / turning step modes;
- ``complementary``: a weighted-switching sanity baseline with a heuristic covariance.

Initialisation never reads truth: position from the first admitted absolute fix, heading
from the latest magnetometer heading (inflated when disturbed), else the PDR heading with
a near-uniform variance. Magnetometer heading uses only the measured Android azimuth
(BLK-005 decided for thesisim by ADR-059; such updates carry the ``BLK-005`` diagnostic
flag naming that decision).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import Field

from thesisim.core.config import ConfigModel
from thesisim.core.provenance import PhysicalParameter
from thesisim.estimation import pedestrian_model as pm
from thesisim.estimation.events import Event, FixEvent, GnssEvent, HeadingEvent, StepEvent, VioEvent
from thesisim.estimation.interface import (
    Estimator,
    EstimatorOutput,
    EstimatorSpec,
    FloatArray,
    NisGate,
    StateComponent,
    position_outputs,
    wrap,
)
from thesisim.estimation.policies import ChannelPolicy, PolicyConfig
from thesisim.world.materials import quantity

BLK005 = "BLK-005 (decided, ADR-059): heading from the measured Android getOrientation azimuth only"


class PedestrianNoise(ConfigModel):
    """Declared noise and initialisation parameters of the pedestrian filters."""

    sigma_length: PhysicalParameter
    sigma_heading_step: PhysicalParameter
    scale_walk: PhysicalParameter
    bias_walk: PhysicalParameter
    heading_measurement: PhysicalParameter
    zaru_measurement: PhysicalParameter
    gnss_sigma_floor: PhysicalParameter
    fix_sigma_default: PhysicalParameter
    initial_heading_disturbed: PhysicalParameter
    initial_scale: PhysicalParameter
    initial_bias: PhysicalParameter

    def step_noise(self, heading_scale: float = 1.0, length_factor: float = 1.0) -> pm.StepNoise:
        """Per-step noise, optionally with a scaled heading noise (IMM modes)."""
        return pm.StepNoise(
            sigma_length_m=quantity(self.sigma_length, "m", positive=True),
            sigma_heading_rad=quantity(self.sigma_heading_step, "rad", positive=True)
            * heading_scale,
            scale_walk=quantity(self.scale_walk, "1"),
            bias_walk=quantity(self.bias_walk, "rad2/s3"),
            length_factor=length_factor,
        )


class ParticleConfig(ConfigModel):
    """Particle count, map-constraint mode and factors, roughening and cloud decimation."""

    particles: int = Field(default=1000, ge=10, le=100_000)
    constraint: Literal["walls", "walls_and_solids", "none"] = "walls"
    crossing_factor: float = Field(default=0.01, ge=0, le=1)
    outside_factor: float = Field(default=0.1, ge=0, le=1)
    roughening: float = Field(default=0.2, ge=0, le=1)
    cloud_every: int = Field(default=0, ge=0, le=100_000)


class FilterConfig(ConfigModel):
    """One pedestrian estimator: kind, name, absolute sources, policy, gate and noise."""

    kind: Literal["pdr_ekf", "pdr_ukf", "pdr_imm", "complementary", "map_pf"]
    name: str = Field(min_length=1)
    sources: tuple[str, ...] = ("gnss",)
    use_heading: bool = True
    use_zaru: bool = True
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    gate: NisGate = Field(default_factory=NisGate)
    noise: PedestrianNoise
    imm_heading_scales: tuple[float, float, float] = (0.2, 1.0, 5.0)
    imm_transition: tuple[tuple[float, float, float], ...] = (
        (0.90, 0.08, 0.02),
        (0.05, 0.90, 0.05),
        (0.02, 0.08, 0.90),
    )
    complementary_heading_gain: float = Field(default=0.05, ge=0, le=1)
    particles: ParticleConfig = Field(default_factory=lambda: ParticleConfig())


def _state_spec(
    kind: str,
    models: tuple[tuple[str, str], ...],
    channels: tuple[str, ...],
    notes: tuple[str, ...] = (),
) -> EstimatorSpec:
    return EstimatorSpec(
        kind=kind,
        state=tuple(
            StateComponent(name=n, unit=u)
            for n, u in zip(pm.STATE_NAMES, pm.STATE_UNITS, strict=True)
        ),
        process_model="per-step PDR model (pedestrian_model.py): psi' = psi + dpsi - b dt; "
        "x' = x + (1+s) L cos psi'",
        measurement_models=models,
        channels=channels,
        output_rate="event",
        notes=notes,
    )


_MODELS = (
    ("gnss", "z = [x, y] + v, R = max(sigma_reported, floor)^2 I"),
    ("model", "z = [x, y] + v, R = reported covariance or default sigma^2 I"),
    ("magnetometer", "z = psi + v (wrapped), disturbance-gated"),
    ("zaru", "z = b + v during dwell"),
)


class _Layer(Estimator):
    """Base of the standalone layers."""

    kind = "layer"

    def __init__(self, name: str, label: str) -> None:
        self.name, self.label = name, label

    def spec(self) -> EstimatorSpec:
        return EstimatorSpec(
            kind=self.kind,
            state=(StateComponent(name="x", unit="m"), StateComponent(name="y", unit="m")),
            process_model="none (single-source layer)"
            if self.kind == "source"
            else "dead reckoning from the first absolute fix",
            measurement_models=(),
            channels=(self.label,),
            output_rate="event",
        )


class SourceLayer(_Layer):
    """Pass one absolute source through: ``gnss`` or one model name (REQ-EST-009..012)."""

    kind = "source"

    def __init__(self, source: str, label: str | None = None) -> None:
        super().__init__(f"source:{source}", label or source)
        self.source = source

    def consume(self, event: Any) -> list[EstimatorOutput]:
        if self.source == "gnss" and isinstance(event, GnssEvent) and event.position:
            sigma = float(event.sigma_m or 0.0)
            return [
                EstimatorOutput(
                    self.name,
                    self.label,
                    event.time_s,
                    event.position,
                    (sigma**2, 0.0, 0.0, sigma**2),
                    layer="source",
                )
            ]
        if isinstance(event, FixEvent) and event.source == self.source:
            return [
                EstimatorOutput(
                    self.name,
                    self.label,
                    event.time_s,
                    event.position,
                    event.covariance,
                    layer="source",
                )
            ]
        return []


class _Anchor:
    """First-fix position anchor and latest magnetometer heading, shared by DR layers."""

    def __init__(self, sources: tuple[str, ...]) -> None:
        self.sources = sources
        self.position: FloatArray | None = None
        self.heading: float | None = None

    def observe(self, event: Event) -> None:
        if self.position is None:
            if isinstance(event, GnssEvent) and event.position and "gnss" in self.sources:
                self.position = np.asarray(event.position, dtype=float)
            elif isinstance(event, FixEvent) and event.source in self.sources:
                self.position = np.asarray(event.position, dtype=float)
        if (
            isinstance(event, HeadingEvent)
            and event.heading_rad is not None
            and not event.disturbed
        ):
            self.heading = event.heading_rad


class PdrOnlyLayer(_Layer):
    """Pure PDR: measured increments from the first fix, aligned once to the magnetometer."""

    kind = "pdr_only"

    def __init__(self, sources: tuple[str, ...]) -> None:
        super().__init__("pdr_only", "pure PDR")
        self.anchor = _Anchor(sources)
        self.rotation: float | None = None

    def consume(self, event: Any) -> list[EstimatorOutput]:
        self.anchor.observe(event)
        if not isinstance(event, StepEvent) or self.anchor.position is None:
            return []
        if self.rotation is None:
            if self.anchor.heading is None:
                return []
            self.rotation = wrap(self.anchor.heading - event.heading_rad)
        c, s = math.cos(self.rotation), math.sin(self.rotation)
        self.anchor.position = self.anchor.position + np.array(
            [c * event.dx - s * event.dy, s * event.dx + c * event.dy]
        )
        p = self.anchor.position
        return [
            EstimatorOutput(
                self.name,
                self.label,
                event.time_s,
                (float(p[0]), float(p[1])),
                diagnostics=dict(alignment_rad=self.rotation, flag=BLK005),
            )
        ]


class PedometerLayer(_Layer):
    """Step length along the latest undisturbed magnetometer heading (REQ-EST-014)."""

    kind = "pedometer"

    def __init__(self, sources: tuple[str, ...]) -> None:
        super().__init__("pedometer", "pedometer distance along heading")
        self.anchor = _Anchor(sources)

    def consume(self, event: Any) -> list[EstimatorOutput]:
        self.anchor.observe(event)
        a = self.anchor
        if not isinstance(event, StepEvent) or a.position is None or a.heading is None:
            return []
        a.position = a.position + event.length_m * np.array(
            [math.cos(a.heading), math.sin(a.heading)]
        )
        p = a.position
        return [
            EstimatorOutput(
                self.name,
                self.label,
                event.time_s,
                (float(p[0]), float(p[1])),
                diagnostics=dict(flag=BLK005),
            )
        ]


class VioLayer(_Layer):
    """VIO-like odometry integrated from the first fix, when the VIO sensor is enabled."""

    kind = "vio"

    def __init__(self, sources: tuple[str, ...]) -> None:
        super().__init__("vio", "VIO-like odometry")
        self.anchor = _Anchor(sources)

    def consume(self, event: Any) -> list[EstimatorOutput]:
        self.anchor.observe(event)
        if not isinstance(event, VioEvent) or self.anchor.position is None:
            return []
        self.anchor.position = self.anchor.position + np.array([event.dx, event.dy])
        p = self.anchor.position
        return [EstimatorOutput(self.name, self.label, event.time_s, (float(p[0]), float(p[1])))]


class PedestrianFilter(Estimator):
    """Shared event handling of the native pedestrian filters (initialisation, policy, gate)."""

    def __init__(self, config: FilterConfig, policy: ChannelPolicy, label: str) -> None:
        self.config, self.policy = config, policy
        self.name, self.label = config.name, label
        self.oracle = config.policy.kind == "oracle_labels"
        n = config.noise
        self.noise = n.step_noise()
        self.gnss_floor = quantity(n.gnss_sigma_floor, "m", positive=True)
        self.fix_sigma = quantity(n.fix_sigma_default, "m", positive=True)
        self.heading_var = quantity(n.heading_measurement, "rad", positive=True) ** 2
        self.zaru_var = quantity(n.zaru_measurement, "rad/s", positive=True) ** 2
        self.heading_disturbed_var = (
            quantity(n.initial_heading_disturbed, "rad", positive=True) ** 2
        )
        self.scale_var = quantity(n.initial_scale, "1") ** 2
        self.bias_var = quantity(n.initial_bias, "rad/s") ** 2
        self.initialised = False
        self.latest_heading: tuple[float, bool] | None = None
        self.last_pdr_heading: float | None = None
        self.skipped_steps = 0

    def spec(self) -> EstimatorSpec:
        return _state_spec(
            self.config.kind,
            _MODELS,
            ("pdr", *self.config.sources, "magnetometer", "zaru"),
            (BLK005,),
        )

    # -- absolute measurements --------------------------------------------------------------
    def _absolute(self, event: Any) -> tuple[str, FloatArray, FloatArray] | None:
        if isinstance(event, GnssEvent) and event.position and "gnss" in self.config.sources:
            sigma = max(float(event.sigma_m or self.fix_sigma), self.gnss_floor)
            return "gnss", np.asarray(event.position), np.eye(2) * sigma**2
        if isinstance(event, FixEvent) and event.source in self.config.sources:
            if event.covariance is not None:
                r = np.asarray(event.covariance, dtype=float).reshape(2, 2)
                if np.trace(r) <= 0:
                    r = np.eye(2) * self.fix_sigma**2
            else:
                r = np.eye(2) * self.fix_sigma**2
            return event.source, np.asarray(event.position), r
        return None

    def _initial(self, z: FloatArray, r: FloatArray) -> tuple[FloatArray, FloatArray]:
        heading, var = (self.last_pdr_heading or 0.0), (math.pi**2) / 3
        if self.latest_heading is not None:
            heading, disturbed = self.latest_heading
            var = self.heading_disturbed_var if disturbed else self.heading_var
        x = np.array([z[0], z[1], heading, 0.0, 0.0])
        return x, pm.initial_covariance(r, var, self.scale_var, self.bias_var)

    def consume(self, event: Any) -> list[EstimatorOutput]:
        if isinstance(event, HeadingEvent) and event.heading_rad is not None:
            self.latest_heading = (event.heading_rad, event.disturbed)
        if isinstance(event, StepEvent):
            if self.last_pdr_heading is None:
                dpsi = 0.0
            else:
                dpsi = wrap(event.heading_rad - self.last_pdr_heading)
            self.last_pdr_heading = event.heading_rad
            if not self.initialised:
                self.skipped_steps += 1
                return []
            self.predict(event.length_m, dpsi, event.interval_s)
            return [self.output(event.time_s, ("pdr",), (), ())]
        absolute = self._absolute(event)
        if absolute is not None:
            channel, z, r = absolute
            weight, decision = self.policy.weight(channel, event.time_s)
            if weight <= 0.0:
                return (
                    [self.output(event.time_s, (), (channel,), (), decision)]
                    if self.initialised
                    else []
                )
            r = r / weight
            if not self.initialised:
                self.start(*self._initial(z, r))
                self.initialised = True
                return [self.output(event.time_s, (channel,), (), (), decision)]
            return [self.measure(event.time_s, channel, z, pm.H_POSITION, r, (), decision)]
        if isinstance(event, HeadingEvent) and self.initialised:
            if event.dwelling and self.config.use_zaru and event.yaw_rate_radps is not None:
                return [
                    self.measure(
                        event.time_s,
                        "zaru",
                        np.array([event.yaw_rate_radps]),
                        pm.H_BIAS,
                        np.array([[self.zaru_var]]),
                        (),
                        None,
                    )
                ]
            if (
                self.config.use_heading
                and not event.dwelling
                and not event.disturbed
                and event.heading_rad is not None
            ):
                # Heading is context-free: seamless policies gate absolute positions only.
                return [
                    self.measure(
                        event.time_s,
                        "magnetometer",
                        np.array([event.heading_rad]),
                        pm.H_HEADING,
                        np.array([[self.heading_var]]),
                        (0,),
                        None,
                    )
                ]
        return []

    def measure(
        self,
        time_s: float,
        channel: str,
        z: FloatArray,
        h: FloatArray,
        r: FloatArray,
        angular: tuple[int, ...],
        decision: str | None,
    ) -> EstimatorOutput:
        """Gated update; ``covariance_driven`` inflates instead of rejecting."""
        applied, nis, dof = self.update(z, h, r, angular, self.config.gate)
        if not applied and self.policy.inflate_on_gate and math.isfinite(nis):
            factor = nis / self.config.gate.threshold(dof)
            applied, nis, dof = self.update(z, h, r * factor, angular, NisGate(enabled=False))
        return self.output(
            time_s,
            (channel,) if applied else (),
            () if applied else (channel,),
            ((channel, nis, dof),),
            decision,
        )

    # -- filter-specific -------------------------------------------------------------------
    def start(self, x: FloatArray, p: FloatArray) -> None:
        raise NotImplementedError

    def predict(self, length: float, dpsi: float, dt: float) -> None:
        raise NotImplementedError

    def update(
        self, z: FloatArray, h: FloatArray, r: FloatArray, angular: tuple[int, ...], gate: NisGate
    ) -> tuple[bool, float, int]:
        raise NotImplementedError

    def moments(self) -> tuple[FloatArray, FloatArray]:
        raise NotImplementedError

    def output(
        self,
        time_s: float,
        updates: tuple[str, ...],
        rejections: tuple[str, ...],
        nis: tuple[tuple[str, float, int], ...],
        decision: str | None = None,
    ) -> EstimatorOutput:
        x, p = self.moments()
        diagnostics: dict[str, Any] = dict(self.extra())
        if decision is not None:
            diagnostics["context_decision"] = decision
        if "magnetometer" in updates or "magnetometer" in rejections:
            diagnostics["flag"] = BLK005
        return position_outputs(
            self.name,
            self.label,
            time_s,
            x,
            p,
            updates=updates,
            rejections=rejections,
            nis=nis,
            diagnostics=diagnostics,
        )

    def extra(self) -> dict[str, Any]:
        return {}


class PdrEkf(PedestrianFilter):
    """PDR-EKF on the five-state step model (REQ-EST-029)."""

    def start(self, x: FloatArray, p: FloatArray) -> None:
        self.x, self.p = x, p

    def predict(self, length: float, dpsi: float, dt: float) -> None:
        f, q = pm.jacobians(self.x, length, dpsi, dt, self.noise)
        self.x = pm.propagate(self.x, length, dpsi, dt, self.noise.length_factor)
        self.p = f @ self.p @ f.T + q
        self.p = 0.5 * (self.p + self.p.T)

    def update(
        self, z: FloatArray, h: FloatArray, r: FloatArray, angular: tuple[int, ...], gate: NisGate
    ) -> tuple[bool, float, int]:
        self.x, self.p, result = pm.gated_update(self.x, self.p, z, h, r, gate, angular)
        return result.applied, result.nis, result.dof

    def moments(self) -> tuple[FloatArray, FloatArray]:
        return self.x, self.p


class PdrUkf(PdrEkf):
    """Unscented variant of the same model (REQ-EST-030): UT prediction, UT update.

    Additive process noise ``Q`` is the linearised step covariance at the prior mean; the
    measurement update uses the unscented cross-covariance (alpha 1, beta 2, kappa 0).
    """

    alpha, beta, kappa = 1.0, 2.0, 0.0

    def predict(self, length: float, dpsi: float, dt: float) -> None:
        _, q = pm.jacobians(self.x, length, dpsi, dt, self.noise)
        points, wm, wc = pm.sigma_points(self.x, self.p, self.alpha, self.beta, self.kappa)
        moved = np.array(
            [pm.propagate(pt, length, dpsi, dt, self.noise.length_factor) for pt in points]
        )
        self.x = pm.unscented_mean(moved, wm)
        self.p = pm.unscented_covariance(moved, self.x, wc) + q

    def update(
        self, z: FloatArray, h: FloatArray, r: FloatArray, angular: tuple[int, ...], gate: NisGate
    ) -> tuple[bool, float, int]:
        points, wm, wc = pm.sigma_points(self.x, self.p, self.alpha, self.beta, self.kappa)
        zs = points @ h.T
        zbar = wm @ zs
        for row in angular:
            zbar[row] = math.atan2(float(wm @ np.sin(zs[:, row])), float(wm @ np.cos(zs[:, row])))
        dz = zs - zbar
        dx = points - self.x
        dx[:, pm.PSI] = (dx[:, pm.PSI] + math.pi) % math.tau - math.pi
        for row in angular:
            dz[:, row] = (dz[:, row] + math.pi) % math.tau - math.pi
        s = dz.T @ (wc[:, None] * dz) + r
        c = dx.T @ (wc[:, None] * dz)
        innovation = z - zbar
        for row in angular:
            innovation[row] = wrap(float(innovation[row]))
        nis = float(innovation @ np.linalg.solve(s, innovation))
        dof = int(z.size)
        if gate.enabled and nis > gate.threshold(dof):
            return False, nis, dof
        k = c @ np.linalg.inv(s)
        self.x = self.x + k @ innovation
        self.x[pm.PSI] = wrap(float(self.x[pm.PSI]))
        self.p = self.p - k @ s @ k.T
        self.p = 0.5 * (self.p + self.p.T)
        return True, nis, dof


class PdrImm(PedestrianFilter):
    """IMM over standing / walking-straight / turning step modes (REQ-EST-032).

    Modes differ only in the step model: standing scales the step by 0 (a detected step is
    treated as spurious) with a small heading noise; straight and turning scale the heading
    noise by the declared factors. Mode probabilities follow the Gaussian innovation
    likelihoods of admitted updates; mixing uses wrapped heading deviations.
    """

    MODES = ("standing", "straight", "turning")

    def __init__(self, config: FilterConfig, policy: ChannelPolicy, label: str) -> None:
        super().__init__(config, policy, label)
        scales = config.imm_heading_scales
        self.mode_noise = [
            config.noise.step_noise(scales[0], 0.0),
            config.noise.step_noise(scales[1]),
            config.noise.step_noise(scales[2]),
        ]
        self.pi = np.asarray(config.imm_transition, dtype=float)
        if self.pi.shape != (3, 3) or not np.allclose(self.pi.sum(axis=1), 1.0):
            raise ValueError("imm_transition must be 3 x 3 with rows summing to one")
        self.mu = np.full(3, 1.0 / 3)

    def start(self, x: FloatArray, p: FloatArray) -> None:
        self.xs = [x.copy() for _ in range(3)]
        self.ps = [p.copy() for _ in range(3)]

    def _mix(self) -> None:
        c = self.pi.T @ self.mu
        mixed_x, mixed_p = [], []
        for j in range(3):
            w = self.pi[:, j] * self.mu / max(c[j], 1e-300)
            ref = self.xs[j][pm.PSI]
            devs = []
            for i in range(3):
                d = self.xs[i].copy()
                d[pm.PSI] = ref + wrap(d[pm.PSI] - ref)
                devs.append(d)
            mean = sum(w[i] * devs[i] for i in range(3))
            cov = sum(
                w[i] * (self.ps[i] + np.outer(devs[i] - mean, devs[i] - mean)) for i in range(3)
            )
            mean[pm.PSI] = wrap(float(mean[pm.PSI]))
            mixed_x.append(mean)
            mixed_p.append(cov)
        self.xs, self.ps, self.mu = mixed_x, mixed_p, c

    def predict(self, length: float, dpsi: float, dt: float) -> None:
        self._mix()
        for j, noise in enumerate(self.mode_noise):
            f, q = pm.jacobians(self.xs[j], length, dpsi, dt, noise)
            self.xs[j] = pm.propagate(self.xs[j], length, dpsi, dt, noise.length_factor)
            self.ps[j] = f @ self.ps[j] @ f.T + q

    def update(
        self, z: FloatArray, h: FloatArray, r: FloatArray, angular: tuple[int, ...], gate: NisGate
    ) -> tuple[bool, float, int]:
        x, p = self.moments()
        _, _, combined = pm.gated_update(x, p, z, h, r, gate, angular)
        if not combined.applied:
            return False, combined.nis, combined.dof
        loglik = np.empty(3)
        open_gate = NisGate(enabled=False)
        for j in range(3):
            self.xs[j], self.ps[j], result = pm.gated_update(
                self.xs[j], self.ps[j], z, h, r, open_gate, angular
            )
            loglik[j] = result.log_likelihood
        weights = self.mu * np.exp(loglik - np.max(loglik))
        if np.isfinite(weights).all() and weights.sum() > 0:
            self.mu = weights / weights.sum()
        return True, combined.nis, combined.dof

    def moments(self) -> tuple[FloatArray, FloatArray]:
        ref = self.xs[int(np.argmax(self.mu))][pm.PSI]
        devs = []
        for x in self.xs:
            d = x.copy()
            d[pm.PSI] = ref + wrap(d[pm.PSI] - ref)
            devs.append(d)
        mean = sum(self.mu[i] * devs[i] for i in range(3))
        cov = sum(
            self.mu[i] * (self.ps[i] + np.outer(devs[i] - mean, devs[i] - mean)) for i in range(3)
        )
        mean = np.asarray(mean, dtype=float)
        mean[pm.PSI] = wrap(float(mean[pm.PSI]))
        return mean, np.asarray(cov, dtype=float)

    def extra(self) -> dict[str, Any]:
        return dict(
            mode_probabilities=dict(zip(self.MODES, (float(m) for m in self.mu), strict=True))
        )


class Complementary(PedestrianFilter):
    """Weighted-switching sanity baseline (REQ-EST-034); covariance is a heuristic.

    Dead reckons with the PDR heading increments; each admitted fix blends the position by
    ``alpha = v_dr / (v_dr + v_fix)`` (variances as traces / 2); each undisturbed heading
    blends the heading with the declared gain. The reported covariance ``v I`` is a
    bookkeeping heuristic, not a consistent estimate.
    """

    def start(self, x: FloatArray, p: FloatArray) -> None:
        self.xy = x[:2].copy()
        self.psi = float(x[pm.PSI])
        self.var = float(np.trace(p[:2, :2]) / 2)

    def predict(self, length: float, dpsi: float, dt: float) -> None:
        self.psi = wrap(self.psi + dpsi)
        self.xy = self.xy + length * np.array([math.cos(self.psi), math.sin(self.psi)])
        self.var += self.noise.sigma_length_m**2 + (length * self.noise.sigma_heading_rad) ** 2

    def update(
        self, z: FloatArray, h: FloatArray, r: FloatArray, angular: tuple[int, ...], gate: NisGate
    ) -> tuple[bool, float, int]:
        if h.shape[0] == 2:
            v_fix = float(np.trace(r) / 2)
            alpha = self.var / (self.var + v_fix)
            self.xy = self.xy + alpha * (z - self.xy)
            self.var = (1 - alpha) * self.var
            return True, math.nan, 2
        if angular:
            gain = self.config.complementary_heading_gain
            self.psi = wrap(self.psi + gain * wrap(float(z[0]) - self.psi))
            return True, math.nan, 1
        return False, math.nan, int(z.size)

    def moments(self) -> tuple[FloatArray, FloatArray]:
        x = np.array([self.xy[0], self.xy[1], self.psi, 0.0, 0.0])
        p = np.zeros((5, 5))
        p[0, 0] = p[1, 1] = self.var
        return x, p

    def extra(self) -> dict[str, Any]:
        return dict(covariance="heuristic")


FILTERS: dict[str, type[PedestrianFilter]] = {
    "pdr_ekf": PdrEkf,
    "pdr_ukf": PdrUkf,
    "pdr_imm": PdrImm,
    "complementary": Complementary,
}
