"""Federated and observability-weighted fusion on the pedestrian model (REQ-EST-033, 052,
057..062; ADR-055).

Local filters per sensor group (default GNSS, BLE, Wi-Fi, magnetic) share the step
propagation and each owns its absolute channels. Absolute measurements are buffered and
fused at fusion epochs ``k * period`` by safe information fusion over the master prior::

    P_g^-1 = P^-1 + sum_i gamma_i H_i^T R_i^-1 H_i,
    x_g    = x + P_g sum_i gamma_i H_i^T R_i^-1 nu_i,

so shared step information is never double counted. Weighting rules: ``unit_information``
(``gamma_i = 1``: the centralised update), ``equal`` (``1 / N_active``),
``covariance_adaptive`` (inverse innovation-covariance traces, normalised over active
locals), ``information_gain`` (the Part 2 successor rule: each admitted local's Gaussian
information gain ``1/2 log det(I + L^T H^T R^+ H L)`` over the master prior ``P = L L^T``,
from ``thesisloc.models.information_allocation`` **unchanged**, normalised over admitted
locals; E0 until EXP-PED-16 is adjudicated) and ``observability_weighted``: the EQ-008/EQ-009
path, which feeds the interval transition Jacobian and each local's masked ``H``/``z`` to
``thesisloc`` ``DegreeOfObservabilityEstimator`` and ``fusion_correction_factors``
**unchanged** (no feedback).

EQ-008/EQ-009 boundary: the criterion is adopted from the Neusypin-school lineage, never
owned; in the tested implementation it is not representation-invariant end to end; the
frozen result is a bounded counterexample, not an impossibility theorem. The optional
**representation probe** runs the same filter with a likelihood-preserving change of
representation applied to what the weighting rule sees (a branch's measurement units, two
branches' units at once, the position-state units, an exactly duplicated row, or a row
permutation), while the fusion itself stays in the base representation, and records how
``gamma_i`` change. It is an illustration, not thesis evidence (SCIENTIFIC_FREEZE.md), and
never a new result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import Field
from thesisloc.models.information_allocation import (
    information_gain,
    information_gain_factors,
)
from thesisloc.models.observability import (
    DegreeOfObservabilityEstimator,
    fusion_correction_factors,
)

from thesisim.core.config import ConfigModel
from thesisim.estimation import pedestrian_model as pm
from thesisim.estimation.events import FixEvent, GnssEvent, HeadingEvent, StepEvent
from thesisim.estimation.interface import (
    EQ_BOUNDARY,
    Estimator,
    EstimatorOutput,
    EstimatorSpec,
    FloatArray,
    NisGate,
    StateComponent,
    position_outputs,
    wrap,
)
from thesisim.estimation.pedestrian import BLK005, PedestrianNoise
from thesisim.estimation.policies import ChannelPolicy, PolicyConfig
from thesisim.world.materials import quantity

ILLUSTRATION = "illustration — not thesis evidence; see SCIENTIFIC_FREEZE.md"
Weighting = Literal[
    "unit_information", "equal", "covariance_adaptive", "information_gain", "observability_weighted"
]
Transform = Literal[
    "branch_units", "heterogeneous_units", "position_state_units", "duplicate_row", "permute_rows"
]


class LocalSpec(ConfigModel):
    """One local filter: its name and absolute channels (``gnss``, model names,
    ``magnetometer``)."""

    name: str = Field(min_length=1)
    channels: tuple[str, ...] = Field(min_length=1)


class ProbeConfig(ConfigModel):
    """Likelihood-preserving re-representation seen by the weighting rule (illustration).

    ``branch_units`` scales ``local``'s rows by ``scale``; ``heterogeneous_units`` also scales
    ``second_local``'s rows by ``second_scale``; ``position_state_units`` rescales the position
    states by ``scale``; ``duplicate_row`` appends an exact copy of ``local``'s first row
    (singular ``R``, modelled exactly); ``permute_rows`` reverses ``local``'s row order.
    """

    transform: Transform = "branch_units"
    local: str = "gnss"
    scale: float = Field(default=100.0, gt=0)
    second_local: str = "ble"
    second_scale: float = Field(default=0.01, gt=0)

    def tag(self) -> str:
        """Short unique tag used in probe estimator names and representations."""
        if self.transform == "heterogeneous_units":
            return (
                f"{self.transform}:{self.local}:{self.scale:g}:"
                f"{self.second_local}:{self.second_scale:g}"
            )
        if self.transform in ("duplicate_row", "permute_rows"):
            return f"{self.transform}:{self.local}"
        return f"{self.transform}:{self.local}:{self.scale:g}"


class FederatedConfig(ConfigModel):
    """Federated estimator configuration (declared defaults in ``presets/estimation.yaml``)."""

    kind: Literal["federated"] = "federated"
    name: str = Field(min_length=1)
    locals: tuple[LocalSpec, ...] = Field(min_length=2)
    weighting: Weighting = "unit_information"
    fusion_period_s: float = Field(default=1.0, gt=0, le=60)
    do_order_window: int = Field(default=pm.DIM, ge=1, le=100)
    do_moment_window: int = Field(default=20, ge=1, le=1000)
    probe: ProbeConfig | None = None
    probes: tuple[ProbeConfig, ...] = ()
    use_zaru: bool = True
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    gate: NisGate = Field(default_factory=NisGate)
    noise: PedestrianNoise


@dataclass(slots=True)
class _Buffered:
    z: FloatArray
    h: FloatArray
    r: FloatArray
    angular: tuple[int, ...]


@dataclass(slots=True)
class _Local:
    spec: LocalSpec
    x: FloatArray
    p: FloatArray
    buffer: dict[str, _Buffered] = field(default_factory=dict)
    do: DegreeOfObservabilityEstimator | None = None


class FederatedFilter(Estimator):
    """Safe-fusion federated filter with selectable weighting and optional probe."""

    def __init__(
        self,
        config: FederatedConfig,
        policy: ChannelPolicy,
        label: str,
        representation: str = "base",
    ) -> None:
        self.config, self.policy = config, policy
        self.name, self.label = config.name, label
        self.oracle = config.policy.kind == "oracle_labels"
        self.representation = representation
        n = config.noise
        self.noise = n.step_noise()
        self.gnss_floor = quantity(n.gnss_sigma_floor, "m", positive=True)
        self.fix_sigma = quantity(n.fix_sigma_default, "m", positive=True)
        self.heading_var = quantity(n.heading_measurement, "rad", positive=True) ** 2
        self.zaru_var = quantity(n.zaru_measurement, "rad/s", positive=True) ** 2
        self.init_var = (
            quantity(n.initial_heading_disturbed, "rad", positive=True) ** 2,
            quantity(n.initial_scale, "1") ** 2,
            quantity(n.initial_bias, "rad/s") ** 2,
        )
        names = [s.name for s in config.locals]
        if len(set(names)) != len(names):
            raise ValueError("Local filter names must be unique")
        for probe in ((config.probe,) if config.probe else ()) + config.probes:
            used = (probe.local, probe.second_local)[
                : 2 if probe.transform == "heterogeneous_units" else 1
            ]
            for name in used:
                if name not in names:
                    raise ValueError(f"Probe local {name!r} is not a local filter")
        self.owner = {ch: s.name for s in config.locals for ch in s.channels}
        self.locals: list[_Local] = []
        self.initialised = False
        self.latest_heading: tuple[float, bool] | None = None
        self.last_pdr_heading: float | None = None
        self.next_epoch = config.fusion_period_s
        self.phi = np.eye(pm.DIM)
        self.diagnostic_rows: list[dict[str, Any]] = []

    def spec(self) -> EstimatorSpec:
        return EstimatorSpec(
            kind=f"federated/{self.config.weighting}",
            state=tuple(
                StateComponent(name=a, unit=b)
                for a, b in zip(pm.STATE_NAMES, pm.STATE_UNITS, strict=True)
            ),
            process_model="shared per-step PDR model (pedestrian_model.py)",
            measurement_models=tuple((s.name, "+".join(s.channels)) for s in self.config.locals),
            channels=("pdr", *self.owner, "zaru"),
            output_rate="fusion_epoch",
            notes=(EQ_BOUNDARY, BLK005)
            + ((ILLUSTRATION,) if self.representation != "base" else ()),
        )

    # -- events -----------------------------------------------------------------------------
    def consume(self, event: Any) -> list[EstimatorOutput]:
        outputs: list[EstimatorOutput] = []
        if self.initialised and event.time_s >= self.next_epoch:
            outputs.append(self._fuse(self.next_epoch))
            while self.next_epoch <= event.time_s:
                self.next_epoch += self.config.fusion_period_s
        if isinstance(event, HeadingEvent) and event.heading_rad is not None:
            self.latest_heading = (event.heading_rad, event.disturbed)
        if isinstance(event, StepEvent):
            dpsi = (
                0.0
                if self.last_pdr_heading is None
                else wrap(event.heading_rad - self.last_pdr_heading)
            )
            self.last_pdr_heading = event.heading_rad
            if self.initialised:
                self._predict(event.length_m, dpsi, event.interval_s)
            return outputs
        measurement = self._measurement(event)
        if measurement is None:
            return outputs
        channel, buffered = measurement
        if channel == "zaru":
            if self.initialised and self.config.use_zaru:
                self._shared_update(buffered)
            return outputs
        weight, _ = self.policy.weight(channel, event.time_s)
        if weight <= 0:
            return outputs
        buffered.r = buffered.r / weight
        if not self.initialised:
            if buffered.h.shape[0] == 2:
                self._start(buffered.z, buffered.r)
            return outputs
        local = self._local(self.owner[channel])
        local.buffer[channel] = buffered
        return outputs

    def _measurement(self, event: Any) -> tuple[str, _Buffered] | None:
        if isinstance(event, GnssEvent) and event.position and "gnss" in self.owner:
            sigma = max(float(event.sigma_m or self.fix_sigma), self.gnss_floor)
            return "gnss", _Buffered(
                np.asarray(event.position), pm.H_POSITION, np.eye(2) * sigma**2, ()
            )
        if isinstance(event, FixEvent) and event.source in self.owner:
            r = (
                np.asarray(event.covariance, dtype=float).reshape(2, 2)
                if event.covariance is not None
                else np.eye(2) * self.fix_sigma**2
            )
            if np.trace(r) <= 0:
                r = np.eye(2) * self.fix_sigma**2
            return event.source, _Buffered(np.asarray(event.position), pm.H_POSITION, r, ())
        if isinstance(event, HeadingEvent):
            if event.dwelling and event.yaw_rate_radps is not None:
                return "zaru", _Buffered(
                    np.array([event.yaw_rate_radps]), pm.H_BIAS, np.array([[self.zaru_var]]), ()
                )
            if (
                not event.dwelling
                and not event.disturbed
                and event.heading_rad is not None
                and "magnetometer" in self.owner
            ):
                return "magnetometer", _Buffered(
                    np.array([event.heading_rad]),
                    pm.H_HEADING,
                    np.array([[self.heading_var]]),
                    (0,),
                )
        return None

    def _local(self, name: str) -> _Local:
        return next(lf for lf in self.locals if lf.spec.name == name)

    # -- filter algebra ----------------------------------------------------------------------
    def _start(self, z: FloatArray, r: FloatArray) -> None:
        heading, disturbed = self.latest_heading or (self.last_pdr_heading or 0.0, True)
        var = self.init_var[0] if disturbed else self.heading_var
        if self.latest_heading is None:
            var = math.pi**2 / 3
        x = np.array([z[0], z[1], heading, 0.0, 0.0])
        p = pm.initial_covariance(r, var, self.init_var[1], self.init_var[2])
        self.x, self.p = x, p
        weighted = self.config.weighting == "observability_weighted"
        self.locals = [
            _Local(
                spec,
                x.copy(),
                p.copy(),
                do=DegreeOfObservabilityEstimator(
                    state_dim=pm.DIM,
                    order_window=self.config.do_order_window,
                    moment_window=self.config.do_moment_window,
                )
                if weighted
                else None,
            )
            for spec in self.config.locals
        ]
        self.initialised = True

    def _predict(self, length: float, dpsi: float, dt: float) -> None:
        f, q = pm.jacobians(self.x, length, dpsi, dt, self.noise)
        self.x = pm.propagate(self.x, length, dpsi, dt, 1.0)
        self.p = f @ self.p @ f.T + q
        self.phi = f @ self.phi
        for lf in self.locals:
            fl, ql = pm.jacobians(lf.x, length, dpsi, dt, self.noise)
            lf.x = pm.propagate(lf.x, length, dpsi, dt, 1.0)
            lf.p = fl @ lf.p @ fl.T + ql

    def _shared_update(self, m: _Buffered) -> None:
        open_gate = NisGate(enabled=False)
        self.x, self.p, _ = pm.gated_update(
            self.x, self.p, m.z, m.h, m.r, self.config.gate, m.angular
        )
        for lf in self.locals:
            lf.x, lf.p, _ = pm.gated_update(lf.x, lf.p, m.z, m.h, m.r, open_gate, m.angular)

    def _stack(self, lf: _Local) -> tuple[FloatArray, FloatArray, FloatArray, tuple[int, ...]]:
        if not lf.buffer:
            return np.zeros(0), np.zeros((0, pm.DIM)), np.zeros((0, 0)), ()
        zs, hs, rs, angular, offset = [], [], [], [], 0
        for key in sorted(lf.buffer):
            m = lf.buffer[key]
            zs.append(m.z)
            hs.append(m.h)
            rs.append(m.r)
            angular += [offset + a for a in m.angular]
            offset += m.z.size
        r = np.zeros((offset, offset))
        i = 0
        for block in rs:
            k = block.shape[0]
            r[i : i + k, i : i + k] = block
            i += k
        return np.concatenate(zs), np.vstack(hs), r, tuple(angular)

    def _represent(
        self, lf: _Local, h: FloatArray, z: FloatArray, r: FloatArray | None = None
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        """What the weighting rule sees: (F, H, z, R, fused x, master P) in the probe
        representation (the base quantities when there is no probe)."""
        probe = self.config.probe
        phi, x, p = self.phi, self.x, self.p
        r = np.zeros((h.shape[0], h.shape[0])) if r is None else r
        if probe is None or self.representation == "base":
            return phi, h, z, r, x, p
        c = probe.scale
        if probe.transform == "position_state_units":
            t = np.diag([c, c, 1.0, 1.0, 1.0])
            t_inv = np.diag([1 / c, 1 / c, 1.0, 1.0, 1.0])
            return t @ phi @ t_inv, h @ t_inv, z, r, t @ x, t @ p @ t.T
        name = lf.spec.name
        if probe.transform == "heterogeneous_units" and name == probe.second_local:
            k = probe.second_scale
            return phi, k * h, k * z, k * k * r, x, p
        if name != probe.local or h.shape[0] == 0:
            return phi, h, z, r, x, p
        if probe.transform == "duplicate_row":
            m = h.shape[0]
            rd = np.zeros((m + 1, m + 1))
            rd[:m, :m] = r
            rd[:m, m] = r[:, 0]
            rd[m, :m] = r[0, :]
            rd[m, m] = r[0, 0]
            return phi, np.vstack([h, h[:1]]), np.append(z, z[0]), rd, x, p
        if probe.transform == "permute_rows":
            idx = np.arange(h.shape[0])[::-1]
            return phi, h[idx], z[idx], r[np.ix_(idx, idx)], x, p
        return phi, c * h, c * z, c * c * r, x, p

    def _fuse(self, time_s: float) -> EstimatorOutput:
        stacks = [self._stack(lf) for lf in self.locals]
        active = [z.size > 0 for z, _, _, _ in stacks]
        innovations: list[FloatArray | None] = []
        admitted: list[bool] = []
        updates: list[str] = []
        rejections: list[str] = []
        nis_records: list[tuple[str, float, int]] = []
        for lf, (z, h, r, ang), on in zip(self.locals, stacks, active, strict=True):
            if not on:
                innovations.append(None)
                admitted.append(False)
                continue
            nu = z - h @ self.x
            for row in ang:
                nu[row] = wrap(float(nu[row]))
            s = h @ self.p @ h.T + r
            nis = float(nu @ np.linalg.solve(s, nu))
            ok = not (self.config.gate.enabled and nis > self.config.gate.threshold(z.size))
            nis_records.append((lf.spec.name, nis, int(z.size)))
            (updates if ok else rejections).append(lf.spec.name)
            innovations.append(nu)
            admitted.append(ok)
        gammas, extra = self._weights(stacks, admitted)
        info = np.linalg.inv(self.p)
        drive = np.zeros(pm.DIM)
        for g, (z, h, r, _), nu, ok in zip(gammas, stacks, innovations, admitted, strict=True):
            if not ok or nu is None:
                continue
            r_inv = np.linalg.inv(r)
            info = info + g * h.T @ r_inv @ h
            drive = drive + g * h.T @ r_inv @ nu
        p_g = np.linalg.inv(info)
        self.x = self.x + p_g @ drive
        self.x[pm.PSI] = wrap(float(self.x[pm.PSI]))
        self.p = 0.5 * (p_g + p_g.T)
        local_diag = {}
        open_gate = NisGate(enabled=False)
        for lf, (z, h, r, ang), ok in zip(self.locals, stacks, admitted, strict=True):
            if ok:
                lf.x, lf.p, _ = pm.gated_update(lf.x, lf.p, z, h, r, open_gate, ang)
            local_diag[lf.spec.name] = dict(cov_trace=float(np.trace(lf.p)), active=bool(ok))
            lf.buffer.clear()
        self.phi = np.eye(pm.DIM)
        diagnostics: dict[str, Any] = dict(
            weighting=self.config.weighting,
            representation=self.representation,
            gamma={lf.spec.name: float(g) for lf, g in zip(self.locals, gammas, strict=True)},
            local=local_diag,
            **extra,
        )
        if self.representation != "base":
            diagnostics["label"] = ILLUSTRATION
        return position_outputs(
            self.name,
            self.label,
            time_s,
            self.x,
            self.p,
            updates=tuple(updates),
            rejections=tuple(rejections),
            nis=tuple(nis_records),
            diagnostics=diagnostics,
            layer="filter" if self.representation == "base" else "probe",
        )

    def _weights(
        self,
        stacks: list[tuple[FloatArray, FloatArray, FloatArray, tuple[int, ...]]],
        admitted: list[bool],
    ) -> tuple[list[float], dict[str, Any]]:
        rule = self.config.weighting
        n = len(self.locals)
        if rule == "unit_information":
            return [1.0] * n, {}
        if rule == "equal":
            k = sum(admitted)
            return [1.0 / k if ok else 0.0 for ok in admitted] if k else [0.0] * n, {}
        if rule == "covariance_adaptive":
            scores = []
            for lf, (z, h, r, _), ok in zip(self.locals, stacks, admitted, strict=True):
                if not ok:
                    scores.append(0.0)
                    continue
                _, hr, _, rr, _, pr = self._represent(lf, h, z, r)
                s = hr @ pr @ hr.T + rr
                scores.append(1.0 / max(float(np.trace(s)), 1e-12))
            total = sum(scores)
            return [v / total if total else 0.0 for v in scores], {}
        if rule == "information_gain":
            gains: dict[str, float] = {}
            for lf, (z, h, r, _), ok in zip(self.locals, stacks, admitted, strict=True):
                if ok:
                    _, hr, _, rr, _, pr = self._represent(lf, h, z, r)
                    gains[lf.spec.name] = information_gain(pr, hr, rr)
            factors = information_gain_factors(gains)
            return [factors.get(lf.spec.name, 0.0) for lf in self.locals], dict(
                information_gain=gains
            )
        lambdas: list[float] = []
        rows = []
        for lf, (z, h, _, _), ok in zip(self.locals, stacks, admitted, strict=True):
            hm, zm = (h, z) if ok else (np.zeros((0, pm.DIM)), np.zeros(0))
            phi, hr, zr, _, xr, _ = self._represent(lf, hm, zm)
            assert lf.do is not None
            lf.do.push(phi, hr, zr)
            d, lam, rank = lf.do.analyze(xr)
            lambdas.append(float(lam))
            rows.append((lf.spec.name, [float(v) for v in d], float(lam), int(rank), bool(ok)))
        gammas, fallback = fusion_correction_factors(lambdas, feedback=False)
        for (name, d, lam, rank, ok), g in zip(rows, gammas, strict=True):
            self.diagnostic_rows.append(
                dict(
                    estimator=self.name,
                    representation=self.representation,
                    time_s=self.next_epoch,
                    local=name,
                    active=ok,
                    rank=rank,
                    D=d,
                    lambda_=lam,
                    gamma=float(g),
                    fallback=bool(fallback),
                    label=ILLUSTRATION if self.representation != "base" else EQ_BOUNDARY,
                )
            )
        return [float(g) for g in gammas], dict(
            lambda_={r[0]: r[2] for r in rows},
            gamma_fallback=bool(fallback),
            obs_rank={r[0]: r[3] for r in rows},
        )
