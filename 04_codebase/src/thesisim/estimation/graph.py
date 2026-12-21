"""Native pedestrian fixed-lag factor graph (REQ-EST-035..042, ADR-056).

The thesis ``SlidingWindowWnlsSolver`` hard-codes vehicle motion factors and has no public
factor-insertion API (ADR-005), so the pedestrian factors live in this separately named
graph. Nodes ``[x, y, psi]`` are created at each detected step and at each dwell epoch.
Factors (residuals ``r``, whitened by the Cholesky factor of their information):

- prior: ``x - m`` on the first node (first fix and heading), later the marginal prior;
- PDR between: ``[x_j - x_i - L cos psi_j, y_j - y_i - L sin psi_j, psi_j - psi_i - dpsi]``;
- stationary (dwell): ``[x_j - x_i, y_j - y_i, psi_j - psi_i - omega dt]``;
- GNSS and model position unaries ``p_j - z`` with a Huber or Cauchy robust loss (IRLS on
  the whitened norm);
- magnetometer heading ``psi_j - z`` (wrapped; BLK-005 flag);
- optional door-crossing landmarks: a position unary at the nearest building entrance when
  the context decision switches between indoor and outdoor (map knowledge, no truth).

Absolute measurements attach to the latest node (at most one step earlier than the
measurement; an approximation recorded in KNOWN_LIMITATIONS). Gauss-Newton with a small
Levenberg damping solves the window; the oldest node is marginalised with the thesis
``schur_complement`` (generic algebra, reused unchanged) when the window exceeds ``W``.

Two layers are produced: the **filtering** estimate of the newest node after each solve,
and the **smoothed** estimate of the node ``lag`` nodes back (``<name> (smoothed)``). The
graph panel data (nodes, factors by type, marginal covariances of the newest and lagged
nodes) ride in each filtering output's diagnostics. The panel also carries the residuals by
factor type at the solution (REQ-FIG-024): ``residual_cost[kind]`` is the robust-weighted
``sum w ||L^T r||^2`` of that type (the per-type sums add up to ``cost``; no factor 1/2) and
``residual_sq[kind]`` the unweighted ``sum ||L^T r||^2`` (equal to ``residual_cost`` for
non-robust types); the factor count per type is ``factors[kind]``. They are computed by a
read-only pass over the solved window after the solve, so the estimates are unchanged. The
optional GTSAM iSAM2 backend is unavailable on this target (BLK-001); the author approved
closing M6 without it.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import Field
from thesisloc.factor_graphs.solver import schur_complement

from thesisim.core.config import ConfigModel
from thesisim.estimation.events import FixEvent, GnssEvent, HeadingEvent, StepEvent
from thesisim.estimation.interface import (
    Estimator,
    EstimatorOutput,
    EstimatorSpec,
    FloatArray,
    StateComponent,
    wrap,
)
from thesisim.estimation.pedestrian import BLK005, PedestrianNoise
from thesisim.estimation.policies import ChannelPolicy, ContextSource, PolicyConfig
from thesisim.world.composition import World
from thesisim.world.materials import quantity

NODE = 3


class GraphConfig(ConfigModel):
    """Window, lag, robust loss, solver limits and optional door landmarks."""

    kind: Literal["factor_graph"] = "factor_graph"
    name: str = Field(min_length=1)
    sources: tuple[str, ...] = ("gnss",)
    window: int = Field(default=20, ge=2, le=500)
    lag: int = Field(default=10, ge=1, le=499)
    robust_loss: Literal["identity", "huber", "cauchy"] = "huber"
    huber_constant: float = Field(default=1.345, gt=0)
    cauchy_constant: float = Field(default=2.3849, gt=0)
    max_iterations: int = Field(default=10, ge=1, le=100)
    tolerance: float = Field(default=1e-4, gt=0)
    damping: float = Field(default=1e-6, ge=0)
    use_heading: bool = True
    door_factors: bool = False
    door_sigma_m: float = Field(default=2.0, gt=0)
    stationary_sigma_m: float = Field(default=0.05, gt=0)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    noise: PedestrianNoise


@dataclass(slots=True)
class Factor:
    """One factor on one or two nodes (global node ids)."""

    kind: str
    nodes: tuple[int, ...]
    information: FloatArray
    data: tuple[float, ...]
    robust: bool = False
    _root: FloatArray | None = None

    @property
    def root(self) -> FloatArray:
        """Cached transposed Cholesky factor ``L^T`` of the information (whitening)."""
        if self._root is None:
            self._root = np.linalg.cholesky(self.information).T
        return self._root

    def residual(self, values: dict[int, FloatArray]) -> tuple[FloatArray, list[FloatArray]]:
        """Unwhitened residual and Jacobians with respect to each node."""
        if self.kind == "prior":
            x = values[self.nodes[0]]
            r = x - np.asarray(self.data)
            r[2] = wrap(float(r[2]))
            return r, [np.eye(NODE)]
        if self.kind in ("between", "stationary"):
            xi, xj = values[self.nodes[0]], values[self.nodes[1]]
            if self.kind == "between":
                length, dpsi = self.data
                c, s = math.cos(xj[2]), math.sin(xj[2])
                r = np.array(
                    [
                        xj[0] - xi[0] - length * c,
                        xj[1] - xi[1] - length * s,
                        wrap(xj[2] - xi[2] - dpsi),
                    ]
                )
                jj = np.array([[1.0, 0, length * s], [0, 1.0, -length * c], [0, 0, 1.0]])
            else:
                (dpsi,) = self.data
                r = np.array([xj[0] - xi[0], xj[1] - xi[1], wrap(xj[2] - xi[2] - dpsi)])
                jj = np.eye(NODE)
            return r, [-np.eye(NODE), jj]
        x = values[self.nodes[0]]
        if self.kind in ("position", "door"):
            return x[:2] - np.asarray(self.data), [np.array([[1.0, 0, 0], [0, 1.0, 0]])]
        return np.array([wrap(x[2] - self.data[0])]), [np.array([[0, 0, 1.0]])]


class FactorGraphSmoother(Estimator):
    """Fixed-lag pedestrian smoother with filtering and smoothed layers."""

    def __init__(
        self,
        config: GraphConfig,
        policy: ChannelPolicy,
        label: str,
        world: World | None,
        context: ContextSource | None,
    ) -> None:
        if config.lag >= config.window:
            raise ValueError("Factor-graph lag must be smaller than the window")
        self.config, self.policy = config, policy
        self.name, self.label = config.name, label
        self.oracle = config.policy.kind == "oracle_labels"
        n = config.noise
        self.sigma_length = quantity(n.sigma_length, "m", positive=True)
        self.sigma_heading = quantity(n.sigma_heading_step, "rad", positive=True)
        self.gnss_floor = quantity(n.gnss_sigma_floor, "m", positive=True)
        self.fix_sigma = quantity(n.fix_sigma_default, "m", positive=True)
        self.heading_var = quantity(n.heading_measurement, "rad", positive=True) ** 2
        self.disturbed_var = quantity(n.initial_heading_disturbed, "rad", positive=True) ** 2
        self.zaru_sigma = quantity(n.zaru_measurement, "rad/s", positive=True)
        self.context = context
        self.entrances = [
            np.asarray(a.center, dtype=float)
            for plan in (world.buildings if world is not None else ())
            for a in plan.apertures
            if a.id.endswith("-entrance")
        ]
        if config.door_factors and (context is None or not self.entrances):
            raise ValueError("Door factors need a context source and map entrances")
        self.values: dict[int, FloatArray] = {}
        self.times: dict[int, float] = {}
        self.order: list[int] = []
        self.factors: list[Factor] = []
        self.next_id = 0
        self.latest_heading: tuple[float, bool] | None = None
        self.last_pdr_heading: float | None = None
        self.last_context: str | None = None
        self.reported_smoothed: set[int] = set()
        self.marginalised = 0
        self.last_solve: dict[str, Any] = {}

    def spec(self) -> EstimatorSpec:
        return EstimatorSpec(
            kind="factor_graph/native",
            state=(
                StateComponent(name="x", unit="m"),
                StateComponent(name="y", unit="m"),
                StateComponent(name="psi", unit="rad"),
            ),
            process_model="PDR between and dwell stationary factors over step nodes",
            measurement_models=(
                ("gnss/model", f"position unary, {self.config.robust_loss} loss"),
                ("magnetometer", "heading unary (wrapped)"),
            ),
            channels=("pdr", *self.config.sources, "magnetometer", "zaru"),
            output_rate="step",
            notes=(BLK005, f"window {self.config.window}, lag {self.config.lag}"),
        )

    # -- graph construction ------------------------------------------------------------------
    def _add_node(self, value: FloatArray, time_s: float) -> int:
        node = self.next_id
        self.next_id += 1
        self.values[node] = value
        self.times[node] = time_s
        self.order.append(node)
        return node

    def _info(self, variances: tuple[float, ...] | FloatArray) -> FloatArray:
        cov = np.diag(variances) if np.ndim(variances) == 1 else np.asarray(variances)
        return np.asarray(np.linalg.inv(cov), dtype=float)

    def consume(self, event: Any) -> list[EstimatorOutput]:
        if isinstance(event, HeadingEvent) and event.heading_rad is not None:
            self.latest_heading = (event.heading_rad, event.disturbed)
        if isinstance(event, StepEvent):
            dpsi = (
                0.0
                if self.last_pdr_heading is None
                else wrap(event.heading_rad - self.last_pdr_heading)
            )
            self.last_pdr_heading = event.heading_rad
            if not self.order:
                return []
            last = self.order[-1]
            prev = self.values[last]
            psi = wrap(prev[2] + dpsi)
            guess = np.array(
                [
                    prev[0] + event.length_m * math.cos(psi),
                    prev[1] + event.length_m * math.sin(psi),
                    psi,
                ]
            )
            node = self._add_node(guess, event.time_s)
            self.factors.append(
                Factor(
                    "between",
                    (last, node),
                    self._info((self.sigma_length**2, self.sigma_length**2, self.sigma_heading**2)),
                    (event.length_m, dpsi),
                )
            )
            return self._door(event.time_s) + self._solve_and_report(event.time_s, True)
        absolute = self._absolute(event)
        if absolute is not None:
            channel, z, r = absolute
            weight, _ = self.policy.weight(channel, event.time_s)
            if weight <= 0:
                return []
            r = r / weight
            if not self.order:
                heading, var = (self.last_pdr_heading or 0.0), math.pi**2 / 3
                if self.latest_heading is not None:
                    heading = self.latest_heading[0]
                    var = self.disturbed_var if self.latest_heading[1] else self.heading_var
                node = self._add_node(np.array([z[0], z[1], heading]), event.time_s)
                cov = np.zeros((NODE, NODE))
                cov[:2, :2], cov[2, 2] = r, var
                self.factors.append(
                    Factor("prior", (node,), self._info(cov), (float(z[0]), float(z[1]), heading))
                )
                return self._solve_and_report(event.time_s, False)
            self.factors.append(
                Factor(
                    "position",
                    (self.order[-1],),
                    self._info(r),
                    (float(z[0]), float(z[1])),
                    robust=True,
                )
            )
            return self._solve_and_report(event.time_s, False, channel)
        if isinstance(event, HeadingEvent) and self.order:
            if event.dwelling and event.yaw_rate_radps is not None:
                last = self.order[-1]
                dt = event.time_s - self.times[last]
                prev = self.values[last]
                node = self._add_node(prev.copy(), event.time_s)
                s = self.config.stationary_sigma_m
                self.factors.append(
                    Factor(
                        "stationary",
                        (last, node),
                        self._info((s**2, s**2, (self.zaru_sigma * max(dt, 1e-3)) ** 2 + 1e-8)),
                        (event.yaw_rate_radps * dt,),
                    )
                )
                return self._solve_and_report(event.time_s, True)
            if (
                self.config.use_heading
                and not event.dwelling
                and not event.disturbed
                and event.heading_rad is not None
            ):
                self.factors.append(
                    Factor(
                        "heading",
                        (self.order[-1],),
                        np.array([[1.0 / self.heading_var]]),
                        (event.heading_rad,),
                        robust=True,
                    )
                )
                return self._solve_and_report(event.time_s, False, "magnetometer")
        return []

    def _absolute(self, event: Any) -> tuple[str, FloatArray, FloatArray] | None:
        if isinstance(event, GnssEvent) and event.position and "gnss" in self.config.sources:
            sigma = max(float(event.sigma_m or self.fix_sigma), self.gnss_floor)
            return "gnss", np.asarray(event.position), np.eye(2) * sigma**2
        if isinstance(event, FixEvent) and event.source in self.config.sources:
            r = (
                np.asarray(event.covariance, dtype=float).reshape(2, 2)
                if event.covariance is not None
                else np.eye(2) * self.fix_sigma**2
            )
            if np.trace(r) <= 0:
                r = np.eye(2) * self.fix_sigma**2
            return event.source, np.asarray(event.position), r
        return None

    def _door(self, time_s: float) -> list[EstimatorOutput]:
        if not self.config.door_factors or self.context is None:
            return []
        label, _ = self.context.decision(time_s)
        switched = (
            self.last_context in ("indoor", "outdoor")
            and label in ("indoor", "outdoor")
            and label != self.last_context
        )
        if label in ("indoor", "outdoor"):
            self.last_context = label
        if switched:
            node = self.order[-1]
            here = self.values[node][:2]
            door = min(self.entrances, key=lambda e: float(np.linalg.norm(e - here)))
            self.factors.append(
                Factor(
                    "door",
                    (node,),
                    np.eye(2) / self.config.door_sigma_m**2,
                    (float(door[0]), float(door[1])),
                    robust=True,
                )
            )
        return []

    # -- solving ---------------------------------------------------------------------------
    def _robust_weight(self, norm: float) -> float:
        loss = self.config.robust_loss
        if loss == "huber":
            k = self.config.huber_constant
            return 1.0 if norm <= k else k / norm
        if loss == "cauchy":
            c = self.config.cauchy_constant
            return 1.0 / (1.0 + (norm / c) ** 2)
        return 1.0

    def _linearise(
        self, factors: list[Factor], nodes: list[int]
    ) -> tuple[FloatArray, FloatArray, float]:
        index = {n: i for i, n in enumerate(nodes)}
        dim = NODE * len(nodes)
        a = np.zeros((dim, dim))
        b = np.zeros(dim)
        cost = 0.0
        for f in factors:
            r, jacs = f.residual(self.values)
            root = f.root
            rw = root @ r
            norm = float(np.linalg.norm(rw))
            w = self._robust_weight(norm) if f.robust else 1.0
            cost += w * norm**2
            blocks = [(index[n], root @ j) for n, j in zip(f.nodes, jacs, strict=True)]
            for i, ji in blocks:
                b[NODE * i : NODE * i + NODE] -= w * ji.T @ rw
                for k, jk in blocks:
                    a[NODE * i : NODE * i + NODE, NODE * k : NODE * k + NODE] += w * ji.T @ jk
        return a, b, cost

    def _solve(self) -> tuple[FloatArray, int, float]:
        iterations, cost = 0, math.inf
        a = np.eye(NODE)
        for iterations in range(1, self.config.max_iterations + 1):
            a, b, cost = self._linearise(self.factors, self.order)
            damped = a + self.config.damping * np.eye(a.shape[0])
            delta = np.linalg.solve(damped, b)
            for i, node in enumerate(self.order):
                v = self.values[node] + delta[NODE * i : NODE * i + NODE]
                v[2] = wrap(float(v[2]))
                self.values[node] = v
            if float(np.max(np.abs(delta))) < self.config.tolerance:
                break
        a, _, cost = self._linearise(self.factors, self.order)
        return np.linalg.inv(a + self.config.damping * np.eye(a.shape[0])), iterations, cost

    def _residuals_by_kind(self) -> tuple[dict[str, float], dict[str, float]]:
        """Robust-weighted and unweighted whitened squared residuals per factor type.

        A read-only pass over the current window at the current values: each term is
        computed exactly as in ``_linearise`` (``L^T r``, its Euclidean norm, the robust IRLS
        weight), so the per-type robust sums add up to the solver's total ``cost`` up to
        floating-point summation order. Nothing is mutated (the Cholesky root is cached
        already by the solve).

        Returns:
            ``(cost_by_kind, squared_by_kind)``: dimensionless ``sum w ||L^T r||^2`` and
            ``sum ||L^T r||^2`` per factor kind, keys sorted.
        """
        weighted: dict[str, float] = {}
        squared: dict[str, float] = {}
        for f in self.factors:
            r, _ = f.residual(self.values)
            norm = float(np.linalg.norm(f.root @ r))
            w = self._robust_weight(norm) if f.robust else 1.0
            weighted[f.kind] = weighted.get(f.kind, 0.0) + w * norm**2
            squared[f.kind] = squared.get(f.kind, 0.0) + norm**2
        return dict(sorted(weighted.items())), dict(sorted(squared.items()))

    def _marginalise(self) -> None:
        oldest, nxt = self.order[0], self.order[1]
        touching = [f for f in self.factors if oldest in f.nodes]
        a, b, _ = self._linearise(touching, [oldest, nxt])
        marginal, eta, _health = schur_complement(
            a, b, NODE, lam_00_floor=1e-12, marginal_floor=1e-9
        )
        cov = np.linalg.inv(marginal)
        mean = self.values[nxt] + cov @ eta
        mean[2] = wrap(float(mean[2]))
        self.factors = [f for f in self.factors if oldest not in f.nodes]
        self.factors.insert(0, Factor("prior", (nxt,), marginal, tuple(float(v) for v in mean)))
        self.order.pop(0)
        del self.values[oldest]
        del self.times[oldest]
        self.marginalised += 1

    def _solve_and_report(
        self, time_s: float, new_node: bool, channel: str | None = None
    ) -> list[EstimatorOutput]:
        while len(self.order) > self.config.window:
            self._marginalise()
        cov, iterations, cost = self._solve()
        newest = self.order[-1]
        k = len(self.order) - 1
        counts = Counter(f.kind for f in self.factors)
        lag_index = max(k - self.config.lag, 0)
        residual_cost, residual_sq = self._residuals_by_kind()
        panel = dict(
            nodes=len(self.order),
            factors=dict(sorted(counts.items())),
            iterations=iterations,
            cost=cost,
            residual_cost=residual_cost,
            residual_sq=residual_sq,
            marginalised=self.marginalised,
            newest_covariance=cov[NODE * k : NODE * k + NODE, NODE * k : NODE * k + NODE].tolist(),
            lagged_covariance=cov[
                NODE * lag_index : NODE * lag_index + NODE,
                NODE * lag_index : NODE * lag_index + NODE,
            ].tolist(),
        )
        if channel == "magnetometer":
            panel["flag"] = BLK005
        outputs = [
            self._output(
                newest,
                cov,
                k,
                time_s,
                "filter",
                panel,
                (channel,) if channel else ("pdr",) if new_node else (),
            )
        ]
        if new_node and k >= self.config.lag:
            node = self.order[lag_index]
            if node not in self.reported_smoothed:
                self.reported_smoothed.add(node)
                outputs.append(
                    self._output(node, cov, lag_index, self.times[node], "smoothed", {}, ())
                )
        return outputs

    def _output(
        self,
        node: int,
        cov: FloatArray,
        index: int,
        time_s: float,
        layer: str,
        diagnostics: dict[str, Any],
        updates: tuple[str, ...],
    ) -> EstimatorOutput:
        x = self.values[node]
        block = cov[NODE * index : NODE * index + NODE, NODE * index : NODE * index + NODE]
        name = self.name if layer == "filter" else f"{self.name} (smoothed)"
        return EstimatorOutput(
            estimator=name,
            label=self.label,
            time_s=time_s,
            position_enu_m=(float(x[0]), float(x[1])),
            covariance_m2=(
                float(block[0, 0]),
                float(block[0, 1]),
                float(block[1, 0]),
                float(block[1, 1]),
            ),
            state=tuple(float(v) for v in x),
            state_covariance=tuple(float(v) for v in block.ravel()),
            updates=updates,
            layer=layer,
            diagnostics=diagnostics,
            diverged=not bool(np.all(np.isfinite(x))),
        )

    def finish(self) -> list[EstimatorOutput]:
        """Final smoothed values of the nodes still unreported in the window."""
        if not self.order:
            return []
        cov, _, _ = self._solve()
        return [
            self._output(node, cov, i, self.times[node], "smoothed", {}, ())
            for i, node in enumerate(self.order)
            if node not in self.reported_smoothed
        ]
