"""Map-constrained particle filter on the pedestrian step model (REQ-EST-031, ADR-053).

Particles ``[x, y, psi, s, b]`` are propagated per detected step with sampled step-model
noise. A particle whose step segment crosses non-traversable geometry (walls, windows,
closed doors; optionally furniture) has its weight multiplied by ``crossing_factor``
(``0`` kills it); a particle that leaves the walkable area (building floors and outdoor
walkable polygons) is multiplied by ``outside_factor``. If every weight would vanish, the
constraint is skipped for that step and ``map_conflict`` is recorded.

Weights follow the Gaussian likelihood of admitted absolute updates (positions, wrapped
heading, zero angular rate). Systematic resampling reuses
``thesisloc.filters.pf.systematic_resample`` unchanged when ``N_eff < N / 2``, with its
uniform draw from a named stream. Optional roughening adds Gaussian jitter after
resampling. The floor plan is S1 map knowledge, not truth.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import shapely
from shapely import union_all
from thesisloc.filters.pf import systematic_resample

from thesisim.core.rng import RandomStreams
from thesisim.estimation import pedestrian_model as pm
from thesisim.estimation.interface import FloatArray, NisGate, wrap
from thesisim.estimation.pedestrian import FilterConfig, ParticleConfig, PedestrianFilter
from thesisim.estimation.policies import ChannelPolicy
from thesisim.world.composition import World
from thesisim.world.geometry import obstacles


class MapConstraint:
    """Prepared obstacle and walkable geometry of a composed world (ENU metres)."""

    def __init__(self, world: World, mode: str) -> None:
        blocked = []
        for plan in world.buildings:
            solid_ids = {s.id for s in plan.solids}
            for key, geometry in obstacles(plan).items():
                if mode == "walls_and_solids" or key not in solid_ids:
                    blocked.append(geometry)
        self.blocked = union_all(blocked)
        self.walkable = union_all(
            [b.footprint.shape() for b in world.buildings]
            + [p.shape() for p in world.outdoor.walkable]
        )
        shapely.prepare(self.blocked)
        shapely.prepare(self.walkable)

    def factors(
        self, start: FloatArray, end: FloatArray, crossing: float, outside: float
    ) -> FloatArray:
        """Per-particle weight factor for steps ``start -> end`` (N x 2 each)."""
        lines = shapely.linestrings(np.stack([start, end], axis=1))
        crossed = shapely.intersects(self.blocked, lines)
        inside = shapely.contains_xy(self.walkable, end[:, 0], end[:, 1])
        factor = np.where(crossed, crossing, 1.0)
        return np.asarray(np.where(inside, factor, factor * outside), dtype=np.float64)


class MapParticleFilter(PedestrianFilter):
    """Bootstrap SIR filter with map matching; the particle cloud is displayable."""

    def __init__(
        self,
        config: FilterConfig,
        policy: ChannelPolicy,
        label: str,
        world: World | None,
        seed: int,
    ) -> None:
        super().__init__(config, policy, label)
        particles: ParticleConfig = config.particles
        self.pconfig = particles
        self.map = (
            MapConstraint(world, particles.constraint)
            if world is not None and particles.constraint != "none"
            else None
        )
        streams = RandomStreams(seed)
        base = f"estimation/pf_{config.name.replace(' ', '_').replace('[', '').replace(']', '')}"
        self.rng_init = streams.generator(f"{base}/init")
        self.rng_process = streams.generator(f"{base}/process")
        self.rng_resample = streams.generator(f"{base}/resampling")
        self.rng_rough = streams.generator(f"{base}/roughening")
        self.n = particles.particles
        self.conflicts = 0
        self.resampled = 0
        self.cloud: list[dict[str, Any]] = []
        self.outputs = 0

    def start(self, x: FloatArray, p: FloatArray) -> None:
        self.particles = self.rng_init.multivariate_normal(x, p, size=self.n, method="cholesky")
        self.particles[:, pm.PSI] = (self.particles[:, pm.PSI] + math.pi) % math.tau - math.pi
        self.weights = np.full(self.n, 1.0 / self.n)

    def predict(self, length: float, dpsi: float, dt: float) -> None:
        noise = self.noise
        draws = self.rng_process.standard_normal((self.n, 4))
        p = self.particles
        start = p[:, :2].copy()
        p[:, pm.BIAS] += math.sqrt(noise.bias_walk * max(dt, 0.0)) * draws[:, 3]
        p[:, pm.SCALE] += math.sqrt(noise.scale_walk) * draws[:, 2]
        psi = p[:, pm.PSI] + dpsi - p[:, pm.BIAS] * dt + noise.sigma_heading_rad * draws[:, 1]
        psi = (psi + math.pi) % math.tau - math.pi
        d = (1.0 + p[:, pm.SCALE]) * (length + noise.sigma_length_m * draws[:, 0])
        p[:, 0] += d * np.cos(psi)
        p[:, 1] += d * np.sin(psi)
        p[:, pm.PSI] = psi
        if self.map is not None:
            factor = self.map.factors(
                start, p[:, :2], self.pconfig.crossing_factor, self.pconfig.outside_factor
            )
            weights = self.weights * factor
            if weights.sum() > 0:
                self.weights = weights / weights.sum()
            else:
                self.conflicts += 1
        self._resample_if_needed()

    def update(
        self, z: FloatArray, h: FloatArray, r: FloatArray, angular: tuple[int, ...], gate: NisGate
    ) -> tuple[bool, float, int]:
        x, p = self.moments()
        innovation = z - h @ x
        for row in angular:
            innovation[row] = wrap(float(innovation[row]))
        s = h @ p @ h.T + r
        nis = float(innovation @ np.linalg.solve(s, innovation))
        dof = int(z.size)
        if gate.enabled and nis > gate.threshold(dof):
            return False, nis, dof
        residuals = z[None, :] - self.particles @ h.T
        for row in angular:
            residuals[:, row] = (residuals[:, row] + math.pi) % math.tau - math.pi
        solved = np.linalg.solve(r, residuals.T).T
        log_w = np.log(self.weights + 1e-300) - 0.5 * np.sum(residuals * solved, axis=1)
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        self.weights = w / w.sum()
        self._resample_if_needed()
        return True, nis, dof

    def _resample_if_needed(self) -> None:
        n_eff = 1.0 / float(np.sum(self.weights**2))
        if n_eff >= self.n / 2.0:
            return
        indices = systematic_resample(self.weights, float(self.rng_resample.uniform()))
        self.particles = self.particles[indices]
        self.weights = np.full(self.n, 1.0 / self.n)
        self.resampled += 1
        if self.pconfig.roughening > 0:
            spread = self.particles.max(axis=0) - self.particles.min(axis=0)
            sigma = self.pconfig.roughening * spread * self.n ** (-1.0 / pm.DIM)
            self.particles = (
                self.particles + self.rng_rough.standard_normal(self.particles.shape) * sigma
            )
            self.particles[:, pm.PSI] = (self.particles[:, pm.PSI] + math.pi) % math.tau - math.pi

    def moments(self) -> tuple[FloatArray, FloatArray]:
        w = self.weights
        mean = w @ self.particles
        mean[pm.PSI] = math.atan2(
            float(w @ np.sin(self.particles[:, pm.PSI])),
            float(w @ np.cos(self.particles[:, pm.PSI])),
        )
        dev = self.particles - mean
        dev[:, pm.PSI] = (dev[:, pm.PSI] + math.pi) % math.tau - math.pi
        cov = dev.T @ (w[:, None] * dev)
        return mean, 0.5 * (cov + cov.T)

    def output(
        self,
        time_s: float,
        updates: tuple[str, ...],
        rejections: tuple[str, ...],
        nis: tuple[tuple[str, float, int], ...],
        decision: str | None = None,
    ) -> Any:
        out = super().output(time_s, updates, rejections, nis, decision)
        self.outputs += 1
        every = self.pconfig.cloud_every
        if every and self.outputs % every == 0:
            self.cloud.append(
                dict(
                    estimator=self.name,
                    time_s=time_s,
                    x=self.particles[:, 0].tolist(),
                    y=self.particles[:, 1].tolist(),
                    weight=self.weights.tolist(),
                )
            )
        return out

    def extra(self) -> dict[str, Any]:
        return dict(
            n_eff=1.0 / float(np.sum(self.weights**2)),
            map_conflicts=self.conflicts,
            resamplings=self.resampled,
        )
