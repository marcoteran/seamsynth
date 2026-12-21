"""Causal consistency-anchored admission state for MECH-9BD-01.

This module contains only the scalar backward recursions and gate from the
frozen Step 9B.D specification. It has no access to truth, scenario labels,
dropout scripts, future measurements, or observability-degree scores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AdmissionStep:
    """One local filter's causal admission result at the current step."""

    gamma: float
    u_bar: float
    epsilon: float | None
    measurement_dof: int
    accumulated_dof: float
    gate_open: bool
    active: bool
    full_rank: bool


class ConsistencyAdmissionController:
    """Decayed NIS/DOF consistency admission for disjoint information increments."""

    def __init__(
        self,
        local_names: tuple[str, ...],
        *,
        rho: float,
        gamma_min: float,
        min_accumulated_dof: float,
        rank_gate_enabled: bool = True,
    ):
        if not local_names or len(set(local_names)) != len(local_names):
            raise ValueError("local_names must be non-empty and unique")
        if not np.isfinite(rho) or not 0.0 < rho < 1.0:
            raise ValueError("rho must be finite and strictly between 0 and 1")
        if not np.isfinite(gamma_min) or not 0.0 < gamma_min <= 1.0:
            raise ValueError("gamma_min must be finite and in (0, 1]")
        if (
            not np.isfinite(min_accumulated_dof)
            or float(min_accumulated_dof) < 0.0
        ):
            raise ValueError("min_accumulated_dof must be finite and non-negative")
        if not isinstance(rank_gate_enabled, bool):
            raise ValueError("rank_gate_enabled must be Boolean")
        self.local_names = local_names
        self.rho = float(rho)
        self.gamma_min = float(gamma_min)
        self.min_accumulated_dof = float(min_accumulated_dof)
        self.rank_gate_enabled = rank_gate_enabled
        self._a = {name: 0.0 for name in local_names}
        self._b = {name: 0.0 for name in local_names}

    def update(
        self,
        name: str,
        *,
        epsilon: float | None,
        measurement_dof: int,
        active: bool,
        full_rank: bool,
    ) -> AdmissionStep:
        """Advance one local recursion from the current increment and past state."""
        if name not in self._a:
            raise KeyError(f"unknown local filter {name!r}")
        if not isinstance(active, bool) or not isinstance(full_rank, bool):
            raise ValueError("active and full_rank must be Boolean")
        if isinstance(measurement_dof, bool) or int(measurement_dof) != measurement_dof:
            raise ValueError("measurement_dof must be an integer")
        dof = int(measurement_dof)
        if active:
            if dof <= 0:
                raise ValueError("an active increment requires positive measurement_dof")
            if epsilon is None or not np.isfinite(epsilon) or float(epsilon) < 0.0:
                raise ValueError("an active increment requires finite non-negative epsilon")
        elif dof != 0 or epsilon is not None:
            raise ValueError("an inactive increment requires dof=0 and epsilon=None")

        a = self.rho * self._a[name]
        b = self.rho * self._b[name]
        if active:
            a += float(epsilon)
            b += float(dof)
        self._a[name] = a
        self._b[name] = b

        u_bar = a / b if b > 0.0 else 1.0
        gate_open = bool(
            active
            and b >= self.min_accumulated_dof
            and (full_rank or not self.rank_gate_enabled)
        )
        gamma = (
            float(np.clip(1.0 / max(u_bar, np.finfo(float).tiny), self.gamma_min, 1.0))
            if gate_open
            else 1.0
        )
        return AdmissionStep(
            gamma=gamma,
            u_bar=float(u_bar),
            epsilon=None if epsilon is None else float(epsilon),
            measurement_dof=dof,
            accumulated_dof=float(b),
            gate_open=gate_open,
            active=active,
            full_rank=full_rank,
        )
