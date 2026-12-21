"""Causal fixed-lag weighted nonlinear least-squares factor-graph solver.

The state at every measurement epoch is ``[x, y, theta, theta_dot, v, phi]``.
The solver uses realized timestamp differences, whitened factor residuals,
Nielsen Levenberg--Marquardt updates, Schur-complement marginalization, and a
block-banded Cholesky solve.  Identity, Huber, and Cauchy losses are implemented
as iteratively reweighted least squares on each factor's whitened residual norm.

This is an E0 implementation artifact for the EXP-FGO-06 comparator.  It makes
no factor-graph novelty or performance claim.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..filters.base import EstimatorStep
from ..models import vehicle
from .base import FactorGraphBackend
from .factors import (
    CHANNEL_FACTOR_TYPES,
    Factor,
    MagneticHeadingFactor,
    MotionFactor,
    PriorFactor,
    UwbRangeFactor,
)
from .variables import STATE_DIM, StateVariable

ROBUST_LOSSES: tuple[str, ...] = ("identity", "huber", "cauchy")
IMPLEMENTED_LOSSES: tuple[str, ...] = ROBUST_LOSSES
FATAL_FAILURE_TYPES: frozenset[str] = frozenset(
    {"cholesky_failure", "marginal_information_not_psd", "window_cost_nonfinite"}
)


def _as_tuple_matrix(value: np.ndarray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(item) for item in row) for row in np.asarray(value, dtype=float))


def _robust_weight_and_cost(norm: float, loss: str, constant: float) -> tuple[float, float]:
    """Return IRLS weight and rho(||r||) for a whitened factor residual."""
    if not math.isfinite(norm) or norm < 0.0:
        return 0.0, math.inf
    if loss == "identity":
        return 1.0, norm * norm
    if constant <= 0.0 or not math.isfinite(constant):
        raise ValueError("robust-loss constant must be finite and positive")
    if loss == "huber":
        if norm <= constant:
            return 1.0, norm * norm
        return constant / max(norm, np.finfo(float).tiny), 2.0 * constant * norm - constant**2
    if loss == "cauchy":
        ratio = norm / constant
        return 1.0 / (1.0 + ratio * ratio), constant**2 * math.log1p(ratio * ratio)
    raise ValueError(f"unknown robust loss {loss!r}")


def schur_complement(
    information: np.ndarray,
    eta: np.ndarray,
    marginalized_dim: int,
    *,
    lam_00_floor: float = 0.0,
    marginal_floor: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | bool]]:
    """Eliminate the leading block of a quadratic information form.

    ``information`` and ``eta`` encode ``0.5*delta.T*A*delta - eta.T*delta``.
    The returned health record is computed before the marginal floor is added,
    so regularization cannot hide an indefinite Schur complement.
    """
    matrix = np.asarray(information, dtype=float)
    vector = np.asarray(eta, dtype=float)
    d = int(marginalized_dim)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("information must be a square matrix")
    if vector.shape != (matrix.shape[0],) or not 0 < d < matrix.shape[0]:
        raise ValueError("eta shape and marginalized_dim must match information")
    if lam_00_floor < 0.0 or marginal_floor < 0.0:
        raise ValueError("Schur regularization floors must be non-negative")

    lam_00 = 0.5 * (matrix[:d, :d] + matrix[:d, :d].T)
    lam_00 = lam_00 + lam_00_floor * np.eye(d)
    lam_01 = matrix[:d, d:]
    lam_11 = matrix[d:, d:]
    solved_01 = np.linalg.solve(lam_00, lam_01)
    solved_eta = np.linalg.solve(lam_00, vector[:d])
    raw = lam_11 - lam_01.T @ solved_01
    eta_marginal = vector[d:] - lam_01.T @ solved_eta
    raw_symmetry_error = float(np.max(np.abs(raw - raw.T))) if raw.size else 0.0
    symmetric = 0.5 * (raw + raw.T)
    symmetry_error = float(np.max(np.abs(symmetric - symmetric.T))) if raw.size else 0.0
    eigenvalues = np.linalg.eigvalsh(symmetric)
    minimum = float(np.min(eigenvalues))
    mean_diagonal = float(np.mean(np.abs(np.diag(symmetric))))
    ratio = marginal_floor / max(mean_diagonal, np.finfo(float).tiny)
    regularized = symmetric + marginal_floor * np.eye(symmetric.shape[0])
    return regularized, eta_marginal, {
        "symmetry_error": symmetry_error,
        "raw_symmetry_error": raw_symmetry_error,
        "min_eigenvalue_before_regularization": minimum,
        "mean_abs_diagonal_before_regularization": mean_diagonal,
        "regularizer": float(marginal_floor),
        "regularizer_over_mean_diagonal": float(ratio),
        "psd_before_regularization": bool(minimum >= -1e-10),
    }


class SlidingWindowWnlsSolver(FactorGraphBackend):
    """Fixed-lag WNLS solver over the shared measurement stream."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        if self.window_length < 0:
            raise ValueError("window_length must be non-negative (zero means full history)")
        self.robust_loss = str(self.config.get("robust_loss", "identity"))
        if self.robust_loss not in ROBUST_LOSSES:
            raise ValueError(f"unknown robust loss {self.robust_loss!r}; valid: {ROBUST_LOSSES}")
        self.huber_constant = float(self.config.get("huber_constant", 1.345))
        self.cauchy_constant = float(self.config.get("cauchy_constant", 2.3849))
        self.sampling_time_s = float(self.config.get("sampling_time_s", 0.1))
        self.max_iterations = int(self.config.get("max_iterations", 25))
        self.tolerance = float(self.config.get("tolerance", 1e-9))
        self.q_w = np.asarray(self.config.get("q_w", (1e-3, 1e-2, 1e-4)), dtype=float)
        self.q_floor = float(self.config.get("q_floor", 1e-9))
        self.marginal_lam_00_floor = float(self.config.get("marginal_lam_00_floor", 1e-12))
        self.marginal_information_floor = float(
            self.config.get("marginal_information_floor", 1e-9)
        )
        self.r_variances: dict[str, tuple[float, ...]] = {
            "gnss": (4.0, 4.0),
            "rss": (9.0, 9.0),
            "imu": (1e-3, 1e-2),
            "odometer": (1e-2, 1e-3),
            "magnetometer": (1e-2,),
            **{
                key: tuple(float(item) for item in value)
                for key, value in self.config.get("r_variances", {}).items()
            },
        }
        self.enable_magnetometer = bool(self.config.get("enable_magnetometer", False))
        self.uwb_anchors = [
            (float(anchor[0]), float(anchor[1]))
            for anchor in self.config.get("uwb_anchors", [])
        ]
        self.uwb_range_variance = float(self.config.get("uwb_range_variance", 0.09))
        x0 = np.asarray(self.config.get("x0", np.zeros(STATE_DIM)), dtype=float)
        p0 = np.asarray(self.config.get("P0", np.ones(STATE_DIM)), dtype=float)
        if x0.shape != (STATE_DIM,):
            raise ValueError(f"x0 must have shape ({STATE_DIM},)")
        self._x0 = x0
        self._P0 = np.diag(p0) if p0.ndim == 1 else p0
        if self._P0.shape != (STATE_DIM, STATE_DIM):
            raise ValueError(f"P0 must have shape ({STATE_DIM},) or ({STATE_DIM}, {STATE_DIM})")
        self.variables: list[StateVariable] = []
        self.factors: list[Factor] = []
        self._prior_factor: PriorFactor | None = None
        self._motion_factors: list[MotionFactor] = []
        self._unary_aggregates: dict[int, dict[str, Any]] = {}
        self._extra_factors: list[Factor] = []
        self._step_count = 0
        self._last_time_s: float | None = None
        self._latest_covariance = self._P0.copy()
        self._pending_failure_types: list[str] = []
        self.marginalization_diagnostics: list[dict[str, float | bool | int]] = []
        self.last_diagnostics: dict[str, Any] = {}
        self.last_step: EstimatorStep | None = None

    @property
    def _loss_constant(self) -> float:
        return self.huber_constant if self.robust_loss == "huber" else self.cauchy_constant

    def add_step(
        self,
        measurement: dict[str, tuple[float, ...]],
        mask: dict[str, bool],
        meta: dict | None = None,
        *,
        time_s: float | None = None,
    ) -> None:
        k = self._step_count
        realized_time = float(k * self.sampling_time_s if time_s is None else time_s)
        if self._last_time_s is not None and realized_time < self._last_time_s:
            raise ValueError("measurement timestamps must be nondecreasing")
        dt = self.sampling_time_s if self._last_time_s is None else realized_time - self._last_time_s
        if self._last_time_s is not None and dt <= 0.0:
            raise ValueError("successive factor-graph timestamps must be strictly increasing")

        if not self.variables:
            estimate = self._x0.copy()
            prior = PriorFactor(
                steps=(k,), covariance=_as_tuple_matrix(self._P0), prior_mean=tuple(self._x0)
            )
            self.factors.append(prior)
            self._prior_factor = prior
        else:
            previous = np.asarray(self.variables[-1].estimate, dtype=float)
            estimate = vehicle.f_deterministic(previous, dt)
            process_covariance = vehicle.process_noise_Q(previous, dt, self.q_w, self.q_floor)
            motion = MotionFactor(
                steps=(k - 1, k),
                covariance=_as_tuple_matrix(process_covariance),
                sampling_time_s=dt,
            )
            self.factors.append(motion)
            self._motion_factors.append(motion)
        self.variables.append(
            StateVariable(step_index=k, time_s=realized_time, estimate=tuple(estimate))
        )
        for channel, factor_type in CHANNEL_FACTOR_TYPES.items():
            if not mask.get(channel, False) or channel not in measurement:
                continue
            variances = self.r_variances[channel]
            covariance = np.diag(np.asarray(variances, dtype=float))
            factor = factor_type(
                steps=(k,),
                covariance=_as_tuple_matrix(covariance),
                measurement=tuple(float(value) for value in measurement[channel]),
            )
            self.factors.append(factor)
            self._accumulate_unary_factor(k, factor)
        if (
            self.enable_magnetometer
            and mask.get("magnetometer", False)
            and "magnetometer" in measurement
        ):
            magnetic = MagneticHeadingFactor(
                steps=(k,),
                covariance=((self.r_variances["magnetometer"][0],),),
                measurement_rad=float(measurement["magnetometer"][0]),
            )
            self.factors.append(magnetic)
            self._extra_factors.append(magnetic)
        if self.uwb_anchors and mask.get("uwb", False) and "uwb" in measurement:
            anchor_indices = tuple((meta or {}).get("uwb_anchor_indices", ()))
            ranges = measurement["uwb"]
            if len(anchor_indices) != len(ranges):
                raise ValueError("UWB ranges and receiver-reported anchor indices must align")
            for anchor_index, range_m in zip(anchor_indices, ranges):
                uwb = UwbRangeFactor(
                    steps=(k,),
                    covariance=((self.uwb_range_variance,),),
                    range_m=float(range_m),
                    anchor_m=self.uwb_anchors[int(anchor_index)],
                )
                self.factors.append(uwb)
                self._extra_factors.append(uwb)
        self._step_count += 1
        self._last_time_s = realized_time
        if self.window_length and len(self.variables) > self.window_length:
            self._marginalize_oldest()

    def _accumulate_unary_factor(self, step: int, factor: Factor) -> None:
        """Aggregate a linear unary factor without changing the public graph."""
        h_matrix = factor._h_matrix()
        omega = factor.information_matrix()
        measurement = np.asarray(factor.measurement, dtype=float)
        aggregate = self._unary_aggregates.setdefault(
            step,
            {
                "information": np.zeros((STATE_DIM, STATE_DIM)),
                "eta_constant": np.zeros(STATE_DIM),
                "cost_constant": 0.0,
                "rows": 0,
            },
        )
        aggregate["information"] += h_matrix.T @ omega @ h_matrix
        aggregate["eta_constant"] += h_matrix.T @ omega @ measurement
        aggregate["cost_constant"] += float(measurement @ omega @ measurement)
        aggregate["rows"] += len(measurement)

    def _factor_linearization(
        self, factor: Factor, estimates: dict[int, np.ndarray]
    ) -> tuple[np.ndarray, list[np.ndarray], float]:
        states = [estimates[step] for step in factor.steps]
        residual = factor.residual(states)
        whiten = factor.sqrt_information().T
        whitened_residual = whiten @ residual
        norm = float(np.linalg.norm(whitened_residual))
        weight, cost = _robust_weight_and_cost(norm, self.robust_loss, self._loss_constant)
        scale = math.sqrt(weight)
        return scale * whitened_residual, [scale * whiten @ jac for jac in factor.jacobians(states)], cost

    def _assemble(
        self, factors: list[Factor], steps: list[int], estimates: dict[int, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Whitened/robustified dense ``(J, r, cost)`` for correctness fixtures."""
        width = len(steps) * STATE_DIM
        columns = {step: index * STATE_DIM for index, step in enumerate(steps)}
        rows_j: list[np.ndarray] = []
        rows_r: list[np.ndarray] = []
        cost = 0.0
        for factor in factors:
            residual, jacobians, factor_cost = self._factor_linearization(factor, estimates)
            block = np.zeros((len(residual), width))
            for step, jacobian in zip(factor.steps, jacobians):
                column = columns[step]
                block[:, column : column + STATE_DIM] = jacobian
            rows_j.append(block)
            rows_r.append(residual)
            cost += factor_cost
        if not rows_j:
            return np.empty((0, width)), np.empty(0), 0.0
        return np.vstack(rows_j), np.concatenate(rows_r), float(cost)

    def _normal_equations(
        self, steps: list[int], estimates: dict[int, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        if self.robust_loss == "identity":
            return self._normal_equations_identity(steps, estimates)
        width = len(steps) * STATE_DIM
        columns = {step: index * STATE_DIM for index, step in enumerate(steps)}
        information = np.zeros((width, width))
        eta = np.zeros(width)
        cost = 0.0
        residual_rows = 0
        for factor in self.factors:
            residual, jacobians, factor_cost = self._factor_linearization(factor, estimates)
            residual_rows += len(residual)
            cost += factor_cost
            blocks = [(columns[step], jacobian) for step, jacobian in zip(factor.steps, jacobians)]
            for left_column, left in blocks:
                eta[left_column : left_column + STATE_DIM] -= left.T @ residual
                for right_column, right in blocks:
                    information[
                        left_column : left_column + STATE_DIM,
                        right_column : right_column + STATE_DIM,
                    ] += left.T @ right
        return information, eta, float(cost), residual_rows

    def _normal_equations_identity(
        self, steps: list[int], estimates: dict[int, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        """Assemble the exact identity-loss normal equations blockwise.

        The generic whitening path remains the reference for fixtures and
        robust IRLS.  This path avoids constructing hundreds of tiny whitened
        arrays per iteration while evaluating the same quadratic products.
        """
        width = len(steps) * STATE_DIM
        columns = {step: index * STATE_DIM for index, step in enumerate(steps)}
        information = np.zeros((width, width))
        eta = np.zeros(width)
        cost = 0.0
        residual_rows = 0
        factors: list[Factor] = []
        if self._prior_factor is not None:
            factors.append(self._prior_factor)
        factors.extend(self._motion_factors)
        factors.extend(self._extra_factors)
        for factor in factors:
            omega = factor.information_matrix()
            residual_rows += omega.shape[0]
            if isinstance(factor, PriorFactor):
                (step,) = factor.steps
                column = columns[step]
                residual = estimates[step] - np.asarray(factor.prior_mean, dtype=float)
                information[
                    column : column + STATE_DIM, column : column + STATE_DIM
                ] += omega
                eta[column : column + STATE_DIM] -= omega @ residual
            elif isinstance(factor, MotionFactor):
                left_step, right_step = factor.steps
                left_column = columns[left_step]
                right_column = columns[right_step]
                left_state = estimates[left_step]
                right_state = estimates[right_step]
                transition = vehicle.f_deterministic(left_state, factor.sampling_time_s)
                residual = right_state - transition
                transition_jacobian = vehicle.jacobian_F(
                    left_state, factor.sampling_time_s
                )
                left_information = transition_jacobian.T @ omega
                information[
                    left_column : left_column + STATE_DIM,
                    left_column : left_column + STATE_DIM,
                ] += left_information @ transition_jacobian
                information[
                    left_column : left_column + STATE_DIM,
                    right_column : right_column + STATE_DIM,
                ] -= left_information
                information[
                    right_column : right_column + STATE_DIM,
                    left_column : left_column + STATE_DIM,
                ] -= omega @ transition_jacobian
                information[
                    right_column : right_column + STATE_DIM,
                    right_column : right_column + STATE_DIM,
                ] += omega
                eta[left_column : left_column + STATE_DIM] += left_information @ residual
                eta[right_column : right_column + STATE_DIM] -= omega @ residual
            else:
                states = [estimates[step] for step in factor.steps]
                residual = factor.residual(states)
                jacobians = factor.jacobians(states)
                for left_step, left in zip(factor.steps, jacobians):
                    left_column = columns[left_step]
                    eta[left_column : left_column + STATE_DIM] -= left.T @ omega @ residual
                    for right_step, right in zip(factor.steps, jacobians):
                        right_column = columns[right_step]
                        information[
                            left_column : left_column + STATE_DIM,
                            right_column : right_column + STATE_DIM,
                        ] += left.T @ omega @ right
            cost += float(residual @ omega @ residual)
        for step, aggregate in self._unary_aggregates.items():
            if step not in columns:
                continue
            column = columns[step]
            state = estimates[step]
            block = aggregate["information"]
            constant_eta = aggregate["eta_constant"]
            information[column : column + STATE_DIM, column : column + STATE_DIM] += block
            eta[column : column + STATE_DIM] += constant_eta - block @ state
            cost += float(
                state @ block @ state
                - 2.0 * state @ constant_eta
                + aggregate["cost_constant"]
            )
            residual_rows += int(aggregate["rows"])
        return information, eta, cost, residual_rows

    def _cost_only(self, estimates: dict[int, np.ndarray]) -> float:
        if self.robust_loss == "identity":
            return self._cost_only_identity(estimates)
        total = 0.0
        for factor in self.factors:
            states = [estimates[step] for step in factor.steps]
            residual = factor.residual(states)
            whitened = factor.sqrt_information().T @ residual
            _, cost = _robust_weight_and_cost(
                float(np.linalg.norm(whitened)), self.robust_loss, self._loss_constant
            )
            total += cost
        return float(total)

    def _cost_only_identity(self, estimates: dict[int, np.ndarray]) -> float:
        total = 0.0
        factors: list[Factor] = []
        if self._prior_factor is not None:
            factors.append(self._prior_factor)
        factors.extend(self._motion_factors)
        factors.extend(self._extra_factors)
        for factor in factors:
            states = [estimates[step] for step in factor.steps]
            residual = factor.residual(states)
            total += float(residual @ factor.information_matrix() @ residual)
        for step, aggregate in self._unary_aggregates.items():
            if step not in estimates:
                continue
            state = estimates[step]
            total += float(
                state @ aggregate["information"] @ state
                - 2.0 * state @ aggregate["eta_constant"]
                + aggregate["cost_constant"]
            )
        return float(total)

    @staticmethod
    def _blocks_to_upper_banded(
        diagonal: np.ndarray, upper: np.ndarray
    ) -> np.ndarray:
        """Encode symmetric block-tridiagonal normal equations for SciPy."""
        n_states = diagonal.shape[0]
        half_bandwidth = 2 * STATE_DIM - 1
        banded = np.zeros((half_bandwidth + 1, n_states * STATE_DIM))
        state_columns = np.arange(n_states) * STATE_DIM
        for row in range(STATE_DIM):
            for column in range(row, STATE_DIM):
                banded[
                    half_bandwidth + row - column, state_columns + column
                ] = diagonal[:, row, column]
        if n_states > 1:
            next_columns = (np.arange(n_states - 1) + 1) * STATE_DIM
            for row in range(STATE_DIM):
                for column in range(STATE_DIM):
                    offset = STATE_DIM + column - row
                    banded[
                        half_bandwidth - offset, next_columns + column
                    ] = upper[:, row, column]
        return banded

    def _banded_normal_equations(
        self, steps: list[int], estimates: dict[int, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        """Assemble the exact block-tridiagonal system without dense storage."""
        n_states = len(steps)
        indices = {step: index for index, step in enumerate(steps)}
        diagonal = np.zeros((n_states, STATE_DIM, STATE_DIM))
        upper = np.zeros((max(n_states - 1, 0), STATE_DIM, STATE_DIM))
        eta = np.zeros((n_states, STATE_DIM))
        cost = 0.0
        residual_rows = 0

        if self.robust_loss != "identity":
            for factor in self.factors:
                residual, jacobians, factor_cost = self._factor_linearization(
                    factor, estimates
                )
                factor_indices = [indices[step] for step in factor.steps]
                residual_rows += len(residual)
                cost += factor_cost
                if len(factor_indices) == 1:
                    index = factor_indices[0]
                    jacobian = jacobians[0]
                    diagonal[index] += jacobian.T @ jacobian
                    eta[index] -= jacobian.T @ residual
                elif len(factor_indices) == 2:
                    left_index, right_index = factor_indices
                    if right_index != left_index + 1:
                        raise ValueError("banded solver requires adjacent binary factors")
                    left, right = jacobians
                    diagonal[left_index] += left.T @ left
                    diagonal[right_index] += right.T @ right
                    upper[left_index] += left.T @ right
                    eta[left_index] -= left.T @ residual
                    eta[right_index] -= right.T @ residual
                else:
                    raise ValueError("banded solver supports unary and adjacent binary factors")
        else:
            factors: list[Factor] = []
            if self._prior_factor is not None:
                factors.append(self._prior_factor)
            factors.extend(self._motion_factors)
            factors.extend(self._extra_factors)
            for factor in factors:
                omega = factor.information_matrix()
                residual_rows += omega.shape[0]
                if isinstance(factor, PriorFactor):
                    index = indices[factor.steps[0]]
                    residual = estimates[factor.steps[0]] - np.asarray(
                        factor.prior_mean, dtype=float
                    )
                    diagonal[index] += omega
                    eta[index] -= omega @ residual
                elif isinstance(factor, MotionFactor):
                    left_step, right_step = factor.steps
                    left_index = indices[left_step]
                    right_index = indices[right_step]
                    if right_index != left_index + 1:
                        raise ValueError("motion factors must connect adjacent states")
                    left_state = estimates[left_step]
                    residual = estimates[right_step] - vehicle.f_deterministic(
                        left_state, factor.sampling_time_s
                    )
                    transition_jacobian = vehicle.jacobian_F(
                        left_state, factor.sampling_time_s
                    )
                    projected = transition_jacobian.T @ omega
                    diagonal[left_index] += projected @ transition_jacobian
                    diagonal[right_index] += omega
                    upper[left_index] -= projected
                    eta[left_index] += projected @ residual
                    eta[right_index] -= omega @ residual
                else:
                    step = factor.steps[0]
                    index = indices[step]
                    states = [estimates[step]]
                    residual = factor.residual(states)
                    jacobian = factor.jacobians(states)[0]
                    diagonal[index] += jacobian.T @ omega @ jacobian
                    eta[index] -= jacobian.T @ omega @ residual
                cost += float(residual @ omega @ residual)
            for step, aggregate in self._unary_aggregates.items():
                if step not in indices:
                    continue
                index = indices[step]
                state = estimates[step]
                block = aggregate["information"]
                constant_eta = aggregate["eta_constant"]
                diagonal[index] += block
                eta[index] += constant_eta - block @ state
                cost += float(
                    state @ block @ state
                    - 2.0 * state @ constant_eta
                    + aggregate["cost_constant"]
                )
                residual_rows += int(aggregate["rows"])

        return (
            self._blocks_to_upper_banded(diagonal, upper),
            eta.reshape(-1),
            float(cost),
            residual_rows,
        )

    @staticmethod
    def _upper_banded(matrix: np.ndarray, half_bandwidth: int) -> np.ndarray:
        size = matrix.shape[0]
        bandwidth = min(int(half_bandwidth), size - 1)
        banded = np.zeros((bandwidth + 1, size))
        for offset in range(bandwidth + 1):
            banded[-1 - offset, offset:] = np.diagonal(matrix, offset=offset)
        return banded

    @classmethod
    def _solve_banded_spd(
        cls, matrix: np.ndarray, right_hand_side: np.ndarray, half_bandwidth: int
    ) -> np.ndarray:
        from scipy.linalg import cholesky_banded, cho_solve_banded

        factor = cholesky_banded(cls._upper_banded(matrix, half_bandwidth), lower=False)
        return cho_solve_banded((factor, False), right_hand_side)

    @staticmethod
    def _solve_upper_banded_spd(
        banded: np.ndarray, right_hand_side: np.ndarray
    ) -> np.ndarray:
        from scipy.linalg import cholesky_banded, cho_solve_banded

        factor = cholesky_banded(banded, lower=False)
        return cho_solve_banded((factor, False), right_hand_side)

    @classmethod
    def _newest_covariance(cls, information: np.ndarray, half_bandwidth: int) -> np.ndarray:
        selector = np.zeros((information.shape[0], STATE_DIM))
        selector[-STATE_DIM:, :] = np.eye(STATE_DIM)
        columns = cls._solve_banded_spd(information, selector, half_bandwidth)
        covariance = columns[-STATE_DIM:, :]
        return 0.5 * (covariance + covariance.T)

    @classmethod
    def _newest_covariance_banded(cls, banded: np.ndarray) -> np.ndarray:
        selector = np.zeros((banded.shape[1], STATE_DIM))
        selector[-STATE_DIM:, :] = np.eye(STATE_DIM)
        columns = cls._solve_upper_banded_spd(banded, selector)
        covariance = columns[-STATE_DIM:, :]
        return 0.5 * (covariance + covariance.T)

    def solve(self) -> EstimatorStep:
        """Optimize the current causal window and return an ``EstimatorStep``."""
        if not self.variables:
            raise ValueError("no steps have been added to the window")
        steps = [variable.step_index for variable in self.variables]
        estimates = {
            variable.step_index: np.asarray(variable.estimate, dtype=float)
            for variable in self.variables
        }
        banded, eta, cost, residual_rows = self._banded_normal_equations(steps, estimates)
        initial_cost = cost
        # Use dimensionless Marquardt scaling.  An absolute multiple of the
        # largest diagonal is pathological here because the six state units
        # span metres, radians, rates, and near-deterministic process rows;
        # one large inverse variance then over-damps every other coordinate.
        damping = 1e-12
        damping_diagonal = np.maximum(banded[-1], 1e-12)
        nu = 2.0
        iterations = 0
        converged = False
        failure_type = ""
        cholesky_failures = 0
        line_search_backtracks = 0

        if not math.isfinite(cost):
            failure_type = "window_cost_nonfinite"
        else:
            for iterations in range(1, self.max_iterations + 1):
                gradient_scale = max(1.0, math.sqrt(max(cost, 0.0)))
                if float(np.max(np.abs(eta))) <= self.tolerance * gradient_scale:
                    converged = True
                    break
                try:
                    damped = banded.copy()
                    damped[-1] += damping * damping_diagonal
                    delta = self._solve_upper_banded_spd(damped, eta)
                except np.linalg.LinAlgError:
                    cholesky_failures += 1
                    damping = max(damping, 1e-12) * nu
                    nu *= 2.0
                    if damping > 1e12:
                        failure_type = "cholesky_failure"
                        break
                    continue
                trial = {
                    step: estimates[step] + delta[index * STATE_DIM : (index + 1) * STATE_DIM]
                    for index, step in enumerate(steps)
                }
                new_cost = self._cost_only(trial)
                if not math.isfinite(new_cost):
                    failure_type = "window_cost_nonfinite"
                    break
                predicted_decrease = float(
                    delta @ (damping * damping_diagonal * delta + eta)
                )
                objective_change_small = abs(cost - new_cost) <= self.tolerance * max(
                    cost, 1.0
                )
                if new_cost <= cost:
                    gain_ratio = (
                        (cost - new_cost) / predicted_decrease
                        if predicted_decrease > 0.0
                        else 1.0
                    )
                    damping *= max(1.0 / 3.0, 1.0 - (2.0 * gain_ratio - 1.0) ** 3)
                    nu = 2.0
                    estimates = trial
                    step_small = float(np.max(np.abs(delta))) < 1e-9
                    decrease_small = objective_change_small
                    cost = new_cost
                    if decrease_small or step_small:
                        converged = True
                        break
                    banded, eta, _, residual_rows = self._banded_normal_equations(
                        steps, estimates
                    )
                    damping_diagonal = np.maximum(banded[-1], 1e-12)
                else:
                    state_scale = max(
                        1.0,
                        max(float(np.max(np.abs(value))) for value in estimates.values()),
                    )
                    accepted_trial: dict[int, np.ndarray] | None = None
                    accepted_cost = new_cost
                    accepted_delta = delta
                    for backtrack in range(1, 13):
                        scale = 0.5**backtrack
                        line_delta = scale * delta
                        line_trial = {
                            step: estimates[step]
                            + line_delta[index * STATE_DIM : (index + 1) * STATE_DIM]
                            for index, step in enumerate(steps)
                        }
                        line_cost = self._cost_only(line_trial)
                        line_search_backtracks += 1
                        if math.isfinite(line_cost) and line_cost <= cost:
                            accepted_trial = line_trial
                            accepted_cost = line_cost
                            accepted_delta = line_delta
                            break
                    if accepted_trial is not None:
                        decrease_small = cost - accepted_cost <= self.tolerance * max(
                            cost, 1.0
                        )
                        estimates = accepted_trial
                        cost = accepted_cost
                        damping = max(1e-12, damping / 3.0)
                        step_small = (
                            float(np.max(np.abs(accepted_delta)))
                            <= self.tolerance * state_scale
                        )
                        if decrease_small or step_small:
                            converged = True
                            break
                        banded, eta, _, residual_rows = self._banded_normal_equations(
                            steps, estimates
                        )
                        damping_diagonal = np.maximum(banded[-1], 1e-12)
                        continue
                    if objective_change_small or (
                        float(np.max(np.abs(delta))) <= self.tolerance * state_scale
                    ):
                        converged = True
                        break
                    damping = max(damping, 1e-12) * nu
                    nu *= 2.0
                    if damping > 1e12:
                        failure_type = "solver_damping_runaway"
                        break

        if not converged and not failure_type:
            failure_type = "solver_iteration_budget"
        banded, eta, final_linearized_cost, residual_rows = self._banded_normal_equations(
            steps, estimates
        )
        # The robust objective and its frozen-IRLS quadratic agree at the
        # current linearization only for identity; report the actual objective.
        cost = self._cost_only(estimates)
        try:
            covariance = self._newest_covariance_banded(banded)
        except np.linalg.LinAlgError:
            covariance = np.full((STATE_DIM, STATE_DIM), np.nan)
            if not failure_type or failure_type == "solver_iteration_budget":
                failure_type = "cholesky_failure"
            converged = False

        pending = list(dict.fromkeys(self._pending_failure_types))
        if pending and (not failure_type or failure_type == "solver_iteration_budget"):
            failure_type = pending[0]
        diverged = failure_type in FATAL_FAILURE_TYPES
        for variable in self.variables:
            variable.estimate = tuple(float(value) for value in estimates[variable.step_index])
        self._latest_covariance = covariance
        degrees_of_freedom = residual_rows - STATE_DIM * len(self.variables)
        normalized_cost = cost / degrees_of_freedom if degrees_of_freedom > 0 else None
        self.last_diagnostics = {
            "iterations": iterations,
            "initial_cost": float(initial_cost),
            "final_cost": float(cost),
            "final_linearized_cost": float(final_linearized_cost),
            "converged": bool(converged),
            "convergence_status": "converged" if converged and not failure_type else failure_type,
            "failure_type": failure_type,
            "cholesky_failure_attempts": cholesky_failures,
            "line_search_backtracks": line_search_backtracks,
            "window_size": len(self.variables),
            "residual_rows": residual_rows,
            "effective_state_dimensions": STATE_DIM * len(self.variables),
            "normalized_window_cost": normalized_cost,
            "damping_final": float(damping),
            "motion_interval_s": (
                None
                if len(self.variables) < 2
                else float(self.variables[-1].time_s - self.variables[-2].time_s)
            ),
            "marginalization_events": len(self.marginalization_diagnostics),
            "last_marginalization": (
                self.marginalization_diagnostics[-1]
                if self.marginalization_diagnostics
                else None
            ),
        }
        self.last_step = EstimatorStep(
            time_s=float(self.variables[-1].time_s),
            estimate=tuple(float(value) for value in self.variables[-1].estimate),
            covariance=_as_tuple_matrix(covariance),
            diagnostics=dict(self.last_diagnostics),
            diverged=bool(diverged),
        )
        return self.last_step

    def current_step(self) -> EstimatorStep:
        if self.last_step is None:
            raise ValueError("solve must be called before current_step")
        return self.last_step

    def _marginalize_oldest(self) -> None:
        oldest = self.variables[0].step_index
        next_step = self.variables[1].step_index
        touching = [factor for factor in self.factors if oldest in factor.steps]
        remaining = [factor for factor in self.factors if oldest not in factor.steps]
        estimates = {
            variable.step_index: np.asarray(variable.estimate, dtype=float)
            for variable in self.variables[:2]
        }
        jacobian, residual, _ = self._assemble(touching, [oldest, next_step], estimates)
        information = jacobian.T @ jacobian
        eta = -jacobian.T @ residual
        try:
            marginal, eta_marginal, health = schur_complement(
                information,
                eta,
                STATE_DIM,
                lam_00_floor=self.marginal_lam_00_floor,
                marginal_floor=self.marginal_information_floor,
            )
            covariance = np.linalg.inv(marginal)
        except np.linalg.LinAlgError:
            self._pending_failure_types.append("marginal_information_not_psd")
            marginal = np.eye(STATE_DIM) * self.marginal_information_floor
            eta_marginal = np.zeros(STATE_DIM)
            covariance = np.linalg.inv(marginal)
            health = {
                "symmetry_error": 1.0e300,
                "raw_symmetry_error": 1.0e300,
                "min_eigenvalue_before_regularization": -1.0e300,
                "mean_abs_diagonal_before_regularization": 0.0,
                "regularizer": self.marginal_information_floor,
                "regularizer_over_mean_diagonal": 1.0e300,
                "psd_before_regularization": False,
            }
        if not bool(health["psd_before_regularization"]):
            self._pending_failure_types.append("marginal_information_not_psd")
        prior_mean = estimates[next_step] + covariance @ eta_marginal
        event: dict[str, float | bool | int] = {
            "eliminated_step": int(oldest),
            "retained_step": int(next_step),
            **health,
        }
        self.marginalization_diagnostics.append(event)
        remaining.insert(
            0,
            PriorFactor(
                steps=(next_step,),
                covariance=_as_tuple_matrix(covariance),
                prior_mean=tuple(float(value) for value in prior_mean),
            ),
        )
        self.factors = remaining
        self._prior_factor = self.factors[0]
        self._motion_factors = [
            factor for factor in self._motion_factors if oldest not in factor.steps
        ]
        self._extra_factors = [
            factor for factor in self._extra_factors if oldest not in factor.steps
        ]
        self._unary_aggregates.pop(oldest, None)
        self.variables = self.variables[1:]
