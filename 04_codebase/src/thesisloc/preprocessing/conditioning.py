"""Feature conditioning and sequence-aware smoothing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _invert_small(matrix: list[list[float]]) -> list[list[float]]:
    """Gauss-Jordan inverse for the tiny Savitzky-Golay normal matrix."""
    size = len(matrix)
    augmented = [
        [*row, *[1.0 if i == j else 0.0 for j in range(size)]]
        for i, row in enumerate(matrix)
    ]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-14:
            raise ValueError("singular Savitzky-Golay design")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(augmented[row], augmented[column])
            ]
    return [row[size:] for row in augmented]


def _savgol_smoothing_coefficients(window: int, order: int) -> np.ndarray:
    """Least-squares polynomial smoothing coefficients at the center sample."""
    offsets = list(range(-(window // 2), window // 2 + 1))
    design = [[float(offset**power) for power in range(order + 1)] for offset in offsets]
    gram = [
        [
            sum(row[left] * row[right] for row in design)
            for right in range(order + 1)
        ]
        for left in range(order + 1)
    ]
    inverse = _invert_small(gram)
    return np.asarray(
        [sum(row[power] * inverse[power][0] for power in range(order + 1)) for row in design],
        dtype=np.float64,
    )


@dataclass
class Conditioner:
    """Fit/transform conditioner selected entirely by config."""

    mode: str
    epsilon: float
    location_: np.ndarray | None = None
    scale_: np.ndarray | None = None

    @classmethod
    def from_config(cls, config: dict) -> Conditioner:
        return cls(mode=str(config["mode"]), epsilon=float(config["epsilon"]))

    def fit(self, values: np.ndarray) -> Conditioner:
        x = np.asarray(values, dtype=np.float64)
        if self.mode in {"none", "per_sample_l2"}:
            return self
        if self.mode == "minmax":
            self.location_ = x.min(axis=0)
            self.scale_ = x.max(axis=0) - self.location_
        elif self.mode == "zscore":
            self.location_ = x.mean(axis=0)
            self.scale_ = x.std(axis=0)
        else:
            raise ValueError(f"unknown conditioning mode {self.mode!r}")
        self.scale_ = np.where(self.scale_ < self.epsilon, 1.0, self.scale_)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        x = np.asarray(values, dtype=np.float64)
        if self.mode == "none":
            return x.astype(np.float32)
        if self.mode == "per_sample_l2":
            norms = np.linalg.norm(x, axis=1, keepdims=True)
            return (x / np.maximum(norms, self.epsilon)).astype(np.float32)
        if self.location_ is None or self.scale_ is None:
            raise RuntimeError("conditioner must be fitted before transform")
        return ((x - self.location_) / self.scale_).astype(np.float32)

    def fit_transform(self, values: np.ndarray) -> np.ndarray:
        return self.fit(values).transform(values)


def _odd_window(window: int, length: int) -> int:
    candidate = min(int(window), int(length))
    if candidate % 2 == 0:
        candidate -= 1
    return max(candidate, 1)


def smooth_sequences(
    values: np.ndarray,
    sequence_ids: np.ndarray,
    config: dict,
) -> np.ndarray:
    """Smooth each trajectory independently, never across sequence boundaries."""
    method = str(config["method"])
    if method == "none":
        return np.asarray(values, dtype=np.float32).copy()
    window = int(config["window_length"])
    if window < 1:
        raise ValueError("smoothing window_length must be positive")
    output = np.asarray(values, dtype=np.float64).copy()
    ids = np.asarray(sequence_ids)
    coefficient_cache: dict[tuple[int, int], np.ndarray] = {}
    for sequence_id in np.unique(ids):
        indices = np.flatnonzero(ids == sequence_id)
        part = output[indices]
        effective = _odd_window(window, len(part))
        if effective <= 1:
            continue
        if method == "moving_average":
            kernel = np.ones(effective, dtype=np.float64) / effective
            padding = effective // 2
            for column in range(part.shape[1]):
                padded = np.pad(part[:, column], padding, mode="edge")
                part[:, column] = np.convolve(padded, kernel, mode="valid")
        elif method == "savgol":
            order = min(int(config["polyorder"]), effective - 1)
            key = (effective, order)
            if key not in coefficient_cache:
                coefficient_cache[key] = _savgol_smoothing_coefficients(effective, order)
            coefficients = coefficient_cache[key]
            padding = effective // 2
            for column in range(part.shape[1]):
                padded = np.pad(part[:, column], padding, mode="edge")
                part[:, column] = np.convolve(padded, coefficients, mode="valid")
        else:
            raise ValueError(f"unknown smoothing method {method!r}")
        output[indices] = part
    return output.astype(np.float32)
