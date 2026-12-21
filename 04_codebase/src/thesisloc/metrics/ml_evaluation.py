"""EXP-ML-07 localization metrics, seed summaries, and paired tests."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, wilcoxon


def position_errors_m(
    truth_position: np.ndarray,
    predicted_position: np.ndarray,
) -> np.ndarray:
    """Return per-sample two-dimensional Euclidean position errors in metres."""
    truth = np.asarray(truth_position, dtype=np.float64)
    predicted = np.asarray(predicted_position, dtype=np.float64)
    if truth.shape != predicted.shape or truth.ndim != 2 or truth.shape[1] != 2:
        raise ValueError("truth and predicted positions must both have shape (n, 2)")
    return np.linalg.norm(predicted - truth, axis=1)


def localization_metrics(
    truth_position: np.ndarray,
    predicted_position: np.ndarray,
    truth_building: np.ndarray | None = None,
    predicted_building: np.ndarray | None = None,
    truth_floor: np.ndarray | None = None,
    predicted_floor: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Required positioning CDF and building/floor hit-rate metrics."""
    errors = position_errors_m(truth_position, predicted_position)
    return {
        "mean_position_error_m": float(errors.mean()),
        "median_position_error_m": float(np.median(errors)),
        "p50_m": float(np.percentile(errors, 50)),
        "p75_m": float(np.percentile(errors, 75)),
        "p90_m": float(np.percentile(errors, 90)),
        "p95_m": float(np.percentile(errors, 95)),
        "building_hit_rate": (
            float(np.mean(np.asarray(truth_building) == np.asarray(predicted_building)))
            if truth_building is not None and predicted_building is not None
            else None
        ),
        "floor_hit_rate": (
            float(np.mean(np.asarray(truth_floor) == np.asarray(predicted_floor)))
            if truth_floor is not None and predicted_floor is not None
            else None
        ),
    }


def summarize_seed_metrics(records: list[dict]) -> dict[str, dict[str, float | int | None]]:
    """Mean +/- sample standard deviation for every scalar metric over seeds."""
    keys = sorted({key for record in records for key in record if key != "seed"})
    summary: dict[str, dict[str, float | int | None]] = {}
    for key in keys:
        values = [record.get(key) for record in records]
        valid = [float(value) for value in values if value is not None]
        summary[key] = {
            "mean": float(np.mean(valid)) if valid else None,
            "std": float(np.std(valid, ddof=1)) if len(valid) > 1 else (0.0 if valid else None),
            "n": len(valid),
            "n_missing": len(values) - len(valid),
        }
    return summary


def paired_wilcoxon(method: list[float], baseline: list[float]) -> dict[str, float | int | str]:
    """Paired Wilcoxon on identical seeds with matched rank-biserial effect."""
    if len(method) != len(baseline) or len(method) < 2:
        raise ValueError("paired Wilcoxon requires equal lists with at least two seeds")
    delta = np.asarray(method, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    nonzero = delta != 0.0
    if not np.any(nonzero):
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "effect_rank_biserial": 0.0,
            "n_pairs": len(delta),
            "alternative": "two-sided",
            "zero_method": "all_zero",
        }
    statistic, p_value = wilcoxon(delta, alternative="two-sided", zero_method="wilcox")
    ranks = rankdata(np.abs(delta[nonzero]))
    positive = float(ranks[delta[nonzero] > 0].sum())
    negative = float(ranks[delta[nonzero] < 0].sum())
    denominator = positive + negative
    effect = (positive - negative) / denominator if denominator else 0.0
    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "effect_rank_biserial": float(effect),
        "n_pairs": len(delta),
        "alternative": "two-sided",
        "zero_method": "wilcox",
    }


def combine_dataset_sha256(hashes: list[str]) -> str:
    """Stable combined reference for a multi-dataset run."""
    import hashlib

    payload = "\n".join(sorted(value.lower() for value in hashes)).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def position_normalizer(position: np.ndarray, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    """Return mean/std used by neural regression heads."""
    mean = np.asarray(position, dtype=np.float64).mean(axis=0)
    scale = np.asarray(position, dtype=np.float64).std(axis=0)
    return mean, np.where(scale < epsilon, 1.0, scale)


def normalize_position(position: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((np.asarray(position) - mean) / scale).astype(np.float32)


def denormalize_position(position: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.asarray(position, dtype=np.float64) * scale + mean
