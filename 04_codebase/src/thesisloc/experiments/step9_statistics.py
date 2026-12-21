"""Paired, seed-level statistical utilities for the Step 9 experiments.

All effect estimates use ``baseline - proposed``.  Positive values therefore
mean that the proposed method has the lower error when the inputs are error
metrics.  Inferential functions operate on independent seed-level values, not
on pooled time samples.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from scipy.stats import rankdata, wilcoxon


def _finite_vector(values: Sequence[float], *, name: str, minimum_size: int = 1) -> np.ndarray:
    """Return a finite one-dimensional float vector or fail explicitly."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size < minimum_size:
        raise ValueError(f"{name} must be one-dimensional with at least {minimum_size} values")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} values must be finite")
    return array


def _canonical_key(value: Any) -> tuple[Any, ...]:
    """Build a sortable, type-aware representation of a pairing key."""
    if value is None:
        return ("none",)
    if isinstance(value, bool):
        return ("bool", int(value))
    if isinstance(value, (int, np.integer)):
        return ("int", int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            raise ValueError("pairing keys must be finite")
        return ("float", number.hex())
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, tuple):
        return ("tuple", tuple(_canonical_key(item) for item in value))
    raise ValueError(
        "pairing keys must contain only None, booleans, integers, finite floats, strings, "
        "or tuples of those values"
    )


def _row_index(
    rows: Sequence[Mapping[str, Any]],
    *,
    key_fields: tuple[str, ...],
    value_field: str,
    label: str,
) -> dict[tuple[Any, ...], float]:
    """Index rows by an explicit composite key while rejecting ambiguity."""
    indexed: dict[tuple[Any, ...], float] = {}
    for row_index, row in enumerate(rows):
        missing = [field for field in (*key_fields, value_field) if field not in row]
        if missing:
            raise ValueError(f"{label} row {row_index} is missing fields: {', '.join(missing)}")
        key = tuple(row[field] for field in key_fields)
        try:
            hash(key)
        except TypeError as exc:
            raise ValueError(f"{label} row {row_index} has an unhashable pairing key") from exc
        # Validate key types here so sorting is deterministic on every supported platform.
        _canonical_key(key)
        if key in indexed:
            raise ValueError(f"duplicate pairing key in {label} rows: {key!r}")
        try:
            value = float(row[value_field])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} value for pairing key {key!r} must be numeric") from exc
        if not np.isfinite(value):
            raise ValueError(f"{label} value for pairing key {key!r} must be finite")
        indexed[key] = value
    return indexed


def pair_rows(
    proposed_rows: Sequence[Mapping[str, Any]],
    baseline_rows: Sequence[Mapping[str, Any]],
    *,
    key_fields: tuple[str, ...],
    value_field: str,
) -> tuple[list[tuple[Any, ...]], list[float], list[float]]:
    """Join proposed and baseline values by explicit keys, never row position.

    Both inputs must contain exactly one row for every pairing key.  A key that
    appears on only one side is an error rather than an implicit exclusion.
    Returned rows are ordered by a deterministic, type-aware representation of
    the key.
    """
    if not key_fields or any(not field for field in key_fields):
        raise ValueError("pairing requires at least one non-empty key field")
    if not value_field:
        raise ValueError("pairing requires a non-empty value field")

    proposed = _row_index(
        proposed_rows,
        key_fields=key_fields,
        value_field=value_field,
        label="proposed",
    )
    baseline = _row_index(
        baseline_rows,
        key_fields=key_fields,
        value_field=value_field,
        label="baseline",
    )
    if not proposed or not baseline:
        raise ValueError("pairing requires non-empty proposed and baseline rows")
    if proposed.keys() != baseline.keys():
        proposed_only = sorted(proposed.keys() - baseline.keys(), key=_canonical_key)
        baseline_only = sorted(baseline.keys() - proposed.keys(), key=_canonical_key)
        raise ValueError(
            "pairing key mismatch; "
            f"proposed_only={proposed_only!r}, baseline_only={baseline_only!r}"
        )

    keys = sorted(proposed, key=_canonical_key)
    return keys, [proposed[key] for key in keys], [baseline[key] for key in keys]


def hodges_lehmann_shift(improvements: Sequence[float]) -> float:
    """Return the paired one-sample Hodges--Lehmann location-shift estimate.

    The estimator is the median of all Walsh averages ``(d_i + d_j) / 2`` for
    ``i <= j``, where ``d`` is the seed-level improvement.
    """
    values = _finite_vector(improvements, name="improvements")
    walsh = np.fromiter(
        (
            (values[left] + values[right]) / 2.0
            for left in range(values.size)
            for right in range(left, values.size)
        ),
        dtype=np.float64,
        count=values.size * (values.size + 1) // 2,
    )
    return float(np.median(walsh))


def paired_comparison(
    proposed_values: Sequence[float],
    baseline_values: Sequence[float],
) -> dict[str, float | int | str]:
    """Run a two-sided paired Wilcoxon test and paired effect estimates.

    Zero differences are discarded for the signed-rank statistic (Wilcox's
    convention) but retained in the reported pair and zero counts.  An all-zero
    sample is represented explicitly as no evidence against the null.
    """
    proposed = _finite_vector(proposed_values, name="proposed", minimum_size=2)
    baseline = _finite_vector(baseline_values, name="baseline", minimum_size=2)
    if proposed.shape != baseline.shape:
        raise ValueError("paired comparison requires equal-length proposed and baseline values")

    improvements = baseline - proposed
    nonzero = improvements != 0.0
    zero_count = int(improvements.size - np.count_nonzero(nonzero))
    if not np.any(nonzero):
        statistic = 0.0
        p_value = 1.0
        rank_biserial = 0.0
    else:
        test = wilcoxon(
            improvements,
            alternative="two-sided",
            zero_method="wilcox",
            method="auto",
        )
        statistic = float(test.statistic)
        p_value = float(test.pvalue)

        nonzero_improvements = improvements[nonzero]
        ranks = rankdata(np.abs(nonzero_improvements), method="average")
        favorable = float(ranks[nonzero_improvements > 0.0].sum())
        unfavorable = float(ranks[nonzero_improvements < 0.0].sum())
        rank_biserial = (favorable - unfavorable) / (favorable + unfavorable)

    hl_shift = hodges_lehmann_shift(improvements)
    return {
        "n_pairs": int(improvements.size),
        "n_nonzero": int(np.count_nonzero(nonzero)),
        "zero_differences": zero_count,
        "wilcoxon_statistic": statistic,
        "p_raw": p_value,
        "rank_biserial": float(rank_biserial),
        "mean_improvement": float(np.mean(improvements)),
        "median_improvement": float(np.median(improvements)),
        "hodges_lehmann_improvement": hl_shift,
        "hodges_lehmann_shift": hl_shift,
        "alternative": "two-sided",
        "zero_method": "wilcox",
        "effect_orientation": "positive values favor the proposed method",
    }


def paired_bootstrap_ci(
    keys: Sequence[Any],
    improvements: Sequence[float],
    *,
    n_resamples: int,
    seed: int,
    confidence: float = 0.95,
    statistic: Literal["median", "mean"] = "median",
) -> tuple[float, float]:
    """Return a deterministic percentile CI from paired seed-level resampling.

    Pairing keys and improvements are sorted together before sampling, making
    the result invariant to input row order.  Resampling is over complete pairs.
    The default estimand is the median paired improvement.
    """
    if len(keys) != len(improvements):
        raise ValueError("paired bootstrap requires one key per improvement")
    values = _finite_vector(improvements, name="improvements")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, (int, np.integer)):
        raise ValueError("n_resamples must be a positive integer")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be a positive integer")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    if statistic not in {"median", "mean"}:
        raise ValueError("statistic must be 'median' or 'mean'")

    canonical_keys = [_canonical_key(key) for key in keys]
    if len(set(canonical_keys)) != len(canonical_keys):
        raise ValueError("paired bootstrap keys must be unique")
    order = sorted(range(len(canonical_keys)), key=canonical_keys.__getitem__)
    ordered_values = values[order]

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, ordered_values.size, size=(int(n_resamples), ordered_values.size))
    samples = ordered_values[indices]
    estimates = np.median(samples, axis=1) if statistic == "median" else np.mean(samples, axis=1)
    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(estimates, [tail, 1.0 - tail])
    return float(lower), float(upper)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Return Holm-adjusted p-values in the input order."""
    values = np.asarray(p_values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("Holm adjustment requires a one-dimensional p-value sequence")
    if not np.all(np.isfinite(values)) or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("Holm adjustment requires finite p-values in [0, 1]")
    if values.size == 0:
        return []

    order = np.argsort(values, kind="stable")
    adjusted_sorted = np.empty(values.size, dtype=np.float64)
    running_max = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, float((values.size - rank) * values[index]))
        running_max = max(running_max, candidate)
        adjusted_sorted[rank] = running_max

    adjusted = np.empty(values.size, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()
