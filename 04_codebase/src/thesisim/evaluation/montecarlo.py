"""Monte Carlo aggregation and paired statistics across runs (S5, M10, REQ-EVL-017..023).

Everything computed here describes **synthetic E0 engineering output**. A p-value, adjusted
p-value, effect size or interval from this module never states or implies that an estimator
is accurate, superior, novel or validated; D-F is required before any confirmatory use.

Conventions:

- Inputs are per-run scalar metrics (for example ``rmse_m`` in metres). For the paired and
  Friedman functions the metric is **lower = better** (an error).
- ``None``, NaN and +/-inf are missing values: excluded, never imputed, and counted.
- Every random draw comes from a seed derived with :class:`thesisim.core.rng.RandomStreams`
  from the caller's master seed and a digest of the group (or pair) identity, so results
  do not depend on input row order or on which other groups are present.
- The paired Wilcoxon test, matched rank-biserial correlation, Hodges--Lehmann shift,
  percentile paired bootstrap and Holm adjustment are the unchanged ``thesisloc``
  functions of :mod:`thesisloc.experiments.step9_statistics`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import numbers
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import (  # type: ignore[import-untyped]
    f as f_distribution,
)
from scipy.stats import (
    friedmanchisquare,
    rankdata,
    studentized_range,
)
from thesisloc.experiments.step9_statistics import (
    hodges_lehmann_shift,
    holm_adjust,
    paired_bootstrap_ci,
    paired_comparison,
)

from thesisim.core.errors import ConfigError
from thesisim.core.rng import RandomStreams

ORIENTATION = (
    "differences d = estimator_b - estimator_a of a lower-is-better metric; positive "
    "rank_biserial, hodges_lehmann, median_difference and CI bounds mean estimator_a had the "
    "lower values; thesisloc EXP-ML-07 paired_wilcoxon(method=a, baseline=b) reports the "
    "same p-value and the opposite sign (a - b)"
)
"""Orientation note carried on every :class:`PairedRow`."""

SMALL_FRIEDMAN = (
    "Friedman p-value uses the chi-square approximation; Demsar (2006) gives N > 10 and "
    "k > 5 as the rule of thumb for it"
)


# --------------------------------------------------------------------------------------
# Validation and deterministic helpers
# --------------------------------------------------------------------------------------


def _check_level(level: float, name: str = "level") -> float:
    if isinstance(level, bool) or not isinstance(level, numbers.Real):
        raise ConfigError(f"{name} must be a number strictly between 0 and 1.")
    value = float(level)
    if not 0.0 < value < 1.0:
        raise ConfigError(f"{name} must lie strictly between 0 and 1, got {level!r}.")
    return value


def _check_count(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ConfigError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


def _check_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ConfigError(f"seed must be a non-negative integer, got {seed!r}.")
    return int(seed)


def _plain(value: object) -> object:
    """Return numpy scalars as Python scalars so identities hash and serialise alike."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return tuple(_plain(item) for item in value)
    return value


def _sort_token(value: object) -> tuple[object, ...]:
    """Total, type-aware order for heterogeneous keys (numbers numerically, then strings)."""
    value = _plain(value)
    if value is None:
        return (0,)
    if isinstance(value, bool):
        return (1, int(value))
    if isinstance(value, numbers.Real):
        number = float(value)
        if math.isfinite(number):
            return (2, number)
        return (3, repr(number))
    if isinstance(value, str):
        return (4, value)
    if isinstance(value, tuple):
        return (5, tuple(_sort_token(item) for item in value))
    return (6, type(value).__name__, repr(value))


def _metric_value(value: object, *, where: str) -> float | None:
    """Return a finite float, or ``None`` for a missing (None/NaN/inf) value."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ConfigError(f"{where}: metric values must be real numbers, got {value!r}.")
    number = float(value)
    return number if math.isfinite(number) else None


def _derived_seed(master_seed: int, *identity: object) -> int:
    """Child seed ``RandomStreams(master).seed("montecarlo/<kind>-<digest>")``.

    The digest is the first 32 hex characters of the SHA-256 of the canonical JSON of the
    identity (numpy scalars converted, non-JSON values by ``str``), so arbitrary group values
    and estimator names map to a valid stream name without collisions in practice.
    """
    kind = str(identity[0])
    payload = json.dumps([_plain(item) for item in identity], default=str, sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
    return RandomStreams(master_seed).seed(f"montecarlo/{kind}-{digest}")


# --------------------------------------------------------------------------------------
# Bootstrap CI and Monte Carlo aggregation (REQ-EVL-017/018)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapCI:
    """Percentile bootstrap confidence interval of a location statistic.

    Attributes:
        estimate: The statistic of the observed sample (same unit as the values).
        lower: Lower percentile bound.
        upper: Upper percentile bound.
        level: Confidence level in (0, 1), e.g. 0.95.
        n_resamples: Number of bootstrap resamples.
        seed: Seed of the ``numpy.random.default_rng`` stream that drew the resamples.
        statistic: ``"mean"`` or ``"median"``.
        method: Interval construction; always ``"percentile"``.
    """

    estimate: float
    lower: float
    upper: float
    level: float
    n_resamples: int
    seed: int
    statistic: str
    method: str = "percentile"


def bootstrap_ci(
    values: Sequence[float],
    *,
    statistic: Literal["mean", "median"] = "mean",
    level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int,
) -> BootstrapCI:
    """Percentile bootstrap CI of the mean or median of independent per-run values.

    The values are sorted before resampling, so the interval does not depend on their
    order. Resampling and the quantiles are ``thesisloc`` ``paired_bootstrap_ci`` applied to
    the sorted values with keys ``0..n-1``: ``n_resamples`` resamples of size ``n`` with
    replacement from ``numpy.random.default_rng(seed)``, bounds at the ``(1-level)/2`` and
    ``(1+level)/2`` quantiles (``numpy.quantile``, linear interpolation).

    Args:
        values: One finite value per run (any unit; the interval has the same unit).
        statistic: ``"mean"`` or ``"median"``.
        level: Confidence level in (0, 1).
        n_resamples: Positive number of resamples.
        seed: Non-negative integer seed (use a derived stream seed).

    Returns:
        The interval. With one value it is degenerate (``lower == upper == estimate``).

    Raises:
        ConfigError: On empty or non-finite values or invalid settings.
    """
    if statistic not in ("mean", "median"):
        raise ConfigError("statistic must be 'mean' or 'median'.")
    confidence = _check_level(level)
    resamples = _check_count(n_resamples, "n_resamples")
    rng_seed = _check_seed(seed)
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ConfigError("bootstrap_ci needs a one-dimensional sequence of at least one value.")
    if not np.all(np.isfinite(array)):
        raise ConfigError("bootstrap_ci values must be finite; drop missing values first.")
    ordered = np.sort(array)
    lower, upper = paired_bootstrap_ci(
        list(range(ordered.size)),
        ordered.tolist(),
        n_resamples=resamples,
        seed=rng_seed,
        confidence=confidence,
        statistic=statistic,
    )
    estimate = float(np.mean(ordered)) if statistic == "mean" else float(np.median(ordered))
    return BootstrapCI(
        estimate=estimate,
        lower=float(lower),
        upper=float(upper),
        level=confidence,
        n_resamples=resamples,
        seed=rng_seed,
        statistic=statistic,
    )


def aggregate_runs(
    rows: Sequence[Mapping[str, object]],
    *,
    group_keys: Sequence[str],
    metrics: Sequence[str],
    level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int,
) -> list[dict[str, object]]:
    """Aggregate per-run metrics into one row per (group, metric) with a bootstrap CI.

    The per-run rows themselves are not altered or returned; callers keep them as the
    per-run distribution (REQ-EVL-017).

    Args:
        rows: One mapping per run (and, e.g., estimator/segment); every row must contain
            every ``group_keys`` field. A missing metric field counts as missing.
        group_keys: Fields that define a group (e.g. ``("estimator", "segment")``).
        metrics: Metric fields to aggregate (e.g. ``("rmse_m", "p95_m")``).
        level: Confidence level of the CI of the mean.
        n_resamples: Bootstrap resamples per (group, metric).
        seed: Master seed in ``[0, 2**63)``; each (group, metric) uses
            ``RandomStreams(seed).seed("montecarlo/agg-<digest>")``.

    Returns:
        Rows sorted by group values then metric order, with the group fields and
        ``metric, n_runs, n_missing, mean, median, std, min, max, ci_level, ci_low, ci_high,
        ci_statistic, n_resamples, seed, master_seed``. ``std`` is the sample standard
        deviation (``ddof=1``; ``None`` below 2 runs). Statistics are ``None`` when no run has a
        value, and the CI is ``None`` below 2 runs. ``seed`` is the derived per-row seed that
        reproduces the CI with :func:`bootstrap_ci`.

    Raises:
        ConfigError: On a missing group field, a non-numeric metric or invalid settings.
    """
    confidence = _check_level(level)
    resamples = _check_count(n_resamples, "n_resamples")
    master = _check_seed(seed)
    RandomStreams(master)  # validates the master-seed range early
    keys = tuple(group_keys)
    metric_names = tuple(metrics)
    if len(set(keys)) != len(keys) or len(set(metric_names)) != len(metric_names):
        raise ConfigError("group_keys and metrics must not contain duplicates.")
    if set(keys) & set(metric_names):
        raise ConfigError("A field cannot be both a group key and a metric.")

    groups: dict[tuple[object, ...], dict[str, list[float]]] = {}
    missing: dict[tuple[object, ...], dict[str, int]] = {}
    for index, row in enumerate(rows):
        absent = [key for key in keys if key not in row]
        if absent:
            raise ConfigError(f"row {index} lacks group field(s): {', '.join(absent)}.")
        group = tuple(_plain(row[key]) for key in keys)
        try:
            hash(group)
        except TypeError as exc:
            raise ConfigError(f"row {index} has an unhashable group value.") from exc
        bucket = groups.setdefault(group, {name: [] for name in metric_names})
        gaps = missing.setdefault(group, dict.fromkeys(metric_names, 0))
        for name in metric_names:
            value = _metric_value(row.get(name), where=f"row {index} field {name!r}")
            if value is None:
                gaps[name] += 1
            else:
                bucket[name].append(value)

    output: list[dict[str, object]] = []
    for group in sorted(groups, key=_sort_token):
        for name in metric_names:
            values = np.sort(np.asarray(groups[group][name], dtype=np.float64))
            row_seed = _derived_seed(master, "agg", list(zip(keys, group, strict=True)), name)
            record: dict[str, object] = dict(zip(keys, group, strict=True))
            n_runs = int(values.size)
            ci: BootstrapCI | None = None
            if n_runs >= 2:
                ci = bootstrap_ci(
                    values.tolist(),
                    statistic="mean",
                    level=confidence,
                    n_resamples=resamples,
                    seed=row_seed,
                )
            record.update(
                {
                    "metric": name,
                    "n_runs": n_runs,
                    "n_missing": missing[group][name],
                    "mean": float(np.mean(values)) if n_runs else None,
                    "median": float(np.median(values)) if n_runs else None,
                    "std": float(np.std(values, ddof=1)) if n_runs >= 2 else None,
                    "min": float(values[0]) if n_runs else None,
                    "max": float(values[-1]) if n_runs else None,
                    "ci_level": confidence,
                    "ci_low": ci.lower if ci else None,
                    "ci_high": ci.upper if ci else None,
                    "ci_statistic": "mean",
                    "n_resamples": resamples,
                    "seed": row_seed,
                    "master_seed": master,
                }
            )
            output.append(record)
    return output


# --------------------------------------------------------------------------------------
# Paired comparisons (REQ-EVL-019..023)
# --------------------------------------------------------------------------------------


def min_attainable_p_wilcoxon(n_pairs: int) -> float:
    """Smallest two-sided p-value of the exact Wilcoxon signed-rank test for ``n`` pairs.

    Under the null every one of the ``2**n`` sign patterns of the ``n`` non-zero ranks is
    equally likely; the most extreme statistic (all signs equal) has one-sided probability
    ``2**-n``, so the two-sided minimum is ``min(1, 2 / 2**n)``. ``n`` counts **non-zero**
    differences (zeros are discarded, Wilcox convention). n = 5 gives 0.0625, so p < 0.05
    two-sided is unattainable; n = 6 gives 0.03125. With ties or a normal approximation
    scipy may report a different p, but the exact bound is the design limit.

    Args:
        n_pairs: Number of non-zero paired differences (>= 0).

    Returns:
        The minimum attainable two-sided p-value in (0, 1]; 1.0 for n = 0 or 1.
    """
    if isinstance(n_pairs, bool) or not isinstance(n_pairs, (int, np.integer)) or n_pairs < 0:
        raise ConfigError(f"n_pairs must be a non-negative integer, got {n_pairs!r}.")
    return min(1.0, 2.0 / 2.0 ** int(n_pairs))


@dataclass(frozen=True)
class PairedRow:
    """One paired comparison of two estimators on one metric (lower = better).

    Differences are ``d = b - a`` per shared run key; see ``orientation``. p-values,
    the Holm-adjusted p-value, effect sizes and the CI are always reported together.

    Attributes:
        estimator_a: Alphabetically first estimator name.
        estimator_b: Second estimator name.
        metric: Metric name (unit as in the inputs).
        n_pairs: Run keys with finite values for both estimators.
        n_nonzero: Pairs with a non-zero difference (used by the signed-rank test).
        wilcoxon_statistic: scipy ``wilcoxon`` statistic, ``None`` below 2 pairs.
        p_raw: Two-sided Wilcoxon p (``zero_method="wilcox"``), ``None`` below 2 pairs.
        p_holm: Holm-adjusted p over every tested pair of the same call.
        rank_biserial: Matched rank-biserial correlation in [-1, 1].
        hodges_lehmann: Hodges--Lehmann shift of ``d`` (metric unit).
        median_difference: Median of ``d`` (metric unit).
        mean_difference: Mean of ``d`` (metric unit).
        ci_low: Lower percentile-bootstrap bound of the median of ``d``.
        ci_high: Upper bound.
        ci_level: Confidence level.
        ci_statistic: ``"median"``.
        n_resamples: Bootstrap resamples.
        seed: Derived seed of the bootstrap stream.
        min_attainable_p: :func:`min_attainable_p_wilcoxon` of ``n_nonzero``.
        alpha: Significance level used for the warning.
        warning: Human-readable warning, or ``None``.
        orientation: Sign convention note.
    """

    estimator_a: str
    estimator_b: str
    metric: str
    n_pairs: int
    n_nonzero: int
    wilcoxon_statistic: float | None
    p_raw: float | None
    p_holm: float | None
    rank_biserial: float | None
    hodges_lehmann: float | None
    median_difference: float | None
    mean_difference: float | None
    ci_low: float | None
    ci_high: float | None
    ci_level: float
    ci_statistic: str
    n_resamples: int
    seed: int
    min_attainable_p: float
    alpha: float
    warning: str | None
    orientation: str = ORIENTATION


def _clean_series(
    values: Mapping[str, Mapping[object, float]],
) -> dict[str, dict[Hashable, float]]:
    """Validate estimator names and keep finite values only, keyed by plain run keys."""
    cleaned: dict[str, dict[Hashable, float]] = {}
    for name, series in values.items():
        if not isinstance(name, str) or not name:
            raise ConfigError(f"Estimator names must be non-empty strings, got {name!r}.")
        kept: dict[Hashable, float] = {}
        for key, raw in series.items():
            plain = _plain(key)
            if not isinstance(plain, Hashable):
                raise ConfigError(f"{name}: run key {key!r} is not hashable.")
            if plain in kept:
                raise ConfigError(f"{name}: duplicate run key {key!r}.")
            value = _metric_value(raw, where=f"{name} run {key!r}")
            if value is not None:
                kept[plain] = value
        cleaned[name] = kept
    return cleaned


def paired_comparisons(
    values: Mapping[str, Mapping[object, float]],
    *,
    metric: str,
    level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int,
    alpha: float = 0.05,
) -> list[PairedRow]:
    """All unordered paired Wilcoxon comparisons with Holm adjustment.

    For each pair ``(a, b)`` of sorted estimator names, only run keys whose value is finite
    for both are paired (same seeds, same streams); keys are sorted with a type-aware total
    order before any computation, so mapping order never matters. The test, rank-biserial
    and Hodges--Lehmann shift are ``thesisloc`` ``paired_comparison(proposed=a,
    baseline=b)``; the CI is ``paired_bootstrap_ci`` of the median difference with seed
    ``RandomStreams(seed).seed("montecarlo/pair-<digest>")``. Holm adjustment
    (``holm_adjust``) runs over every pair with a p-value in this call.

    A warning is set when fewer than 2 pairs exist (no test) or when the exact minimum
    attainable p-value exceeds ``alpha`` (the comparison cannot reach significance at that
    level, whatever the data).

    Args:
        values: ``values[estimator][run_key]`` = metric value, lower = better.
        metric: Metric name copied into each row.
        level: CI confidence level.
        n_resamples: Bootstrap resamples per pair.
        seed: Master seed in ``[0, 2**63)``.
        alpha: Significance level used only for the warning.

    Returns:
        Rows in ``(estimator_a, estimator_b)`` order; empty with fewer than 2 estimators.
    """
    confidence = _check_level(level)
    resamples = _check_count(n_resamples, "n_resamples")
    master = _check_seed(seed)
    RandomStreams(master)
    threshold = _check_level(alpha, "alpha")
    series = _clean_series(values)
    names = sorted(series)

    drafts: list[PairedRow] = []
    for i, name_a in enumerate(names):
        for name_b in names[i + 1 :]:
            drafts.append(
                _pair(
                    series[name_a],
                    series[name_b],
                    names=(name_a, name_b),
                    metric=metric,
                    confidence=confidence,
                    resamples=resamples,
                    pair_seed=_derived_seed(master, "pair", metric, name_a, name_b),
                    alpha=threshold,
                )
            )

    tested = [index for index, row in enumerate(drafts) if row.p_raw is not None]
    adjusted = holm_adjust([drafts[index].p_raw for index in tested]) if tested else []
    holm = {index: float(p) for index, p in zip(tested, adjusted, strict=True)}
    return [dataclasses.replace(row, p_holm=holm.get(index)) for index, row in enumerate(drafts)]


def _pair(
    series_a: Mapping[Hashable, float],
    series_b: Mapping[Hashable, float],
    *,
    names: tuple[str, str],
    metric: str,
    confidence: float,
    resamples: int,
    pair_seed: int,
    alpha: float,
) -> PairedRow:
    """One unadjusted :class:`PairedRow` (``p_holm`` is filled in by the caller)."""
    shared = sorted(series_a.keys() & series_b.keys(), key=_sort_token)
    a_values = [series_a[key] for key in shared]
    b_values = [series_b[key] for key in shared]
    differences = np.asarray(b_values, dtype=np.float64) - np.asarray(a_values, dtype=np.float64)
    n_pairs = len(shared)
    n_nonzero = int(np.count_nonzero(differences))
    statistic: float | None = None
    p_raw: float | None = None
    rank_biserial: float | None = None
    hodges_lehmann: float | None = None
    median_difference: float | None = None
    mean_difference: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    if n_pairs:
        hodges_lehmann = float(hodges_lehmann_shift(differences.tolist()))
        median_difference = float(np.median(differences))
        mean_difference = float(np.mean(differences))
    if n_pairs >= 2:
        result = paired_comparison(a_values, b_values)
        n_nonzero = int(result["n_nonzero"])
        statistic = float(result["wilcoxon_statistic"])
        p_raw = float(result["p_raw"])
        rank_biserial = float(result["rank_biserial"])
        hodges_lehmann = float(result["hodges_lehmann_improvement"])
        low, high = paired_bootstrap_ci(
            list(range(n_pairs)),
            differences.tolist(),
            n_resamples=resamples,
            seed=pair_seed,
            confidence=confidence,
            statistic="median",
        )
        ci_low, ci_high = float(low), float(high)

    p_min = min_attainable_p_wilcoxon(n_nonzero)
    warnings: list[str] = []
    if n_pairs < 2:
        warnings.append(f"n_pairs={n_pairs} < 2: no paired test, no CI")
    elif p_min > alpha:
        warnings.append(
            f"n_nonzero={n_nonzero}: minimum attainable two-sided exact Wilcoxon p = "
            f"{p_min:.6g} > alpha = {alpha:g}; this comparison cannot reach significance "
            "at alpha whatever the data"
        )
    if 0 < n_nonzero < n_pairs:
        warnings.append(f"{n_pairs - n_nonzero} zero difference(s) discarded by the test")
    return PairedRow(
        estimator_a=names[0],
        estimator_b=names[1],
        metric=metric,
        n_pairs=n_pairs,
        n_nonzero=n_nonzero,
        wilcoxon_statistic=statistic,
        p_raw=p_raw,
        p_holm=None,
        rank_biserial=rank_biserial,
        hodges_lehmann=hodges_lehmann,
        median_difference=median_difference,
        mean_difference=mean_difference,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_level=confidence,
        ci_statistic="median",
        n_resamples=resamples,
        seed=pair_seed,
        min_attainable_p=p_min,
        alpha=alpha,
        warning="; ".join(warnings) if warnings else None,
    )


def to_records(rows: Sequence[PairedRow]) -> list[dict[str, object]]:
    """Flat dictionaries (one per row, field order preserved) for CSV/Parquet export."""
    return [dataclasses.asdict(row) for row in rows]


# --------------------------------------------------------------------------------------
# Friedman + Nemenyi (REQ-EVL-021)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FriedmanResult:
    """Friedman test, Nemenyi post-hoc and critical-difference data for k >= 3 estimators.

    Attributes:
        estimators: Sorted estimator names (k of them).
        n_blocks: Complete blocks N (run keys finite for every estimator).
        n_incomplete: Run keys present for some but not all estimators (excluded).
        statistic: scipy ``friedmanchisquare`` statistic (tie-corrected), ``None`` if
            undefined (N < 2 or every block fully tied).
        p_value: Its chi-square p-value with k - 1 degrees of freedom.
        iman_davenport_f: ``(N-1) chi2 / (N(k-1) - chi2)`` from ``statistic``; ``None`` when
            undefined (including perfect concordance, zero denominator).
        iman_davenport_p: Its F(k-1, (k-1)(N-1)) upper-tail p-value.
        mean_ranks: Mean rank per estimator; rank 1 = lowest metric value, ties averaged.
        critical_difference: Nemenyi CD in rank units at ``alpha``.
        q_alpha: Studentized-range quantile ``q(1-alpha; k, inf) / sqrt(2)``.
        alpha: Significance level of the CD.
        nemenyi_p: Pairwise Nemenyi p-values, stored for both ``(a, b)`` and ``(b, a)``.
        warning: Human-readable warning, or ``None``.
    """

    estimators: tuple[str, ...]
    n_blocks: int
    n_incomplete: int
    statistic: float | None
    p_value: float | None
    iman_davenport_f: float | None
    iman_davenport_p: float | None
    mean_ranks: dict[str, float]
    critical_difference: float | None
    q_alpha: float
    alpha: float
    nemenyi_p: dict[tuple[str, str], float]
    warning: str | None


def nemenyi_q_alpha(k: int, alpha: float = 0.05) -> float:
    """Two-tailed Nemenyi critical value ``q_alpha`` for ``k`` estimators (Demsar 2006).

    ``studentized_range.ppf(1 - alpha, k, inf) / sqrt(2)``; k = 4, alpha = 0.05 gives 2.569.
    """
    count = _check_count(k, "k")
    if count < 2:
        raise ConfigError("k must be at least 2.")
    level = _check_level(alpha, "alpha")
    return float(studentized_range.ppf(1.0 - level, count, np.inf)) / math.sqrt(2.0)


def friedman_nemenyi(
    values: Mapping[str, Mapping[object, float]],
    *,
    alpha: float = 0.05,
) -> FriedmanResult | None:
    """Friedman test with Nemenyi post-hoc and CD data (Demsar 2006, section 3.2.2).

    Blocks are run keys with a finite value for **every** estimator; incomplete keys are
    excluded and counted. Within each block the estimators are ranked with rank 1 for the
    lowest value (best for an error metric), ties averaged. The Nemenyi p of a pair is
    ``studentized_range.sf(|R_i - R_j| / sqrt(k(k+1)/(6N)) * sqrt(2), k, inf)`` and
    ``CD = q_alpha * sqrt(k(k+1)/(6N))``.

    Args:
        values: ``values[estimator][run_key]`` = metric value, lower = better.
        alpha: Significance level of the critical difference.

    Returns:
        ``None`` when fewer than 3 estimators are given (use :func:`paired_comparisons`);
        otherwise the result. With N < 2 complete blocks the test statistics are ``None`` and
        a warning is set.
    """
    level = _check_level(alpha, "alpha")
    series = _clean_series(values)
    names = tuple(sorted(series))
    k = len(names)
    if k < 3:
        return None
    all_keys = set().union(*(series[name].keys() for name in names))
    complete = sorted(
        (key for key in all_keys if all(key in series[name] for name in names)),
        key=_sort_token,
    )
    n_blocks = len(complete)
    n_incomplete = len(all_keys) - n_blocks
    q_alpha = nemenyi_q_alpha(k, level)
    warnings: list[str] = []
    if n_incomplete:
        warnings.append(f"{n_incomplete} incomplete run key(s) excluded")
    if n_blocks == 0:
        warnings.append("no complete block: nothing to test")
        return FriedmanResult(
            estimators=names,
            n_blocks=0,
            n_incomplete=n_incomplete,
            statistic=None,
            p_value=None,
            iman_davenport_f=None,
            iman_davenport_p=None,
            mean_ranks={},
            critical_difference=None,
            q_alpha=q_alpha,
            alpha=level,
            nemenyi_p={},
            warning="; ".join(warnings),
        )

    matrix = np.array([[series[name][key] for name in names] for key in complete])
    ranks = rankdata(matrix, axis=1, method="average")
    mean_rank_array = np.mean(ranks, axis=0)
    mean_ranks = {name: float(mean_rank_array[j]) for j, name in enumerate(names)}
    standard_error = math.sqrt(k * (k + 1) / (6.0 * n_blocks))
    nemenyi: dict[tuple[str, str], float] = {}
    for i in range(k):
        for j in range(i + 1, k):
            z = abs(float(mean_rank_array[i] - mean_rank_array[j])) / standard_error
            p = float(studentized_range.sf(z * math.sqrt(2.0), k, np.inf))
            p = min(1.0, max(0.0, p))
            nemenyi[(names[i], names[j])] = p
            nemenyi[(names[j], names[i])] = p

    statistic: float | None = None
    p_value: float | None = None
    f_stat: float | None = None
    f_p: float | None = None
    if n_blocks < 2:
        warnings.append("fewer than 2 complete blocks: Friedman test undefined")
    elif bool(np.all(matrix == matrix[:, :1])):
        # scipy's tie correction is zero here and its statistic would be 0/0.
        warnings.append("every block is fully tied: Friedman statistic undefined")
    else:
        test = friedmanchisquare(*(matrix[:, j] for j in range(k)))
        if math.isfinite(float(test.statistic)):
            statistic = float(test.statistic)
            p_value = float(test.pvalue)
            denominator = n_blocks * (k - 1) - statistic
            if denominator > 0:
                f_stat = (n_blocks - 1) * statistic / denominator
                f_p = float(f_distribution.sf(f_stat, k - 1, (k - 1) * (n_blocks - 1)))
            else:
                warnings.append("Iman-Davenport F undefined (perfect concordance)")
        else:
            warnings.append("every block is fully tied: Friedman statistic undefined")
        if n_blocks <= 10 or k <= 5:
            warnings.append(SMALL_FRIEDMAN)
    return FriedmanResult(
        estimators=names,
        n_blocks=n_blocks,
        n_incomplete=n_incomplete,
        statistic=statistic,
        p_value=p_value,
        iman_davenport_f=f_stat,
        iman_davenport_p=f_p,
        mean_ranks=mean_ranks,
        critical_difference=q_alpha * standard_error,
        q_alpha=q_alpha,
        alpha=level,
        nemenyi_p=nemenyi,
        warning="; ".join(warnings) if warnings else None,
    )
