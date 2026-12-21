"""Monte Carlo aggregation and paired statistics (M10, REQ-EVL-017..023); synthetic E0 only."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import friedmanchisquare, studentized_range
from thesisloc.experiments.step9_statistics import (
    holm_adjust,
    paired_bootstrap_ci,
    paired_comparison,
)
from thesisloc.metrics.ml_evaluation import paired_wilcoxon

from thesisim.core.errors import ConfigError
from thesisim.core.rng import RandomStreams
from thesisim.evaluation.montecarlo import (
    BootstrapCI,
    FriedmanResult,
    PairedRow,
    aggregate_runs,
    bootstrap_ci,
    friedman_nemenyi,
    min_attainable_p_wilcoxon,
    nemenyi_q_alpha,
    paired_comparisons,
    to_records,
)

FAST = 400  # bootstrap resamples in tests


def _three_estimators(n: int = 12, seed: int = 7) -> dict[str, dict[object, float]]:
    rng = np.random.default_rng(seed)
    base = rng.normal(5.0, 1.0, n)
    return {
        "ekf": {k: float(base[k] + rng.normal(0.0, 0.3)) for k in range(n)},
        "pf": {k: float(base[k] + 0.4 + rng.normal(0.0, 0.3)) for k in range(n)},
        "ukf": {k: float(base[k] + 0.1 + rng.normal(0.0, 0.3)) for k in range(n)},
    }


# ---------------------------------------------------------------------------- bootstrap


def test_bootstrap_is_deterministic_and_order_invariant() -> None:
    values = [3.2, 1.1, 4.8, 2.0, 2.0, 5.5, 0.7]
    first = bootstrap_ci(values, seed=11, n_resamples=FAST)
    again = bootstrap_ci(list(reversed(values)), seed=11, n_resamples=FAST)
    assert first == again
    assert isinstance(first, BootstrapCI)
    assert first.method == "percentile" and first.statistic == "mean"
    assert first.lower <= first.estimate <= first.upper
    assert first.estimate == pytest.approx(np.mean(values))
    assert bootstrap_ci(values, seed=12, n_resamples=FAST) != first


def test_bootstrap_equals_thesisloc_percentile_ci() -> None:
    values = sorted([0.4, 2.2, 1.7, 3.9, 0.9, 2.8, 1.3, 5.1])
    for statistic in ("mean", "median"):
        ours = bootstrap_ci(values, statistic=statistic, level=0.9, n_resamples=FAST, seed=5)
        reference = paired_bootstrap_ci(
            list(range(len(values))),
            values,
            n_resamples=FAST,
            seed=5,
            confidence=0.9,
            statistic=statistic,
        )
        assert (ours.lower, ours.upper) == reference


def test_bootstrap_coverage_sanity() -> None:
    streams = RandomStreams(2026)
    data_rng = streams.generator("tests/montecarlo-coverage")
    hits = 0
    repetitions = 200
    for repetition in range(repetitions):
        sample = data_rng.normal(10.0, 2.0, 40)
        ci = bootstrap_ci(sample.tolist(), n_resamples=300, seed=repetition)
        hits += ci.lower <= 10.0 <= ci.upper
    # Nominal 95 %; the percentile bootstrap undercovers slightly at n = 40.
    assert hits / repetitions >= 0.88


@pytest.mark.parametrize(
    ("kwargs", "values"),
    [
        ({"level": 1.0}, [1.0, 2.0]),
        ({"level": 0.0}, [1.0, 2.0]),
        ({"n_resamples": 0}, [1.0, 2.0]),
        ({}, []),
        ({}, [1.0, float("nan")]),
    ],
)
def test_bootstrap_rejects_bad_input(kwargs: dict[str, float], values: list[float]) -> None:
    with pytest.raises(ConfigError):
        bootstrap_ci(values, seed=1, **kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- aggregation


def _runs() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(3)
    for run in range(9):
        for estimator in ("ekf", "pf"):
            for segment in ("indoor_A", "outdoor"):
                rows.append(
                    {
                        "run": run,
                        "estimator": estimator,
                        "segment": segment,
                        "rmse_m": float(rng.gamma(2.0, 1.5)),
                        "p95_m": float(rng.gamma(3.0, 2.0)),
                    }
                )
    rows[0]["rmse_m"] = None
    rows[1]["rmse_m"] = float("nan")
    del rows[2]["p95_m"]
    return rows


def test_aggregate_runs_columns_missing_and_order_invariance() -> None:
    rows = _runs()
    kwargs = {
        "group_keys": ("estimator", "segment"),
        "metrics": ("rmse_m", "p95_m"),
        "n_resamples": FAST,
        "seed": 99,
    }
    result = aggregate_runs(rows, **kwargs)  # type: ignore[arg-type]
    shuffled = list(rows)
    random.Random(4).shuffle(shuffled)
    assert aggregate_runs(shuffled, **kwargs) == result  # type: ignore[arg-type]
    assert len(result) == 2 * 2 * 2
    expected_columns = {
        "estimator", "segment", "metric", "n_runs", "n_missing", "mean", "median", "std",
        "min", "max", "ci_level", "ci_low", "ci_high", "ci_statistic", "n_resamples", "seed",
    }  # fmt: skip
    assert expected_columns <= set(result[0])
    first = next(r for r in result if r["estimator"] == "ekf" and r["segment"] == "indoor_A")
    assert first["metric"] == "rmse_m"
    assert (first["n_runs"], first["n_missing"]) == (8, 1)
    values = [
        float(str(r["rmse_m"]))
        for r in rows
        if r["estimator"] == "ekf" and r["segment"] == "indoor_A" and r["rmse_m"] is not None
    ]
    finite = [v for v in values if math.isfinite(v)]
    assert first["mean"] == pytest.approx(np.mean(finite))
    assert first["std"] == pytest.approx(np.std(finite, ddof=1))
    ci = bootstrap_ci(finite, n_resamples=FAST, seed=int(str(first["seed"])))
    assert (first["ci_low"], first["ci_high"]) == (ci.lower, ci.upper)
    seeds = {r["seed"] for r in result}
    assert len(seeds) == len(result)  # every (group, metric) has its own stream


def test_aggregate_runs_group_seed_independent_of_other_groups() -> None:
    rows = _runs()
    kwargs = {"group_keys": ("estimator",), "metrics": ("rmse_m",), "n_resamples": FAST}
    full = aggregate_runs(rows, seed=5, **kwargs)  # type: ignore[arg-type]
    only_pf = aggregate_runs(
        [r for r in rows if r["estimator"] == "pf"],
        seed=5,
        **kwargs,  # type: ignore[arg-type]
    )
    assert only_pf == [r for r in full if r["estimator"] == "pf"]


def test_aggregate_runs_empty_and_single_groups() -> None:
    rows = [
        {"e": "a", "x": 2.0},
        {"e": "b", "x": None},
        {"e": "c", "x": float("inf")},
    ]
    out = {r["e"]: r for r in aggregate_runs(rows, group_keys=["e"], metrics=["x"], seed=1)}
    assert out["a"]["n_runs"] == 1 and out["a"]["std"] is None and out["a"]["ci_low"] is None
    assert out["b"]["n_runs"] == 0 and out["b"]["mean"] is None and out["b"]["n_missing"] == 1
    assert out["c"]["n_missing"] == 1
    with pytest.raises(ConfigError):
        aggregate_runs([{"x": 1.0}], group_keys=["e"], metrics=["x"], seed=1)
    with pytest.raises(ConfigError):
        aggregate_runs([{"e": "a", "x": "bad"}], group_keys=["e"], metrics=["x"], seed=1)


# ------------------------------------------------------------------------ paired tests


def test_min_attainable_p() -> None:
    assert min_attainable_p_wilcoxon(5) == 0.0625
    assert min_attainable_p_wilcoxon(6) == 0.03125
    assert min_attainable_p_wilcoxon(0) == 1.0
    assert min_attainable_p_wilcoxon(1) == 1.0
    with pytest.raises(ConfigError):
        min_attainable_p_wilcoxon(-1)


def test_n5_cannot_reach_005_and_warns() -> None:
    values = {
        "a": {seed: 1.0 + seed for seed in range(5)},
        "b": {seed: 1.5 + 1.1 * seed for seed in range(5)},
    }
    (row,) = paired_comparisons(values, metric="rmse_m", n_resamples=FAST, seed=1)
    assert row.n_pairs == row.n_nonzero == 5
    assert row.p_raw == pytest.approx(0.0625)  # exact, all signs equal
    assert row.min_attainable_p == 0.0625
    assert row.warning is not None and "cannot reach" in row.warning
    assert row.rank_biserial == 1.0  # every run favours a (lower values)
    six = {name: {**series, 5: series[4] + (0.0 if name == "a" else 3.0)} for name, series in values.items()}  # fmt: skip
    (row6,) = paired_comparisons(six, metric="rmse_m", n_resamples=FAST, seed=1)
    assert row6.min_attainable_p == 0.03125 and row6.warning is None


def test_paired_matches_thesisloc_and_ml07_convention() -> None:
    values = _three_estimators()
    rows = paired_comparisons(values, metric="rmse_m", n_resamples=FAST, seed=8)
    assert [(r.estimator_a, r.estimator_b) for r in rows] == [
        ("ekf", "pf"),
        ("ekf", "ukf"),
        ("pf", "ukf"),
    ]
    for row in rows:
        keys = sorted(values[row.estimator_a])
        a = [values[row.estimator_a][k] for k in keys]
        b = [values[row.estimator_b][k] for k in keys]
        reference = paired_comparison(a, b)
        assert row.p_raw == reference["p_raw"]
        assert row.rank_biserial == reference["rank_biserial"]
        assert row.hodges_lehmann == reference["hodges_lehmann_improvement"]
        assert row.median_difference == reference["median_improvement"]
        ml07 = paired_wilcoxon(a, b)
        assert row.p_raw == pytest.approx(ml07["p_value"])
        assert row.rank_biserial == pytest.approx(-float(ml07["effect_rank_biserial"]))
        improvements = (np.asarray(b) - np.asarray(a)).tolist()
        ci = paired_bootstrap_ci(keys, improvements, n_resamples=FAST, seed=row.seed)
        assert (row.ci_low, row.ci_high) == ci
        assert row.p_raw is not None and row.p_holm is not None
        assert row.ci_low is not None and row.rank_biserial is not None  # never a p alone
    assert [r.p_holm for r in rows] == holm_adjust([r.p_raw for r in rows])


def test_paired_missing_values_and_records() -> None:
    values = _three_estimators(n=8)
    values["pf"][3] = float("nan")
    values["ukf"][5] = None  # type: ignore[assignment]
    del values["ekf"][0]
    rows = paired_comparisons(values, metric="rmse_m", n_resamples=FAST, seed=2)
    counts = {(r.estimator_a, r.estimator_b): r.n_pairs for r in rows}
    assert counts == {("ekf", "pf"): 6, ("ekf", "ukf"): 6, ("pf", "ukf"): 6}
    records = to_records(rows)
    assert records[0]["estimator_a"] == "ekf" and "orientation" in records[0]
    assert list(records[0]) == [f.name for f in PairedRow.__dataclass_fields__.values()]


def test_paired_too_few_pairs() -> None:
    values = {"a": {1: 1.0, 2: 2.0}, "b": {1: 1.5}, "c": {}}
    rows = {(r.estimator_a, r.estimator_b): r for r in paired_comparisons(values, metric="m", seed=1)}  # fmt: skip
    one = rows[("a", "b")]
    assert one.n_pairs == 1 and one.p_raw is None and one.p_holm is None and one.ci_low is None
    assert one.median_difference == 0.5 and one.warning is not None
    none = rows[("a", "c")]
    assert none.n_pairs == 0 and none.median_difference is None
    assert paired_comparisons({"a": {1: 1.0}}, metric="m", seed=1) == []


# -------------------------------------------------------------------- Friedman/Nemenyi

# Demsar (2006), JMLR 7, Table 6 (p. 14): AUC of four C4.5 variants on 14 data sets. AUC is
# higher-is-better, so the negated AUC is ranked. The table's rounded values tie on
# "voting" (0.975), which the paper ranks 2 and 3; 0.9751 restores the published ranks.
DEMSAR_AUC = {
    "C4.5": [0.763, 0.599, 0.954, 0.628, 0.882, 0.936, 0.661, 0.583, 0.775, 1.000, 0.940,
             0.619, 0.972, 0.957],
    "C4.5+m": [0.768, 0.591, 0.971, 0.661, 0.888, 0.931, 0.668, 0.583, 0.838, 1.000, 0.962,
               0.666, 0.981, 0.978],
    "C4.5+cf": [0.771, 0.590, 0.968, 0.654, 0.886, 0.916, 0.609, 0.563, 0.866, 1.000, 0.965,
                0.614, 0.9751, 0.946],
    "C4.5+m+cf": [0.798, 0.569, 0.967, 0.657, 0.898, 0.931, 0.685, 0.625, 0.875, 1.000,
                  0.962, 0.669, 0.975, 0.970],
}  # fmt: skip


def test_friedman_reproduces_demsar_worked_example() -> None:
    values = {name: {i: -v for i, v in enumerate(col)} for name, col in DEMSAR_AUC.items()}
    result = friedman_nemenyi(values)
    assert isinstance(result, FriedmanResult)
    assert result.n_blocks == 14 and result.estimators == tuple(sorted(DEMSAR_AUC))
    published = {"C4.5": 3.143, "C4.5+m": 2.000, "C4.5+cf": 2.893, "C4.5+m+cf": 1.964}
    for name, rank in published.items():
        assert result.mean_ranks[name] == pytest.approx(rank, abs=5e-4)
    k, n = 4, 14
    # Demsar's (uncorrected) chi2_F = 9.28 and F_F = 3.69 from the mean ranks.
    chi2 = (
        12
        * n
        / (k * (k + 1))
        * (sum(r**2 for r in result.mean_ranks.values()) - k * (k + 1) ** 2 / 4)
    )
    assert chi2 == pytest.approx(9.28, abs=0.005)
    assert (n - 1) * chi2 / (n * (k - 1) - chi2) == pytest.approx(3.69, abs=0.005)
    # The reported statistic is scipy's (tie-corrected), and F_F is computed from it.
    columns = [[values[name][i] for i in range(n)] for name in result.estimators]
    assert result.statistic == pytest.approx(friedmanchisquare(*columns).statistic, rel=1e-12)
    assert result.statistic is not None and result.iman_davenport_f is not None
    expected_f = (n - 1) * result.statistic / (n * (k - 1) - result.statistic)
    assert result.iman_davenport_f == pytest.approx(expected_f)
    assert result.critical_difference == pytest.approx(1.25, abs=0.005)  # p. 14


def test_critical_difference_table_value() -> None:
    assert nemenyi_q_alpha(4, 0.05) == pytest.approx(2.569, abs=5e-4)
    values = {
        name: {run: float(run + offset) for run in range(10)}
        for name, offset in (("a", 0.0), ("b", 0.1), ("c", 0.2), ("d", 0.3))
    }
    result = friedman_nemenyi(values)
    assert result is not None and result.critical_difference is not None
    assert result.critical_difference == pytest.approx(2.569 * math.sqrt(4 * 5 / 60), abs=1e-3)
    assert result.critical_difference == pytest.approx(1.483, abs=1e-3)


def test_nemenyi_symmetric_and_formula() -> None:
    values = _three_estimators(n=15)
    result = friedman_nemenyi(values)
    assert result is not None
    names = result.estimators
    se = math.sqrt(3 * 4 / (6 * 15))
    for a in names:
        for b in names:
            if a == b:
                continue
            assert result.nemenyi_p[(a, b)] == result.nemenyi_p[(b, a)]
            z = abs(result.mean_ranks[a] - result.mean_ranks[b]) / se
            assert result.nemenyi_p[(a, b)] == pytest.approx(
                studentized_range.sf(z * math.sqrt(2), 3, np.inf)
            )
    assert sum(result.mean_ranks.values()) == pytest.approx(3 * 4 / 2)


def test_friedman_complete_blocks_and_small_cases() -> None:
    assert friedman_nemenyi({"a": {1: 1.0}, "b": {1: 2.0}}) is None
    values = _three_estimators(n=6)
    values["pf"][2] = float("nan")
    del values["ukf"][4]
    result = friedman_nemenyi(values)
    assert result is not None and result.n_blocks == 4 and result.n_incomplete == 2
    assert result.warning is not None and "incomplete" in result.warning
    single = friedman_nemenyi({"a": {1: 1.0}, "b": {1: 2.0}, "c": {1: 3.0}})
    assert single is not None and single.statistic is None and single.warning is not None
    empty = friedman_nemenyi({"a": {1: 1.0}, "b": {2: 2.0}, "c": {3: 3.0}})
    assert empty is not None and empty.n_blocks == 0 and empty.critical_difference is None
    tied = friedman_nemenyi({name: {1: 1.0, 2: 4.0} for name in "abc"})
    assert tied is not None and tied.statistic is None and tied.p_value is None
    assert tied.warning is not None and "fully tied" in tied.warning
    assert set(tied.nemenyi_p.values()) == {1.0}


# ---------------------------------------------------------------------------- property


@settings(max_examples=25, deadline=None)
@given(
    data=st.lists(
        st.tuples(*(st.integers(min_value=0, max_value=6) for _ in range(3))),
        min_size=3,
        max_size=9,
    ),
    order_seed=st.integers(min_value=0, max_value=1_000),
)
def test_permuting_run_keys_changes_nothing(
    data: list[tuple[int, int, int]], order_seed: int
) -> None:
    names = ("ekf", "pf", "ukf")
    values = {
        name: {f"run{index}": float(row[j]) / 2.0 for index, row in enumerate(data)}
        for j, name in enumerate(names)
    }
    order = list(range(len(data)))
    random.Random(order_seed).shuffle(order)
    reordered = {name: {f"run{i}": values[name][f"run{i}"] for i in order} for name in names}
    kwargs = {"metric": "rmse_m", "n_resamples": 50, "seed": 3}
    assert paired_comparisons(reordered, **kwargs) == paired_comparisons(values, **kwargs)  # type: ignore[arg-type]
    assert friedman_nemenyi(reordered) == friedman_nemenyi(values)
    # Relabelling run keys consistently leaves every rank-based quantity unchanged.
    relabelled = {
        name: {f"seed{order[i]}": values[name][f"run{i}"] for i in range(len(data))}
        for name in names
    }
    for before, after in zip(
        paired_comparisons(values, **kwargs),  # type: ignore[arg-type]
        paired_comparisons(relabelled, **kwargs),  # type: ignore[arg-type]
        strict=True,
    ):
        assert (before.p_raw, before.rank_biserial, before.hodges_lehmann) == (
            after.p_raw,
            after.rank_biserial,
            after.hodges_lehmann,
        )
    first, second = friedman_nemenyi(values), friedman_nemenyi(relabelled)
    assert first is not None and second is not None
    assert first.mean_ranks == pytest.approx(second.mean_ranks)
    assert first.nemenyi_p == pytest.approx(second.nemenyi_p)
