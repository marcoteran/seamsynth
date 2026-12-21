"""M11 batch figures 8, 16, 17, 18, 19 (tables) and 20 on fake M10 batches.

The fake runner below writes well-formed bundles of the real schemas (run metrics of every
column, error series, transition events, estimator timing) whose values are deterministic
functions of the run seed and levels; nothing here is a simulation. Two batches are built
once per session with the real M10 executor and aggregation: a one-at-a-time design
(``ble_beacons`` x ``walking_speed_mps``) and a two-factor full factorial (``ble_beacons``
x ``particle_count``). The shared ``figure_batches``/``figure_run`` fixtures of
``figure_fixtures`` cover the single-run, one-factor and pruned cases.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest
from figure_fixtures import (
    FAKE_ESTIMATORS,
    FigureBatches,
    _manifest,
    _segment,
    figure_batches,
    figure_run,
    repository_shim,
)

from thesisim.batch.executor import RunPayload
from thesisim.batch.single_run import RunBundles
from thesisim.core.errors import ConfigError, OutputExistsError
from thesisim.evaluation.montecarlo import friedman_nemenyi
from thesisim.figures import captions, registry, style
from thesisim.figures.output import TableText, save_table, table_files
from thesisim.figures.results_sensitivity import factor_slice, batch_factors
from thesisim.figures.results_statistics import cliques, recompute_friedman
from thesisim.figures.sources import load_sources
from thesisim.figures.tables import COLUMNS, RenderedTable, latex_escape

pytestmark = pytest.mark.slow

__all__ = ["figure_batches", "figure_run"]  # fixtures imported for pytest

_CACHE: dict[str, Any] = {}
EVENTS = (("transition", "transition_A", 8.0, 2.0), ("dropout", "ble", 12.0, 3.0))


# ---------------------------------------------------------------------------- fake runner
def _numeric_levels(levels: dict[str, Any]) -> float:
    return float(
        sum(
            float(v)
            for v in levels.values()
            if isinstance(v, int | float) and not isinstance(v, bool)
        )
    )


def stats_runner(payload: RunPayload, directory: Path) -> None:
    """Fake run with every product the batch figures read (deterministic in seed/levels)."""
    from thesisim.evaluation.runner import errors_schema, events_schema, metrics_schema
    from thesisim.evaluation.scorer import INTEGER_COLUMNS, METRIC_COLUMNS
    from thesisim.models.runner import write_parquet

    scale = 1.0 + 0.05 * _numeric_levels(payload.levels)
    particles = float(payload.levels.get("particle_count", 100))
    sensors = directory / "sensors" / "20260101T000000Z_sensors"
    sensors.mkdir(parents=True)
    (sensors / "truth_log.parquet").write_bytes(b"truth placeholder " * 50)
    _manifest(sensors, seed=payload.seed, survey_seed=7)
    models = directory / "models" / "20260101T000001Z_models"
    models.mkdir(parents=True)
    (models / "model_outputs.parquet").write_bytes(b"model outputs " * 10)
    _manifest(models, dummy_models=["dummy_ble"])
    estimation = directory / "estimation" / "20260101T000002Z_estimation"
    estimation.mkdir(parents=True)
    (estimation / "estimator_outputs.parquet").write_bytes(b"estimator outputs " * 10)
    timing: dict[str, Any] = {}
    metrics: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    times = np.arange(0.0, 20.0, 0.5)
    for k, (name, kind, oracle) in enumerate(FAKE_ESTIMATORS):
        rng = np.random.default_rng([payload.seed % 2**32, k])
        values = np.exp(rng.normal(np.log((0.5 + 0.4 * k) * scale), 0.4, times.size))
        for t, e in zip(times, values, strict=True):
            seg = _segment(float(t))
            errors.append(
                dict(
                    estimator=name,
                    oracle=oracle,
                    time_s=float(t),
                    error_m=float(e),
                    segment=seg,
                    context=seg.split("_")[0],
                    nees=1.0,
                )
            )
        row: dict[str, Any] = dict(
            estimator=name,
            label=name,
            kind=kind,
            oracle=oracle,
            scope_kind="overall",
            scope="all",
        )
        for column in METRIC_COLUMNS:
            row[column] = 0 if column in INTEGER_COLUMNS else None
        p95 = float(np.percentile(values, 95))
        row.update(
            n_outputs=int(times.size),
            n_scored=int(times.size),
            mean_m=float(values.mean()),
            median_m=float(np.median(values)),
            rmse_m=float(np.sqrt(np.mean(values**2))),
            p75_m=float(np.percentile(values, 75)),
            p90_m=float(np.percentile(values, 90)),
            p95_m=p95,
            ce95_m=p95,
            max_m=float(values.max()),
            availability=float(min(1.0, 0.85 + 0.03 * k + 0.02 * rng.random())),
            anees=None if kind == "source" else float(1.0 + 0.3 * rng.normal()),
            transition_spike_ratio=float(1.2 + 0.4 * k + 0.1 * rng.random()),
        )
        metrics.append(row)
        segment_row = dict(row, scope_kind="segment", scope="outdoor", rmse_m=row["rmse_m"] * 2)
        metrics.append(segment_row)
        if kind != "source":
            mean_ms = 0.02 * (k + 1) * particles / 100.0 * (1.0 + 0.1 * rng.random())
            timing[name] = dict(
                calls=400,
                mean_ms=mean_ms,
                p95_ms=2 * mean_ms,
                max_ms=3 * mean_ms,
                total_s=400 * mean_ms / 1e3,
            )
        for event_kind, event, onset, duration in EVENTS:
            never = name == "beta" and event_kind == "dropout" and payload.replicate == 0
            events.append(
                dict(
                    estimator=name,
                    oracle=oracle,
                    event_kind=event_kind,
                    event=event,
                    mode=event_kind,
                    onset_s=onset,
                    duration_s=duration,
                    peak_error_during_m=float(values.max()),
                    recovery_time_s=None if never else float(0.5 + k + rng.random()),
                    pre_mean_error_m=1.0,
                    post_mean_error_m=1.0,
                )
            )
    (estimation / "estimator_timing.json").write_text(
        json.dumps(dict(note="fake wall time", estimators=timing), sort_keys=True), "utf-8"
    )
    _manifest(estimation)
    evaluation = directory / "evaluation" / "20260101T000003Z_evaluation"
    evaluation.mkdir(parents=True)
    write_parquet(evaluation / "run_metrics.parquet", metrics_schema(), metrics)
    write_parquet(evaluation / "error_series.parquet", errors_schema(), errors)
    write_parquet(evaluation / "transition_events.parquet", events_schema(), events)
    _manifest(evaluation, seed=payload.seed)


@dataclass(frozen=True)
class StatBatches:
    """``oat``: one-at-a-time, 5 points x 3; ``factorial``: 2 x 2 full factorial x 3."""

    oat: Path
    factorial: Path


def _sweep(name: str, design: str, factors: list[dict[str, Any]]) -> Any:
    from thesisim.batch.sweep import SweepDefinition

    return SweepDefinition.model_validate_json(
        json.dumps(dict(name=name, log_level="summary", design=dict(kind=design), factors=factors))
    )


@pytest.fixture(scope="session")
def stat_batches(tmp_path_factory: pytest.TempPathFactory) -> StatBatches:
    if "stat" not in _CACHE:
        from thesisim.batch.aggregate import aggregate_batch
        from thesisim.batch.executor import run_batch
        from thesisim.batch.sweep import load_base

        root = tmp_path_factory.mktemp("m11_stat_batches")
        sweeps = {
            "oat": _sweep(
                "fig_oat",
                "one_at_a_time",
                [
                    dict(name="ble_beacons", alias="ble_beacons", levels=[2, 4, 8], baseline=4),
                    dict(
                        name="walking_speed_mps",
                        alias="walking_speed_mps",
                        levels=[1.0, 1.2, 1.4],
                        baseline=1.2,
                    ),
                ],
            ),
            "factorial": _sweep(
                "fig_factorial",
                "full_factorial",
                [
                    dict(name="ble_beacons", alias="ble_beacons", levels=[2, 4]),
                    dict(name="particle_count", alias="particle_count", levels=[100, 1000]),
                ],
            ),
        }
        out: dict[str, Path] = {}
        with repository_shim():
            for key, sweep in sweeps.items():
                out[key] = root / key
                run_batch(
                    sweep, out[key], n_runs=3, workers=1, runner=stats_runner, base=load_base(sweep)
                )
                aggregate_batch(out[key], n_resamples=200)
        _CACHE["stat"] = StatBatches(out["oat"], out["factorial"])
    batches: StatBatches = _CACHE["stat"]
    return batches


# ---------------------------------------------------------------------------- helpers
def _context(path: Path, **options: Any) -> registry.FigureContext:
    sources = load_sources(path)
    styles = style.StyleMap.from_names(
        (e.name for e in sources.estimators),
        oracle=(e.name for e in sources.estimators if e.oracle),
        dummy=(e.name for e in sources.estimators if e.dummy),
    )
    opts = registry.FigureOptions(n_resamples=options.pop("n_resamples", 100), **options)
    return registry.FigureContext(sources=sources, styles=styles, preset="paper", options=opts)


def _spec(number: int) -> registry.FigureSpec:
    return next(s for s in registry.figure_specs() if s.number == number)


@pytest.fixture()
def paper() -> Iterator[None]:
    with style.rc_preset("paper"):
        yield


def _build(path: Path, number: int, **options: Any) -> list[registry.RenderedFigure]:
    spec = _spec(number)
    with style.rc_preset("paper"):
        return list(spec.builder(_context(path, **options), spec))


def _summary(path: Path) -> dict[tuple[int, str, str], dict[str, str]]:
    with (path / "aggregate" / "summary_ci.csv").open(encoding="utf-8", newline="") as handle:
        return {
            (int(r["design_point"]), r["estimator"], r["metric"]): r
            for r in csv.DictReader(handle)
            if r["scope_kind"] == "overall"
        }


def _digests(folder: Path) -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.iterdir())
        if p.is_file()
    }


def _neutral(text: str) -> None:
    assert captions.forbidden_words(text) == [], captions.forbidden_words(text)


# ---------------------------------------------------------------------------- registry
def test_registry_lists_the_batch_figures_and_table() -> None:
    specs = {s.number: s for s in registry.figure_specs()}
    for number, applies in (
        (8, "batch"),
        (16, "both"),
        (17, "both"),
        (18, "batch"),
        (19, "both"),
        (20, "batch"),
    ):
        assert specs[number].applies_to == applies
    assert specs[19].id == "tab19_summary"
    assert {"aggregate", "batch"} <= specs[8].requires and "aggregate" in specs[18].requires


def test_single_run_skips_batch_only_figures(figure_run: RunBundles, tmp_path: Path) -> None:
    report = registry.generate_figures(figure_run.root, out_dir=tmp_path, only=[8, 18, 20])
    assert report.generated == () and not report.failed
    for skipped in report.skipped:
        assert "batch figure" in skipped.reason


def test_single_run_cost_and_table(figure_run: RunBundles) -> None:
    (cost,) = _build(figure_run.root, 16)
    assert cost.figure_id == "fig16_cost" and cost.meta.ci_method is None
    assert "machine-dependent" in cost.caption and "not deterministic" in cost.caption
    timing = json.loads(
        next(s.path for s in cost.sources if s.path.name == "estimator_timing.json").read_text(
            "utf-8"
        )
    )["estimators"]
    for name, value in cost.meta.extra["values"].items():
        assert value["mean_ms"] == timing[name]["mean_ms"]
    (table,) = _build(figure_run.root, 19)
    assert isinstance(table, RenderedTable) and table.figure_id == "tab19_summary"
    rows = list(csv.DictReader(table.table.csv.splitlines()))
    metrics = pq.read_table(
        next(s.path for s in table.sources if s.path.name == "run_metrics.parquet")
    ).to_pylist()
    overall = {r["estimator"]: r for r in metrics if r["scope_kind"] == "overall"}
    assert [r["estimator"] for r in rows] == sorted(r["estimator"] for r in rows)
    for row in rows:
        for key in ("p75_m", "rmse_m", "availability"):
            value = overall[row["estimator"]][key]
            assert row[key] == ("" if value is None else str(float(value)))
            assert row[f"{key}_ci_low"] == ""
    assert "from the evaluation project of the run" in table.caption


# ---------------------------------------------------------------------------- figure 8
def test_sensitivity_curves_use_the_aggregate_numbers(stat_batches: StatBatches) -> None:
    built = _build(stat_batches.oat, 8)
    ids = sorted(f.figure_id for f in built)
    assert ids == sorted(
        f"fig08_sensitivity_{f}_{m}"
        for f in ("ble_beacons", "walking_speed_mps")
        for m in ("rmse", "p75")
    )
    summary = _summary(stat_batches.oat)
    item = next(f for f in built if f.figure_id == "fig08_sensitivity_ble_beacons_rmse")
    extra = item.meta.extra
    assert [s["level"] for s in extra["slice"]] == [2, 4, 8]
    assert extra["x_scale"] == "linear" and extra["design_kind"] == "one_at_a_time"
    points = [s["design_point"] for s in extra["slice"]]
    ax = item.figure.axes[0]
    for name, line in zip(item.meta.estimators, ax.lines, strict=True):
        expected = [float(summary[(dp, name, "rmse_m")]["mean"]) for dp in points]
        assert list(line.get_ydata()) == expected
    assert "gamma [ORACLE]" not in item.meta.estimators
    assert "aggregate/summary_ci.csv" in item.caption and "one-at-a-time" in item.caption
    _neutral(item.caption)


def test_baseline_slices(stat_batches: StatBatches, figure_batches: FigureBatches) -> None:
    oat = load_sources(stat_batches.oat)
    factors = batch_factors(oat)
    assert [f.baseline for f in factors] == [4, 1.2]
    assert factor_slice(oat, factors[1], factors) == [(1.0, 3), (1.2, 0), (1.4, 4)]
    full = load_sources(stat_batches.factorial)
    factors = batch_factors(full)
    assert factor_slice(full, factors[0], factors) == [(2, 0), (4, 2)]
    one = load_sources(figure_batches.full)
    (shift,) = batch_factors(one)
    assert [dp for _, dp in factor_slice(one, shift, [shift])] == [0, 1]


def test_sensitivity_skips_without_aggregate(figure_batches: FigureBatches, tmp_path: Path) -> None:
    report = registry.generate_figures(figure_batches.summary, out_dir=tmp_path, only=[8, 19])
    reasons = {s.number: s.reason for s in report.skipped}
    assert "batch aggregate" in reasons[8] and "batch aggregate" in reasons[19]


# ---------------------------------------------------------------------------- figure 20
def test_heatmap_skips_unless_two_factor_full_factorial(
    stat_batches: StatBatches, figure_batches: FigureBatches
) -> None:
    with pytest.raises(registry.FigureNotApplicable, match="needs a full-factorial design"):
        _build(stat_batches.oat, 20)
    with pytest.raises(registry.FigureNotApplicable, match="exactly two swept factors"):
        _build(figure_batches.full, 20)


def test_heatmap_cells_equal_the_aggregate(stat_batches: StatBatches) -> None:
    built = _build(stat_batches.factorial, 20)
    assert [f.figure_id for f in built] == ["fig20_heatmap_rmse", "fig20_heatmap_p75"]
    summary = _summary(stat_batches.factorial)
    item = built[0]
    extra = item.meta.extra
    assert extra["rows_factor"] == "ble_beacons" and extra["columns_factor"] == "particle_count"
    images = [ax.images[0] for ax in item.figure.axes if ax.images]
    assert len(images) == len(item.meta.estimators)
    for name, image in zip(item.meta.estimators, images, strict=True):
        grid = np.asarray(image.get_array())
        for cell in extra["cells"][name]:
            i = extra["rows_levels"].index(cell["row_level"])
            j = extra["columns_levels"].index(cell["column_level"])
            expected = float(summary[(cell["design_point"], name, "rmse_m")]["mean"])
            assert (
                grid[i, j] == expected
                and cell["mean"] == summary[(cell["design_point"], name, "rmse_m")]["mean"]
            )
    _neutral(item.caption)


# ---------------------------------------------------------------------------- figure 18
def test_cd_diagram_uses_the_nemenyi_cd(stat_batches: StatBatches) -> None:
    friedman = json.loads(
        (stat_batches.factorial / "aggregate" / "friedman_rmse_m.json").read_text("utf-8")
    )
    record = next(r for r in friedman if r["design_point"] == 1)
    full = _build(stat_batches.factorial, 18, include_oracle=True)
    cd = next(f for f in full if f.figure_id == "fig18_cd_rmse_m_dp001")
    assert cd.meta.extra["recomputed_for_subset"] is False
    assert cd.meta.extra["critical_difference"] == record["critical_difference"]
    assert cd.meta.extra["mean_ranks"] == record["mean_ranks"]
    default = _build(stat_batches.factorial, 18)
    cd = next(f for f in default if f.figure_id == "fig18_cd_rmse_m_dp001")
    names = list(cd.meta.estimators)
    assert "gamma [ORACLE]" not in names and cd.meta.extra["recomputed_for_subset"] is True
    rows = pq.read_table(stat_batches.factorial / "aggregate" / "run_metrics_all.parquet")
    values: dict[str, dict[object, float]] = {n: {} for n in names}
    for row in rows.to_pylist():
        if (
            row["design_point"] == 1
            and row["scope_kind"] == "overall"
            and row["estimator"] in names
        ):
            values[row["estimator"]][row["replicate"]] = row["rmse_m"]
    expected = friedman_nemenyi(values, alpha=record["alpha"])
    assert expected is not None
    assert cd.meta.extra["critical_difference"] == expected.critical_difference
    assert cd.meta.extra["mean_ranks"] == expected.mean_ranks
    again = recompute_friedman(
        rows.to_pylist(),
        metric="rmse_m",
        design_point=1,
        scope_kind="overall",
        scope="all",
        estimators=names,
        alpha=record["alpha"],
    )
    assert again.mean_ranks == expected.mean_ranks
    assert "recomputed with thesisim.evaluation.montecarlo.friedman_nemenyi" in cd.caption
    assert "Minimum attainable two-sided exact Wilcoxon p = 0.25 > alpha = 0.05" in cd.caption
    assert "ranks and does not order the estimators by merit" in cd.caption
    _neutral(cd.caption)


def test_effect_matrix_copies_the_paired_rows(stat_batches: StatBatches) -> None:
    built = _build(stat_batches.factorial, 18)
    matrix = next(f for f in built if f.figure_id == "fig18_effects_p75_m_dp000")
    with (stat_batches.factorial / "aggregate" / "paired_p75_m.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        rows = {
            (r["estimator_a"], r["estimator_b"]): r
            for r in csv.DictReader(handle)
            if r["design_point"] == "0"
        }
    for pair in matrix.meta.extra["pairs"]:
        row = rows[(pair["estimator_a"], pair["estimator_b"])]
        assert pair["p_holm"] == row["p_holm"] and pair["rank_biserial"] == row["rank_biserial"]
    assert matrix.meta.extra["holm_family_size"] == len(rows) == 6
    assert "3 of them involve series not drawn" in matrix.caption
    assert "Minimum attainable" in matrix.caption
    image = matrix.figure.axes[0].images[0].get_array()
    names = list(matrix.meta.estimators)
    a, b = names[0], names[1]
    r = float(rows[(a, b)]["rank_biserial"])
    assert image[0, 1] == pytest.approx(r) and image[1, 0] == pytest.approx(-r)
    _neutral(matrix.caption)


def test_cliques_are_maximal_runs_below_cd() -> None:
    ranks = {"a": 1.0, "b": 1.5, "c": 2.4, "d": 4.0}
    order = sorted(ranks, key=ranks.__getitem__)
    assert cliques(order, ranks, 1.5) == [(0, 2)]
    assert cliques(order, ranks, 1.0) == [(0, 1), (1, 2)]
    assert cliques(order, ranks, 0.1) == []


# ---------------------------------------------------------------------------- figures 16, 17
def test_cost_bars_and_particle_scaling(stat_batches: StatBatches) -> None:
    built = _build(stat_batches.factorial, 16)
    ids = [f.figure_id for f in built]
    assert ids == [
        *(f"fig16_cost_dp{i:03d}" for i in range(4)),
        "fig16_cost_scaling_particle_count",
    ]
    bars = built[0]
    assert "percentile bootstrap" in str(bars.meta.ci_method)
    assert bars.meta.extra["machine_dependent"] is True
    assert "not deterministic" in bars.caption and "SHA-256 are in the sidecar" in bars.caption
    assert sum(1 for s in bars.sources if s.path.name == "estimator_timing.json") == 3
    scaling = built[-1]
    assert [s["level"] for s in scaling.meta.extra["slice"]] == [100, 1000]
    _neutral(bars.caption)
    _neutral(scaling.caption)


def test_cost_and_recovery_skip_with_reasons(figure_batches: FigureBatches) -> None:
    with pytest.raises(registry.FigureNotApplicable, match="no estimator_timing.json"):
        _build(figure_batches.full, 16)
    with pytest.raises(registry.FigureNotApplicable, match="no transition or dropout event"):
        _build(figure_batches.full, 17)


def test_recovery_box_plots(stat_batches: StatBatches) -> None:
    built = _build(stat_batches.oat, 17)
    assert [f.figure_id for f in built] == [f"fig17_recovery_dp{i:03d}" for i in range(5)]
    item = built[0]
    extra = item.meta.extra
    assert extra["panels"] == ["transition", "dropout", "spike_ratio"]
    assert extra["n_events"] == {"transition": 3, "dropout": 3}
    assert extra["never_recovered"]["dropout"] == {"beta": 1}
    assert extra["recovery_counts"]["dropout"]["beta"] == 2
    assert "1/3 n.r." in [t.get_text() for t in item.figure.axes[1].texts]
    assert "aggregate/summary_ci.csv" in str(item.meta.ci_method)
    _neutral(item.caption)


# ---------------------------------------------------------------------------- table 19
def _unescaped_underscores(latex: str) -> list[str]:
    body = re.sub(r"\\label\{[^}]*\}", "", latex)
    body = "\n".join(line for line in body.splitlines() if not line.startswith("%"))
    return re.findall(r"(?<!\\)_", body)


def _balanced(text: str) -> bool:
    depth = 0
    for i, ch in enumerate(text):
        if ch in "{}" and i > 0 and text[i - 1] == "\\":
            continue
        depth += {"{": 1, "}": -1}.get(ch, 0)
        if depth < 0:
            return False
    return depth == 0


def test_table_numbers_equal_summary_ci(stat_batches: StatBatches) -> None:
    built = _build(stat_batches.factorial, 19)
    assert [f.figure_id for f in built] == [f"tab19_summary_dp{i:03d}" for i in range(4)]
    summary = _summary(stat_batches.factorial)
    for item in built:
        assert isinstance(item, RenderedTable)
        dp = item.meta.extra["design_point"]
        rows = list(csv.DictReader(item.table.csv.splitlines()))
        assert [r["estimator"] for r in rows] == ["alpha", "beta", "source:dummy_ble"]
        latex_rows = {
            line.split(" & ")[0]: line.rstrip(" \\").split(" & ")[1:]
            for line in item.table.latex.splitlines()
            if " & " in line and not line.startswith(" ") and not line.startswith("Estimator")
        }
        for row in rows:
            cells = latex_rows[latex_escape(row["label"])]
            for index, column in enumerate(COLUMNS):
                if column.key == "compute_ms":
                    continue
                source = summary[(dp, row["estimator"], column.key)]
                assert row[column.key] == source["mean"]
                assert row[f"{column.key}_ci_low"] == source["ci_low"]
                assert row[f"{column.key}_ci_high"] == source["ci_high"]
                assert row[f"{column.key}_n_runs"] == source["n_runs"]
                shown = "--" if source["mean"] == "" else column.fmt.format(float(source["mean"]))
                assert cells[index] == shown
        assert rows[2]["compute_ms"] == "" and rows[0]["compute_ms"] != ""
        assert rows[2]["anees"] == "" and "--" in item.table.latex


def test_table_latex_is_booktabs_and_escaped(stat_batches: StatBatches) -> None:
    item = _build(stat_batches.factorial, 19)[0]
    assert isinstance(item, RenderedTable)
    latex = item.table.latex
    for rule in ("\\toprule", "\\midrule", "\\bottomrule", "\\begin{tabular}", "\\end{table*}"):
        assert latex.count(rule) == 1, rule
    assert _balanced(latex)
    assert _unescaped_underscores(latex) == []
    assert "source:dummy\\_ble" in latex and "\\usepackage" not in latex.replace(
        "% Requires \\usepackage{booktabs}.", ""
    )
    assert captions.SYNTHETIC_STATEMENT in latex
    assert "single floor" in latex and "single floor" in item.caption
    assert "not the ISO/IEC 18305 availability" in latex
    assert latex.count("[") >= len(COLUMNS)  # interval rows below the value rows
    _neutral(latex)
    _neutral(item.caption)
    assert latex_escape("a_b & c%") == "a\\_b \\& c\\%"


def test_table_latex_compiles_if_pdflatex_is_available(
    stat_batches: StatBatches, tmp_path: Path
) -> None:
    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        pytest.skip("pdflatex not installed")
    item = _build(stat_batches.factorial, 19)[0]
    assert isinstance(item, RenderedTable)
    (tmp_path / "table.tex").write_text(item.table.latex, "utf-8")
    (tmp_path / "doc.tex").write_text(
        "\\documentclass{article}\n\\usepackage{booktabs}\n\\begin{document}\n"
        "\\input{table.tex}\n\\end{document}\n",
        "utf-8",
    )
    result = subprocess.run(
        [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "doc.tex"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-2000:]


def test_save_table_files_sidecar_and_overwrite(stat_batches: StatBatches, tmp_path: Path) -> None:
    item = _build(stat_batches.factorial, 19)[1]
    assert isinstance(item, RenderedTable)

    def save(out: Path, force: bool = False) -> Any:
        with style.rc_preset("paper"):
            return save_table(
                item.figure,
                out,
                item.figure_id,
                table=item.table,
                sources=item.sources,
                meta=item.meta,
                caption=item.caption,
                force=force,
            )

    files = save(tmp_path / "a")
    assert [p.suffix for p in files.paths()] == [
        ".pdf",
        ".svg",
        ".png",
        ".json",
        ".txt",
        ".tex",
        ".csv",
    ]
    assert files == table_files(tmp_path / "a", item.figure_id)
    side = json.loads(files.sidecar.read_text("utf-8"))
    assert side["artefact"] == "table" and side["evidence_label"] == "E0"
    assert set(side["outputs"]) == {
        f"{item.figure_id}.{x}" for x in ("pdf", "svg", "png", "tex", "csv")
    }
    assert files.csv.read_text("utf-8") == item.table.csv
    with pytest.raises(OutputExistsError):
        save(tmp_path / "a")
    save(tmp_path / "a", force=True)
    save(tmp_path / "b")
    assert _digests(tmp_path / "a") == _digests(tmp_path / "b")
    with pytest.raises(ConfigError, match="never written"):
        save(tmp_path / "08_evidence")
    bad = TableText(latex="\\begin{table}\\end{table}", csv="a\n")
    with style.rc_preset("paper"), pytest.raises(ConfigError, match="synthetic"):
        save_table(
            item.figure,
            tmp_path / "c",
            "t",
            table=bad,
            sources=[],
            meta=item.meta,
            caption=item.caption,
        )


# ---------------------------------------------------------------------------- whole set
def test_generated_set_is_deterministic_and_neutral(
    stat_batches: StatBatches, tmp_path: Path
) -> None:
    options = registry.FigureOptions(n_resamples=100)
    only = [8, 16, 17, 18, 19, 20]
    first = registry.generate_figures(
        stat_batches.factorial, out_dir=tmp_path / "a", only=only, options=options
    )
    registry.generate_figures(
        stat_batches.factorial, out_dir=tmp_path / "b", only=only, options=options
    )
    assert not first.failed, [s.reason for s in first.failed]
    numbers = {g.number for g in first.generated}
    assert numbers == set(only)
    assert _digests(tmp_path / "a") == _digests(tmp_path / "b")
    for path in (tmp_path / "a").glob("*.txt"):
        text = path.read_text("utf-8")
        assert text.rstrip().endswith(captions.SYNTHETIC_STATEMENT)
        _neutral(text)
    assert (tmp_path / "a" / "tab19_summary_dp000.json").is_file()
    assert (tmp_path / "a" / "tab19_summary_dp000.png").is_file()
    index = json.loads((tmp_path / "a" / registry.INDEX_FILE).read_text("utf-8"))
    assert {g["number"] for g in index["generated"]} == set(only)
    for side in (tmp_path / "a").glob("fig[0-9]*.json"):
        data = json.loads(side.read_text("utf-8"))
        assert data["oracle_series"] == [] and data["synthetic"] is True
        assert all(math.isfinite(float(v)) for v in data["seeds"])
