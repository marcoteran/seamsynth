"""M11 result figures 1 and 3–7: build, determinism, skips, oracle handling, analytic checks."""

from __future__ import annotations

import functools
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from figure_fixtures import FigureBatches, figure_batches, figure_run, repository_shim
from scipy.stats import chi2

from thesisim.batch.executor import RunPayload
from thesisim.batch.single_run import RunBundles
from thesisim.core.errors import ConfigError
from thesisim.figures import captions, registry
from thesisim.figures.results_common import (
    Selection,
    TruthData,
    bin_edges,
    binned_mean,
    nice_bin_width,
    select_series,
)
from thesisim.figures.results_distributions import checkpoints, running_mean
from thesisim.figures.results_maps import CellGrid, cell_means, cell_sums, transition_windows
from thesisim.figures.results_time import anees_band, nees_step_band
from thesisim.figures.sources import load_sources
from thesisim.figures.style import StyleMap, rc_preset

pytestmark = pytest.mark.slow

__all__ = ["figure_batches", "figure_run"]  # fixtures imported for pytest

MY_IDS = {
    "fig01_scenario_map": 1,
    "fig01_error_links": 1,
    "fig03_error_time": 3,
    "fig04_error_boxes": 4,
    "fig05_error_heatmap": 5,
    "fig06_consistency": 6,
    "fig07_rmse_convergence": 7,
}
EXTENSIONS = ("pdf", "svg", "png", "json", "txt")
_CACHE: dict[str, Path] = {}


def _digests(folder: Path) -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.iterdir())
        if p.is_file() and p.name != registry.INDEX_FILE
    }


def _side(report: registry.FigureSetReport, figure_id: str) -> dict[str, Any]:
    item = next(g for g in report.generated if g.figure_id == figure_id)
    data: dict[str, Any] = json.loads(item.files.sidecar.read_text("utf-8"))
    return data


def _caption(report: registry.FigureSetReport, figure_id: str) -> str:
    item = next(g for g in report.generated if g.figure_id == figure_id)
    return item.files.caption.read_text("utf-8")


def _context(path: Path, **options: Any) -> registry.FigureContext:
    sources = load_sources(path)
    styles = StyleMap.from_names(
        (e.name for e in sources.estimators),
        oracle=(e.name for e in sources.estimators if e.oracle),
        dummy=(e.name for e in sources.estimators if e.dummy),
    )
    return registry.FigureContext(sources, styles, "paper", registry.FigureOptions(**options))


def _spec(spec_id: str) -> registry.FigureSpec:
    return next(s for s in registry.figure_specs() if s.id == spec_id)


def _copy_runner(source: str, payload: RunPayload, directory: Path) -> None:
    """Batch runner that copies one finished real run (identical replicates)."""
    del payload
    for stage in ("sensors", "models", "estimation", "evaluation"):
        found = sorted((Path(source) / stage).iterdir())[-1]
        shutil.copytree(found, directory / stage / found.name)


@pytest.fixture(scope="session")
def copied_batch(figure_run: RunBundles, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 1-design-point x 2-replicate ``log_level: full`` batch of copies of the real run."""
    if "copied" not in _CACHE:
        from thesisim.batch.executor import run_batch
        from thesisim.batch.sweep import SweepDefinition, load_base

        root = tmp_path_factory.mktemp("m11_copied") / "batch"
        sweep = SweepDefinition.model_validate_json(
            json.dumps(dict(name="fig_copied", log_level="full"))
        )
        with repository_shim():
            run_batch(
                sweep,
                root,
                n_runs=2,
                workers=1,
                runner=functools.partial(_copy_runner, str(figure_run.root)),
                base=load_base(sweep),
            )
        _CACHE["copied"] = root
    return _CACHE["copied"]


# ---------------------------------------------------------------------------- registry
def test_result_figures_are_registered() -> None:
    specs = {s.id: s for s in registry.figure_specs()}
    for spec_id, number in MY_IDS.items():
        assert specs[spec_id].number == number
    assert specs["fig07_rmse_convergence"].applies_to == "batch"
    assert "multi_run" in specs["fig07_rmse_convergence"].requires
    assert specs["fig01_scenario_map"].requires == {"truth", "full_logs"}
    assert specs["fig05_error_heatmap"].requires == {"truth"}
    assert not specs["fig03_error_time"].requires  # error series survive log_level summary
    assert {s.id for s in registry.select_specs([1])} >= {"fig01_scenario_map", "fig01_error_links"}


# ---------------------------------------------------------------------------- single run
def test_run_figures_build_deterministically(figure_run: RunBundles, tmp_path: Path) -> None:
    only = [1, 3, 4, 5, 6, 7]
    options = registry.FigureOptions(n_resamples=200)
    first = registry.generate_figures(
        figure_run.root, out_dir=tmp_path / "a", only=only, options=options
    )
    registry.generate_figures(figure_run.root, out_dir=tmp_path / "b", only=only, options=options)
    ids = {g.figure_id for g in first.generated}
    assert ids == {
        "fig01_scenario_map",
        "fig01_error_links",
        "fig03_error_time",
        "fig04_error_boxes",
        "fig05_error_heatmap",
        "fig06_consistency_time",
        "fig06_consistency_summary",
    }
    assert not first.failed
    assert [s.spec_id for s in first.skipped] == ["fig07_rmse_convergence"]
    assert "batch figure" in first.skipped[0].reason
    for figure_id in ids:
        for ext in EXTENSIONS:
            assert (tmp_path / "a" / f"{figure_id}.{ext}").is_file()
    assert _digests(tmp_path / "a") == _digests(tmp_path / "b")  # every file, every module
    for figure_id in ids:
        side = _side(first, figure_id)
        text = _caption(first, figure_id)
        assert side["oracle_series"] == [] and side["n_runs"] == 1
        assert not any("[ORACLE]" in e for e in side["estimators"])
        assert captions.ORACLE_EXCLUDED_NOTE in text
        assert captions.forbidden_words(text) == []
        assert text.rstrip().endswith(captions.SYNTHETIC_STATEMENT)
        assert side["sources"] and all(len(s["sha256"]) == 64 for s in side["sources"])


def test_run_figure_details(figure_run: RunBundles, tmp_path: Path) -> None:
    report = registry.generate_figures(figure_run.root, out_dir=tmp_path, only=[1, 3, 5, 6])
    sources = load_sources(figure_run.root)
    eligible = [e.name for e in sources.estimators if not e.oracle]
    time_side = _side(report, "fig03_error_time")
    # the readable default subset: one per layer group, the rest listed, never silent
    assert len(time_side["estimators"]) <= 7
    assert time_side["extra"]["series_omitted"]
    assert set(time_side["estimators"]) | set(time_side["extra"]["series_omitted"]) <= set(eligible)
    assert "Readable default subset" in _caption(report, "fig03_error_time")
    assert time_side["extra"]["events_available"] or time_side["extra"]["events_missing"]
    consistency = _side(report, "fig06_consistency_time")
    assert consistency["extra"]["nis_panel"] is True
    low, high = consistency["extra"]["nees_step_band"]
    assert low == pytest.approx(chi2.ppf(0.025, 2)) and high == pytest.approx(chi2.ppf(0.975, 2))
    heat = _side(report, "fig05_error_heatmap")
    assert heat["extra"]["cell_m"] == 2.0 and heat["extra"]["min_count"] == 5
    assert "fewer than 5 scored outputs" in _caption(report, "fig05_error_heatmap")
    links = _side(report, "fig01_error_links")
    assert all(v > 0 for v in links["extra"]["evaluation_points"].values())
    map_caption = _caption(report, "fig01_scenario_map")
    assert "zoom" in map_caption.lower()


def test_oracle_is_dashed_and_labelled_when_selected(figure_run: RunBundles) -> None:
    from thesisim.figures.results_time import build_error_time

    sources = load_sources(figure_run.root)
    oracle = next(e.name for e in sources.estimators if e.oracle)
    plain = next(e.name for e in sources.estimators if not e.oracle and not e.dummy)
    ctx = _context(figure_run.root, include_oracle=True, estimators=(oracle, plain))
    with rc_preset("paper"):
        (rendered,) = build_error_time(ctx, _spec("fig03_error_time"))
    series = {
        line.get_label(): line.get_linestyle()
        for ax in rendered.figure.axes
        for line in ax.get_lines()
        if not str(line.get_label()).startswith("_")
    }
    oracle_label = ctx.styles[oracle].label
    assert "[ORACLE]" in oracle_label
    assert series[oracle_label] == "--"
    assert series[ctx.styles[plain].label] != "--"
    assert captions.ORACLE_NOTE in rendered.caption
    assert rendered.meta.oracle_series == (oracle,)


# ---------------------------------------------------------------------------- batches
def test_full_batch_figures_and_convergence_mean(
    figure_batches: FigureBatches, tmp_path: Path
) -> None:
    options = registry.FigureOptions(n_resamples=200)
    only = [3, 4, 6, 7]
    first = registry.generate_figures(
        figure_batches.full, out_dir=tmp_path / "a", only=only, options=options
    )
    registry.generate_figures(
        figure_batches.full, out_dir=tmp_path / "b", only=only, options=options
    )
    assert not first.failed
    # the fake bundles hold only overall metric rows: figure 4 needs per-segment rows
    assert [(s.spec_id, "per-segment" in s.reason) for s in first.skipped] == [
        ("fig04_error_boxes", True)
    ]
    assert _digests(tmp_path / "a") == _digests(tmp_path / "b")
    ids = {g.figure_id for g in first.generated}
    for dp in ("dp000", "dp001"):
        assert {
            f"fig03_error_time_{dp}",
            f"fig06_consistency_time_{dp}",
            f"fig07_rmse_convergence_{dp}",
        } <= ids
    # the fake metric rows carry no NEES/NIS fractions, so no consistency summary is drawn
    assert not any(i.startswith("fig06_consistency_summary") for i in ids)
    error_time = _side(first, "fig03_error_time_dp001")
    assert "bootstrap" in error_time["ci_method"] and "median" in error_time["ci_method"]
    assert error_time["extra"]["bin_width_s"] > 0 and error_time["n_runs"] == 3
    assert any("transition_events" in m for m in error_time["extra"]["events_missing"])
    # figure 7: the final running mean equals the mean of the per-run RMSE
    side = _side(first, "fig07_rmse_convergence_dp001")
    assert len(side["extra"]["run_order"]) == 3
    sources = load_sources(figure_batches.full)
    for name, final in side["extra"]["final_running_mean_m"].items():
        values = []
        for run in sources.runs_of(1):
            table, _ = sources.read_parquet(run, "evaluation", "run_metrics.parquet")
            rows = [r for r in table.to_pylist() if r["estimator"] == name]
            values += [r["rmse_m"] for r in rows if r["scope_kind"] == "overall"]
        assert final == pytest.approx(float(np.mean(values)), rel=1e-12)
    assert "gamma [ORACLE]" not in side["estimators"]
    assert "seeded random order" in _caption(first, "fig07_rmse_convergence_dp001")


def test_summary_batch_skips_with_reasons(figure_batches: FigureBatches, tmp_path: Path) -> None:
    report = registry.generate_figures(
        figure_batches.summary,
        out_dir=tmp_path,
        only=[1, 3, 4, 5, 6, 7],
        options=registry.FigureOptions(n_resamples=100),
    )
    reasons = {s.spec_id: s.reason for s in report.skipped}
    assert "needs" in reasons["fig01_scenario_map"]
    assert "needs" in reasons["fig01_error_links"]
    assert "truth log" in reasons["fig05_error_heatmap"]
    assert not report.failed
    generated = {g.figure_id for g in report.generated}
    assert {"fig03_error_time_dp000", "fig07_rmse_convergence_dp000"} <= generated
    assert "NIS column skipped" in _caption(report, "fig06_consistency_time_dp000")
    error_time = _side(report, "fig03_error_time_dp000")
    assert any("log_level full" in m for m in error_time["extra"]["events_missing"])


def test_real_batch_maps_and_boxes(copied_batch: Path, tmp_path: Path) -> None:
    report = registry.generate_figures(copied_batch, out_dir=tmp_path, only=[1, 4, 5])
    ids = {g.figure_id for g in report.generated}
    assert ids == {
        "fig01_scenario_map",
        "fig01_error_links",
        "fig04_error_boxes_dp000",
        "fig05_error_heatmap_dp000",
    }
    boxes = _side(report, "fig04_error_boxes_dp000")
    assert boxes["extra"]["unit"] == "run" and boxes["n_runs"] == 2
    box_caption = _caption(report, "fig04_error_boxes_dp000")
    assert "per-run" in box_caption and captions.forbidden_words(box_caption) == []
    side = _side(report, "fig01_scenario_map")
    assert side["extra"]["representative_run"] == "dp000_r0000"
    assert "Representative run: dp000_r0000" in _caption(report, "fig01_scenario_map")
    heat = _side(report, "fig05_error_heatmap_dp000")
    assert heat["n_runs"] == 2 and heat["design_points"] == [0]


def test_estimator_filter_and_no_selection(figure_run: RunBundles, tmp_path: Path) -> None:
    sources = load_sources(figure_run.root)
    names = tuple(e.name for e in sources.estimators if not e.oracle)[:2]
    report = registry.generate_figures(
        figure_run.root,
        out_dir=tmp_path,
        only=[3],
        options=registry.FigureOptions(estimators=names),
    )
    side = _side(report, "fig03_error_time")
    assert tuple(side["estimators"]) == tuple(sorted(names))
    assert side["extra"]["series_rule"] == "user --estimators filter"
    empty = registry.generate_figures(
        figure_run.root,
        out_dir=tmp_path / "none",
        only=[1, 3, 4, 5, 6],
        options=registry.FigureOptions(estimators=("no such estimator",)),
    )
    # only the scenario map (world and truth) remains meaningful without an estimator
    assert [g.figure_id for g in empty.generated] == ["fig01_scenario_map"] and not empty.failed
    assert all("not applicable" in s.reason for s in empty.skipped)
    assert "No estimator trajectory" in empty.generated[0].files.caption.read_text("utf-8")


# ---------------------------------------------------------------------------- CLI
def test_cli_estimators_option(
    figure_run: RunBundles, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from thesisim.cli import main

    sources = load_sources(figure_run.root)
    names = [e.name for e in sources.estimators if not e.oracle][:2]
    out = tmp_path / "cli"
    args = ["figures", str(figure_run.root), "--out", str(out), "--only", "4"]
    assert main([*args, "--estimators", ",".join(names)]) == 0
    side = json.loads((out / "fig04_error_boxes.json").read_text("utf-8"))
    assert side["estimators"] == sorted(names)
    capsys.readouterr()
    assert main([*args, "--force", "--estimators", "nope"]) == 2
    assert "Unknown estimator" in capsys.readouterr().err


# ---------------------------------------------------------------------------- analytic
def test_heatmap_cell_mean_matches_a_hand_computation() -> None:
    xy = np.array([[0.5, 0.5], [1.5, 0.5], [0.2, 1.9], [2.5, 0.1], [2.9, 0.9], [9.0, 9.0]])
    err = np.array([1.0, 3.0, 5.0, 2.0, 4.0, 100.0])
    grid = CellGrid(x0=0.0, y0=0.0, cell_m=2.0, nx=2, ny=1)
    sums, counts = cell_sums(xy, err, grid)
    # cell (0,0): x in [0,2), y in [0,2): 1, 3, 5; cell (0,1): x in [2,4): 2, 4; (9,9) outside
    assert counts.tolist() == [[3, 2]]
    assert sums.tolist() == [[9.0, 6.0]]
    means = cell_means(sums, counts, min_count=3)
    assert means[0, 0] == pytest.approx(3.0) and bool(np.ma.is_masked(means[0, 1]))
    assert cell_means(sums, counts, min_count=2)[0, 1] == pytest.approx(3.0)
    covering = CellGrid.covering(xy[:5], 2.0)
    assert (covering.x0, covering.y0, covering.nx, covering.ny) == (0.0, 0.0, 2, 1)
    with pytest.raises(ConfigError):
        CellGrid.covering(np.full((2, 2), np.nan), 2.0)


def test_running_mean_and_checkpoints() -> None:
    values = [4.0, 2.0, 6.0, 0.0]
    assert running_mean(values).tolist() == [4.0, 3.0, 4.0, 3.0]
    assert running_mean(values)[-1] == pytest.approx(np.mean(values))
    assert checkpoints(1) == [] and checkpoints(5) == [2, 3, 4, 5]
    grid = checkpoints(1000, limit=60)
    assert grid[0] == 2 and grid[-1] == 1000 and len(grid) <= 61 and grid == sorted(set(grid))


def test_consistency_bands_follow_the_m7_definitions() -> None:
    assert nees_step_band(0.95) == pytest.approx((chi2.ppf(0.025, 2), chi2.ppf(0.975, 2)))
    n = 37
    low, high = anees_band(0.95, n)
    assert low == pytest.approx(chi2.ppf(0.025, 2 * n) / n)
    assert high == pytest.approx(chi2.ppf(0.975, 2 * n) / n)
    from thesisim.evaluation.metrics import nees_consistency

    reference = nees_consistency([1.0] * n, 0.95)
    assert (low, high) == pytest.approx((reference["anees_band_low"], reference["anees_band_high"]))


def test_time_bins_and_binned_means() -> None:
    assert nice_bin_width(340.0, 120) == 5.0
    assert nice_bin_width(9.0, 120) == pytest.approx(0.1)
    assert nice_bin_width(1.0, 1) == 1.0 and nice_bin_width(0.0, 10) == 1.0
    edges = bin_edges(0.0, 10.0, 5.0)
    assert edges.tolist() == [0.0, 5.0, 10.0]
    t = np.array([0.0, 1.0, 4.9, 5.0, 10.0])
    v = np.array([1.0, 3.0, np.nan, 2.0, 4.0])
    assert binned_mean(t, v, edges).tolist() == [2.0, 3.0]  # the last bin holds its edge


def test_transition_windows_merge_close_transitions() -> None:
    times = np.arange(0.0, 100.0, 1.0)
    labels = ["indoor_A"] * 20 + ["transition_A"] * 10 + ["outdoor"] * 40
    labels += ["transition_B"] * 10 + ["indoor_B"] * 5 + ["transition_B"] * 5 + ["indoor_B"] * 10
    truth = TruthData(times, np.zeros((100, 2)), tuple(labels), (None,) * 100)
    assert transition_windows(truth) == [(20.0, 30.0), (70.0, 90.0)]


def test_default_subset_keeps_one_series_per_layer_group(figure_run: RunBundles) -> None:
    ctx = _context(figure_run.root)
    names = [e.name for e in ctx.estimators]
    selection = select_series(ctx, names)
    assert isinstance(selection, Selection) and selection.default_subset
    assert len(selection.drawn) <= 7 and not any("[probe" in n for n in selection.drawn)
    assert sorted([*selection.drawn, *selection.omitted]) == sorted(names)
    assert "choose others with --estimators" in str(selection.note())
    few = select_series(ctx, names[:3])
    assert not few.default_subset and few.drawn == tuple(sorted(names[:3]))
    chosen = select_series(_context(figure_run.root, estimators=tuple(names)), names)
    assert chosen.user_filter and len(chosen.drawn) == len(names)
