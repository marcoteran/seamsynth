"""M10 batch aggregation and report on fake runs (statistics come from montecarlo)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from batch_fakes import ESTIMATORS, SCOPES, failing_runner

from thesisim.batch.aggregate import aggregate_batch
from thesisim.batch.executor import run_batch
from thesisim.batch.sweep import SweepDefinition, load_base
from thesisim.core.errors import ConfigError

pytest.importorskip("thesisim.evaluation.montecarlo")


def _sweep() -> SweepDefinition:
    return SweepDefinition.model_validate_json(
        json.dumps(
            dict(
                name="agg",
                factors=[
                    dict(
                        name="shift",
                        target="sensors",
                        path="presentation.playback_rate",
                        levels=[1.0, 2.0],
                    )
                ],
            )
        )
    )


@pytest.fixture(scope="module")
def batch(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("agg") / "batch"
    base = load_base(_sweep())
    run_batch(_sweep(), out, n_runs=6, workers=1, runner=failing_runner, base=base)
    return out


def test_aggregate_products_and_manifest(batch: Path) -> None:
    path = aggregate_batch(batch, n_resamples=200)
    assert path == batch / "aggregate"
    manifest = json.loads((path / "run_manifest.json").read_text("utf-8"))
    assert manifest["evidence_label"] == "E0" and manifest["synthetic"] is True
    assert manifest["runs_done"] == 11
    table = pq.read_table(path / "run_metrics_all.parquet")
    assert table.num_rows == 11 * len(ESTIMATORS) * len(SCOPES)
    names = table.schema.names
    for column in ("run_id", "design_point", "replicate", "seed", "level.shift", "rmse_m"):
        assert column in names
    assert "dp001_r0001" not in set(table.column("run_id").to_pylist())  # failed run excluded
    with (path / "summary_ci.csv").open(encoding="utf-8") as handle:
        summary = list(csv.DictReader(handle))
    rmse = [
        r
        for r in summary
        if r["metric"] == "rmse_m" and r["scope_kind"] == "overall" and r["estimator"] == "alpha"
    ]
    assert [(r["design_point"], r["n_runs"]) for r in rmse] == [("0", "6"), ("1", "5")]
    assert all(float(r["ci_low"]) <= float(r["mean"]) <= float(r["ci_high"]) for r in rmse)
    assert {r["level.shift"] for r in rmse} == {"1.0", "2.0"}
    with (path / "paired_rmse_m.csv").open(encoding="utf-8") as handle:
        paired = list(csv.DictReader(handle))
    assert len(paired) == 2 * 3  # two design points x three estimator pairs, overall scope
    assert {"p_raw", "p_holm", "rank_biserial", "ci_low", "min_attainable_p"} <= set(paired[0])
    assert (path / "paired_unavailability.csv").is_file()
    friedman = json.loads((path / "friedman_rmse_m.json").read_text("utf-8"))
    assert len(friedman) == 2 and friedman[0]["estimators"] == sorted(n for n, _ in ESTIMATORS)


def test_batch_report_statement_warnings_and_neutral_wording(batch: Path) -> None:
    path = aggregate_batch(batch, n_resamples=200)
    markdown = (path / "report.md").read_text("utf-8")
    html = (path / "report.html").read_text("utf-8")
    assert markdown.startswith("# thesisim batch (Monte Carlo) report")
    assert "<title>thesisim batch (Monte Carlo) report</title>" in html
    assert "SYNTHETIC" in markdown and "SYNTHETIC" in html
    assert "Evidence label E0" in markdown
    assert "Failed runs, excluded from every table: 1: dp001_r0001" in markdown
    assert "minimum attainable two-sided exact Wilcoxon p" in markdown
    assert "Oracle arms used" in markdown and "gamma [ORACLE]" in markdown
    assert "Dummy models used" in markdown
    unverified = re.search(r"Unverified parameters in the base sensor project: (\d+) of", markdown)
    assert unverified is not None and int(unverified.group(1)) > 0
    assert "log_level summary" in markdown
    lowered = markdown.lower()
    for word in ("better", "best", "outperform", "winner", "wins"):
        assert not re.search(rf"\b{word}\b", lowered), word


def test_aggregation_is_deterministic_and_replaces_the_previous(batch: Path) -> None:
    first = aggregate_batch(batch, n_resamples=200)
    a = (first / "summary_ci.csv").read_text("utf-8")
    second = aggregate_batch(batch, n_resamples=200)
    assert (second / "summary_ci.csv").read_text("utf-8") == a
    assert not (batch / ".aggregate-previous").exists()
    other = aggregate_batch(batch, n_resamples=200, seed=1)
    assert (other / "summary_ci.csv").read_text("utf-8") != a


def test_aggregate_refuses_empty_or_unknown(batch: Path, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="batch index"):
        aggregate_batch(tmp_path)
    with pytest.raises(ConfigError, match="Unknown metric"):
        aggregate_batch(batch, metrics=("no_such_metric",))
    with pytest.raises(ConfigError, match="Unknown metric"):
        aggregate_batch(batch, paired_metrics=("no_such_metric",))
