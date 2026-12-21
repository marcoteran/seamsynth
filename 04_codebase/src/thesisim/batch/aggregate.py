"""Monte Carlo aggregation and the per-batch report of a finished batch (M10, REQ-EVL-024).

``aggregate_batch`` reads every completed run of a batch directory and publishes
``<batch>/aggregate/`` as an ordinary E0 engineering bundle (config, source hashes,
environment, data card, run manifest):

- ``run_metrics_all.parquet``: every per-run row of every completed run, with ``run_id``,
  ``design_point``, ``replicate``, ``seed`` and one ``level.<factor>`` column per factor
  (the per-run distributions are preserved, REQ-EVL-017);
- ``summary_ci.csv`` / ``summary_ci.parquet``: ``thesisim.evaluation.montecarlo.aggregate_runs``
  per design point, estimator and scope (mean, median, std, range, bootstrap CI of the mean);
- ``paired_<metric>.csv``: every unordered estimator pair per design point and scope
  (Wilcoxon signed-rank over replicates with Holm adjustment, matched rank-biserial,
  Hodges-Lehmann shift, bootstrap CI of the median difference, minimum attainable p);
- ``friedman_<metric>.json``: Friedman test, Nemenyi post-hoc and critical-difference data
  when three or more estimators are compared;
- ``report.md`` and ``report.html``: the batch report, with the mandatory synthetic-data
  statement and its warnings. Numbers are reported neutrally; nothing here ranks an
  estimator or calls one accurate, superior, novel or validated.

``availability`` is higher-is-larger, while the paired and Friedman functions treat values
as lower-is-better errors, so the paired files use ``unavailability = 1 - availability``.
ANEES is not paired (neither direction is "lower is better" for a consistency ratio); its
distribution is in the summary.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import json
import math
import shutil
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from thesisim.core.config import ConfigModel, ProjectConfig
from thesisim.core.errors import ConfigError
from thesisim.core.rng import RandomStreams
from thesisim.evaluation.report import Section, Table, fmt, render_html, render_markdown

AGGREGATE_DIR = "aggregate"
BATCH_TITLE = "thesisim batch (Monte Carlo) report"
GROUP_KEYS = ("design_point", "estimator", "oracle", "scope_kind", "scope")
SUMMARY_METRICS: tuple[str, ...] = (
    "mean_m",
    "median_m",
    "rmse_m",
    "p75_m",
    "p90_m",
    "p95_m",
    "max_m",
    "ce95_m",
    "availability",
    "time_to_first_output_s",
    "max_excursion_m",
    "drift_per_distance",
    "anees",
    "nees_fraction_in_band",
    "nis_normalized_mean",
    "nis_fraction_in_band",
    "divergence_onsets",
    "transition_spike_ratio",
)
"""Default metrics of ``summary_ci`` (every metric stays per run in ``run_metrics_all``)."""
HEADLINE_METRICS: tuple[str, ...] = ("rmse_m", "p75_m", "p90_m", "availability", "anees")
"""Metrics tabulated in the report (overall scope)."""
PAIRED_METRICS: tuple[str, ...] = ("rmse_m", "p75_m", "unavailability")
"""Metrics of the paired and Friedman files (lower values = smaller error)."""
DERIVED = {"unavailability": "availability"}
PAIRED_ORIENTATION = (
    "Differences d = b - a per replicate (a, b: estimator_a, estimator_b, alphabetical); "
    "positive rank-biserial, Hodges-Lehmann shift, median difference and interval bounds "
    "mean that estimator_a had the lower values (smaller error)."
)
REPORT_ROW_LIMIT = 200
"""Largest paired table copied into the report; larger ones stay in their CSV only."""
BATCH_NO_RANKING = (
    "Tables are sorted by design point, then alphabetically by estimator and scope. No "
    "estimator is ranked or described as accurate, superior, novel or validated. Intervals "
    "are percentile bootstrap intervals over runs; every p-value is shown with its "
    "Holm-adjusted p-value, effect sizes and an interval, and describes these synthetic runs "
    "only."
)


class AggregationConfig(ConfigModel):
    """Declared statistical settings of one aggregation (dimensionless)."""

    level: float = Field(default=0.95, gt=0.0, lt=1.0)
    n_resamples: int = Field(default=10_000, ge=1, le=1_000_000)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    metrics: tuple[str, ...] = SUMMARY_METRICS
    paired_metrics: tuple[str, ...] = PAIRED_METRICS
    paired_scope_kinds: tuple[str, ...] = ("overall",)
    sweep_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class AggregateProject(ProjectConfig):
    """Bundle project of ``aggregate/``: ``run_seed`` holds the aggregation seed."""

    aggregation: AggregationConfig


# ---------------------------------------------------------------------------- reading
def _factor_types(index: Mapping[str, Any]) -> dict[str, str]:
    """Arrow type name per factor from its declared levels (mixed types become strings)."""
    out: dict[str, str] = {}
    for factor in index.get("factors", []):
        levels = factor["levels"]
        if all(isinstance(v, bool) for v in levels):
            out[factor["name"]] = "bool"
        elif all(isinstance(v, int) and not isinstance(v, bool) for v in levels):
            out[factor["name"]] = "int64"
        elif all(isinstance(v, int | float) and not isinstance(v, bool) for v in levels):
            out[factor["name"]] = "float64"
        else:
            out[factor["name"]] = "string"
    return out


def _cast(value: Any, kind: str) -> Any:
    if value is None:
        return None
    if kind == "float64":
        return float(value)
    if kind == "string":
        return "true" if value is True else "false" if value is False else str(value)
    return value


def _level_columns(levels: Mapping[str, Any], types: Mapping[str, str]) -> dict[str, Any]:
    return {f"level.{name}": _cast(levels.get(name), kind) for name, kind in types.items()}


def read_runs(
    output_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """The index, the run records of completed runs and their per-run metric rows."""
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    from thesisim.batch.executor import RUNS_DIR, done_runs, read_index

    index = read_index(output_dir)
    records = done_runs(output_dir)
    types = _factor_types(index)
    rows: list[dict[str, Any]] = []
    for record in records:
        path = output_dir / RUNS_DIR / record["run_id"] / record["run_metrics"]
        identity = dict(
            run_id=record["run_id"],
            design_point=record["design_point"],
            replicate=record["replicate"],
            seed=record["seed"],
            **_level_columns(record["levels"], types),
        )
        for row in pq.read_table(path).to_pylist():
            rows.append({**identity, **row})
    return index, records, rows


# ---------------------------------------------------------------------------- writing
def _finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(v) for v in value]
    return value


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({c: "" if row.get(c) is None else row.get(c) for c in columns})
    with path.open("x", encoding="utf-8", newline="") as handle:
        handle.write(buffer.getvalue())


def _columns(rows: Sequence[Mapping[str, Any]], first: Sequence[str]) -> list[str]:
    seen = list(first)
    for row in rows:
        seen += [k for k in row if k not in seen]
    return seen


def _write_table(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pylist([{c: row.get(c) for c in columns} for row in rows])
    with path.open("xb") as stream:
        pq.write_table(table, stream, compression="NONE", use_dictionary=False)


def _metrics_table(path: Path, rows: list[dict[str, Any]], types: Mapping[str, str]) -> int:
    import pyarrow as pa

    from thesisim.evaluation.runner import metrics_schema
    from thesisim.models.runner import write_parquet

    arrow = {"bool": pa.bool_(), "int64": pa.int64(), "float64": pa.float64()}
    base = metrics_schema()
    fields = [
        ("run_id", pa.string()),
        ("design_point", pa.int64()),
        ("replicate", pa.int64()),
        ("seed", pa.int64()),
        *((f"level.{n}", arrow.get(k, pa.string())) for n, k in types.items()),
        *((f.name, f.type) for f in base),
    ]
    metadata = dict(base.metadata or {})
    metadata[b"thesisim.product"] = b"M10 batch per-run metrics of every completed run; E0"
    return write_parquet(path, pa.schema(fields, metadata=metadata), rows)


# ---------------------------------------------------------------------------- statistics
def _value(row: Mapping[str, Any], metric: str) -> float | None:
    source = DERIVED.get(metric, metric)
    value = row.get(source)
    if value is None or isinstance(value, bool):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return 1.0 - number if metric in DERIVED else number


def _scope_seed(master: int, *identity: object) -> int:
    digest = hashlib.sha256(json.dumps(identity, default=str).encode("utf-8")).hexdigest()[:32]
    return RandomStreams(master).seed(f"batch/paired-{digest}")


def paired_tables(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    scope_kinds: Sequence[str],
    level: float,
    n_resamples: int,
    seed: int,
    alpha: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Paired rows and Friedman results per design point and scope for one metric.

    Run key = replicate (the same seed for every estimator of a run, and, by the common
    random numbers rule, for every design point).
    """
    from thesisim.evaluation.montecarlo import friedman_nemenyi, paired_comparisons, to_records

    cells: dict[tuple[int, str, str], dict[str, dict[int, float | None]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in rows:
        if row["scope_kind"] not in scope_kinds:
            continue
        key = (int(row["design_point"]), str(row["scope_kind"]), str(row["scope"]))
        cells[key][str(row["estimator"])][int(row["replicate"])] = _value(row, metric)
    paired: list[dict[str, Any]] = []
    friedman: list[dict[str, Any]] = []
    for key in sorted(cells):
        dp, scope_kind, scope = key
        values: dict[str, Mapping[object, float]] = {
            name: {r: v for r, v in series.items() if v is not None}
            for name, series in cells[key].items()
        }
        where = dict(design_point=dp, scope_kind=scope_kind, scope=scope)
        for record in to_records(
            paired_comparisons(
                values,
                metric=metric,
                level=level,
                n_resamples=n_resamples,
                seed=_scope_seed(seed, metric, dp, scope_kind, scope),
                alpha=alpha,
            )
        ):
            record.pop("orientation", None)  # one note for the file: data card and report
            paired.append({**where, **record})
        result = friedman_nemenyi(values, alpha=alpha)
        if result is not None:
            data = dataclasses.asdict(result)
            data["nemenyi_p"] = {
                f"{a} | {b}": p for (a, b), p in sorted(result.nemenyi_p.items()) if a < b
            }
            data["estimators"] = list(result.estimators)
            friedman.append({**where, "metric": metric, **_finite(data)})
    return paired, friedman


# ---------------------------------------------------------------------------- report
def _warnings(
    index: Mapping[str, Any],
    output_dir: Path,
    records: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    paired: Mapping[str, list[dict[str, Any]]],
    alpha: float,
) -> list[str]:
    from thesisim.estimation.interface import EQ_BOUNDARY, VEHICLE_APPROXIMATION
    from thesisim.evaluation.inputs import provenance_counts
    from thesisim.evaluation.montecarlo import min_attainable_p_wilcoxon
    from thesisim.sensors.project import load_inertial_project

    out: list[str] = []
    runs = index.get("runs", [])
    failed = [r for r in runs if r["status"] == "failed"]
    pending = [r for r in runs if r["status"] in ("pending", "running")]
    if failed:
        shown = ", ".join(f"{r['run_id']} ({r.get('error')})" for r in failed[:20])
        more = f" and {len(failed) - 20} more" if len(failed) > 20 else ""
        out.append(f"Failed runs, excluded from every table: {len(failed)}: {shown}{more}")
    if pending:
        out.append(f"Runs not completed (pending), excluded: {len(pending)}")
    per_point: dict[int, int] = defaultdict(int)
    for record in records:
        per_point[int(record["design_point"])] += 1
    if per_point:
        n = min(per_point.values())
        p_min = min_attainable_p_wilcoxon(n)
        text = (
            f"Smallest number of completed runs in a design point: n = {n}; the minimum "
            f"attainable two-sided exact Wilcoxon p for n pairs is {p_min:.4g}"
        )
        if p_min > alpha:
            text += f" > alpha = {alpha:g}: no paired test of such a point can reach alpha"
        out.append(text)
    oracle = sorted({str(r["estimator"]) for r in rows if r.get("oracle")})
    if oracle:
        out.append(
            "Oracle arms used (receive true segment labels; upper-bound comparators only): "
            + ", ".join(oracle)
        )
    dummies: set[str] = set()
    for record in records[:1]:
        models = record.get("bundles", {}).get("models")
        if models:
            path = output_dir / "runs" / record["run_id"] / models / "run_manifest.json"
            dummies |= set(json.loads(path.read_text("utf-8")).get("dummy_models") or ())
    if dummies:
        out.append(
            "Dummy models used (fixes generated from truth through the labelled "
            "oracle-error-model channel): " + ", ".join(sorted(dummies))
        )
    base = output_dir / "base" / "sensors.thesisim.yaml"
    if base.is_file():
        counts = provenance_counts(load_inertial_project(base).model_dump(mode="json"))
        kinds = ", ".join(f"{k[11:]} {v}" for k, v in counts.items() if k.startswith("unverified_"))
        out.append(
            f"Unverified parameters in the base sensor project: {counts.get('unverified', 0)} "
            f"of {counts.get('parameters', 0)} provenance records ({kinds}); swept levels are "
            "declared assumptions (provenance note 'batch sweep level <factor>=<level>')"
        )
    names = {str(r["estimator"]) for r in rows}
    if any(n.startswith("thesis/") for n in names):
        out.append(VEHICLE_APPROXIMATION)
    if any("observability" in n or n == "thesis/mfkf" for n in names):
        out.append(EQ_BOUNDARY)
    probes = sorted(n for n in names if "[probe" in n)
    if probes:
        out.append(
            "Representation-probe rows are an illustration — not thesis evidence; see "
            "SCIENTIFIC_FREEZE.md: " + ", ".join(probes)
        )
    if index.get("log_level") == "summary":
        out.append(
            "log_level summary: the per-step Parquet logs of the sensor, model and estimation "
            "bundles were deleted after scoring (manifests and hashes kept); runs of this "
            "batch cannot be replayed or re-scored from disk"
        )
    flagged = sum(1 for rows_ in paired.values() for r in rows_ if r.get("warning"))
    if flagged:
        out.append(f"{flagged} paired comparison row(s) carry a warning (column 'warning')")
    return out


def _levels_text(levels: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}={fmt(v)}" for k, v in levels.items()) or "(base)"


def build_batch_report(
    index: Mapping[str, Any],
    output_dir: Path,
    records: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    summary: Sequence[Mapping[str, Any]],
    paired: Mapping[str, list[dict[str, Any]]],
    friedman: Mapping[str, list[dict[str, Any]]],
    config: AggregationConfig,
    aggregation_seed: int,
    files: Sequence[str],
) -> list[Section]:
    """Every section of the batch report, in order."""
    from thesisim.evaluation.report import NOT_EVIDENCE, SOURCES
    from thesisim.io.preview import CROSSING_LIMIT, SYNTHETIC

    sections = [
        Section(
            "Synthetic-data statement",
            paragraphs=[f"{SYNTHETIC}; {CROSSING_LIMIT}.", NOT_EVIDENCE, BATCH_NO_RANKING],
        ),
        Section(
            "Warnings", items=_warnings(index, output_dir, records, rows, paired, config.alpha)
        ),
    ]
    points = index.get("design_points", [])
    runs = index.get("runs", [])
    by_point: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in runs:
        by_point[int(r["design_point"])][r["status"]] += 1
    sections.append(
        Section(
            "Configuration and seeds",
            paragraphs=[
                f"Sweep {index.get('sweep_name')} (content hash {index.get('sweep_hash')}); "
                f"design {index.get('design', {}).get('kind')}; "
                f"{index.get('n_design_points')} design point(s) x "
                f"{index.get('n_runs_per_point')} replicate(s) = {index.get('total_runs')} runs; "
                f"log level {index.get('log_level')}.",
                f"Seed rule: {index.get('seed_rule')}. Batch master seed "
                f"{index.get('batch_master_seed')}; survey seed(s) in use "
                f"{index.get('survey_seeds')}.",
                f"Aggregation: percentile bootstrap, level {fmt(config.level)}, "
                f"{config.n_resamples} resamples, alpha {fmt(config.alpha)}, master seed "
                f"{aggregation_seed} (each group and pair derives its own stream).",
            ],
            tables=[
                Table(
                    "Factors",
                    ("factor", "addressed by", "levels", "baseline"),
                    [
                        (
                            f["name"],
                            f"alias {f['alias']}"
                            if f.get("alias")
                            else f"{f.get('target')}:{f.get('path')}",
                            ", ".join(fmt(v) for v in f["levels"]),
                            fmt(f["baseline"] if f.get("baseline") is not None else f["levels"][0]),
                        )
                        for f in index.get("factors", [])
                    ],
                ),
                Table(
                    "Design points",
                    ("design point", "levels", "done", "failed", "pending"),
                    [
                        (
                            str(p["design_point"]),
                            _levels_text(p["levels"]),
                            str(by_point[p["design_point"]]["done"]),
                            str(by_point[p["design_point"]]["failed"]),
                            str(
                                by_point[p["design_point"]]["pending"]
                                + by_point[p["design_point"]]["running"]
                            ),
                        )
                        for p in points
                    ],
                ),
            ],
        )
    )
    sections.append(
        Section(
            "Execution (machine-dependent)",
            paragraphs=[
                "Sessions of this batch directory; wall times depend on the machine and are "
                "excluded from replay comparison."
            ],
            tables=[
                Table(
                    "Sessions",
                    (
                        "started (UTC)",
                        "finished (UTC)",
                        "workers",
                        "cpu count",
                        "start method",
                        "runs executed",
                        "cancelled",
                    ),
                    [
                        (
                            str(s.get("started_utc")),
                            str(s.get("finished_utc")),
                            fmt(s.get("workers")),
                            fmt(s.get("cpu_count")),
                            str(s.get("start_method")),
                            fmt(s.get("executed")),
                            fmt(s.get("cancelled")),
                        )
                        for s in index.get("sessions", [])
                    ],
                )
            ],
        )
    )
    overall = [s for s in summary if s["scope_kind"] == "overall"]
    tables = []
    for metric in HEADLINE_METRICS:
        selected = [s for s in overall if s["metric"] == metric]
        if not selected:
            continue
        tables.append(
            Table(
                f"{metric} over runs (overall scope)",
                (
                    "design point",
                    "estimator",
                    "n runs",
                    "n missing",
                    "mean",
                    "CI low",
                    "CI high",
                    "median",
                    "std",
                    "min",
                    "max",
                ),
                [
                    (
                        str(s["design_point"]),
                        str(s["estimator"]) + (" (oracle)" if s["oracle"] else ""),
                        fmt(s["n_runs"]),
                        fmt(s["n_missing"]),
                        fmt(s["mean"]),
                        fmt(s["ci_low"]),
                        fmt(s["ci_high"]),
                        fmt(s["median"]),
                        fmt(s["std"]),
                        fmt(s["min"]),
                        fmt(s["max"]),
                    )
                    for s in sorted(selected, key=lambda s: (s["design_point"], s["estimator"]))
                ],
            )
        )
    sections.append(
        Section(
            "Monte Carlo summary",
            paragraphs=[
                "Per design point and estimator: mean, median, sample standard deviation and "
                f"range over completed runs, with a {fmt(config.level)} percentile bootstrap "
                "interval of the mean (none below 2 runs). Every metric and scope is in "
                "summary_ci.csv; every per-run value is in run_metrics_all.parquet."
            ],
            tables=tables,
        )
    )
    paired_tables_: list[Table] = []
    paragraphs = [
        f"Orientation: {PAIRED_ORIENTATION} Pairs share the replicate (same run seed). "
        "unavailability = 1 - availability. Holm adjustment runs over the pairs of one "
        "design point, scope and metric."
    ]
    for metric, rows_ in paired.items():
        shown = [r for r in rows_ if r["scope_kind"] == "overall"]
        if len(shown) > REPORT_ROW_LIMIT:
            paragraphs.append(
                f"{metric}: {len(shown)} overall-scope rows, not copied here; see "
                f"paired_{metric}.csv."
            )
            continue
        paired_tables_.append(
            Table(
                f"Paired {metric} (overall scope)",
                (
                    "design point",
                    "a",
                    "b",
                    "n pairs",
                    "median d",
                    "CI low",
                    "CI high",
                    "rank-biserial",
                    "HL shift",
                    "p raw",
                    "p Holm",
                    "min attainable p",
                    "warning",
                ),
                [
                    (
                        str(r["design_point"]),
                        str(r["estimator_a"]),
                        str(r["estimator_b"]),
                        fmt(r["n_pairs"]),
                        fmt(r["median_difference"]),
                        fmt(r["ci_low"]),
                        fmt(r["ci_high"]),
                        fmt(r["rank_biserial"]),
                        fmt(r["hodges_lehmann"]),
                        fmt(r["p_raw"]),
                        fmt(r["p_holm"]),
                        fmt(r["min_attainable_p"]),
                        str(r["warning"] or ""),
                    )
                    for r in shown
                ],
            )
        )
    sections.append(Section("Paired comparisons", paragraphs=paragraphs, tables=paired_tables_))
    sections.append(
        Section(
            "Friedman test and Nemenyi post-hoc",
            paragraphs=[
                "Blocks are replicates complete for every estimator; mean ranks and Nemenyi "
                "p-values are in friedman_<metric>.json (rank 1 = lowest value)."
            ],
            tables=[
                Table(
                    "Friedman per design point and scope",
                    (
                        "design point",
                        "scope",
                        "metric",
                        "k",
                        "N",
                        "chi2",
                        "p",
                        "Iman-Davenport F",
                        "F p",
                        "critical difference",
                        "warning",
                    ),
                    [
                        (
                            str(f["design_point"]),
                            f"{f['scope_kind']}:{f['scope']}",
                            str(f["metric"]),
                            str(len(f["estimators"])),
                            fmt(f["n_blocks"]),
                            fmt(f["statistic"]),
                            fmt(f["p_value"]),
                            fmt(f["iman_davenport_f"]),
                            fmt(f["iman_davenport_p"]),
                            fmt(f["critical_difference"]),
                            str(f["warning"] or ""),
                        )
                        for rows_ in friedman.values()
                        for f in rows_
                    ],
                )
            ],
        )
    )
    sections.append(
        Section(
            "Figures",
            paragraphs=["No figure is linked: figures of a batch are milestone M11 (REQ-FIG)."],
        )
    )
    sections.append(Section("Files", items=list(files)))
    sections.append(Section("Metric sources and definitions", paragraphs=[SOURCES]))
    return sections


def render_batch_report(sections: list[Section]) -> tuple[str, str]:
    """``(markdown, html)`` of the batch report (the single-run renderers, batch title)."""
    return (
        render_markdown(sections, BATCH_TITLE),
        render_html(sections, BATCH_TITLE),
    )


# ---------------------------------------------------------------------------- entry point
def aggregate_batch(
    output_dir: Path,
    *,
    level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int | None = None,
    alpha: float = 0.05,
    metrics: Sequence[str] = SUMMARY_METRICS,
    paired_metrics: Sequence[str] = PAIRED_METRICS,
    paired_scope_kinds: Sequence[str] = ("overall",),
    command: str = "thesisim batch aggregate",
) -> Path:
    """Aggregate the completed runs of ``output_dir`` into ``output_dir/aggregate``.

    An existing ``aggregate/`` is derived data and is replaced (restored if this call
    fails). Failed and pending runs are excluded and listed in the report.

    Args:
        output_dir: A batch directory written by ``run_batch``.
        level: Confidence level of every interval.
        n_resamples: Bootstrap resamples per group and per pair.
        seed: Aggregation master seed; ``None`` derives
            ``RandomStreams(batch_master_seed).seed("batch/aggregate")``.
        alpha: Level of the minimum-attainable-p warnings and the Nemenyi CD.
        metrics: Metrics of ``summary_ci`` (columns of ``run_metrics.parquet``).
        paired_metrics: Metrics of the paired and Friedman files (``unavailability`` is
            ``1 - availability``).
        paired_scope_kinds: Scope kinds compared pairwise (``overall``, ``context``,
            ``segment``).
        command: Recorded in the run manifest.

    Returns:
        The published ``aggregate`` directory.

    Raises:
        ConfigError: no batch index, no completed run, or an unknown metric.
    """
    from thesisim.evaluation.montecarlo import aggregate_runs
    from thesisim.evaluation.scorer import METRIC_COLUMNS
    from thesisim.io.bundle import EngineeringBundle
    from thesisim.io.preview import _json
    from thesisim.sensors.project import load_inertial_project

    output_dir = output_dir.resolve()
    unknown = sorted(
        set(metrics) - set(METRIC_COLUMNS)
        | {m for m in paired_metrics if DERIVED.get(m, m) not in METRIC_COLUMNS}
    )
    if unknown:
        raise ConfigError(f"Unknown metric(s) {unknown}; choose from {METRIC_COLUMNS}")
    index, records, rows = read_runs(output_dir)
    if not records:
        raise ConfigError(f"{output_dir}: no completed run to aggregate")
    master = int(index["batch_master_seed"])
    aggregation_seed = seed if seed is not None else RandomStreams(master).seed("batch/aggregate")
    config = AggregationConfig(
        level=level,
        n_resamples=n_resamples,
        alpha=alpha,
        metrics=tuple(metrics),
        paired_metrics=tuple(paired_metrics),
        paired_scope_kinds=tuple(paired_scope_kinds),
        sweep_hash=index["sweep_hash"],
    )
    types = _factor_types(index)
    levels = {p["design_point"]: p["levels"] for p in index.get("design_points", [])}

    summary = aggregate_runs(
        rows,
        group_keys=GROUP_KEYS,
        metrics=config.metrics,
        level=config.level,
        n_resamples=config.n_resamples,
        seed=aggregation_seed,
    )
    summary = [{**s, **_level_columns(levels.get(s["design_point"], {}), types)} for s in summary]
    paired: dict[str, list[dict[str, Any]]] = {}
    friedman: dict[str, list[dict[str, Any]]] = {}
    for metric in config.paired_metrics:
        rows_p, rows_f = paired_tables(
            rows,
            metric=metric,
            scope_kinds=config.paired_scope_kinds,
            level=config.level,
            n_resamples=config.n_resamples,
            seed=aggregation_seed,
            alpha=config.alpha,
        )
        paired[metric] = [
            {**r, **_level_columns(levels.get(r["design_point"], {}), types)} for r in rows_p
        ]
        friedman[metric] = rows_f

    base_path = output_dir / "base" / "sensors.thesisim.yaml"
    survey = (
        load_inertial_project(base_path).survey_seed
        if base_path.is_file()
        else int(index["survey_seeds"][0])
    )
    project = AggregateProject(
        project_name=str(index["sweep_name"]),
        run_seed=aggregation_seed,
        survey_seed=survey,
        batch_master_seed=master,
        aggregation=config,
    )
    destination = output_dir / AGGREGATE_DIR
    previous = output_dir / f".{AGGREGATE_DIR}-previous"
    if previous.exists():
        shutil.rmtree(previous)
    if destination.exists():
        destination.rename(previous)
    try:
        bundle = EngineeringBundle(
            project,
            "batch aggregate",
            output_root=output_dir,
            run_id=AGGREGATE_DIR,
            command=command,
        )
        path = bundle.path
        count = _metrics_table(path / "run_metrics_all.parquet", rows, types)
        level_cols = [f"level.{n}" for n in types]
        columns = _columns(summary, [*GROUP_KEYS, *level_cols, "metric"])
        _write_csv(path / "summary_ci.csv", summary, columns)
        _write_table(path / "summary_ci.parquet", summary, columns)
        files = ["run_metrics_all.parquet", "summary_ci.csv", "summary_ci.parquet"]
        for metric, rows_p in paired.items():
            name = f"paired_{metric}.csv"
            _write_csv(
                path / name,
                rows_p,
                _columns(rows_p, ["design_point", "scope_kind", "scope", *level_cols]),
            )
            _json(path / f"friedman_{metric}.json", friedman[metric])
            files += [name, f"friedman_{metric}.json"]
        sections = build_batch_report(
            index,
            output_dir,
            records,
            rows,
            summary,
            paired,
            friedman,
            config,
            aggregation_seed,
            [*files, "report.md", "report.html", "summary.json"],
        )
        markdown, html = render_batch_report(sections)
        for name, text in (("report.md", markdown), ("report.html", html)):
            with (path / name).open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
        runs = index.get("runs", [])
        summary_json = dict(
            sweep_name=index["sweep_name"],
            sweep_hash=index["sweep_hash"],
            runs_total=len(runs),
            runs_done=len(records),
            runs_failed=sum(1 for r in runs if r["status"] == "failed"),
            runs_pending=sum(1 for r in runs if r["status"] in ("pending", "running")),
            metric_rows=count,
            summary_rows=len(summary),
            paired_rows={m: len(r) for m, r in paired.items()},
            friedman_results={m: len(r) for m, r in friedman.items()},
            aggregation_seed=aggregation_seed,
            evidence_label="E0",
        )
        _json(path / "summary.json", summary_json)
        card: dict[str, object] = dict(
            source_batch_index_sha256=hashlib.sha256(
                (output_dir / "batch_index.json").read_bytes()
            ).hexdigest(),
            source_runs={r["run_id"]: r["run_metrics_sha256"] for r in records},
            units="horizontal error m; elapsed s; NEES/NIS dimensionless; availability fraction",
            paired_orientation=PAIRED_ORIENTATION,
            scope=(
                "M10 Monte Carlo aggregation of synthetic runs of one batch: per-run metrics "
                "of every completed run, bootstrap intervals over runs, paired Wilcoxon/Holm "
                "comparisons over replicates, Friedman/Nemenyi data, report.md/report.html. "
                "Figures are M11."
            ),
            limitations=(
                "Uncalibrated E0 engineering output on synthetic runs; no accuracy, ranking, "
                "superiority, novelty or validation claim for any estimator. Oracle arms are "
                "upper-bound comparators; dummy-model fixes come from truth through the "
                "labelled oracle-error-model channel. Confirmatory use requires advisor "
                "decision D-F and the repository's new-experiment routing."
            ),
        )
        published = bundle.finish(
            summary="summary.json",
            dataset="run_metrics_all.parquet",
            card=card,
            manifest_extra=dict(
                source_batch=str(index["sweep_name"]),
                source_sweep_hash=index["sweep_hash"],
                runs_done=len(records),
                report=["report.md", "report.html"],
            ),
        )
    except BaseException:
        if previous.exists() and not destination.exists():
            previous.rename(destination)
        raise
    if previous.exists():
        shutil.rmtree(previous)
    return published
