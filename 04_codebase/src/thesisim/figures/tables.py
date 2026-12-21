"""Table 19: summary tables as LaTeX (booktabs) and CSV (M11, REQ-FIG-029).

One table per single run (``tab19_summary``) or per design point of a batch
(``tab19_summary_dpNNN``); one row per selected estimator in alphabetical order (no
ranking), oracle arms only if selected (REQ-EST-056). Columns (overall scope):

``P75`` (the headline percentile: the third quartile is the IPIN competitions' score
quantile, Potorti et al. 2021 and 2024, adopted by the M11 figure literature check), then
mean, median, RMSE, P90, P95, CE95 (equal to P95 by construction of the scorer, listed
under its own name), availability, ANEES and compute time.

- **Batch**: every metric cell is the M10 aggregate's ``summary_ci.csv`` row (design point,
  estimator, overall scope, metric): ``mean`` with ``[ci_low, ci_high]``, the percentile
  bootstrap CI of the mean over runs from
  :func:`thesisim.evaluation.montecarlo.aggregate_runs`. The CSV copies those strings
  unchanged; the LaTeX rounds them for display (:data:`COLUMNS` formats). Compute time is
  not in the aggregate: it is the mean over runs of each run's ``mean_ms`` of
  ``estimator_timing.json`` with a :func:`~thesisim.evaluation.montecarlo.bootstrap_ci`
  interval (statistic mean, figure resamples, seeded figure stream), and it is wall-clock,
  machine-dependent and not deterministic (deterministic only given the same timing files).
- **Single run**: the run's ``run_metrics.parquet`` overall row; no interval.

**Availability** is the published per-run ``availability`` metric of the evaluation
bundle: the fraction of a regular time grid (``availability_rate_hz``) whose latest valid
output is younger than ``max_age_s`` (values read from the evaluation project; defaults
10 Hz and 2 s). It is a time availability of *an output*; it applies no
minimum-performance threshold, so it is **not** the ISO/IEC 18305 availability ("fraction
of test time where minimum performance is met", as summarised by Potorti et al. 2018; the
standard itself was not consulted). It is an engineering summary. A floor-detection /
floor-hit column (IPIN practice) is **not applicable**: thesisim simulates a single floor.

Files: ``<id>.tex`` (a ``table*`` float; needs only ``\\usepackage{booktabs}``),
``<id>.csv``, a provenance sidecar ``<id>.json`` and a caption draft ``<id>.txt``, written
by :func:`thesisim.figures.output.save_table`; the PDF/SVG/PNG are a rendered preview of
the table (values without intervals). Through the registry the builder returns
:class:`RenderedTable` items (a :class:`~thesisim.figures.registry.RenderedFigure` with a
``table`` attribute); a registry that does not yet dispatch on ``table`` saves the preview,
sidecar and caption only.
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from thesisim.figures.captions import SYNTHETIC_STATEMENT, build_caption, n_statement
from thesisim.figures.output import TableText
from thesisim.figures.registry import (
    FigureContext,
    FigureNotApplicable,
    FigureSpec,
    RenderedFigure,
    figure,
)
from thesisim.figures.results_common import caption_flags, ci_percent, has_artifact, read_table
from thesisim.figures.results_cost import read_timing
from thesisim.figures.results_sensitivity import read_summary, summary_ci_method
from thesisim.figures.sources import RunSource, SourceFile
from thesisim.figures.style import IEEE_DOUBLE_IN

TABLE_ID = "tab19_summary"
NUMBER = 19
TITLE = "Summary of the horizontal-error, availability, consistency and compute-time metrics"
COMPUTE = "compute_ms"


@dataclass(frozen=True)
class TableColumn:
    """One metric column.

    Attributes:
        key: Metric name (``run_metrics`` / ``summary_ci`` column) or ``compute_ms``.
        header: LaTeX/preview header.
        unit: Unit text (second header line).
        fmt: ``str.format`` spec of the LaTeX display value.
    """

    key: str
    header: str
    unit: str
    fmt: str


COLUMNS: tuple[TableColumn, ...] = (
    TableColumn("p75_m", "P75", "m", "{:.2f}"),
    TableColumn("mean_m", "Mean", "m", "{:.2f}"),
    TableColumn("median_m", "Median", "m", "{:.2f}"),
    TableColumn("rmse_m", "RMSE", "m", "{:.2f}"),
    TableColumn("p90_m", "P90", "m", "{:.2f}"),
    TableColumn("p95_m", "P95", "m", "{:.2f}"),
    TableColumn("ce95_m", "CE95", "m", "{:.2f}"),
    TableColumn("availability", "Avail.", "fraction", "{:.3f}"),
    TableColumn("anees", "ANEES", "-", "{:.3g}"),
    TableColumn(COMPUTE, "Compute", "ms/event", "{:.3g}"),
)
"""Table columns in order (P75 first: the headline percentile)."""
METRIC_KEYS = tuple(c.key for c in COLUMNS if c.key != COMPUTE)
FLOOR_NOTE = (
    "A floor-detection / floor-hit-rate column is not applicable: thesisim simulates a single floor"
)
CE95_NOTE = "CE95 equals P95 by construction of the scorer and is listed under its own name"
P75_NOTE = (
    "P75 (third quartile) is the headline percentile, the IPIN competitions' score quantile "
    "(Potorti et al. 2021, 2024); rows are alphabetical and carry no ranking"
)
ANEES_NOTE = (
    "ANEES: average normalised estimation error squared of the horizontal position (2 dof); "
    "dashes mark series without a covariance or without timing"
)
COMPUTE_NOTE = (
    "Compute: wall-clock consume() time per input event (estimator_timing.json), "
    "machine-dependent and not deterministic; a dash marks a series without a timing record"
)
_LATEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "[": "{[}",
    "]": "{]}",
}


def latex_escape(text: str) -> str:
    """Escape LaTeX special characters (underscores, ampersands, brackets...) of plain text."""
    return "".join(_LATEX_SPECIAL.get(ch, ch) for ch in text)


@dataclass(frozen=True)
class TableCell:
    """One metric cell: CSV strings (unchanged from the source) and the parsed value."""

    value: str
    ci_low: str
    ci_high: str
    n_runs: str

    def number(self, field: str = "value") -> float | None:
        """A field as a finite float (``None`` when empty or non-finite)."""
        text = getattr(self, field)
        if text == "":
            return None
        number = float(text)
        return number if math.isfinite(number) else None


EMPTY = TableCell("", "", "", "")


@dataclass(frozen=True)
class TableRow:
    """One estimator row of a summary table."""

    estimator: str
    label: str
    oracle: bool
    dummy: bool
    cells: Mapping[str, TableCell]


@dataclass
class RenderedTable(RenderedFigure):
    """A rendered table: the preview figure plus the LaTeX and CSV text."""

    table: TableText


def _plain(value: Any) -> str:
    if value is None:
        return ""
    number = float(value)
    return str(number) if math.isfinite(number) else ""


def _display(column: TableColumn, cell: TableCell, field: str = "value") -> str:
    number = cell.number(field)
    return "--" if number is None else column.fmt.format(number)


def csv_text(rows: Sequence[TableRow], design_point: int) -> str:
    """CSV of a table: identity columns, then value, CI bounds and n runs per column."""
    header = ["design_point", "estimator", "label", "oracle", "dummy"]
    for column in COLUMNS:
        header += [
            column.key,
            f"{column.key}_ci_low",
            f"{column.key}_ci_high",
            f"{column.key}_n_runs",
        ]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        line = [str(design_point), row.estimator, row.label, str(row.oracle), str(row.dummy)]
        for column in COLUMNS:
            cell = row.cells.get(column.key, EMPTY)
            line += [cell.value, cell.ci_low, cell.ci_high, cell.n_runs]
        writer.writerow(line)
    return buffer.getvalue()


def latex_text(
    rows: Sequence[TableRow],
    *,
    table_id: str,
    caption_title: str,
    notes: Sequence[str],
    with_ci: bool,
) -> str:
    """A booktabs ``table*`` with one row per estimator (and a CI row below it in batches)."""
    lines = [
        f"% thesisim summary table {table_id} (generated; edit the caption, not the numbers)",
        "% " + SYNTHETIC_STATEMENT,
        "% Requires \\usepackage{booktabs}.",
        "\\begin{table*}[!t]",
        "\\centering",
        f"\\caption{{{latex_escape(caption_title)}}}",
        f"\\label{{tab:{table_id}}}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        f"\\begin{{tabular}}{{l*{{{len(COLUMNS)}}}{{r}}}}",
        "\\toprule",
        "Estimator & " + " & ".join(latex_escape(c.header) for c in COLUMNS) + " \\\\",
        " & " + " & ".join(f"({latex_escape(c.unit)})" for c in COLUMNS) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        cells = [_display(c, row.cells.get(c.key, EMPTY)) for c in COLUMNS]
        lines.append(f"{latex_escape(row.label)} & " + " & ".join(cells) + " \\\\")
        if with_ci:
            bounds = []
            for column in COLUMNS:
                cell = row.cells.get(column.key, EMPTY)
                if cell.number("ci_low") is None or cell.number("ci_high") is None:
                    bounds.append("")
                else:
                    bounds.append(
                        f"[{_display(column, cell, 'ci_low')}, {_display(column, cell, 'ci_high')}]"
                    )
            lines.append(" & " + " & ".join(bounds) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "",
        "\\smallskip",
        "\\parbox{\\textwidth}{\\scriptsize "
        + " ".join(latex_escape(n.rstrip(".") + ".") for n in notes)
        + "}",
        "\\end{table*}",
        "",
    ]
    return "\n".join(lines)


def _preview(ctx: FigureContext, rows: Sequence[TableRow]) -> Figure:
    """A rendered preview of the table (values only, no intervals)."""
    header = ["Estimator", *(f"{c.header}\n({c.unit})" for c in COLUMNS)]
    body = [[r.label, *(_display(c, r.cells.get(c.key, EMPTY)) for c in COLUMNS)] for r in rows]
    from matplotlib.table import Table

    n = len(rows) + 1
    fig = Figure(figsize=(IEEE_DOUBLE_IN, 0.3 + 0.16 * (n + 1)))
    fig.set_layout_engine("none")
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.01, 0.01, 0.98, 0.98))
    ax.set_axis_off()
    table = Table(ax, loc="center")
    height = 1.0 / (n + 1)
    for r, line in enumerate([header, *body]):
        for c, text in enumerate(line):
            cell = table.add_cell(
                r,
                c,
                width=0.1,
                height=2 * height if r == 0 else height,
                text=text,
                loc="left" if c == 0 else "right",
                edgecolor="#BBBBBB",
            )
            cell.set_linewidth(0.3)
            if r == 0:
                cell.set_text_props(fontweight="bold")
    table.auto_set_font_size(False)
    table.set_fontsize(6.5)
    table.auto_set_column_width(list(range(len(header))))
    ax.add_table(table)
    # Grow the preview so that no column is clipped (the table is laid out at draw time).
    fig.draw_without_rendering()
    extent = table.get_window_extent()
    width_in = extent.width / fig.dpi / 0.98 + 0.1
    if width_in > fig.get_figwidth():
        fig.set_size_inches(width_in, fig.get_figheight())
    return fig


def _availability_note(ctx: FigureContext, run: RunSource) -> tuple[str, SourceFile | None]:
    import yaml

    from thesisim.evaluation.scorer import EvaluationConfig

    defaults = EvaluationConfig()
    rate, age = defaults.availability_rate_hz, defaults.max_age_s
    source: SourceFile | None = None
    origin = "EvaluationConfig defaults; the evaluation project was not found"
    if has_artifact(run, "evaluation", "project.thesisim.yaml"):
        source = ctx.sources.verified(run, "evaluation", "project.thesisim.yaml")
        data = yaml.safe_load(source.path.read_text(encoding="utf-8")) or {}
        config = data.get("evaluation") or {}
        rate = float(config.get("availability_rate_hz", rate))
        age = float(config.get("max_age_s", age))
        origin = "from the evaluation project of the run"
    return (
        f"Availability: the published per-run availability metric, the fraction of a "
        f"{rate:g} Hz time grid whose latest valid output is younger than {age:g} s ({origin}); "
        "a time availability of an output with no minimum-performance threshold, hence not "
        "the ISO/IEC 18305 availability (fraction of test time where a minimum performance is "
        "met, as summarised by Potorti et al. 2018); an engineering summary",
        source,
    )


def _compute_cell(
    ctx: FigureContext, values: Sequence[float], table_id: str, name: str
) -> TableCell:
    from thesisim.evaluation.montecarlo import bootstrap_ci

    if not values:
        return EMPTY
    mean = float(sum(values) / len(values))
    if len(values) < 2:
        return TableCell(_plain(mean), "", "", str(len(values)))
    if min(values) == max(values):
        return TableCell(_plain(mean), _plain(mean), _plain(mean), str(len(values)))
    ci = bootstrap_ci(
        list(values),
        statistic="mean",
        level=ctx.options.ci_level,
        n_resamples=ctx.options.n_resamples,
        seed=ctx.stream_seed(table_id, name, COMPUTE),
    )
    return TableCell(_plain(ci.estimate), _plain(ci.lower), _plain(ci.upper), str(len(values)))


def _run_rows(ctx: FigureContext, run: RunSource) -> tuple[list[TableRow], list[SourceFile]]:
    metrics, source = read_table(ctx, run, "evaluation", "run_metrics.parquet")
    timing = read_timing(ctx, run)
    sources = [source] + ([timing.source] if timing is not None else [])
    info = {e.name: e for e in ctx.sources.estimators}
    wanted = [e.name for e in ctx.estimators]
    by_name: dict[str, dict[str, Any]] = {}
    for i, name in enumerate(metrics["estimator"]):
        if metrics["scope_kind"][i] == "overall" and name in wanted:
            by_name[str(name)] = {k: metrics[k][i] for k in METRIC_KEYS}
    rows: list[TableRow] = []
    for name in wanted:
        if name not in by_name:
            continue
        cells = {
            k: TableCell(_plain(v), "", "", "1" if v is not None else "0")
            for k, v in by_name[name].items()
        }
        if timing is not None and name in timing.mean_ms:
            cells[COMPUTE] = TableCell(_plain(timing.mean_ms[name]), "", "", "1")
        rows.append(
            TableRow(name, ctx.styles[name].label, info[name].oracle, info[name].dummy, cells)
        )
    return rows, sources


def _batch_rows(
    ctx: FigureContext,
    table: Mapping[tuple[int, str, str], Mapping[str, str]],
    dp: int,
    table_id: str,
) -> tuple[list[TableRow], list[SourceFile], list[Mapping[str, str]]]:
    runs = ctx.sources.runs_of(dp)
    timings = [t for t in (read_timing(ctx, r) for r in runs) if t is not None]
    info = {e.name: e for e in ctx.sources.estimators}
    rows: list[TableRow] = []
    used: list[Mapping[str, str]] = []
    for e in ctx.estimators:
        cells: dict[str, TableCell] = {}
        for key in METRIC_KEYS:
            row = table.get((dp, e.name, key))
            if row is None:
                continue
            used.append(row)
            cells[key] = TableCell(row["mean"], row["ci_low"], row["ci_high"], row["n_runs"])
        if not cells:
            continue
        values = [t.mean_ms[e.name] for t in timings if e.name in t.mean_ms]
        cells[COMPUTE] = _compute_cell(ctx, values, table_id, e.name)
        rows.append(
            TableRow(
                e.name, ctx.styles[e.name].label, info[e.name].oracle, info[e.name].dummy, cells
            )
        )
    return rows, [t.source for t in timings], used


def _rendered(
    ctx: FigureContext,
    spec: FigureSpec,
    rows: Sequence[TableRow],
    *,
    table_id: str,
    label: str,
    runs: Sequence[RunSource],
    sources: Sequence[SourceFile],
    ci_method: str | None,
    extra_notes: Sequence[str],
    extra: Mapping[str, Any],
    design_point: int,
) -> RenderedTable:
    availability, config_source = _availability_note(ctx, runs[0])
    notes = [
        *extra_notes,
        P75_NOTE,
        CE95_NOTE,
        availability,
        ANEES_NOTE,
        COMPUTE_NOTE,
        FLOOR_NOTE,
    ]
    drawn = [r.estimator for r in rows]
    caption = build_caption(
        label=label,
        title=TITLE,
        content=(
            "Overall-scope horizontal-error statistics (m), availability, ANEES and compute "
            "time per estimator, one row per estimator in alphabetical order"
        ),
        n=n_statement(len(runs)),
        ci_method=ci_method,
        notes=notes,
        **caption_flags(ctx, drawn),
    )
    caption_title = f"{label}. {TITLE}"
    latex = latex_text(
        rows,
        table_id=table_id,
        caption_title=caption_title,
        notes=[*notes, SYNTHETIC_STATEMENT],
        with_ci=ctx.sources.is_batch,
    )
    meta = ctx.meta(
        spec,
        runs,
        estimators=drawn,
        ci_method=ci_method,
        extra=dict(
            kind="table",
            columns=[
                dict(key=c.key, header=c.header, unit=c.unit, latex_format=c.fmt) for c in COLUMNS
            ],
            floor_hit_rate="not applicable (single-floor simulator)",
            availability_definition=availability,
            compute_machine_dependent=True,
            **extra,
        ),
    )
    all_sources = list(sources) + ([config_source] if config_source is not None else [])
    return RenderedTable(
        table_id,
        _preview(ctx, rows),
        all_sources,
        meta,
        caption,
        TableText(latex=latex, csv=csv_text(rows, design_point)),
    )


@figure(
    id=TABLE_ID,
    number=NUMBER,
    title=TITLE,
    applies_to="both",
    description="Summary table (LaTeX booktabs + CSV): P75, mean, median, RMSE, P90, P95, "
    "CE95, availability, ANEES, compute time; batch: aggregate means with bootstrap CIs",
)
def build_tables(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of table 19 (see module docstring)."""
    if not ctx.estimators:
        raise FigureNotApplicable("not applicable: no estimator selected")
    out: list[RenderedFigure] = []
    if not ctx.sources.is_batch:
        run = ctx.sources.runs[0]
        rows, sources = _run_rows(ctx, run)
        if not rows:
            raise FigureNotApplicable("not applicable: no overall metric row of the selection")
        out.append(
            _rendered(
                ctx,
                spec,
                rows,
                table_id=TABLE_ID,
                label="Table 19",
                runs=[run],
                sources=sources,
                ci_method=None,
                extra_notes=["Values of one synthetic run from run_metrics.parquet"],
                extra=dict(mode="single-run summary table"),
                design_point=0,
            )
        )
        return out
    if not ctx.sources.has_aggregate:
        raise FigureNotApplicable(ctx.sources.missing_reason("aggregate"))
    table, summary_source = read_summary(ctx.sources)
    for point in ctx.sources.design_points:
        table_id = f"{TABLE_ID}_dp{point.index:03d}"
        rows, timing_sources, used = _batch_rows(ctx, table, point.index, table_id)
        if not rows:
            continue
        runs = ctx.sources.runs_of(point.index)
        ci_method = (
            summary_ci_method(used)
            + "; values are the aggregate's mean over runs with the interval in brackets; "
            f"compute time: {ci_percent(ctx.options.ci_level)} percentile bootstrap CI of the "
            "mean over runs (thesisim.evaluation.montecarlo.bootstrap_ci, statistic mean, "
            f"{ctx.options.n_resamples} resamples, seeded figure stream)"
        )
        out.append(
            _rendered(
                ctx,
                spec,
                rows,
                table_id=table_id,
                label=f"Table 19 ({point.label()})",
                runs=runs,
                sources=[
                    summary_source,
                    *timing_sources,
                    ctx.sources.batch_file("batch_index.json"),
                ],
                ci_method=ci_method,
                extra_notes=[
                    "LaTeX values are rounded for display; the CSV keeps the "
                    "aggregate/summary_ci.csv strings unchanged"
                ],
                extra=dict(
                    mode="batch summary table (aggregate summary_ci)",
                    design_point=point.index,
                    levels=dict(point.levels),
                    ci_level=ctx.options.ci_level,
                    compute_n_resamples=ctx.options.n_resamples,
                    bootstrap_master_seed=ctx.master_seed,
                ),
                design_point=point.index,
            )
        )
    if not out:
        raise FigureNotApplicable("not applicable: no aggregate row of the selected estimators")
    return out
