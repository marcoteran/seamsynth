"""Figure 18: critical-difference diagram and pairwise effect-size matrix (M11, REQ-FIG-028).

Batch only; reads the M10 aggregate (``thesisim batch aggregate``). For every paired metric
of the aggregate (``friedman_<metric>.json`` / ``paired_<metric>.csv``; by default
``rmse_m``, ``p75_m`` and ``unavailability = 1 - availability``, all lower = smaller error)
and every design point, overall scope:

- **Critical-difference diagram** (``fig18_cd_<metric>_dpNNN``), in the style of Demšar
  (2006, JMLR 7, section 3.2.2 and Fig. 1): the mean rank of every drawn estimator over the
  complete blocks (replicates; rank 1 = lowest metric value, ties averaged) on a rank axis,
  the Nemenyi critical difference ``CD = q_alpha * sqrt(k(k+1)/(6N))`` as a scale bar, and
  thick bars joining groups of estimators whose mean ranks differ by less than CD. Ranks
  and CD are those of :func:`thesisim.evaluation.montecarlo.friedman_nemenyi`: copied from
  ``friedman_<metric>.json`` when the drawn estimators are exactly the aggregate's, else
  recomputed with that function (same alpha) over the drawn estimators from the
  aggregate's per-run rows ``run_metrics_all.parquet`` (ranks depend on the compared set;
  the default excludes oracle arms, REQ-EST-056). The caption says which.
- **Pairwise effect-size matrix** (``fig18_effects_<metric>_dpNNN``): the matched
  rank-biserial correlation of every drawn pair from ``paired_<metric>.csv`` (unchanged),
  as an antisymmetric matrix (cell row i, column j > 0: estimator i had the lower values in
  most replicates), with the Holm-adjusted p-value of the file: written in the cell for up
  to :data:`ANNOTATE_MAX` estimators, otherwise a dot marks ``p_Holm < alpha``. The Holm
  family is the file's (every pair of the aggregate at that design point, including pairs
  with series not drawn); the caption gives its size. When the minimum attainable exact
  Wilcoxon p exceeds alpha (few replicates), the caption says no pair can reach alpha.

Ranks and effect sizes are reported, not interpreted: no estimator is called best.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from thesisim.figures.captions import build_caption, n_statement
from thesisim.figures.registry import (
    FigureContext,
    FigureNotApplicable,
    FigureSpec,
    RenderedFigure,
    figure,
)
from thesisim.figures.results_common import caption_flags
from thesisim.figures.sources import FigureSources, SourceFile
from thesisim.figures.style import IEEE_DOUBLE_IN, IEEE_SINGLE_IN, TOL_BAD

FIGURE_ID = "fig18_statistics"
NUMBER = 18
TITLE = "Statistical comparison: critical-difference diagram and pairwise effect sizes"
CD_TITLE = "Critical-difference diagram of mean ranks (Friedman test, Nemenyi post-hoc)"
MATRIX_TITLE = "Pairwise effect-size matrix with Holm-adjusted p-values"
OVERALL = "overall"
ANNOTATE_MAX = 8
"""Effect-size cells carry their numbers up to this many estimators."""
DEFAULT_ORDER: tuple[str, ...] = ("rmse_m", "p75_m", "unavailability")
METRIC_TEXT: Mapping[str, str] = {
    "rmse_m": "RMSE of horizontal error (m)",
    "p75_m": "P75 of horizontal error (m)",
    "unavailability": "unavailability = 1 - availability (fraction)",
}
CHAR_IN = 0.6 * 8.0 / 72.0
"""Approximate width of one 8 pt DejaVu Sans character [in] (CD label layout)."""
DEMSAR = "Demšar (2006), J. Mach. Learn. Res. 7:1-30"


def _metric_text(metric: str) -> str:
    return METRIC_TEXT.get(metric, metric)


def _manifest_names(sources: FigureSources) -> list[str]:
    if sources.aggregate_dir is None:
        return []
    manifest = json.loads((sources.aggregate_dir / "run_manifest.json").read_text("utf-8"))
    return sorted(manifest.get("artifact_hashes") or {})


def paired_metrics(sources: FigureSources) -> list[str]:
    """Metrics with both ``friedman_<m>.json`` and ``paired_<m>.csv`` in the aggregate."""
    names = set(_manifest_names(sources))
    found = sorted(
        n[len("friedman_") : -len(".json")]
        for n in names
        if n.startswith("friedman_") and n.endswith(".json")
    )
    found = [m for m in found if f"paired_{m}.csv" in names]
    return [m for m in DEFAULT_ORDER if m in found] + [m for m in found if m not in DEFAULT_ORDER]


def _value(row: Mapping[str, Any], metric: str) -> float | None:
    """The aggregate's paired value of a per-run row (``unavailability`` = 1 - availability)."""
    from thesisim.batch.aggregate import DERIVED

    raw = row.get(DERIVED.get(metric, metric))
    if raw is None or isinstance(raw, bool):
        return None
    number = float(raw)
    if not math.isfinite(number):
        return None
    return 1.0 - number if metric in DERIVED else number


def recompute_friedman(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    design_point: int,
    scope_kind: str,
    scope: str,
    estimators: Sequence[str],
    alpha: float,
) -> Any:
    """``friedman_nemenyi`` over ``estimators`` from per-run rows, as the aggregate builds it.

    Run key = replicate; values ``None`` are dropped before the call (exactly as
    ``thesisim.batch.aggregate.paired_tables``).
    """
    from thesisim.evaluation.montecarlo import friedman_nemenyi

    wanted = set(estimators)
    values: dict[str, dict[object, float]] = {name: {} for name in sorted(wanted)}
    for row in rows:
        if (
            int(row["design_point"]) != design_point
            or row["scope_kind"] != scope_kind
            or str(row["scope"]) != scope
            or row["estimator"] not in wanted
        ):
            continue
        value = _value(row, metric)
        if value is not None:
            values[str(row["estimator"])][int(row["replicate"])] = value
    return friedman_nemenyi(values, alpha=alpha)


def cliques(order: Sequence[str], ranks: Mapping[str, float], cd: float) -> list[tuple[int, int]]:
    """Maximal runs ``(i, j)`` of rank-sorted estimators whose rank spread is below ``cd``.

    ``order`` is sorted by mean rank; a run ``i..j`` (``j > i``) qualifies when
    ``ranks[order[j]] - ranks[order[i]] < cd``; runs contained in another are dropped.
    """
    out: list[tuple[int, int]] = []
    for i in range(len(order)):
        j = i
        while j + 1 < len(order) and ranks[order[j + 1]] - ranks[order[i]] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in out):
            out.append((i, j))
    return out


def _draw_cd(
    ctx: FigureContext, ranks: Mapping[str, float], cd: float, k_axis: int
) -> tuple[Figure, list[tuple[int, int]]]:
    order = sorted(ranks, key=lambda n: (ranks[n], n))
    k = len(order)
    groups = cliques(order, ranks, cd)
    half = math.ceil(k / 2)
    rows = max(half, k - half)
    step = 0.22
    longest = max(len(f"{ctx.styles[n].label} ({ranks[n]:.2f})") for n in order)
    label_in = CHAR_IN * longest + 0.15
    lo, hi = 1.0, float(max(k_axis, 2))
    span = hi - lo
    width = IEEE_SINGLE_IN
    if width - 2 * label_in < 1.2 + 0.25 * span:
        width = IEEE_DOUBLE_IN
    axis_in = max(width - 2 * label_in, 1.0)
    margin = label_in * span / axis_in
    width = axis_in + 2 * label_in
    height = 0.95 + 0.12 * len(groups) + step * (rows - 1)
    fig = Figure(figsize=(width, height))
    fig.set_layout_engine("none")
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_axis_off()
    ax.set_xlim(lo - margin, hi + margin)
    top = 0.0
    bottom = -(0.25 + 0.12 * len(groups) + step * (rows - 1) + 0.15)
    ax.set_ylim(bottom, 0.55)
    ax.plot([lo, hi], [top, top], color="black", linewidth=0.8)
    for r in range(1, int(hi) + 1):
        ax.plot([r, r], [top, top + 0.05], color="black", linewidth=0.6)
        ax.text(r, top + 0.08, str(r), ha="center", va="bottom")
    ax.text(
        (lo + hi) / 2,
        top + 0.26,
        "mean rank (1 = lowest metric value)",
        ha="center",
        va="bottom",
    )
    # critical-difference scale bar, top left
    ax.plot([lo, lo + cd], [top + 0.45, top + 0.45], color="black", linewidth=1.0)
    for x in (lo, lo + cd):
        ax.plot([x, x], [top + 0.41, top + 0.49], color="black", linewidth=0.8)
    ax.text(lo + cd + 0.05 * span, top + 0.45, f"CD = {cd:.3f}", ha="left", va="center")
    for g, (i, j) in enumerate(groups):
        y = -(0.12 + 0.12 * g)
        ax.plot(
            [ranks[order[i]] - 0.03 * span / max(k, 1), ranks[order[j]] + 0.03 * span / k],
            [y, y],
            color="black",
            linewidth=2.2,
            solid_capstyle="butt",
        )
    first = -(0.25 + 0.12 * len(groups))
    for n_idx, name in enumerate(order):
        style = ctx.styles[name]
        x = ranks[name]
        left = n_idx < half
        row = n_idx if left else k - 1 - n_idx
        y = first - step * row
        end = lo - 0.05 * margin if left else hi + 0.05 * margin
        ax.plot([x, x, end], [top, y, y], color="#444444", linewidth=0.6)
        ax.plot(
            [x],
            [top],
            marker=style.marker,
            color=style.color,
            markeredgecolor=style.edgecolor,
            markersize=4,
            linestyle="none",
        )
        ax.text(
            end + (-0.03 if left else 0.03) * margin,
            y,
            f"{style.label} ({x:.2f})",
            ha="right" if left else "left",
            va="center",
        )
    return fig, groups


def _draw_matrix(
    ctx: FigureContext,
    names: Sequence[str],
    pairs: Mapping[tuple[str, str], Mapping[str, str]],
    alpha: float,
) -> tuple[Figure, int]:
    import matplotlib as mpl

    k = len(names)
    matrix = np.full((k, k), np.nan)
    holm = np.full((k, k), np.nan)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                continue
            key, sign = ((a, b), 1.0) if (a, b) in pairs else ((b, a), -1.0)
            row = pairs.get(key)
            if row is None:
                continue
            r = _float(row.get("rank_biserial"))
            p = _float(row.get("p_holm"))
            if r is not None:
                matrix[i, j] = sign * r
            if p is not None:
                holm[i, j] = p
    cell = 0.32 if k <= ANNOTATE_MAX else 0.16
    longest = max(len(ctx.styles[n].label) for n in names)
    label_in = min(2.6, 0.06 * longest + 0.2)
    width = min(IEEE_DOUBLE_IN, max(IEEE_SINGLE_IN, label_in + cell * k + 1.0))
    height = label_in + cell * k + 0.6
    fig = Figure(figsize=(width, height))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    cmap = mpl.colormaps["PuOr"].with_extremes(bad=TOL_BAD)
    image = ax.imshow(matrix, cmap=cmap, norm=Normalize(-1.0, 1.0), aspect="equal")
    labels = [ctx.styles[n].label for n in names]
    ax.set_xticks(range(k), labels, rotation=90)
    ax.set_yticks(range(k), labels)
    ax.set_xlabel("estimator j")
    ax.set_ylabel("estimator i")
    ax.grid(False)
    ax.tick_params(length=0)
    marked = 0
    for i in range(k):
        for j in range(k):
            if i == j or not math.isfinite(holm[i, j]):
                continue
            below = holm[i, j] < alpha
            marked += int(below)
            if k <= ANNOTATE_MAX:
                r = matrix[i, j]
                text = (f"{r:+.2f}" if math.isfinite(r) else "n/a") + f"\np={holm[i, j]:.3g}"
                strong = math.isfinite(r) and abs(r) > 0.6  # dark PuOr ends: white text
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=6.0,
                    color="white" if strong else "black",
                )
            elif below:
                ax.plot([j], [i], marker="o", markersize=2.0, color="black", linestyle="none")
    bar = fig.colorbar(image, ax=ax, shrink=0.8)
    bar.set_label("matched rank-biserial r (row i vs column j; > 0: i lower)")
    return fig, marked // 2


def _float(text: str | None) -> float | None:
    if text is None or text == "":
        return None
    value = float(text)
    return value if math.isfinite(value) else None


def _read_paired(source: SourceFile) -> list[dict[str, str]]:
    with source.path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@figure(
    id=FIGURE_ID,
    number=NUMBER,
    title=TITLE,
    applies_to="batch",
    requires=("batch", "aggregate"),
    description="Critical-difference diagram (Friedman/Nemenyi mean ranks) and pairwise "
    "rank-biserial matrix with Holm-adjusted p per paired metric and design point",
)
def build_statistics(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 18 (see module docstring)."""
    metrics = paired_metrics(ctx.sources)
    if not metrics:
        raise FigureNotApplicable(
            "not applicable: the aggregate has no friedman_<metric>.json / paired_<metric>.csv"
        )
    drawn_all = [e.name for e in ctx.estimators]
    if len(drawn_all) < 2:
        raise FigureNotApplicable("not applicable: fewer than 2 estimators selected")
    out: list[RenderedFigure] = []
    per_run: list[dict[str, Any]] | None = None
    per_run_source: SourceFile | None = None
    batch_index = ctx.sources.batch_file("batch_index.json")
    skipped: list[str] = []
    for metric in metrics:
        friedman_source = ctx.sources.aggregate_file(f"friedman_{metric}.json")
        paired_source = ctx.sources.aggregate_file(f"paired_{metric}.csv")
        records = json.loads(friedman_source.path.read_text("utf-8"))
        paired_rows = _read_paired(paired_source)
        for record in records:
            if record["scope_kind"] != OVERALL:
                continue
            dp = int(record["design_point"])
            scope = str(record["scope"])
            point = next((p for p in ctx.sources.design_points if p.index == dp), None)
            if point is None:
                continue
            runs = ctx.sources.runs_of(dp)
            label = f"dp{dp:03d}"
            agg_names = list(record["estimators"])
            names = [n for n in drawn_all if n in agg_names]
            alpha = float(record["alpha"])
            family = [
                r
                for r in paired_rows
                if int(r["design_point"]) == dp
                and r["scope_kind"] == OVERALL
                and r["scope"] == scope
            ]
            pairs = {
                (r["estimator_a"], r["estimator_b"]): r
                for r in family
                if r["estimator_a"] in names and r["estimator_b"] in names
            }
            min_p = [_float(r.get("min_attainable_p")) for r in pairs.values()]
            unreachable = [p for p in min_p if p is not None and p > alpha]
            warn_notes: list[str] = []
            if unreachable:
                warn_notes.append(
                    f"Minimum attainable two-sided exact Wilcoxon p = {max(unreachable):.4g} > "
                    f"alpha = {alpha:g} for {len(unreachable)} of {len(pairs)} drawn pair(s) "
                    "(few non-zero paired differences): such a pair cannot reach alpha "
                    "whatever the data"
                )
            flags = caption_flags(ctx, names)
            # ------------------------------------------------ CD diagram
            subset = sorted(names) != sorted(agg_names)
            cd_sources: list[SourceFile] = [friedman_source, batch_index]
            if len(names) < 3:
                skipped.append(f"CD {metric} {label}: fewer than 3 drawn estimators")
            else:
                if subset:
                    if per_run is None:
                        import pyarrow.parquet as pq  # type: ignore[import-untyped]

                        per_run_source = ctx.sources.aggregate_file("run_metrics_all.parquet")
                        per_run = pq.read_table(per_run_source.path).to_pylist()
                    assert per_run_source is not None
                    result = recompute_friedman(
                        per_run,
                        metric=metric,
                        design_point=dp,
                        scope_kind=OVERALL,
                        scope=scope,
                        estimators=names,
                        alpha=alpha,
                    )
                    cd_sources.append(per_run_source)
                    ranks = dict(result.mean_ranks)
                    cd = result.critical_difference
                    n_blocks = result.n_blocks
                    friedman = dict(
                        statistic=result.statistic,
                        p_value=result.p_value,
                        iman_davenport_f=result.iman_davenport_f,
                        iman_davenport_p=result.iman_davenport_p,
                        warning=result.warning,
                        q_alpha=result.q_alpha,
                    )
                    origin = (
                        "Mean ranks and CD recomputed with "
                        "thesisim.evaluation.montecarlo.friedman_nemenyi over the "
                        f"{len(names)} drawn estimators from aggregate/run_metrics_all.parquet "
                        f"(same alpha); friedman_{metric}.json ranks all {len(agg_names)} "
                        "aggregate estimators"
                    )
                else:
                    ranks = {n: float(record["mean_ranks"][n]) for n in names}
                    cd = record["critical_difference"]
                    n_blocks = int(record["n_blocks"])
                    friedman = {
                        key: record.get(key)
                        for key in (
                            "statistic",
                            "p_value",
                            "iman_davenport_f",
                            "iman_davenport_p",
                            "warning",
                            "q_alpha",
                        )
                    }
                    origin = (
                        f"Mean ranks and CD from aggregate/friedman_{metric}.json "
                        "(thesisim.evaluation.montecarlo.friedman_nemenyi)"
                    )
                if cd is None or not ranks:
                    skipped.append(f"CD {metric} {label}: no complete block")
                else:
                    fig, groups = _draw_cd(ctx, ranks, float(cd), len(names))
                    notes = [
                        origin,
                        f"k = {len(names)} estimators, N = {n_blocks} complete blocks "
                        f"(replicates), alpha = {alpha:g}; CD = q_alpha sqrt(k(k+1)/(6N)) "
                        f"= {float(cd):.4g} rank units ({DEMSAR})",
                        "Thick bars join estimators whose mean ranks differ by less than CD "
                        "(Nemenyi); the diagram reports ranks and does not order the "
                        "estimators by merit",
                    ]
                    if friedman.get("p_value") is not None:
                        notes.append(
                            f"Friedman chi-square = {float(friedman['statistic']):.4g}, "
                            f"p = {float(friedman['p_value']):.4g}"
                        )
                    if friedman.get("warning"):
                        notes.append(f"Warning: {friedman['warning']}")
                    notes += warn_notes
                    caption = build_caption(
                        label=f"Figure 18a ({_metric_text(metric)}; {point.label()})",
                        title=CD_TITLE,
                        content=(
                            f"Mean rank of each estimator on {_metric_text(metric)} over the "
                            "replicates of one design point (rank 1 = lowest value in a "
                            "replicate, ties averaged), overall scope"
                        ),
                        n=n_statement(len(runs)),
                        ci_method=(
                            "No confidence interval: the Nemenyi critical difference is drawn "
                            "as a scale bar"
                        ),
                        notes=notes,
                        **flags,
                    )
                    meta = ctx.meta(
                        spec,
                        runs,
                        estimators=names,
                        ci_method="Nemenyi critical difference (no interval)",
                        extra=dict(
                            mode="critical-difference diagram",
                            metric=metric,
                            design_point=dp,
                            levels=dict(point.levels),
                            scope_kind=OVERALL,
                            scope=scope,
                            recomputed_for_subset=subset,
                            aggregate_estimators=agg_names,
                            mean_ranks={n: ranks[n] for n in sorted(ranks)},
                            critical_difference=float(cd),
                            n_blocks=n_blocks,
                            alpha=alpha,
                            groups=[
                                [
                                    sorted(ranks, key=lambda n: (ranks[n], n))[x]
                                    for x in range(i, j + 1)
                                ]
                                for i, j in groups
                            ],
                            friedman=friedman,
                        ),
                    )
                    out.append(
                        RenderedFigure(
                            f"fig18_cd_{metric}_dp{dp:03d}", fig, cd_sources, meta, caption
                        )
                    )
            # ------------------------------------------------ effect matrix
            if not pairs:
                skipped.append(f"effects {metric} {label}: no paired row of the drawn estimators")
                continue
            fig, marked = _draw_matrix(ctx, sorted(names), pairs, alpha)
            p_raw = [_float(r.get("p_raw")) for r in pairs.values()]
            notes = [
                f"Values unchanged from aggregate/paired_{metric}.csv "
                "(thesisim.evaluation.montecarlo.paired_comparisons: two-sided Wilcoxon "
                "signed-rank over replicates, matched rank-biserial r, Holm adjustment)",
                f"Holm family: the {len(family)} pair(s) of the aggregate at this design point "
                f"and scope ({len(agg_names)} estimators)"
                + (
                    f"; {len(family) - len(pairs)} of them involve series not drawn"
                    if len(family) > len(pairs)
                    else ""
                ),
                (
                    "Cell text: r (row i versus column j) and p_Holm"
                    if len(names) <= ANNOTATE_MAX
                    else f"A dot marks p_Holm < alpha = {alpha:g}; every value is in the CSV"
                ),
                "Sign convention: r > 0 when estimator i (row) had the lower values in most "
                "replicates; the matrix is antisymmetric; grey cells have no test",
                f"{marked} of {len(pairs)} drawn pair(s) have p_Holm < alpha = {alpha:g}; "
                f"{sum(1 for p in p_raw if p is None)} pair(s) without a test",
            ]
            notes += warn_notes
            caption = build_caption(
                label=f"Figure 18b ({_metric_text(metric)}; {point.label()})",
                title=MATRIX_TITLE,
                content=(
                    f"Matched rank-biserial correlation of the paired per-replicate "
                    f"differences in {_metric_text(metric)} for every pair of drawn "
                    "estimators of one design point, overall scope (diverging PuOr scale "
                    "from -1 to +1)"
                ),
                n=n_statement(len(runs)) + f"; {len(pairs)} pair(s)",
                ci_method=(
                    "Effect sizes and Holm-adjusted p-values only; the percentile bootstrap "
                    f"CI of each median difference is in aggregate/paired_{metric}.csv"
                ),
                notes=notes,
                **flags,
            )
            meta = ctx.meta(
                spec,
                runs,
                estimators=sorted(names),
                ci_method="none drawn (bootstrap CI of the median difference in the CSV)",
                extra=dict(
                    mode="pairwise effect-size matrix",
                    metric=metric,
                    design_point=dp,
                    levels=dict(point.levels),
                    scope_kind=OVERALL,
                    scope=scope,
                    alpha=alpha,
                    holm_family_size=len(family),
                    pairs=[
                        dict(
                            estimator_a=a,
                            estimator_b=b,
                            rank_biserial=row["rank_biserial"],
                            p_raw=row["p_raw"],
                            p_holm=row["p_holm"],
                            min_attainable_p=row["min_attainable_p"],
                            warning=row.get("warning", ""),
                        )
                        for (a, b), row in sorted(pairs.items())
                    ],
                ),
            )
            out.append(
                RenderedFigure(
                    f"fig18_effects_{metric}_dp{dp:03d}",
                    fig,
                    [paired_source, batch_index],
                    meta,
                    caption,
                )
            )
    if not out:
        raise FigureNotApplicable("not applicable: " + ("; ".join(skipped) or "no data"))
    return out
