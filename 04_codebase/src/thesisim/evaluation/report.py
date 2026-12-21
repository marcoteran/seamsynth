"""Single-run ``report.md`` and ``report.html`` (REQ-EVL-024, per-run part).

One structured report is rendered twice, to Markdown and to self-contained HTML, from the
same sections, so both carry identical content. The report never ranks estimators: tables
are alphabetical and no wording calls any estimator accurate, superior, novel or validated.
Every report starts with the mandatory synthetic-data statement and lists its warnings
(oracle arms, dummy models, leakage-guard findings, unverified parameters).
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Any

from thesisim.estimation.interface import EQ_BOUNDARY, VEHICLE_APPROXIMATION
from thesisim.evaluation.inputs import EvaluationInputs, provenance_counts
from thesisim.evaluation.metrics import CONTEXTS
from thesisim.evaluation.scorer import EvaluationConfig, RunScore
from thesisim.io.preview import CROSSING_LIMIT, SYNTHETIC

TITLE = "thesisim single-run evaluation report"
NOT_EVIDENCE = (
    "Evidence label E0. This is an engineering report on synthetic data, not scientific "
    "evidence: it does not confirm or refute any thesis hypothesis, and confirmatory use of "
    "thesisim needs advisor decision D-F and the repository's new-experiment routing."
)
NO_RANKING = (
    "Tables are sorted alphabetically by estimator. No estimator is ranked or described as "
    "accurate, superior, novel or validated; single-run numbers carry no confidence "
    "interval (Monte Carlo aggregation is milestone M10)."
)
SOURCES = (
    "Metric terminology: ISO/IEC 18305:2016 (test and evaluation of localization and "
    "tracking systems; scope verified on the ISO catalogue page "
    "https://www.iso.org/standard/62090.html) was not consulted in full text, so no metric "
    "definition here is attributed to it (unverified). P75: the IPIN competition accuracy "
    "score is the third quartile (75th percentile) of an error that combines horizontal "
    "error and floor detection (Renaudin et al., 'Evaluating Indoor Positioning Systems in a "
    "Shopping Mall: The Lessons Learned From the IPIN 2018 Competition', IEEE Access 7, 2019; "
    "verified at abstract level, https://repositori.uji.es/xmlui/handle/10234/189979). "
    "thesisim worlds are single-floor, so P75 here is the plain horizontal-error quartile "
    "without a floor term. Definitions used: reference/evaluation.md."
)


@dataclass(slots=True)
class Table:
    """One table: caption, headers and formatted rows."""

    caption: str
    headers: tuple[str, ...]
    rows: list[tuple[str, ...]]


@dataclass(slots=True)
class Section:
    """A titled block of paragraphs, bullet items and tables."""

    title: str
    paragraphs: list[str] = field(default_factory=list)
    items: list[str] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)


def fmt(value: Any) -> str:
    """Deterministic cell text: ``n/a`` for None, 3 decimals for floats."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _name(row: dict[str, Any]) -> str:
    return str(row["estimator"]) + (" (oracle)" if row["oracle"] else "")


def _metric_table(
    caption: str, rows: list[dict[str, Any]], columns: tuple[str, ...], scope: bool = False
) -> Table:
    headers = ("estimator",) + (("scope",) if scope else ()) + columns
    body = [
        (_name(r),) + ((r["scope"],) if scope else ()) + tuple(fmt(r[c]) for c in columns)
        for r in rows
    ]
    return Table(caption, headers, body)


def _warnings(inputs: EvaluationInputs, score: RunScore, zone_only: list[str]) -> list[str]:
    est, mod = inputs.estimation, inputs.models
    out: list[str] = []
    arms = list(est.manifest.get("oracle_arms") or ())
    if arms:
        out.append(
            "Oracle arms used (receive true segment labels; upper-bound comparators only): "
            + ", ".join(arms)
        )
    if mod is not None:
        dummies = list(mod.manifest.get("dummy_models") or ())
        if dummies:
            out.append(
                "Dummy models used (fixes generated from truth through the labelled "
                "oracle-error-model channel): " + ", ".join(dummies)
            )
        findings = mod.card.get("leakage_findings") or []
        out.append(
            f"Leakage-guard findings in the model bundle: {len(findings)}"
            + (": " + "; ".join(str(f) for f in findings) if findings else "")
        )
    counts = provenance_counts(inputs.sensor_project)
    out.append(
        f"Unverified parameters in the sensor project: {counts.get('unverified', 0)} of "
        f"{counts.get('parameters', 0)} provenance records ("
        + ", ".join(f"{k[11:]} {v}" for k, v in counts.items() if k.startswith("unverified_"))
        + ")"
    )
    if any(str(n).startswith("thesis/") for n in inputs.specs):
        out.append(VEHICLE_APPROXIMATION)
    if any("observability" in str(n) or n == "thesis/mfkf" for n in inputs.specs):
        out.append(EQ_BOUNDARY)
    probes = sorted(n for n in inputs.specs if "[probe" in n)
    if probes:
        out.append(
            "Representation-probe rows are an illustration — not thesis evidence; see "
            "SCIENTIFIC_FREEZE.md: " + ", ".join(probes)
        )
    out.append(
        "Magnetometer-heading outputs carry the BLK-005 flag: the magnetic convention is "
        "decided for thesisim (ADR-059, Android getOrientation azimuth)."
    )
    if score.flags.get("outside_truth"):
        out.append(
            "Valid outputs outside the truth horizon are counted, not scored: "
            + ", ".join(score.flags["outside_truth"])
        )
    if zone_only:
        out.append(
            "Zone-only dropout rules have no time window and are not scored: "
            + ", ".join(zone_only)
        )
    return out


def build_report(
    inputs: EvaluationInputs,
    score: RunScore,
    config: EvaluationConfig,
    dropouts: list[dict[str, Any]],
    zone_only: list[str],
    config_hash: str,
) -> list[Section]:
    """Every section of the single-run report, in order."""
    est, sen, mod = inputs.estimation, inputs.sensors, inputs.models
    overall = [r for r in score.metrics if r["scope_kind"] == "overall"]
    segments = [r for r in score.metrics if r["scope_kind"] == "segment"]
    contexts = [r for r in score.metrics if r["scope_kind"] == "context"]
    sections = [
        Section(
            "Synthetic-data statement",
            paragraphs=[f"{SYNTHETIC}; {CROSSING_LIMIT}.", NOT_EVIDENCE, NO_RANKING],
        ),
        Section("Warnings", items=_warnings(inputs, score, zone_only)),
    ]
    cfg = config.model_dump(mode="json")
    sources = [
        (b.name, b.manifest.get("dataset", {}).get("name", ""), b)
        for b in (est, sen, mod)
        if b is not None
    ]
    sections.append(
        Section(
            "Configuration, sources and seeds",
            paragraphs=[f"Evaluation configuration hash: {config_hash}."],
            tables=[
                Table(
                    "Evaluation settings",
                    ("setting", "value"),
                    [(k, fmt(v)) for k, v in sorted(cfg.items())],
                ),
                Table(
                    "Source bundles",
                    ("bundle", "product", "git commit", "seed", "survey seed"),
                    [
                        (
                            name,
                            product,
                            str(b.manifest.get("git_commit", "")),
                            fmt(b.manifest.get("seed")),
                            fmt(b.manifest.get("survey_seed")),
                        )
                        for name, product, b in sources
                    ],
                ),
                Table(
                    "Verified input hashes (SHA-256)",
                    ("artifact", "sha256"),
                    [(k, v) for k, v in inputs.hashes.items()],
                ),
            ],
        )
    )
    sections.append(
        Section(
            "Source data cards",
            tables=[
                Table(
                    "Data-card identity and statements",
                    ("bundle", "dataset_id", "product", "evidence label", "statements"),
                    [
                        (
                            name,
                            str(b.card.get("dataset_id", "")),
                            str(b.card.get("product", "")),
                            str(b.card.get("evidence_label", "")),
                            " / ".join(str(s) for s in b.card.get("statements", [])),
                        )
                        for name, _, b in sources
                    ],
                )
            ],
        )
    )
    sections.append(
        Section(
            "Accuracy, overall",
            paragraphs=[
                "Horizontal error [m] against truth interpolated at each output time; "
                "availability is the fraction of a regular grid with a valid output no older "
                f"than {fmt(config.max_age_s)} s."
            ],
            tables=[
                _metric_table(
                    "Overall horizontal error",
                    overall,
                    (
                        "n_scored",
                        "mean_m",
                        "median_m",
                        "rmse_m",
                        "p75_m",
                        "p90_m",
                        "p95_m",
                        "ce95_m",
                        "max_m",
                        "availability",
                        "time_to_first_output_s",
                    ),
                )
            ],
        )
    )
    sections.append(
        Section(
            "Accuracy per segment",
            paragraphs=[
                "Segments are the truth labels; contexts group them into "
                + ", ".join(CONTEXTS)
                + "."
            ],
            tables=[
                _metric_table(
                    "Per segment",
                    segments,
                    ("n_scored", "median_m", "rmse_m", "p75_m", "p95_m", "max_m", "availability"),
                    scope=True,
                ),
                _metric_table(
                    "Per context",
                    contexts,
                    ("n_scored", "median_m", "rmse_m", "p75_m", "p95_m", "max_m", "availability"),
                    scope=True,
                ),
            ],
        )
    )
    sections.append(
        Section(
            "Excursion and dead-reckoning drift",
            paragraphs=[
                "Max excursion is the largest distance from an estimate to the true walked "
                "path, ignoring timing. Drift (final error over distance walked) is computed "
                "for dead-reckoning layers only."
            ],
            tables=[
                _metric_table(
                    "Excursion and drift", overall, ("max_excursion_m", "drift_per_distance")
                )
            ],
        )
    )
    sections.append(
        Section(
            "Consistency",
            paragraphs=[
                f"Position NEES (2 dof) per step against the two-sided {fmt(config.confidence)} "
                "chi-square band, and ANEES against its N-step band (independence assumed, so "
                "the band is optimistic). NIS covers every attempted update, gated ones "
                "included, each against its own dof. Divergence counts the estimator's own "
                "numerical-failure flag."
            ],
            tables=[
                _metric_table(
                    "Consistency and divergence",
                    overall,
                    (
                        "nees_steps",
                        "anees",
                        "anees_band_low",
                        "anees_band_high",
                        "nees_fraction_in_band",
                        "nis_updates",
                        "nis_normalized_mean",
                        "nis_fraction_in_band",
                        "divergence_onsets",
                        "diverged_outputs",
                    ),
                )
            ],
        )
    )
    events = [e for e in score.events if e["event_kind"] == "transition"]
    sections.append(
        Section(
            "Transitions",
            paragraphs=[
                "Spike ratio: thesisloc TGT-003 definition (transition-segment P95 over the P50 "
                "of the steady segments). Recovery: time after the end of each true transition "
                f"segment until the error first falls to {fmt(config.recovery_threshold_m)} m "
                f"or less; pre/post: mean error in the {fmt(config.transition_window_s)} s "
                "before onset and after the end."
            ],
            tables=[
                _metric_table("Transition spike ratio", overall, ("transition_spike_ratio",)),
                Table(
                    "Error around true transitions",
                    (
                        "estimator",
                        "event",
                        "onset_s",
                        "duration_s",
                        "peak_m",
                        "recovery_s",
                        "pre_mean_m",
                        "post_mean_m",
                    ),
                    [
                        (
                            e["estimator"] + (" (oracle)" if e["oracle"] else ""),
                            e["event"],
                            fmt(e["onset_s"]),
                            fmt(e["duration_s"]),
                            fmt(e["peak_error_during_m"]),
                            fmt(e["recovery_time_s"]),
                            fmt(e["pre_mean_error_m"]),
                            fmt(e["post_mean_error_m"]),
                        )
                        for e in events
                    ],
                ),
            ],
        )
    )
    drops = [e for e in score.events if e["event_kind"] == "dropout"]
    sections.append(
        Section(
            "Dropouts",
            paragraphs=[
                f"{len(dropouts)} time-windowed hard/intermittent fault rule(s) in the sensor "
                "project."
                if dropouts
                else "The sensor project scripts no time-windowed hard/intermittent fault, so no "
                "dropout recovery is scored."
            ],
            tables=[
                Table(
                    "Recovery after scripted dropouts",
                    ("estimator", "rule", "onset_s", "duration_s", "peak_m", "recovery_s"),
                    [
                        (
                            e["estimator"],
                            e["event"],
                            fmt(e["onset_s"]),
                            fmt(e["duration_s"]),
                            fmt(e["peak_error_during_m"]),
                            fmt(e["recovery_time_s"]),
                        )
                        for e in drops
                    ],
                )
            ]
            if drops
            else [],
        )
    )
    det_rows: list[tuple[str, ...]] = []
    confusion: list[tuple[str, ...]] = []
    for name, d in sorted(score.detectors.items()):
        det_rows.append(
            (
                name,
                d["kind"],
                d["posterior_kind"],
                fmt(d["outputs"]),
                fmt(d["accuracy"]),
                fmt(d["switches"]),
                fmt(d["false_switches"]),
                fmt(d["true_changes"]),
                fmt(d["missed_changes"]),
                fmt(d["latency_median_s"]),
                fmt(d["latency_max_s"]),
            )
        )
        for i, true in enumerate(CONTEXTS):
            confusion.append(
                (name, true, *(fmt(v) for v in d["confusion"]["rows_true_columns_decided"][i]))
            )
    sections.append(
        Section(
            "Transition detectors",
            paragraphs=[
                "Accuracy against the true context at each decision time. A switch is false "
                "when its new decision differs from the true context. Latency: first decision "
                "of the new true context after a true change, before the next change; "
                "otherwise the change is missed."
            ],
            tables=[
                Table(
                    "Detector summary",
                    (
                        "detector",
                        "kind",
                        "output",
                        "decisions",
                        "accuracy",
                        "switches",
                        "false switches",
                        "true changes",
                        "missed",
                        "median latency_s",
                        "max latency_s",
                    ),
                    det_rows,
                ),
                Table(
                    "Confusion (rows: true context; columns: decision)",
                    ("detector", "true", *CONTEXTS),
                    confusion,
                ),
            ],
        )
    )
    timing = inputs.timing.get("estimators", {})
    sections.append(
        Section(
            "Compute time (machine-dependent)",
            paragraphs=[
                "Wall-clock consume() time per event from the estimation bundle's "
                "estimator_timing.json; it depends on the machine and is excluded from "
                "replay comparison."
            ],
            tables=[
                Table(
                    "Compute time per event",
                    ("estimator", "calls", "mean_ms", "p95_ms", "max_ms"),
                    [
                        (
                            n,
                            fmt(t.get("calls")),
                            fmt(t.get("mean_ms")),
                            fmt(t.get("p95_ms")),
                            fmt(t.get("max_ms")),
                        )
                        for n, t in sorted(timing.items())
                    ],
                )
            ],
        )
    )
    sections.append(
        Section(
            "Figures",
            paragraphs=[
                "No figure is linked: the publication figure suite is milestone M11 "
                "(REQ-FIG). This report contains tables only."
            ],
        )
    )
    sections.append(Section("Metric sources and definitions", paragraphs=[SOURCES]))
    return sections


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(sections: list[Section], title: str = TITLE) -> str:
    """Markdown rendering (GitHub-style tables)."""
    lines = [f"# {title}", ""]
    for s in sections:
        lines += [f"## {s.title}", ""]
        for p in s.paragraphs:
            lines += [p, ""]
        if s.items:
            lines += [f"- {_md_cell(i)}" for i in s.items] + [""]
        for t in s.tables:
            lines += [f"**{t.caption}**", ""]
            if not t.rows:
                lines += ["(no rows)", ""]
                continue
            lines.append("| " + " | ".join(_md_cell(h) for h in t.headers) + " |")
            lines.append("|" + "---|" * len(t.headers))
            lines += ["| " + " | ".join(_md_cell(c) for c in r) + " |" for r in t.rows]
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


_STYLE = (
    "body{font-family:system-ui,sans-serif;margin:2rem;max-width:80rem;color:#1b1b1b;"
    "background:#fff}table{border-collapse:collapse;margin:0.5rem 0 1.5rem;font-size:0.85rem}"
    "th,td{border:1px solid #bbb;padding:0.2rem 0.45rem;text-align:left}th{background:#eee}"
    ".banner{border:2px solid #a33;padding:0.6rem 1rem;background:#fdf3f3}"
    "caption{font-weight:600;text-align:left;padding:0.2rem 0}"
)


def render_html(sections: list[Section], title: str = TITLE) -> str:
    """Self-contained HTML rendering of the same sections (no external resources)."""
    e = html.escape
    parts = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{e(title)}</title><style>{_STYLE}</style></head><body>",
        f"<h1>{e(title)}</h1>",
    ]
    for k, s in enumerate(sections):
        banner = ' class="banner"' if k == 0 else ""
        parts.append(f"<section{banner}><h2>{e(s.title)}</h2>")
        parts += [f"<p>{e(p)}</p>" for p in s.paragraphs]
        if s.items:
            parts.append("<ul>" + "".join(f"<li>{e(i)}</li>" for i in s.items) + "</ul>")
        for t in s.tables:
            parts.append(f"<table><caption>{e(t.caption)}</caption><thead><tr>")
            parts.append("".join(f"<th>{e(h)}</th>" for h in t.headers) + "</tr></thead><tbody>")
            if not t.rows:
                parts.append(f'<tr><td colspan="{len(t.headers)}">(no rows)</td></tr>')
            parts += ["<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>" for r in t.rows]
            parts.append("</tbody></table>")
        parts.append("</section>")
    parts.append("</body></html>")
    return "\n".join(parts) + "\n"
