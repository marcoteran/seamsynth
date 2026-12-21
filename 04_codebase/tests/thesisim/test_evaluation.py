"""M7 S5 metrics: analytic fixtures, metamorphic invariance, chi-square calibration, detectors."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import chi2

from thesisim.evaluation.inputs import provenance_counts, scripted_dropouts
from thesisim.evaluation.metrics import (
    Truth,
    availability,
    context_of,
    detector_metrics,
    divergence,
    drift_per_distance,
    error_statistics,
    max_excursion,
    nees_consistency,
    nis_consistency,
    position_nees,
    recovery,
    spike_ratio,
)
from thesisim.evaluation.report import Section, Table, render_html, render_markdown
from thesisim.evaluation.scorer import METRIC_COLUMNS, EvaluationConfig, score_run
from thesisloc.metrics.localization import summarize_by_segment, transition_spike_ratio

SEGMENTS = (
    ("indoor_A", 0.0, 30.0),
    ("transition_A", 30.0, 40.0),
    ("outdoor", 40.0, 70.0),
    ("transition_B", 70.0, 80.0),
    ("indoor_B", 80.0, 100.01),
)


def straight_truth(rate: float = 10.0) -> Truth:
    """Walk along +x at 1 m/s for 100 s; the five default segments by time."""
    t = np.round(np.arange(0.0, 100.0 + 1e-9, 1.0 / rate), 9)
    labels = tuple(next(n for n, a, b in SEGMENTS if a <= v < b) for v in t)
    return Truth(t, np.column_stack([t, np.zeros_like(t)]), labels, t.copy())


def columns(rows: list[dict]) -> dict[str, list]:
    keys = (
        "estimator", "label", "layer", "oracle", "time_s", "valid", "position_enu_m",
        "covariance_m2", "state", "state_covariance", "updates", "rejections", "nis",
        "diverged", "diagnostics",
    )  # fmt: skip
    rows = sorted(rows, key=lambda r: (r["time_s"], r["estimator"]))
    return {k: [r.get(k) for r in rows] for k in keys}


def output(name, t, xy, cov=None, *, oracle=False, valid=True, nis=None, diverged=False):
    return dict(
        estimator=name,
        label=name,
        layer="filter",
        oracle=oracle,
        time_s=float(t),
        valid=valid,
        position_enu_m=list(xy) if valid else None,
        covariance_m2=list(cov) if cov is not None else None,
        nis=json.dumps(nis) if nis else None,
        diverged=diverged,
    )


def test_truth_alignment_segments_runs_and_context_changes():
    truth = straight_truth()
    assert np.allclose(truth.position(np.array([12.34])), [[12.34, 0.0]])
    assert truth.segment_at(np.array([29.99, 30.0, 30.05, 200.0])) == [
        "indoor_A",
        "transition_A",
        "transition_A",
        "indoor_B",
    ]
    assert [r[0] for r in truth.runs()] == [s[0] for s in SEGMENTS]
    assert [(c[1], c[2]) for c in truth.context_changes()] == [
        ("indoor", "transition"),
        ("transition", "outdoor"),
        ("outdoor", "transition"),
        ("transition", "indoor"),
    ]
    assert list(truth.inside(np.array([-0.1, 0.0, 100.0, 100.1]))) == [False, True, True, False]
    with pytest.raises(ValueError):
        Truth(np.array([0.0, 0.0]), np.zeros((2, 2)), ("indoor_A",) * 2, np.zeros(2))
    with pytest.raises(ValueError):
        context_of("cellar")


def test_error_statistics_match_numpy_and_thesisloc_segment_summary():
    rng = np.random.default_rng(7)
    errors = rng.gamma(2.0, 1.5, 999)
    stats = error_statistics(errors)
    assert stats["n"] == 999
    assert stats["mean_m"] == pytest.approx(errors.mean())
    assert stats["rmse_m"] == pytest.approx(math.sqrt(np.mean(errors**2)))
    for p in (50, 75, 90, 95):
        assert stats[f"p{p}_m"] == pytest.approx(np.percentile(errors, p))
    assert stats["ce95_m"] == stats["p95_m"] and stats["median_m"] == stats["p50_m"]
    assert stats["max_m"] == errors.max()
    labels = ["a" if k % 3 else "b" for k in range(errors.size)]
    reference = summarize_by_segment(list(errors), labels)
    for label in ("a", "b"):
        mine = error_statistics(errors[np.array(labels) == label])
        assert mine["rmse_m"] == pytest.approx(reference[label]["rmse"])
        assert mine["mean_m"] == pytest.approx(reference[label]["mae"])
        for p in (50, 90, 95):
            assert mine[f"p{p}_m"] == pytest.approx(reference[label][f"p{p}"])
    empty = error_statistics([])
    assert empty["n"] == 0 and all(v is None for k, v in empty.items() if k != "n")


def test_availability_counts_the_age_window_exactly():
    grid = np.arange(0.0, 10.0, 0.5)
    assert availability(np.array([]), grid, 1.0).sum() == 0
    flags = availability(np.array([2.0, 2.6, 7.0]), grid, 1.0)
    # available on (t, t + 1): 2.0, 2.5, 3.0 (age 0.4 from 2.6), 3.5 (0.9), 7.0, 7.5
    assert list(grid[flags == 1]) == [2.0, 2.5, 3.0, 3.5, 7.0, 7.5]


def test_max_excursion_ignores_timing_but_error_does_not():
    truth = straight_truth()
    t = np.arange(5.0, 95.0, 1.0)
    lagged = np.column_stack([t - 3.0, np.zeros_like(t)])
    errors = np.hypot(*(lagged - truth.position(t)).T)
    assert errors.min() == pytest.approx(3.0)
    assert max_excursion(lagged, truth.xy) == pytest.approx(0.0, abs=1e-12)
    off = lagged + np.array([0.0, 2.5])
    assert max_excursion(off, truth.xy) == pytest.approx(2.5)
    assert max_excursion(np.empty((0, 2)), truth.xy) is None


def test_drift_per_distance_on_a_linear_dead_reckoning_error():
    route = np.linspace(0.0, 120.0, 61)
    errors = 0.02 * route + 0.5
    assert drift_per_distance(errors, route) == pytest.approx(errors[-1] / 120.0)
    assert drift_per_distance(errors[:1], route[:1]) is None
    assert drift_per_distance(np.ones(3), np.zeros(3)) is None


def test_position_nees_is_exact_on_an_analytic_offset_and_calibrated_on_gaussian_noise():
    est = np.array([[1.0, 0.0], [0.0, 2.0]])
    cov = np.array([[1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 4.0]])
    assert position_nees(est, cov, np.zeros((2, 2))) == [pytest.approx(1.0), pytest.approx(1.0)]
    singular = position_nees(est[:1], np.zeros((1, 4)), np.zeros((1, 2)))
    assert singular == [None]
    rng = np.random.default_rng(11)
    p = np.array([[4.0, 1.2], [1.2, 1.0]])
    n = 4000
    noise = rng.multivariate_normal([0.0, 0.0], p, n)
    nees = position_nees(noise, np.tile(p.ravel(), (n, 1)), np.zeros((n, 2)))
    summary = nees_consistency(nees, 0.95)
    assert summary["anees_band_low"] <= summary["anees"] <= summary["anees_band_high"]
    assert summary["nees_fraction_in_band"] == pytest.approx(0.95, abs=0.015)
    assert summary["nees_band_high"] == pytest.approx(chi2.ppf(0.975, 2))
    overconfident = nees_consistency([4.0 * v for v in nees], 0.95)
    assert overconfident["anees"] > overconfident["anees_band_high"]
    assert nees_consistency([], 0.95) == dict(steps=0)


def test_nis_consistency_uses_each_update_dof():
    rng = np.random.default_rng(3)
    dofs = [int(d) for d in rng.choice([1, 2, 3], 6000)]
    values = [float(rng.chisquare(d)) for d in dofs]
    summary = nis_consistency(values, dofs, 0.95)
    assert summary["nis_normalized_mean"] == pytest.approx(1.0, abs=0.05)
    assert summary["nis_fraction_in_band"] == pytest.approx(0.95, abs=0.012)
    assert (summary["nis_dof_min"], summary["nis_dof_max"]) == (1.0, 3.0)
    with_invalid = nis_consistency([None, 1.0], [2, 2], 0.95)
    assert with_invalid["nis_invalid"] == 1
    assert nis_consistency([], [], 0.95) == dict(updates=0)


def test_divergence_counts_onsets_not_rows():
    assert divergence([False, True, True, False, True, False]) == (2, 3)
    assert divergence([True]) == (1, 1) and divergence([]) == (0, 0)


def test_spike_ratio_reuses_thesisloc_over_present_transition_labels():
    errors = [1.0] * 50 + [5.0] * 10 + [1.0] * 40
    segs = ["indoor_A"] * 50 + ["transition_B"] * 10 + ["indoor_B"] * 40
    assert spike_ratio(errors, segs) == pytest.approx(5.0)
    assert spike_ratio(errors, segs) == transition_spike_ratio(errors, segs, ("transition_B",))
    assert spike_ratio([1.0, 2.0], ["indoor_A", "outdoor"]) is None


def test_recovery_after_a_transition_window():
    times = np.arange(0.0, 60.0, 1.0)
    errors = np.where((times >= 20) & (times < 30), 8.0, 1.0)
    errors[30:35] = [6.0, 5.0, 4.0, 2.0, 1.0]
    event = dict(channel="transition_A", mode="transition", onset_s=20.0, duration_s=10.0)
    (row,) = recovery(times, errors, [event], threshold_m=3.0, window_s=5.0)
    assert row["peak_error_during_m"] == 8.0
    assert row["recovery_time_s"] == pytest.approx(3.0)
    assert row["pre_mean_error_m"] == pytest.approx(1.0)
    assert row["post_mean_error_m"] == pytest.approx(np.mean([6.0, 5.0, 4.0, 2.0, 1.0]))
    (never,) = recovery(times, errors + 10.0, [event], threshold_m=3.0, window_s=5.0)
    assert never["recovery_time_s"] is None


def test_detector_latency_false_switches_and_confusion():
    truth = straight_truth()
    times = np.arange(1.0, 100.0, 1.0)
    true = [context_of(s) for s in truth.segment_at(times)]
    perfect = detector_metrics(times, true, truth)
    assert perfect["accuracy"] == 1.0 and perfect["false_switches"] == 0
    assert perfect["missed_changes"] == 0 and perfect["latency_max_s"] == 0.0
    delayed = list(true)
    for k, t in enumerate(times):
        if 40 <= t < 43:
            delayed[k] = "transition"
        if 55 <= t < 57:
            delayed[k] = "indoor"
    d = detector_metrics(times, delayed, truth)
    lat = {(x["from_context"], x["to_context"]): x["latency_s"] for x in d["latencies"]}
    assert lat[("transition", "outdoor")] == pytest.approx(3.0)
    assert d["false_switches"] == 1  # the jump to indoor at 55 s
    assert d["switches"] == 6
    confusion = d["confusion"]["rows_true_columns_decided"]
    assert confusion[2][1] == 3 and confusion[2][0] == 2
    assert sum(map(sum, confusion)) == times.size
    never = detector_metrics(times, ["indoor"] * times.size, truth)
    assert never["missed_changes"] == 3 and never["recall"]["outdoor"] == 0.0


@settings(max_examples=40, deadline=None)
@given(
    angle=st.floats(-math.pi, math.pi),
    dx=st.floats(-1e4, 1e4),
    dy=st.floats(-1e4, 1e4),
    lag=st.floats(0.0, 5.0),
    offset=st.floats(0.5, 3.0),  # non-degenerate: the spike ratio divides two errors
)
def test_scoring_is_invariant_under_a_rigid_motion_of_the_scene(angle, dx, dy, lag, offset):
    """Metamorphic: rotating and translating truth and estimates together changes no metric."""
    truth = straight_truth(rate=2.0)
    t = np.arange(1.0, 99.0, 1.0)
    est = truth.position(np.clip(t - lag, 0.0, None)) + np.array([0.0, offset])
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -s], [s, c]])

    def move(xy):
        return xy @ rot.T + np.array([dx, dy])

    moved = Truth(truth.time_s, move(truth.xy), truth.segment, truth.route_m)
    cov = (rot @ np.diag([4.0, 1.0]) @ rot.T).ravel()
    rows_a = [output("e", ti, xy, (4.0, 0.0, 0.0, 1.0)) for ti, xy in zip(t, est, strict=True)]
    rows_b = [output("e", ti, xy, cov) for ti, xy in zip(t, move(est), strict=True)]
    config = EvaluationConfig()
    a = score_run(columns(rows_a), {}, truth, {}, (), config)
    b = score_run(columns(rows_b), {}, moved, {}, (), config)
    for ra, rb in zip(a.metrics, b.metrics, strict=True):
        for col in METRIC_COLUMNS:
            if ra[col] is None:
                assert rb[col] is None
            else:
                assert rb[col] == pytest.approx(ra[col], rel=1e-6, abs=1e-6), col


def test_score_run_rows_scopes_oracle_flags_and_outside_horizon():
    truth = straight_truth()
    rows = []
    for t in np.arange(0.5, 100.0, 0.5):
        rows.append(output("a", t, (t, 1.0), (1.0, 0.0, 0.0, 1.0), nis=[["gnss", 2.0, 2]]))
        rows.append(output("z [ORACLE]", t, (t, 0.0), oracle=True))
    rows.append(output("a", 150.0, (0.0, 0.0)))
    rows.append(output("a", 10.0, None, valid=False, diverged=True))
    specs = {"a": {"kind": "pdr_only"}, "z [ORACLE]": {"kind": "pdr_ekf"}}
    dropout = [dict(channel="d1 (gnss)", mode="hard", onset_s=45.0, duration_s=5.0)]
    score = score_run(columns(rows), specs, truth, {}, dropout, EvaluationConfig())
    per = {(r["estimator"], r["scope_kind"], r["scope"]): r for r in score.metrics}
    assert len(score.metrics) == 2 * (1 + 5 + 3)
    a = per[("a", "overall", "all")]
    assert a["n_outputs"] == 201 and a["n_valid"] == 200 and a["n_scored"] == 199
    assert a["n_outside_truth"] == 1
    assert a["mean_m"] == pytest.approx(1.0) and a["max_excursion_m"] == pytest.approx(1.0)
    assert a["anees"] == pytest.approx(1.0) and a["nees_steps"] == 199
    assert a["nis_updates"] == 199 and a["nis_normalized_mean"] == pytest.approx(1.0)
    assert a["divergence_onsets"] == 1 and a["drift_per_distance"] is not None
    assert a["transition_spike_ratio"] == pytest.approx(1.0)
    assert a["time_to_first_output_s"] == pytest.approx(0.5)
    z = per[("z [ORACLE]", "overall", "all")]
    assert z["oracle"] and z["mean_m"] == pytest.approx(0.0) and z["anees"] is None
    assert z["drift_per_distance"] is None  # not a dead-reckoning kind
    assert per[("a", "segment", "outdoor")]["n_scored"] == 60
    assert per[("a", "context", "transition")]["n_scored"] == 40
    assert score.flags == dict(oracle=["z [ORACLE]"], dead_reckoning=["a"], outside_truth=["a"])
    kinds = sorted({(e["estimator"], e["event_kind"]) for e in score.events})
    assert kinds == [(n, k) for n in ("a", "z [ORACLE]") for k in ("dropout", "transition")]
    assert all(e["oracle"] == (e["estimator"] == "z [ORACLE]") for e in score.events)
    assert all(r["oracle"] == (r["estimator"] == "z [ORACLE]") for r in score.errors)


def test_scripted_dropouts_and_provenance_counts():
    q = lambda v: dict(value=v, unit="s", provenance=dict(kind="declared_assumption", note="n"))  # noqa: E731
    project = dict(
        faults=[
            dict(id="g1", sensor_id="gnss", mode="hard", start=q(10.0), end=q(15.0)),
            dict(id="z1", sensor_id="ble", mode="hard", zones=["canyon"]),
            dict(id="b1", sensor_id="gyroscope", mode="bias_jump", start=q(1.0), end=q(2.0),
                 vector=[dict(value=0.1, unit="rad/s",
                              provenance=dict(kind="declared_assumption", note="n"))] * 3),
        ],
        other=dict(provenance=dict(kind="literature", reference="r", note="n", verified=True)),
    )  # fmt: skip
    events, zone_only = scripted_dropouts(project)
    assert events == [dict(channel="g1 (gnss)", mode="hard", onset_s=10.0, duration_s=5.0)]
    assert zone_only == ["z1"]
    assert scripted_dropouts({}) == ([], [])
    counts = provenance_counts(project)
    assert counts["parameters"] == 8 and counts["unverified"] == 7
    assert counts["unverified_declared_assumption"] == 7


def test_markdown_and_html_render_the_same_escaped_content():
    sections = [
        Section(
            "Title & <x>",
            paragraphs=["a | b"],
            items=["item <1>"],
            tables=[Table("cap", ("h|1", "h2"), [("v<1>", "2")]), Table("empty", ("h",), [])],
        )
    ]
    md, html_text = render_markdown(sections), render_html(sections)
    assert "| h\\|1 | h2 |" in md and "(no rows)" in md and "a | b" in md
    assert "&lt;x&gt;" in html_text and "v&lt;1&gt;" in html_text and "<x>" not in html_text
    assert html_text.count("<table>") == 2 and "http" not in html_text.split("<body>")[0]
