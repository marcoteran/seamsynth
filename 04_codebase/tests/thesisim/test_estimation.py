"""M6 estimators: thesis-adapter bit-for-bit equivalence, pedestrian filters, federated and
EQ-008/EQ-009 diagnostics, factor graph, detectors, policies and the oracle firewall."""

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2
from thesisloc.simulation.transition_detector import DetectorFeatures, HmmSegmentDetector

from thesisim.core.errors import LeakageError
from thesisim.estimation import pedestrian_model as pm
from thesisim.estimation.events import FixEvent, GnssEvent, HeadingEvent, StepEvent
from thesisim.estimation.federated import FederatedConfig, FederatedFilter, LocalSpec, ProbeConfig
from thesisim.estimation.graph import FactorGraphSmoother, GraphConfig
from thesisim.estimation.interface import EQ_BOUNDARY, NisGate, canonical_json
from thesisim.estimation.particle import MapParticleFilter
from thesisim.estimation.pedestrian import (
    FilterConfig,
    ParticleConfig,
    PdrEkf,
    PdrImm,
    PdrUkf,
    SourceLayer,
)
from thesisim.estimation.policies import ChannelPolicy, DetectorSeries, PolicyConfig
from thesisim.estimation.runner import default_noise
from thesisim.estimation.thesis import ThesisAdapter, ThesisConfig, ThesisEstimator, build_native
from thesisim.estimation.transition import (
    DetectorConfig,
    ExtendedDetector,
    Features,
    run_detector,
)
from thesisim.oracle.segments import OracleSegmentChannel, context_of

NOISE = default_noise()
ALL = ChannelPolicy(PolicyConfig())


# -- synthetic fixtures --------------------------------------------------------------------
def walk(
    seed, duration=60.0, fix_sigma=1.5, heading_sigma=0.2, step_noise=(0.1, 0.05), sources=("gnss",)
):
    """Events and truth of a walk that follows the filter step model exactly."""
    rng = np.random.default_rng(seed)
    sl, sp = step_noise
    x = np.array([0.0, 0.0])
    psi = rng.uniform(-math.pi, math.pi)
    pdr_heading = 0.0
    events, truth = [], []
    t_step, t_fix, t_head = 0.5, 0.7, 0.5
    heading_events = []
    while min(t_step, t_fix, t_head) < duration:
        t = min(t_step, t_fix, t_head)
        if t == t_fix:
            for src in sources:
                z = x + rng.normal(0, fix_sigma, 2)
                if src == "gnss":
                    events.append(GnssEvent(t, t, True, (z[0], z[1]), fix_sigma, 10, 8, 40.0))
                else:
                    events.append(
                        FixEvent(
                            t, t, src, src, (z[0], z[1]), (fix_sigma**2, 0.0, 0.0, fix_sigma**2)
                        )
                    )
            t_fix += 1.0
        elif t == t_step:
            dpsi_true = 0.15 * math.sin(0.1 * t)
            length_true = 0.6
            psi = pm.wrap(psi + dpsi_true + rng.normal(0, sp))
            measured_length = length_true
            step = (1.0) * (length_true + rng.normal(0, sl))
            x = x + step * np.array([math.cos(psi), math.sin(psi)])
            pdr_heading = pm.wrap(pdr_heading + dpsi_true)
            events.append(StepEvent(t, t, 0.0, 0.0, pdr_heading, measured_length, 1, 0.5))
            t_step += 0.5
        else:
            h = pm.wrap(psi + rng.normal(0, heading_sigma))
            heading_events.append(HeadingEvent(t, h, 30.0, 0.1, False, 0.0, False))
            events.append(heading_events[-1])
            t_head += 0.5
        truth.append((t, x.copy(), psi))
    return events, truth


def filt(kind="pdr_ekf", **extra):
    return FilterConfig.model_validate(dict(kind=kind, name=kind, noise=NOISE) | extra)


def run(estimator, events):
    outs = []
    for e in events:
        outs += estimator.consume(e)
    return outs + estimator.finish()


# -- thesis adapters: bit-for-bit -------------------------------------------------------------
def thesis_sequence():
    rng = np.random.default_rng(7)
    seq, t = [], 0.0
    for k in range(40):
        t += 0.5
        theta = pm.wrap(math.pi - 0.05 + 0.01 * k)  # crosses the +-pi wrap
        m = {
            "gnss": (float(rng.normal(3, 1)), float(rng.normal(-2, 1))),
            "rss": (float(rng.normal(3, 2)), float(rng.normal(-2, 2))),
            "imu": (0.02, 1.1),
            "odometer": (1.1, 0.0),
            "magnetometer": (theta,),
        }
        mask = {
            "gnss": k % 3 != 0,
            "rss": k % 4 != 1,
            "imu": k % 5 != 2,
            "odometer": k % 7 == 0,
            "magnetometer": k % 2 == 0,
        }
        if 15 <= k < 20:
            mask = dict.fromkeys(m, False)  # full dropout
        seq.append((0.5, m, mask, t))
    return seq


THESIS_CASES = [
    ("thesis_ekf", {}, False),
    ("thesis_ukf", {}, False),
    ("thesis_pf", {"n_particles": 200}, False),
    ("thesis_imm", {}, False),
    ("thesis_fkf", {"weighting_rule": "unit_information"}, False),
    ("thesis_fkf", {"weighting_rule": "equal", "enable_magnetometer": True}, False),
    ("thesis_fkf", {"weighting_rule": "covariance_adaptive"}, False),
    (
        "thesis_fkf",
        {"weighting_rule": "fixed", "fusion_weights": {"LF1": 0.5, "LF2": 0.3, "LF3": 0.2}},
        False,
    ),
    ("thesis_fkf", {"weighting_rule": "unit_information"}, True),
    ("thesis_mfkf", {"enable_magnetometer": True}, False),
    ("thesis_mfkf", {}, True),
    ("thesis_cafkf", {}, False),
    ("thesis_fgo", {"window_length": 10, "robust_loss": "huber", "sampling_time_s": 0.5}, False),
]


@pytest.mark.parametrize(("kind", "options", "feedback"), THESIS_CASES)
def test_thesis_adapter_is_bit_for_bit(kind, options, feedback):
    """REQ-EST-027: the adapter's calls reproduce the native interface exactly."""
    cfg = {"x0": [3.0, -2.0, math.pi - 0.1, 0.0, 1.0, 0.0], "P0": [4, 4, 0.5, 0.1, 1, 0.01]}
    cfg |= options
    seq = thesis_sequence()
    native = build_native(kind, dict(cfg), seed=11, feedback=feedback)
    adapter = ThesisAdapter(build_native(kind, dict(cfg), seed=11, feedback=feedback))
    for dt, m, mask, t in seq:
        if kind == "thesis_fgo":
            native.add_step(m, mask, time_s=t)
            expected = native.solve()
        else:
            native.predict(dt)
            native.update(m, mask)
            expected = native.current_step()
        got = adapter.advance(dt, m, mask, t)
        assert got.estimate == expected.estimate
        assert got.covariance == expected.covariance
        assert got.diagnostics.get("nis") == expected.diagnostics.get("nis")
        assert got.diverged == expected.diverged


@pytest.mark.parametrize("kind", ["thesis_ekf", "thesis_mfkf", "thesis_pf", "thesis_fgo"])
def test_thesis_estimator_outputs_equal_native_replay(kind):
    """The full pedestrian pipeline equals a native replay of the recorded calls."""
    events, _ = walk(3, duration=30.0, sources=("gnss", "dummy_ble_wifi"))
    config = ThesisConfig(
        kind=kind, name=kind, native={"n_particles": 100} if kind == "thesis_pf" else {}
    )
    est = ThesisEstimator(config, ALL, kind, seed=5, record=True)
    outs = run(est, events)
    assert outs and est.adapter is not None
    x0 = tuple(est.adapter.native.config["x0"])
    native = build_native(kind, est.native_config(x0), seed=5, feedback=False)
    replay = []
    if kind != "thesis_fgo":
        replay.append(native.current_step())
    for dt, m, mask, t in est.adapter.calls:
        if kind == "thesis_fgo":
            native.add_step(m, mask, time_s=t)
            replay.append(native.solve())
        else:
            native.predict(dt)
            native.update(m, mask)
            replay.append(native.current_step())
    assert len(replay) == len(outs)
    for out, step in zip(outs, replay, strict=True):
        assert out.state == tuple(float(v) for v in step.estimate)
        assert out.position_enu_m == (step.estimate[0], step.estimate[1])
    assert any("magnetometer" in m for _, m, _, _ in est.adapter.calls)
    assert est.spec().notes[0].startswith("Engineering approximation")


def test_vehicle_mapper_never_double_counts_speed():
    """PDR speed goes to imu or odometer, never both; phi is a declared zero pseudo-value."""
    events, _ = walk(4, duration=10.0)
    for channel in ("imu", "odometer"):
        est = ThesisEstimator(
            ThesisConfig(kind="thesis_ekf", name="e", speed_channel=channel),
            ALL,
            "e",
            seed=1,
            record=True,
        )
        run(est, events)
        assert est.adapter is not None
        for _, m, mask, _ in est.adapter.calls:
            assert not (mask["imu"] and mask["odometer"])
            if "odometer" in m:
                assert m["odometer"][1] == 0.0


def test_thesis_adapter_rejects_weighting_policies():
    with pytest.raises(ValueError, match="admission policies"):
        ThesisEstimator(
            ThesisConfig(kind="thesis_ekf", name="e"),
            ChannelPolicy(PolicyConfig(kind="soft_weighting", detector="d")),
            "e",
            1,
        )


# -- pedestrian filters ------------------------------------------------------------------
def nees_at_end(make, runs=40, duration=40.0):
    values = []
    for seed in range(runs):
        events, truth = walk(100 + seed, duration=duration)
        est = make()
        outs = run(est, events)
        last = outs[-1]
        xy = truth[-1][1]
        d = np.asarray(last.position_enu_m) - xy
        c = np.asarray(last.covariance_m2).reshape(2, 2)
        values.append(float(d @ np.linalg.solve(c, d)))
    return float(np.mean(values)), runs


@pytest.mark.parametrize("cls", [PdrEkf, PdrUkf])
def test_kf_family_anees_within_chi_square_bounds(cls):
    """Linear-Gaussian-like fixture: ANEES of the final position within 99 % chi-square bounds."""
    cfg = filt(gate=NisGate(enabled=False), use_zaru=False)
    anees, n = nees_at_end(lambda: cls(cfg, ALL, "f"))
    low, high = chi2.ppf([0.005, 0.995], 2 * n) / n
    assert low <= anees <= high


def test_particle_filter_approaches_the_ekf():
    events, _ = walk(9, duration=30.0)
    cfg = filt(gate=NisGate(enabled=False), use_zaru=False)
    ekf = run(PdrEkf(cfg, ALL, "ekf"), events)
    pf_cfg = filt(
        "map_pf",
        gate=NisGate(enabled=False),
        use_zaru=False,
        particles=ParticleConfig(particles=4000, constraint="none", roughening=0.0),
    )
    pf = run(MapParticleFilter(pf_cfg, ALL, "pf", None, seed=3), events)
    gap = [
        np.hypot(*(np.asarray(a.position_enu_m) - b.position_enu_m))
        for a, b in zip(ekf, pf, strict=True)
    ]
    assert float(np.median(gap)) < 0.3


def test_imm_mode_probabilities_and_standing_mode():
    events, _ = walk(12, duration=20.0)
    imm = PdrImm(filt("pdr_imm"), ALL, "imm")
    outs = run(imm, events)
    probs = [o.diagnostics["mode_probabilities"] for o in outs if o.diagnostics]
    assert all(math.isclose(sum(p.values()), 1.0, abs_tol=1e-9) for p in probs)
    assert imm.mode_noise[0].length_factor == 0.0


def test_gate_rejects_outliers_and_covariance_driven_inflates():
    events, _ = walk(13, duration=20.0)
    outlier = GnssEvent(10.05, 10.05, True, (500.0, 500.0), 1.0, 10, 8, 40.0)
    events = sorted([*events, outlier], key=lambda e: e.time_s)
    gated = run(PdrEkf(filt(), ALL, "g"), events)
    assert any("gnss" in o.rejections for o in gated if o.time_s == 10.05)
    inflating = run(
        PdrEkf(filt(), ChannelPolicy(PolicyConfig(kind="covariance_driven")), "c"), events
    )
    assert any("gnss" in o.updates for o in inflating if o.time_s == 10.05)


def test_map_constraint_kills_wall_crossings_and_down_weights_outside():
    from shapely.geometry import LineString, Polygon

    from thesisim.estimation.particle import MapConstraint

    class Fake:
        blocked = LineString([(1, -5), (1, 5)]).buffer(0.1)
        walkable = Polygon([(-10, -10), (10, -10), (10, 10), (-10, 10)])

    mc = MapConstraint.__new__(MapConstraint)
    mc.blocked, mc.walkable = Fake.blocked, Fake.walkable
    start = np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 5.0]])
    end = np.array([[2.0, 0.0], [0.5, 0.0], [12.0, 5.0]])
    np.testing.assert_allclose(mc.factors(start, end, 0.0, 0.1), [0.0, 1.0, 0.1])


# -- policies and oracle ---------------------------------------------------------------------
def test_policies_switch_soft_weight_and_never_gate_heading():
    series = DetectorSeries([1.0, 2.0], ["indoor", "outdoor"], [(0.9, 0.1, 0.0), None])
    switch = ChannelPolicy(PolicyConfig(kind="detector_switching", detector="d"), series)
    assert switch.weight("gnss", 0.5) == (1.0, "transition")  # before the first decision
    assert switch.weight("gnss", 1.5) == (0.0, "indoor")
    assert switch.weight("dummy_ble", 1.5) == (1.0, "indoor")
    assert switch.weight("dummy_ble", 2.5) == (0.0, "outdoor")
    soft = ChannelPolicy(PolicyConfig(kind="soft_weighting", detector="d", epsilon=0.05), series)
    assert soft.weight("gnss", 1.5)[0] == pytest.approx(0.05)
    assert soft.weight("dummy_ble", 1.5)[0] == pytest.approx(0.95)


def test_oracle_segment_channel_refuses_ordinary_consumers(tmp_path):
    with pytest.raises(LeakageError, match="not a declared"):
        OracleSegmentChannel(tmp_path, object())
    assert context_of("indoor_A") == "indoor"
    assert context_of("transition_B") == "transition"
    assert context_of("outdoor") == "outdoor"


# -- federated / EQ-008/EQ-009 -----------------------------------------------------------------
def fed(weighting="unit_information", probe=None, policy=None):
    locals_ = (
        LocalSpec(name="gnss", channels=("gnss",)),
        LocalSpec(name="ble", channels=("dummy_ble",)),
    )
    return FederatedConfig(
        name=f"fed/{weighting}",
        locals=locals_,
        weighting=weighting,
        probe=probe,
        noise=NOISE,
        use_zaru=False,
        policy=policy or PolicyConfig(),
        gate=NisGate(enabled=False),
    )


def test_unit_information_fusion_equals_the_centralised_update():
    """Safe fusion with gamma = 1 is the centralised information update (no step in between)."""
    tick = HeadingEvent(1.0, None, None, None, True, None, False)
    events = [
        GnssEvent(0.1, 0.1, True, (1.0, 2.0), 2.0, 10, 8, 40.0),
        HeadingEvent(0.2, 0.3, 30.0, 0.1, True, 0.0, False),
        StepEvent(0.3, 0.3, 0.0, 0.0, 0.1, 0.7, 1, 0.5),
        GnssEvent(0.6, 0.6, True, (1.8, 2.1), 2.0, 10, 8, 40.0),
        FixEvent(0.7, 0.7, "dummy_ble", "b", (1.5, 2.6), (2.0, 0.3, 0.3, 3.0)),
        tick,
    ]
    f = FederatedFilter(fed(), ALL, "fed")
    out = run(f, events)[-1]
    ekf = PdrEkf(
        filt(
            sources=("gnss", "dummy_ble"),
            use_zaru=False,
            use_heading=False,
            gate=NisGate(enabled=False),
        ),
        ALL,
        "ekf",
    )
    ref = run(ekf, events[:-1])[-1]
    np.testing.assert_allclose(out.state, ref.state, rtol=0, atol=1e-9)
    np.testing.assert_allclose(out.state_covariance, ref.state_covariance, rtol=0, atol=1e-9)


def test_observability_weighting_reuses_thesisloc_and_probe_illustrates():
    events, _ = walk(21, duration=30.0, sources=("gnss", "dummy_ble"))
    base = FederatedFilter(
        fed("observability_weighted", policy=PolicyConfig(kind="observability_weighted")),
        ALL,
        "base",
    )
    run(base, events)
    assert base.diagnostic_rows
    by_time: dict[float, list[dict]] = {}
    for r in base.diagnostic_rows:
        by_time.setdefault(r["time_s"], []).append(r)
        assert r["label"] == EQ_BOUNDARY and len(r["D"]) == pm.DIM
    for rows in by_time.values():
        assert math.isclose(sum(r["gamma"] for r in rows), 1.0, abs_tol=1e-12)

    def probe(scale):
        cfg = fed(
            "observability_weighted",
            ProbeConfig(local="gnss", scale=scale),
            PolicyConfig(kind="observability_weighted"),
        )
        p = FederatedFilter(cfg, ALL, "probe", representation=f"probe:branch_units:gnss:{scale}")
        run(p, events)
        return p

    same = probe(1.0)
    assert [r["gamma"] for r in same.diagnostic_rows] == [r["gamma"] for r in base.diagnostic_rows]
    scaled = probe(100.0)
    g_base = np.mean([r["gamma"] for r in base.diagnostic_rows if r["local"] == "gnss"])
    g_probe = np.mean([r["gamma"] for r in scaled.diagnostic_rows if r["local"] == "gnss"])
    assert g_probe > g_base
    assert all("not thesis evidence" in r["label"] for r in scaled.diagnostic_rows)


@pytest.mark.parametrize("weighting", ["equal", "covariance_adaptive", "information_gain"])
def test_baseline_weightings_are_normalised(weighting):
    events, _ = walk(22, duration=10.0, sources=("gnss", "dummy_ble"))
    outs = run(FederatedFilter(fed(weighting), ALL, "f"), events)
    for o in outs:
        gammas = o.diagnostics["gamma"]
        active = [k for k, v in o.diagnostics["local"].items() if v["active"]]
        if active:
            assert math.isclose(sum(gammas[k] for k in active), 1.0, abs_tol=1e-12)


def test_information_gain_weights_reuse_thesisloc_on_the_master_prior():
    """One fusion epoch: gamma_i are the thesisloc gains over the master prior, normalised."""
    from thesisloc.models.information_allocation import information_gain

    events = [
        GnssEvent(0.1, 0.1, True, (1.0, 2.0), 2.0, 10, 8, 40.0),
        StepEvent(0.3, 0.3, 0.0, 0.0, 0.1, 0.7, 1, 0.5),
        GnssEvent(0.6, 0.6, True, (1.8, 2.1), 3.0, 10, 8, 40.0),
        FixEvent(0.7, 0.7, "dummy_ble", "b", (1.5, 2.6), (2.0, 0.3, 0.3, 3.0)),
    ]
    f = FederatedFilter(fed("information_gain"), ALL, "iga")
    for e in events:
        f.consume(e)
    prior = f.p.copy()
    out = f.consume(HeadingEvent(1.0, None, None, None, True, None, False))[-1]
    g = {
        "gnss": information_gain(prior, pm.H_POSITION, np.eye(2) * 9.0),
        "ble": information_gain(prior, pm.H_POSITION, np.array([[2.0, 0.3], [0.3, 3.0]])),
    }
    total = sum(g.values())
    for name, value in g.items():
        assert math.isclose(out.diagnostics["gamma"][name], value / total, rel_tol=1e-12)
        assert math.isclose(out.diagnostics["information_gain"][name], value, rel_tol=1e-12)


INVARIANCE_PROBES = (
    ProbeConfig(transform="branch_units", local="gnss", scale=100.0),
    ProbeConfig(transform="heterogeneous_units", local="gnss", scale=100.0),
    ProbeConfig(transform="position_state_units", local="gnss", scale=100.0),
    ProbeConfig(transform="duplicate_row", local="ble"),
    ProbeConfig(transform="permute_rows", local="ble"),
)


def probe_gap(weighting, probe, events):
    """Max fused 2D position change between the base filter and its probe twin."""
    policy = PolicyConfig(kind=weighting) if weighting == "observability_weighted" else None
    base = run(FederatedFilter(fed(weighting, policy=policy), ALL, "base"), events)
    twin = FederatedFilter(
        fed(weighting, probe, policy), ALL, "probe", representation=f"probe:{probe.tag()}"
    )
    other = run(twin, events)
    assert len(base) == len(other) > 5
    return max(
        float(np.hypot(*(np.asarray(a.position_enu_m) - np.asarray(b.position_enu_m))))
        for a, b in zip(base, other, strict=True)
    )


@pytest.mark.parametrize("probe", INVARIANCE_PROBES, ids=lambda p: p.transform)
def test_information_gain_is_invariant_end_to_end(probe):
    events, _ = walk(23, duration=30.0, sources=("gnss", "dummy_ble"))
    assert probe_gap("information_gain", probe, events) <= 1e-9


def test_non_invariant_rules_move_under_the_unit_probes():
    events, _ = walk(23, duration=30.0, sources=("gnss", "dummy_ble"))
    units = INVARIANCE_PROBES[0]
    assert probe_gap("covariance_adaptive", units, events) > 1e-6
    assert probe_gap("observability_weighted", units, events) > 1e-6
    assert probe_gap("equal", units, events) == 0.0


def test_probe_locals_are_validated():
    bad = ProbeConfig(transform="heterogeneous_units", local="gnss", second_local="wifi")
    with pytest.raises(ValueError, match="wifi"):
        FederatedFilter(fed("information_gain", bad), ALL, "bad")
    cfg = fed("information_gain").model_copy(update=dict(probes=INVARIANCE_PROBES))
    assert len({p.tag() for p in cfg.probes}) == len(INVARIANCE_PROBES)


# -- factor graph -----------------------------------------------------------------------------
def graph(**extra):
    return GraphConfig.model_validate(dict(name="fg", noise=NOISE, window=12, lag=5) | extra)


def test_graph_recovers_a_noise_free_walk_and_reports_both_layers():
    events, truth = walk(
        31, duration=20.0, fix_sigma=1e-3, heading_sigma=1e-3, step_noise=(0.0, 0.0)
    )
    fg = FactorGraphSmoother(graph(robust_loss="identity"), ALL, "fg", None, None)
    outs = run(fg, events)
    smoothed = [o for o in outs if o.layer == "smoothed"]
    filtered = [o for o in outs if o.layer == "filter"]
    assert smoothed and filtered and len(fg.order) <= 12 and fg.marginalised > 0
    final = filtered[-1]
    assert np.hypot(*(np.asarray(final.position_enu_m) - truth[-1][1])) < 0.05
    panel = filtered[-1].diagnostics
    assert panel["nodes"] <= 12 and "between" in panel["factors"]


def test_robust_loss_limits_an_outlier():
    events, truth = walk(32, duration=20.0)
    outlier = GnssEvent(15.05, 15.05, True, (80.0, -60.0), 1.0, 10, 8, 40.0)
    events = sorted([*events, outlier], key=lambda e: e.time_s)

    def final_error(loss):
        outs = run(FactorGraphSmoother(graph(robust_loss=loss), ALL, "fg", None, None), events)
        last = [o for o in outs if o.layer == "filter"][-1]
        return float(np.hypot(*(np.asarray(last.position_enu_m) - truth[-1][1])))

    assert final_error("cauchy") < final_error("identity")


# -- detectors ---------------------------------------------------------------------------
def features(n=30):
    rng = np.random.default_rng(5)
    out = []
    for k in range(n):
        valid = k > 15
        out.append(
            Features(
                k + 1.0,
                valid,
                3.0 if valid else None,
                10 if valid else 0,
                40.0 if valid else None,
                int(rng.integers(0, 8)),
                -75.0,
                int(rng.integers(0, 6)),
                -80.0,
                0.4,
                None,
                float(rng.uniform(0, 20)) if valid else None,
            )
        )
    return out


def test_thesis_hmm_adapter_equals_native_detector():
    feats = features()
    rows = run_detector(DetectorConfig(kind="thesis_hmm", name="h"), feats)
    native = HmmSegmentDetector({})
    for row, f in zip(rows, feats, strict=True):
        d = native.step(
            DetectorFeatures(
                gnss_valid=f.gnss_valid,
                gnss_quality=f.gnss_sigma_m or 99.0,
                rss_beacon_count=f.ble_count,
                rss_mean_power_dbm=f.ble_mean_dbm,
                innovation_stats={}
                if f.reference_nis is None
                else {"reference_ekf_nis": f.reference_nis},
            )
        )
        assert row["label"] == d.label and tuple(row["posterior"]) == d.probabilities


def test_threshold_vote_is_never_called_a_posterior_and_extended_normalises():
    rows = run_detector(DetectorConfig(kind="thesis_threshold", name="t"), features())
    assert {r["posterior_kind"] for r in rows} == {"degenerate_vote"}
    ext = ExtendedDetector(DetectorConfig(kind="extended", name="x"))
    for f in features():
        label, post = ext.step(f)
        assert math.isclose(sum(post), 1.0, abs_tol=1e-12) and label in (
            "indoor",
            "transition",
            "outdoor",
        )
    assert ext.step(features()[-1])[0] == "outdoor"


def test_source_layer_passes_fixes_through_and_json_is_canonical():
    layer = SourceLayer("dummy_ble")
    fix = FixEvent(1.0, 1.0, "dummy_ble", "b", (1.0, 2.0), None)
    assert layer.consume(fix)[0].position_enu_m == (1.0, 2.0)
    assert canonical_json({"b": np.float64(1.0), "a": [np.int64(2)], "c": math.nan}) == (
        '{"a":[2],"b":1.0,"c":null}'
    )


def test_events_reader_refuses_truth_tables_and_foreign_model_outputs(tmp_path):
    import json

    import pyarrow as pa

    from thesisim.estimation.events import read_model_fixes
    from thesisim.models.sensor_log import SensorLog

    truth = pa.table({"time_s": [0.0], "body_position_enu_m": [[0.0, 0.0, 0.0]]})
    with pytest.raises(LeakageError):
        SensorLog.from_table(truth, "x")
    bundle = tmp_path / "models"
    bundle.mkdir()
    import pyarrow.parquet as pq

    from thesisim.models.sensor_log import sha256_file

    pq.write_table(pa.table({"model": ["m"]}), bundle / "model_outputs.parquet")
    (bundle / "run_manifest.json").write_text(
        json.dumps(
            dict(
                artifact_hashes={
                    "model_outputs.parquet": sha256_file(bundle / "model_outputs.parquet")
                },
                source_sensor_log_sha256="another",
            )
        ),
        encoding="utf-8",
    )
    with pytest.raises(LeakageError, match="another sensor log"):
        read_model_fixes(bundle, "this")


def test_estimation_modules_never_import_truth_side_packages():
    root = Path(__file__).resolve().parents[2] / "src/thesisim/estimation"
    text = "\n".join(p.read_text(encoding="utf-8") for p in root.glob("*.py"))
    for banned in (
        "thesisim.truth",
        "thesisim.pedestrian",
        "thesisim.sensors",
        "thesisim.evaluation",
        "thesisim.radiomap",
        "oracle.channel",
    ):
        assert banned not in text


@pytest.mark.parametrize("probe", INVARIANCE_PROBES, ids=lambda p: p.transform)
def test_each_probe_transformation_preserves_the_likelihood_information(probe):
    """Independent check of ``_represent``: every transformation keeps H^T R^+ H (covariantly
    for the state rescaling, with P -> T P T^T), so it is likelihood-preserving."""
    f = FederatedFilter(fed("information_gain", probe), ALL, "p", representation="probe:x")
    f._start(np.array([1.0, 2.0]), np.eye(2) * 4.0)
    f.p = f.p + 0.1 * np.ones((pm.DIM, pm.DIM)) + np.eye(pm.DIM)
    h = np.array([[1.0, 0, 0, 0, 0], [0, 1.0, 0, 0, 0]])
    r = np.array([[2.0, 0.3], [0.3, 3.0]])
    z = np.array([1.5, 2.5])
    for lf in f.locals:
        _, hr, zr, rr, xr, pr = f._represent(lf, h, z, r)
        info = h.T @ np.linalg.inv(r) @ h
        info_r = hr.T @ np.linalg.pinv(rr, hermitian=True) @ hr
        if probe.transform == "position_state_units":
            t = np.diag([probe.scale, probe.scale, 1.0, 1.0, 1.0])
            t_inv = np.linalg.inv(t)
            np.testing.assert_allclose(info_r, t_inv.T @ info @ t_inv, atol=1e-12)
            np.testing.assert_allclose(pr, t @ f.p @ t.T, atol=1e-9)
        else:
            np.testing.assert_allclose(info_r, info, rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(pr, f.p)
        touched = probe.transform == "position_state_units" or lf.spec.name in (
            probe.local,
            probe.second_local if probe.transform == "heterogeneous_units" else None,
        )
        assert touched == (not np.array_equal(hr, h) or not np.array_equal(zr, z)), lf.spec.name
