"""REQ-FIG-024: factor-graph residuals by factor type (``residual_cost``, ``residual_sq``).

The native fixed-lag graph logs, after every solve, the robust-weighted whitened squared
residual ``sum w ||L^T r||^2`` and the unweighted ``sum ||L^T r||^2`` per factor kind. The
tests check, on small deterministic synthetic streams (E0 engineering fixtures):

1. the per-type robust sums add up to the logged total window ``cost`` (no factor 1/2 in
   this cost convention), unweighted equals weighted for non-robust kinds, and the robust
   weights only ever shrink a term;
2. a two-factor graph on one node reproduces the closed-form information-weighted mean and
   its two residual terms;
3. the diagnostics pass is read-only: with the pass stubbed out, every estimate (position,
   covariance, state, state covariance, updates) is bit-for-bit identical and the remaining
   diagnostics are unchanged.
"""

import math

import numpy as np
import pytest

from thesisim.estimation import pedestrian_model as pm
from thesisim.estimation.events import FixEvent, GnssEvent, HeadingEvent, StepEvent
from thesisim.estimation.graph import FactorGraphSmoother, GraphConfig
from thesisim.estimation.policies import ChannelPolicy, PolicyConfig
from thesisim.estimation.runner import default_noise

NOISE = default_noise()
ALL = ChannelPolicy(PolicyConfig())
NEW_KEYS = ("residual_cost", "residual_sq")
ROBUST_KINDS = {"position", "heading", "door"}


def graph(**extra):
    base = dict(name="fg", noise=NOISE, window=12, lag=5, sources=("gnss", "dummy_ble"))
    return GraphConfig.model_validate(base | extra)


def stream(seed=3, duration=24.0):
    """Receipt-ordered walk with a dwell (stationary factors), GNSS with one gross outlier,
    a second fix source and magnetometer headings (heading factors)."""
    rng = np.random.default_rng(seed)
    x, psi, pdr = np.zeros(2), 0.4, 0.0
    events = []
    k = 1
    while 0.5 * k < duration:
        t = 0.5 * k
        dwelling = 9.0 <= t < 12.0
        if not dwelling:
            dpsi = 0.08 * math.sin(0.2 * t)
            psi, pdr = pm.wrap(psi + dpsi), pm.wrap(pdr + dpsi)
            x = x + 0.6 * np.array([math.cos(psi), math.sin(psi)])
            events.append(StepEvent(t, t, 0.0, 0.0, pdr, 0.6 + rng.normal(0, 0.02), k, 0.5))
        events.append(
            HeadingEvent(
                t + 0.01,
                pm.wrap(psi + rng.normal(0, 0.05)),
                30.0,
                0.1,
                False,
                0.0 if dwelling else None,
                dwelling,
            )
        )
        if k % 2 == 0:
            z = x + rng.normal(0, 1.5, 2)
            if abs(t - 15.0) < 0.25:
                z = z + np.array([60.0, -45.0])  # gross outlier: robust weights act
            events.append(GnssEvent(t + 0.02, t + 0.02, True, (z[0], z[1]), 1.5, 10, 8, 40.0))
        if k % 3 == 0:
            z = x + rng.normal(0, 2.0, 2)
            events.append(
                FixEvent(t + 0.03, t + 0.03, "dummy_ble", "dummy_ble", (z[0], z[1]), (4, 0, 0, 4))
            )
        k += 1
    return events


def run(estimator, events):
    outs = []
    for e in events:
        outs += estimator.consume(e)
    return outs + estimator.finish()


def panels(outs):
    return [o.diagnostics for o in outs if o.layer == "filter" and o.diagnostics]


@pytest.mark.parametrize("loss", ["identity", "huber", "cauchy"])
def test_residuals_by_type_add_up_to_the_total_cost(loss):
    diags = panels(
        run(FactorGraphSmoother(graph(robust_loss=loss), ALL, "fg", None, None), stream())
    )
    assert diags
    seen, shrunk = set(), False
    for d in diags:
        cost, sq = d["residual_cost"], d["residual_sq"]
        assert list(cost) == sorted(d["factors"]) == list(sq)
        assert math.fsum(cost.values()) == pytest.approx(d["cost"], rel=1e-12, abs=1e-300)
        for kind in cost:
            assert cost[kind] >= 0.0 and sq[kind] >= 0.0
            if kind in ROBUST_KINDS and loss != "identity":
                assert cost[kind] <= sq[kind] * (1 + 1e-12)
                shrunk |= cost[kind] < sq[kind] * (1 - 1e-6)
            else:
                assert cost[kind] == sq[kind]
        seen |= set(cost)
    assert seen == {"prior", "between", "stationary", "position", "heading"}
    assert shrunk == (loss != "identity")


def test_two_factor_graph_matches_the_closed_form_residuals():
    sp, sz = 2.0, 1.0
    z1, z2 = np.array([1.0, -2.0]), np.array([4.0, 2.0])
    fg = FactorGraphSmoother(graph(robust_loss="identity"), ALL, "fg", None, None)
    fix = [
        FixEvent(1.0, 1.0, "dummy_ble", "b", (z1[0], z1[1]), (sp**2, 0.0, 0.0, sp**2)),
        FixEvent(2.0, 2.0, "dummy_ble", "b", (z2[0], z2[1]), (sz**2, 0.0, 0.0, sz**2)),
    ]
    first = fg.consume(fix[0])[0].diagnostics
    assert first["residual_cost"] == {"prior": pytest.approx(0.0, abs=1e-20)}
    (out,) = fg.consume(fix[1])
    d = out.diagnostics
    wp, wz = 1 / sp**2, 1 / sz**2
    mean = (wp * z1 + wz * z2) / (wp + wz)
    np.testing.assert_allclose(out.position_enu_m, mean, rtol=1e-6)
    prior = wp * float(np.sum((mean - z1) ** 2))
    position = wz * float(np.sum((mean - z2) ** 2))
    assert d["factors"] == {"position": 1, "prior": 1}
    assert d["residual_cost"]["prior"] == pytest.approx(prior, rel=1e-5)
    assert d["residual_cost"]["position"] == pytest.approx(position, rel=1e-5)
    assert d["residual_sq"] == d["residual_cost"]
    assert d["cost"] == pytest.approx(prior + position, rel=1e-5)


@pytest.mark.parametrize("loss", ["identity", "huber", "cauchy"])
def test_residual_diagnostics_leave_the_estimates_bit_for_bit_unchanged(loss, monkeypatch):
    events = stream(seed=11)
    with_pass = run(FactorGraphSmoother(graph(robust_loss=loss), ALL, "fg", None, None), events)
    monkeypatch.setattr(FactorGraphSmoother, "_residuals_by_kind", lambda self: ({}, {}))
    without = run(FactorGraphSmoother(graph(robust_loss=loss), ALL, "fg", None, None), events)
    assert len(with_pass) == len(without) > 0
    for a, b in zip(with_pass, without, strict=True):
        ra, rb = a.row(), b.row()
        del ra["diagnostics"], rb["diagnostics"]
        assert ra == rb  # exact float equality of every estimate column
        trimmed = {k: v for k, v in a.diagnostics.items() if k not in NEW_KEYS}
        assert trimmed == {k: v for k, v in b.diagnostics.items() if k not in NEW_KEYS}
        if a.layer == "filter":
            assert set(NEW_KEYS) <= set(a.diagnostics)
