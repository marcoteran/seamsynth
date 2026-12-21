"""REQ-ARC-005: late and out-of-order events follow ADR-051 "apply at receipt, no retrodiction".

A late event is one whose measured time lies well before its report (receipt) time; two
events are out of order when their measured order differs from their receipt order. ADR-051
declares that every estimator processes the receipt-ordered stream and applies each
measurement when it is received. These tests check the three consequences on a small
synthetic stream (E0 engineering fixture, not evidence):

1. the measured time of an event never changes any output (receipt time is what counts);
2. outputs emitted before the receipt time are identical with and without the late event;
3. the late event is processed at its receipt time (it is offered to the estimator then).
"""

import math

import numpy as np
import pytest

from thesisim.estimation import pedestrian_model as pm
from thesisim.estimation.events import (
    FixEvent,
    GnssEvent,
    HeadingEvent,
    StepEvent,
    event_order,
)
from thesisim.estimation.federated import FederatedConfig, FederatedFilter, LocalSpec
from thesisim.estimation.graph import FactorGraphSmoother, GraphConfig
from thesisim.estimation.interface import NisGate
from thesisim.estimation.particle import MapParticleFilter
from thesisim.estimation.pedestrian import (
    Complementary,
    FilterConfig,
    ParticleConfig,
    PdrEkf,
    PdrImm,
    PdrUkf,
    SourceLayer,
)
from thesisim.estimation.policies import ChannelPolicy, PolicyConfig
from thesisim.estimation.runner import default_noise
from thesisim.estimation.thesis import ThesisConfig, ThesisEstimator

pytestmark = pytest.mark.slow

NOISE = default_noise()
ALL = ChannelPolicy(PolicyConfig())
RECEIPT = 15.25  # report time of the late event [s]
MEASURED = 5.0  # its measured time [s], 10.25 s earlier


def base_stream(duration=24.0):
    """Deterministic receipt-ordered walk: steps and headings at 2 Hz, fixes at 1 Hz."""
    rng = np.random.default_rng(42)
    x = np.zeros(2)
    psi = 0.3
    events = []
    k = 1
    while 0.5 * k < duration:
        t = 0.5 * k
        psi = pm.wrap(psi + 0.05 * math.sin(0.2 * t))
        x = x + 0.6 * np.array([math.cos(psi), math.sin(psi)])
        events.append(StepEvent(t, t, 0.0, 0.0, psi, 0.6, 1, 0.5))
        events.append(HeadingEvent(t, psi + rng.normal(0, 0.05), 30.0, 0.1, False, 0.0, False))
        if k % 2 == 0:
            z = x + rng.normal(0, 1.0, 2)
            events.append(GnssEvent(t + 0.2, t + 0.2, True, (z[0], z[1]), 1.5, 10, 8, 40.0))
            z = x + rng.normal(0, 2.0, 2)
            events.append(FixEvent(t + 0.3, t + 0.3, "dummy_ble", "b", (z[0], z[1]), None))
        k += 1
    return sorted(events, key=event_order), x


def with_event(events, event):
    """Insert one event at its receipt position, exactly as ``load_inputs`` orders it."""
    return sorted([*events, event], key=event_order)


def late_gnss(measured_s):
    """A GNSS report received at ``RECEIPT`` whose measurement time is ``measured_s``."""
    return GnssEvent(RECEIPT, measured_s, True, (6.0, 4.0), 1.5, 9, 7, 38.0)


def filt(kind, **extra):
    return FilterConfig.model_validate(
        dict(kind=kind, name=kind, noise=NOISE, sources=("gnss", "dummy_ble")) | extra
    )


def fed():
    return FederatedConfig(
        name="fed",
        locals=(
            LocalSpec(name="gnss", channels=("gnss",)),
            LocalSpec(name="ble", channels=("dummy_ble",)),
        ),
        weighting="unit_information",
        noise=NOISE,
        use_zaru=False,
        policy=PolicyConfig(),
        gate=NisGate(enabled=False),
    )


ESTIMATORS = {
    "source:gnss": lambda: SourceLayer("gnss"),
    "pdr_ekf": lambda: PdrEkf(filt("pdr_ekf"), ALL, "ekf"),
    "pdr_ekf_ungated": lambda: PdrEkf(filt("pdr_ekf", gate=NisGate(enabled=False)), ALL, "e"),
    "pdr_ukf": lambda: PdrUkf(filt("pdr_ukf"), ALL, "ukf"),
    "pdr_imm": lambda: PdrImm(filt("pdr_imm"), ALL, "imm"),
    "complementary": lambda: Complementary(filt("complementary"), ALL, "comp"),
    "map_pf": lambda: MapParticleFilter(
        filt("map_pf", particles=ParticleConfig(particles=300, constraint="none")),
        ALL,
        "pf",
        None,
        seed=3,
    ),
    "federated": lambda: FederatedFilter(fed(), ALL, "fed"),
    "factor_graph": lambda: FactorGraphSmoother(
        GraphConfig.model_validate(dict(name="fg", noise=NOISE, window=12, lag=5)),
        ALL,
        "fg",
        None,
        None,
    ),
    "thesis_ekf": lambda: ThesisEstimator(
        ThesisConfig(kind="thesis_ekf", name="thesis_ekf"), ALL, "thesis_ekf", seed=5
    ),
}


def rows(name, events):
    """Canonical output rows (NaN-safe) of a fresh estimator fed ``events`` in order."""
    estimator = ESTIMATORS[name]()
    out = []
    for event in events:
        out += estimator.consume(event)
    out += estimator.finish()
    return [o.row() for o in out]


def test_late_event_is_placed_at_its_receipt_time_in_the_stream():
    events, _ = base_stream()
    stream = with_event(events, late_gnss(MEASURED))
    index = stream.index(late_gnss(MEASURED))
    assert all(e.time_s <= RECEIPT for e in stream[:index])
    assert all(e.time_s >= RECEIPT for e in stream[index + 1 :])
    # Events measured after the late one are received (and therefore consumed) before it.
    assert any(getattr(e, "measured_s", e.time_s) > MEASURED for e in stream[:index])


@pytest.mark.parametrize("name", sorted(ESTIMATORS))
def test_late_event_applied_at_receipt_without_retrodiction(name):
    events, _ = base_stream()
    without = rows(name, events)
    late = rows(name, with_event(events, late_gnss(MEASURED)))
    on_time = rows(name, with_event(events, late_gnss(RECEIPT)))
    # 1. Only receipt time matters: the measured time never changes an output.
    assert late == on_time

    # 2. No retrodiction: every output emitted before receipt is unchanged. The fixed-lag
    #    smoother's "smoothed" layer is a declared after-the-fact layer and is excluded.
    def before(rs):
        return [r for r in rs if r["time_s"] < RECEIPT and r["layer"] != "smoothed"]

    assert before(late) and before(late) == before(without)

    # 3. The late event is processed at receipt: some output at or after it changes.
    def after(rs):
        return [r for r in rs if r["time_s"] >= RECEIPT]

    assert after(late) != after(without)


@pytest.mark.parametrize("name", ["pdr_ekf", "federated", "thesis_ekf", "factor_graph"])
def test_out_of_order_measurements_are_applied_in_receipt_order(name):
    """Two fixes whose measured order is reversed relative to their receipt order."""
    events, _ = base_stream()
    first = GnssEvent(RECEIPT, 14.9, True, (6.0, 4.0), 1.5, 9, 7, 38.0)
    second = GnssEvent(RECEIPT + 0.01, 3.0, True, (6.5, 4.5), 1.5, 9, 7, 38.0)
    swapped = with_event(with_event(events, first), second)
    stamped = with_event(
        with_event(events, GnssEvent(RECEIPT, RECEIPT, True, (6.0, 4.0), 1.5, 9, 7, 38.0)),
        GnssEvent(RECEIPT + 0.01, RECEIPT + 0.01, True, (6.5, 4.5), 1.5, 9, 7, 38.0),
    )
    assert swapped.index(second) == swapped.index(first) + 1
    assert rows(name, swapped) == rows(name, stamped)
