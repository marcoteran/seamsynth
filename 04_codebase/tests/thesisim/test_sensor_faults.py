"""Fault precedence, legacy missingness semantics and independent per-rule streams."""

import numpy as np
import pytest
from pydantic import ValidationError

from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.rng import RandomStreams
from thesisim.sensors.faults import FaultLink, FaultRule
from thesisloc.simulation.missingness import DropoutProfile, script_masks


def q(value, unit="1"):
    return PhysicalParameter(
        value=float(value),
        unit=unit,
        provenance=Provenance(kind="declared_assumption", note="Synthetic fault test fixture"),
    )


def rule(name, mode, **kwargs):
    return FaultRule(
        id=name, sensor_id="imu", mode=mode, **(dict(start=q(1, "s"), end=q(3, "s")) | kwargs)
    )


def link(rules, dimension=1):
    return FaultLink("imu", "x", dimension, "m/s2", tuple(rules), RandomStreams(12))


def test_legacy_hard_and_max_sigma_semantics_and_half_open_windows():
    rules = (
        rule("a", "degrade", parameter=q(2)),
        rule("b", "degrade", parameter=q(3)),
        rule("c", "hard", start=q(2, "s")),
    )
    old = script_masks(
        [
            DropoutProfile("x", 1, 2, "degrade", 2),
            DropoutProfile("x", 1, 2, "degrade", 3),
            DropoutProfile("x", 2, 1, "hard"),
        ],
        [0, 1, 2, 3],
        12,
    )
    channel = link(rules)
    for i, t in enumerate((0.0, 1.0, 2.0, 3.0)):
        report = channel.sample(t, (10.0,), (2.0,))
        expected_scale = old.degrade_factors[i].get("x", 1)
        assert report.sigma_scale == expected_scale
        assert report.value == ((10 + 2 * expected_scale,) if old.masks[i].get("x", True) else None)
    assert not rules[0].active(3.0, frozenset())


def test_zone_and_time_intersection_and_environment_loss():
    channel = link((rule("bad", "hard", zones=("kitchen", "canyon")),))
    assert channel.sample(0.0, (1.0,), (0.0,), zones=frozenset({"kitchen"})).value == (1.0,)
    assert channel.sample(1.0, (1.0,), (0.0,)).value == (1.0,)
    assert channel.sample(2.0, (1.0,), (0.0,), zones=frozenset({"canyon"})).value is None
    assert channel.sample(3.0, (1.0,), (0.0,), zones=frozenset({"kitchen"})).value == (1.0,)
    assert channel.sample(4.0, (1.0,), (0.0,), available=False).value is None
    zone_only = rule("zone", "hard", start=None, end=None, zones=("kitchen",))
    assert zone_only.active(1000.0, frozenset({"kitchen"}))
    assert not zone_only.active(1000.0, frozenset())


def test_stuck_holds_last_available_value_and_releases_after_window():
    channel = link(
        (rule("freeze", "stuck"), rule("loss", "hard", start=q(2, "s"), end=q(2.5, "s")))
    )
    assert channel.sample(0.0, (10.0,), (1.0,)).value == (11.0,)
    assert channel.sample(1.0, (20.0,), (1.0,)).value == (11.0,)
    assert channel.sample(2.0, (30.0,), (1.0,)).value is None
    assert channel.sample(2.5, (40.0,), (1.0,)).value == (11.0,)
    assert channel.sample(3.0, (50.0,), (1.0,)).value == (51.0,)
    initial = link((rule("freeze", "stuck", start=q(0, "s")),))
    assert initial.sample(0.0, (10.0,), (0.0,), available=False).value is None
    assert initial.sample(1.0, (20.0,), (1.0,)).value == (21.0,)
    assert initial.sample(2.0, (30.0,), (1.0,)).value == (21.0,)


def test_temporary_bias_and_outlier_draws_are_independent_and_replayable():
    jump = rule("bias", "bias_jump", vector=(q(-2, "m/s2"), q(3, "m/s2")))
    channel = link((jump,), 2)
    assert channel.sample(0.0, (10.0, 20.0), (0.0, 0.0)).value == (10.0, 20.0)
    assert channel.sample(1.0, (10.0, 20.0), (0.0, 0.0)).value == (8.0, 23.0)
    assert channel.sample(3.0, (10.0, 20.0), (0.0, 0.0)).value == (10.0, 20.0)
    burst = rule("burst", "outlier_burst", start=q(0, "s"), end=q(10, "s"), vector=(q(2, "m/s2"),))
    loss = rule("loss", "intermittent", start=q(0, "s"), end=q(10, "s"), parameter=q(0.3))
    first, second, control = link((burst, loss)), link((loss, burst)), link((burst,))
    for i in range(100):
        time = i / 10
        a = first.sample(time, (10.0,), (0.0,))
        assert a == second.sample(time, (10.0,), (0.0,))
        b = control.sample(time, (10.0,), (0.0,))
        if a.value is not None:
            assert a.value == b.value
    # Inactive and unavailable attempts still consume their own rule's draws.
    delayed = rule("burst", "outlier_burst", start=q(1, "s"), end=q(10, "s"), vector=burst.vector)
    a, b = link((burst,)), link((delayed,))
    a.sample(0.0, (0.0,), (0.0,), available=False)
    b.sample(0.0, (0.0,), (0.0,))
    assert a.sample(1.0, (0.0,), (0.0,)) == b.sample(1.0, (0.0,), (0.0,))
    for probability in (0.0, 1.0):
        c = link((rule("loss", "intermittent", parameter=q(probability)),))
        assert (c.sample(1.0, (0.0,), (0.0,)).value is None) == bool(probability)


@pytest.mark.parametrize(
    "changes",
    [
        dict(start=None),
        dict(start=None, end=None),
        dict(end=q(1, "s")),
        dict(zones=("a", "a")),
        dict(parameter=q(1)),
        dict(vector=(q(1, "m/s2"),)),
        dict(mode="degrade"),
        dict(mode="degrade", parameter=q(0.5)),
        dict(mode="intermittent", parameter=q(1.1)),
        dict(mode="bias_jump"),
        dict(mode="bias_jump", vector=(q(1, "m"), q(1, "s"))),
        dict(mode="outlier_burst", vector=(q(-1, "m/s2"),)),
    ],
)
def test_invalid_fault_rules(changes):
    with pytest.raises(ValidationError):
        FaultRule(**(rule("bad", "hard").model_dump() | changes))


def test_link_guards_and_channel_selection():
    ignored = rule("other", "hard", channel_id="y")
    assert link((ignored,)).sample(1.0, (1.0,), (0.0,)).value == (1.0,)
    with pytest.raises(ConfigError, match="unique"):
        link((ignored, ignored))
    with pytest.raises(ConfigError, match="dimension"):
        link((), 0)
    with pytest.raises(ConfigError, match="shape/unit"):
        link((rule("bias", "bias_jump", vector=(q(1, "m"),)),))
    channel = link(())
    for nominal, noise in (((1.0, 2.0), (0.0,)), ((1.0,), (np.nan,))):
        with pytest.raises(ConfigError, match="vectors"):
            channel.sample(0.0, nominal, noise)
    channel.sample(0.0, (1.0,), (0.0,))
    for time in (0.0, -1.0, np.inf):
        with pytest.raises(ConfigError, match="times"):
            channel.sample(time, (1.0,), (0.0,))
    with np.errstate(over="ignore"), pytest.raises(ConfigError, match="overflowed"):
        channel.sample(1.0, (1e308,), (1e308,))
