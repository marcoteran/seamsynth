"""Causal candidate transport, independent losses, ADC and delivered-step integration."""

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
from pydantic import ValidationError
import pytest

from thesisim.core.errors import ConfigError
from thesisim.core.measurements import OdometryQuality, PdrObservation, StepObservation, StepQuality
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.rng import RandomStreams
from thesisim.sensors.derived import DerivedOutput, DerivedOutputConfig, default_derived_output
from thesisim.sensors.faults import FaultRule
from thesisim.sensors.generate import write_inertial
from thesisim.sensors.pdr import PdrConfig, default_pdr
from thesisim.sensors.project import InertialProject, load_inertial_project
from thesisim.sensors.steps import StepDetectorConfig, default_steps


def q(value, unit):
    return PhysicalParameter(
        value=value,
        unit=unit,
        provenance=Provenance(
            kind="declared_assumption", note="Derived transport analytical fixture"
        ),
    )


def config(kind="step_detector", clock=None, instrument=None):
    raw = default_derived_output(kind).model_dump()
    raw["clock"].update(clock or {})
    raw["instrument"].update(instrument or {})
    return DerivedOutputConfig(**raw)


def candidate(i, t=None, kind="step_detector", value=2.0):
    t = float(i + 1) if t is None else t
    common = dict(index=i, timestamp_s=t - 0.01, report_time_s=t)
    if kind == "step_detector":
        return StepObservation(**common, step=StepQuality(count=i + 1, prominence_mps2=value))
    return PdrObservation(
        **common,
        value=(value, 0.0),
        odometry=OdometryQuality(heading_rad=0.0, step_length_m=value, step_count=i + 1),
    )


def engine(c=None, rules=()):
    return DerivedOutput(c or config(), rules, RandomStreams(31))


def fault(mode, **kw):
    return FaultRule(
        id="transport",
        sensor_id="step_detector",
        mode=mode,
        start=q(1.0, "s"),
        end=q(3.0, "s"),
        **kw,
    )


@pytest.mark.parametrize(
    "kind,changes",
    [
        ("step_detector", {"clock": {"id": "invalid"}}),
        ("step_detector", {"instrument": {"minimum": q(0.0, "m/s2")}}),
        ("pdr", {"instrument": {"minimum": q(0.0, "m")}}),
        ("pdr", {"instrument": {"maximum": q(1.7e308, "m")}}),
    ],
)
def test_invalid_output(kind, changes):
    with pytest.raises(ValidationError):
        config(kind, **changes)


def test_wrong_units_and_owner():
    raw = config().model_dump()
    raw["instrument"] = config("pdr").instrument
    with pytest.raises(ValidationError, match="requires m/s2"):
        DerivedOutputConfig(**raw)
    for cls, base, wrong in (
        (StepDetectorConfig, default_steps(), "pdr"),
        (PdrConfig, default_pdr(), "step_detector"),
    ):
        with pytest.raises(ValidationError):
            cls(**(base.model_dump() | {"output": config(wrong)}))
        assert "output" not in base.model_dump()


def test_identity_order_and_finite_clock_guards():
    e = engine()
    o = candidate(0)
    result, audit = e.sample(o)
    assert result == o and e.emitted == 1 and audit["reported"]
    for bad in (o, candidate(2), candidate(1, 0.5), candidate(1, kind="pdr")):
        with pytest.raises(ConfigError, match="consecutive"):
            e.sample(bad)
    with pytest.raises(ConfigError, match="overflowed"):
        engine(config(clock={"latency": q(1.7e308, "s")})).sample(candidate(0, 1.7e308))


def test_offset_rate_disabled_and_extra_delivery_latency():
    e = engine(
        config(
            clock={
                "rate": q(1.0, "Hz"),
                "offset": q(2.0, "s"),
                "latency": q(0.4, "s"),
                "timestamp_jitter": q(0.02, "s"),
            }
        )
    )
    results = [e.sample(candidate(i, t)) for i, t in enumerate((1.0, 2.0, 2.5, 3.0))]
    assert [a["status"] for _, a in results] == [
        "before_offset",
        "reported",
        "rate_limited",
        "reported",
    ]
    for i in (1, 3):
        out = results[i][0]
        assert out.report_time_s == (2.0 if i == 1 else 3.0) + 0.4
        assert abs(out.timestamp_s - candidate(i, 2.0 if i == 1 else 3.0).timestamp_s) <= 0.02
        assert out.step.count == i + 1
    assert engine(config(clock={"enabled": False})).sample(candidate(0))[1]["status"] == "disabled"


def test_dropped_rate_slots_and_white_draws_advance():
    lost = engine(config(clock={"rate": q(1.0, "Hz"), "dropout_probability": q(1.0, "1")}))
    assert lost.sample(candidate(0, 1.0))[1]["status"] == "clock_dropout"
    assert lost.sample(candidate(1, 1.5))[1]["status"] == "rate_limited"
    c = config(instrument={"sigma": q(0.1, "m/s2")})
    clean = engine(c)
    partial = engine(
        config(clock={"dropout_probability": q(0.5, "1")}, instrument={"sigma": q(0.1, "m/s2")})
    )
    survivors = 0
    for i in range(100):
        a, _ = clean.sample(candidate(i))
        b, _ = partial.sample(candidate(i))
        if b is not None:
            assert a == b
            survivors += 1
    assert 20 < survivors < 80


def test_noise_statistics_and_degrade_only_scales_noise():
    c = config(instrument={"sigma": q(0.1, "m/s2")})
    a = engine(c)
    rule = FaultRule(
        id="scale",
        sensor_id="step_detector",
        mode="degrade",
        start=q(0.0, "s"),
        end=q(3000.0, "s"),
        parameter=q(3.0, "1"),
    )
    b = engine(c, (rule,))
    residuals = []
    for i in range(2000):
        x, _ = a.sample(candidate(i))
        y, audit = b.sample(candidate(i))
        residuals.append(x.step.prominence_mps2 - 2.0)
        assert y.step.prominence_mps2 - 2.0 == pytest.approx(3 * residuals[-1])
        assert audit["noise_sigma_scale"] == 3.0
    assert abs(np.mean(residuals)) < 0.01
    assert np.std(residuals) == pytest.approx(0.1, rel=0.08)


@pytest.mark.parametrize(
    "mode,kwargs",
    [
        ("hard", {}),
        ("intermittent", {"parameter": q(1.0, "1")}),
        ("bias_jump", {"vector": (q(1000.0, "m/s2"),)}),
        ("outlier_burst", {"vector": (q(1000.0, "m/s2"),)}),
        ("stuck", {}),
    ],
)
def test_faults_zones_half_open_windows_and_adc(mode, kwargs):
    e = engine(
        config(instrument={"quantum": q(0.5, "m/s2")}), (fault(mode, zones=("door",), **kwargs),)
    )
    a, _ = e.sample(candidate(0, 0.5))
    b, audit = e.sample(candidate(1, 1.0, value=3.1), frozenset({"door"}))
    c, after = e.sample(candidate(2, 3.0, value=4.1), frozenset({"door"}))
    assert audit["active_fault_ids"] == ("transport",)
    assert after["active_fault_ids"] == () and c.step.prominence_mps2 == 4.0
    if mode in ("hard", "intermittent"):
        assert b is None and audit["status"] == "fault_dropout"
    elif mode == "stuck":
        assert b.step.prominence_mps2 == a.step.prominence_mps2
    else:
        assert audit["clipped"] == [True]
        assert 0 < b.step.prominence_mps2 <= 100
    assert c.step.count == 3


def test_pdr_modified_metadata_zero_suppression_and_unmodified_identity():
    original = candidate(0, kind="pdr", value=0.6)
    assert engine(config("pdr")).sample(original)[0] == original
    rule = FaultRule(
        id="bias",
        sensor_id="pdr",
        channel_id="displacement",
        mode="bias_jump",
        start=q(0.0, "s"),
        end=q(10.0, "s"),
        vector=(q(0.2, "m"), q(0.6, "m")),
    )
    out, _ = engine(config("pdr"), (rule,)).sample(original)
    assert out.value == pytest.approx((0.8, 0.6))
    assert out.odometry.step_length_m == pytest.approx(1.0)
    assert out.odometry.heading_rad == pytest.approx(math.atan2(0.6, 0.8))
    assert out.odometry.step_count == 1
    zero = engine(config("pdr", instrument={"quantum": q(2.0, "m")}))
    out, audit = zero.sample(original)
    assert out is None and audit["status"] == "zero_displacement" and zero.emitted == 0


def test_schema7_before_transport_golden(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "golden_level", Path("04_codebase/examples/thesisim/constant_level.py").resolve()
    )
    example = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = example
    spec.loader.exec_module(example)
    expected = json.loads(
        (Path(__file__).parent / "golden/sensor_schema_7_hashes.json").read_text()
    )["7"]
    base = load_inertial_project()
    project = InertialProject(
        **(
            base.model_dump()
            | {
                "plugin_sensors": (example.selection(),),
                "acquisition_duration": base.acquisition_duration.model_copy(update={"value": 0.3}),
            }
        )
    )
    assert project.computation_hash() == expected["config_hash"]
    out = write_inertial(project, output_root=tmp_path, registry=example.registry())
    assert {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob("*.parquet")
    } == expected["parquet"]


def test_delivered_steps_feed_pdr_and_audit_only(tmp_path):
    base = load_inertial_project()
    steps = StepDetectorConfig(
        **(
            default_steps().model_dump()
            | {
                "output": config(
                    clock={"latency": q(0.13, "s"), "dropout_probability": q(0.4, "1")}
                )
            }
        )
    )
    pdr = PdrConfig(
        **(default_pdr().model_dump() | {"output": config("pdr", clock={"latency": q(0.2, "s")})})
    )
    project = InertialProject(
        **(base.model_dump() | {"steps": steps, "pdr": pdr, "acquisition_duration": q(20.0, "s")})
    )
    a = write_inertial(project, output_root=tmp_path)
    b = write_inertial(project, output_root=tmp_path)
    for f in a.glob("*.parquet"):
        assert f.read_bytes() == (b / f.name).read_bytes()
    rows = pq.read_table(a / "sensor_log.parquet").to_pylist()
    keys = [(r["report_time_s"], r["sensor"], r["index"]) for r in rows]
    assert keys == sorted(keys)
    steps_out = [r for r in rows if r["sensor"] == "step_detector"]
    pdr_out = [r for r in rows if r["sensor"] == "pdr"]
    summary = json.loads((a / "summary.json").read_text())
    assert 0 < len(steps_out) < summary["detected_steps"]
    assert summary["step_output_reports"] == len(steps_out)
    assert summary["pdr_reports"] == len(pdr_out) > 0
    assert summary["observations"] == len(rows)
    assert len(pdr_out) <= len(steps_out)
    audit = pq.read_table(a / "derived_output_audit.parquet")
    assert b"forbidden for ordinary inference" in audit.schema.metadata[b"thesisim.product"]
    assert sum(r["reported"] for r in audit.to_pylist()) == len(steps_out) + len(pdr_out)
    assert "active_fault_ids" not in rows[0] and "ideal_value" not in rows[0]
