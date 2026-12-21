"""Optional sensor physical limits, fault isolation, replay and inference firewall."""

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from pydantic import ValidationError
import pytest
from shapely.geometry import box
from shapely.strtree import STRtree

from thesisim.cli import main
from thesisim.core.config import save_project
from thesisim.core.errors import ConfigError
from thesisim.core.measurements import ScalarObservation, VioObservation
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.rng import RandomStreams
from thesisim.sensors.clock import AcquisitionAttempt
from thesisim.sensors.faults import FaultRule
from thesisim.sensors.generate import write_inertial
from thesisim.sensors.optional import OptionalSensors
from thesisim.sensors.optional_config import OptionalSensorsConfig, default_optional_sensors
from thesisim.sensors.pdr import default_pdr
from thesisim.sensors.project import InertialProject, load_inertial_project
from thesisim.sensors.steps import default_steps
from thesisim.world.composition import compose_world


def q(value, unit):
    return PhysicalParameter(
        value=value,
        unit=unit,
        provenance=Provenance(kind="declared_assumption", note="Test fixture, not calibration"),
    )


def config(*enabled):
    raw = default_optional_sensors().model_dump()
    for kind in enabled:
        raw[kind]["clock"]["enabled"] = True
    return OptionalSensorsConfig(**raw)


@pytest.fixture(scope="module")
def world():
    return compose_world(load_inertial_project().world)


def runtime(world, c=None, rules=()):
    return OptionalSensors(
        world, c or config("barometer", "vio", "uwb", "context"), rules, RandomStreams(72)
    )


def event(kind, i, dropped=False):
    return AcquisitionAttempt(kind, i, i * 0.1, i * 0.1 - 0.01, i * 0.1 + 0.02, dropped)


def sample(s, kind, i, pos=(0.0, 0.0, 1.0), dropped=False, zones=frozenset(), indoor=True):
    return s.sample(event(kind, i, dropped), pos, 0.0, indoor, zones)


def test_all_off_and_provenance():
    c = default_optional_sensors()
    assert all(not getattr(c, k).clock.enabled for k in ("barometer", "vio", "uwb", "context"))

    def walk(v):
        if isinstance(v, dict):
            if "value" in v:
                assert v["unit"] and v["provenance"]["kind"] == "declared_assumption"
                assert v["provenance"]["verified"] is False
            for child in v.values():
                walk(child)
        elif isinstance(v, list):
            for child in v:
                walk(child)

    walk(c.model_dump(mode="json"))
    assert c.channels("unknown") == ()


@pytest.mark.parametrize(
    "path,value",
    [
        ("barometer.clock.id", "wrong"),
        ("vio.clock.id", "wrong"),
        ("uwb.clock.id", "wrong"),
        ("context.clock.id", "wrong"),
        ("barometer.reference_height.unit", "s"),
        ("barometer.reference_pressure.value", 0),
        ("barometer.scale_height.value", 0),
        ("barometer.channel.minimum.value", 0),
        ("barometer.channel.sigma.value", -1),
        ("barometer.channel.quantum.value", -1),
        ("barometer.channel.maximum.unit", "m"),
        ("barometer.channel.maximum.value", 1),
        ("barometer.channel.quantum.value", 1e6),
        ("barometer.channel.quantum.value", 1e-320),
        ("vio.initial_scale.value", 0),
        ("vio.heading_drift.unit", "m"),
        ("uwb.maximum_range.value", 0),
        ("uwb.nlos_bias.value", -1),
        ("uwb.channel.minimum.value", -1),
        ("uwb.anchors.0.position.0.unit", "s"),
        ("context.channels.0.id", "unknown"),
        ("context.channels.1.id", "ambient_light"),
        ("context.channels.0.indoor.value", -1),
        ("context.channels.1.channel.quantum.value", 0.5),
        ("context.channels.1.channel.minimum.value", 0.1),
    ],
)
def test_configuration_rejects_bad_units_ranges_and_identities(path, value):
    raw = default_optional_sensors().model_dump(mode="json")
    target = raw
    parts = path.split(".")
    for part in parts[:-1]:
        target = target[int(part)] if isinstance(target, list) else target[part]
    target[parts[-1]] = value
    with pytest.raises(ValidationError):
        OptionalSensorsConfig.model_validate_json(json.dumps(raw))


def test_budget_unknown_zones_and_overflow(world):
    c = config("uwb")
    raw = c.model_dump()
    raw["uwb"]["anchors"] = (*c.uwb.anchors, c.uwb.anchors[0])
    with pytest.raises(ValidationError, match="unique"):
        OptionalSensorsConfig(**raw)
    raw = c.model_dump()
    raw["vio"]["low_texture_zones"] = ("missing",)
    with pytest.raises(ConfigError, match="low-texture"):
        runtime(world, OptionalSensorsConfig(**raw))
    for height in (-1e308, 1e308):
        raw = c.model_dump()
        raw["barometer"]["floor_up"] = q(height, "m")
        with pytest.raises(ConfigError, match="Barometer"):
            runtime(world, OptionalSensorsConfig(**raw))
    s = runtime(world, c)
    s.validate_budget(1, 22)
    with pytest.raises(ConfigError, match="expanded"):
        s.validate_budget(1, 21)


@pytest.mark.parametrize("kind", ["barometer", "vio", "uwb", "context"])
def test_drop_and_unrelated_sensor_independence(world, kind):
    full, partial = runtime(world), runtime(world, config(kind))
    for i in range(20):
        a, _ = sample(full, kind, i, pos=(i * 0.1, 0.0, 1.0))
        b, _ = sample(partial, kind, i, pos=(i * 0.1, 0.0, 1.0), dropped=i in (2, 7, 8))
        if i in (2, 7, 8):
            assert b == []
        else:
            assert a == b


def test_order_anchor_addition_and_context_order(world):
    c = config("uwb", "context")
    raw = c.model_dump()
    raw["uwb"]["anchors"] = tuple(reversed(c.uwb.anchors))
    raw["context"]["channels"] = tuple(reversed(c.context.channels))
    a, b = runtime(world, c), runtime(world, OptionalSensorsConfig(**raw))
    for k in ("uwb", "context"):
        assert sample(a, k, 0) == sample(b, k, 0)
    raw["uwb"]["anchors"] = (c.uwb.anchors[0],)
    s = runtime(world, OptionalSensorsConfig(**raw))
    assert sample(s, "uwb", 0)[0] == sample(runtime(world, c), "uwb", 0)[0][:1]


def test_barometer_equation_hvac_and_white_statistics(world):
    raw = config("barometer").model_dump()
    b = raw["barometer"]
    b["weather_drift"], b["weather_diffusion"] = q(0, "Pa/s"), q(0, "Pa/sqrt(s)")
    b["channel"]["quantum"] = q(0, "Pa")
    s = runtime(world, OptionalSensorsConfig(**raw))
    expected = b["reference_pressure"]["value"] * math.exp(
        -world.config.geodesy.anchor.height.value / b["scale_height"]["value"]
    )
    residuals = []
    for i in range(2000):
        obs, audit = sample(s, "barometer", i, indoor=i % 2 == 0)
        assert audit[0]["ideal"] == pytest.approx((expected,))
        bias = b["indoor_offset"]["value"] if i % 2 == 0 else 0
        assert audit[0]["hidden_error"] == (bias,)
        residuals.append(obs[0].value[0] - expected - bias)
    assert abs(np.mean(residuals)) < 0.08
    assert 0.9 < np.std(residuals) < 1.1


def test_vio_drift_tracking_recovery_and_relative_clock(world):
    c = config("vio")
    raw = c.model_dump()
    raw["vio"]["translation"]["sigma"] = q(0, "m")
    raw["vio"]["heading"]["sigma"] = q(0, "rad")
    raw["vio"]["translation"]["quantum"] = q(0, "m")
    raw["vio"]["heading"]["quantum"] = q(0, "rad")
    s = runtime(world, OptionalSensorsConfig(**raw))
    s.low_texture = {"dark"}
    assert sample(s, "vio", 0)[0] == []
    obs, rows = sample(s, "vio", 1, pos=(1.0, 0.0, 1.0))
    scale = 1.01 * math.exp(0.0005)
    assert obs[0].value == pytest.approx((scale * math.cos(0.011), scale * math.sin(0.011), 0.001))
    assert obs[0].relative_pose.start_timestamp_s == -0.01
    assert all(r["reported"] for r in rows)
    assert sample(s, "vio", 2, pos=(2.0, 0.0, 1.0), zones=frozenset({"dark"}))[0] == []
    assert sample(s, "vio", 3, pos=(3.0, 0.0, 1.0))[0] == []
    obs, _ = sample(s, "vio", 4, pos=(4.0, 0.0, 1.0))
    assert obs[0].relative_pose.start_index == 3
    assert math.hypot(*obs[0].value[:2]) == pytest.approx(1.01 * math.exp(0.002))
    raw["vio"]["log_scale_drift"] = q(1e308, "1/m")
    s = runtime(world, OptionalSensorsConfig(**raw))
    sample(s, "vio", 0)
    with pytest.raises(ConfigError, match="drift"):
        sample(s, "vio", 1, pos=(2.0, 0.0, 1.0))


def test_uwb_nlos_tangencies_positive_bias_and_range_loss(world):
    s = runtime(world)
    s.obstacles = STRtree([box(1, -1, 2, 1)])
    assert s.nlos((0.0, 0.0, 1.0), (3.0, 0.0, 2.0))
    assert not s.nlos((0.0, 1.0, 1.0), (3.0, 1.0, 2.0))
    assert s.nlos((1.5, 0.0, 1.0), (1.5, 0.0, 2.0))
    assert not s.nlos((0.0, 0.0, 1.0), (0.0, 0.0, 2.0))
    s.anchor_positions = {"anchor_a": (3.0, 0.0, 2.0), "anchor_b": (100.0, 0.0, 2.0)}
    obs, rows = sample(s, "uwb", 0)
    assert len(obs) == 1 and obs[0].channel_id == "anchor_a"
    assert rows[0]["ideal"] == pytest.approx((math.sqrt(10),))
    assert rows[0]["nlos"] and rows[0]["hidden_error"][0] >= 0.5
    assert rows[1]["available"] is False and not rows[1]["reported"]


def test_context_no_hidden_labels_and_typed_firewall(world):
    obs, rows = sample(runtime(world), "context", 0)
    assert len(obs) == len(rows) == 4
    for o in obs:
        for field in ("indoor", "position", "hidden_error", "nlos", "active_fault_ids"):
            with pytest.raises(ValidationError):
                ScalarObservation(**(o.model_dump() | {field: True}))
        with pytest.raises(ValidationError):
            ScalarObservation(**(o.model_dump() | {"unit": "s"}))
    satellite = next(o for o in obs if o.unit == "count")
    for value in (-1.0, 0.5):
        with pytest.raises(ValidationError):
            ScalarObservation(**(satellite.model_dump() | {"value": (value,)}))
    for changes in ({"channel_id": "unknown"}, {"value": (1.0, 2.0)}):
        with pytest.raises(ValidationError):
            ScalarObservation(**(satellite.model_dump() | changes))
    vio = runtime(world)
    sample(vio, "vio", 0)
    v = sample(vio, "vio", 1)[0][0]
    with pytest.raises(ValidationError):
        VioObservation(**(v.model_dump() | {"index": 3}))


@pytest.mark.parametrize(
    "mode", ["hard", "degrade", "intermittent", "stuck", "bias_jump", "outlier_burst"]
)
def test_fault_modes_before_adc_and_channel_isolation(world, mode):
    kwargs = dict(
        id="fault",
        sensor_id="context",
        channel_id="ambient_light",
        mode=mode,
        start=q(0.1, "s"),
        end=q(0.3, "s"),
    )
    if mode in ("degrade", "intermittent"):
        kwargs["parameter"] = q(3 if mode == "degrade" else 1, "1")
    if mode in ("bias_jump", "outlier_burst"):
        kwargs["vector"] = (q(1e8, "lux"),)
    s, clean = runtime(world, rules=(FaultRule(**kwargs),)), runtime(world)
    first = None
    for i in range(5):
        obs, rows = sample(s, "context", i)
        baseline, _ = sample(clean, "context", i)
        assert obs[1:] == baseline[1:] if len(obs) == 4 else obs == baseline[1:]
        if i == 0:
            first = obs[0].value
        if i in (1, 2):
            assert rows[0]["active_fault_ids"] == ("fault",)
            if mode in ("hard", "intermittent"):
                assert len(obs) == 3
            if mode == "stuck":
                assert obs[0].value == first
            if mode == "bias_jump":
                assert obs[0].clipped == (True,) and obs[0].value == (120000.0,)
            if mode == "degrade":
                assert rows[0]["noise_sigma_scale"] == 3
        elif i > 2:
            assert obs == baseline


def test_invalid_attempts_fault_targets_and_vio_channel_loss(world):
    s = runtime(world)
    for e in (
        event("bad", 0),
        event("barometer", 1),
        replace(event("barometer", 0), acquisition_time_s=float("nan")),
    ):
        with pytest.raises(ConfigError):
            s.sample(e, (0.0, 0.0, 1.0), 0.0, True)
    with pytest.raises(ConfigError):
        s.sample(event("barometer", 0), (float("nan"), 0.0, 1.0), 0.0, True)
    sample(s, "barometer", 0)
    with pytest.raises(ConfigError):
        sample(s, "barometer", 0)
    f = FaultRule(
        id="lost",
        sensor_id="vio",
        channel_id="heading",
        mode="hard",
        start=q(0, "s"),
        end=q(1, "s"),
    )
    s = runtime(world, rules=(f,))
    sample(s, "vio", 0)
    obs, rows = sample(s, "vio", 1)
    assert not obs and all(not r["reported"] for r in rows)
    f = FaultRule(
        id="bad",
        sensor_id="context",
        mode="bias_jump",
        vector=(q(1, "lux"),),
        start=q(0, "s"),
        end=q(1, "s"),
    )
    with pytest.raises(ConfigError, match="shape/unit"):
        runtime(world, rules=(f,))
    base = load_inertial_project()
    InertialProject(**(base.model_dump() | {"optional_sensors": config("vio"), "faults": (f,)}))
    with pytest.raises(ValidationError):
        InertialProject(**(base.model_dump() | {"faults": (f,)}))


@pytest.mark.parametrize("version", [4, 5])
def test_legacy_schema_bytes_captured_before_optional_integration(version, tmp_path):
    expected = json.loads(
        (Path(__file__).parent / "golden/sensor_schema_4_5_hashes.json").read_text()
    )[str(version)]
    p = load_inertial_project()
    extra = {
        "steps": default_steps(),
        "acquisition_duration": p.acquisition_duration.model_copy(update={"value": 0.1}),
    }
    if version == 5:
        extra["pdr"] = default_pdr()
    p = InertialProject(**(p.model_dump() | extra))
    assert p.computation_hash() == expected["config_hash"]
    out = write_inertial(p, output_root=tmp_path)
    assert {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob("*.parquet")
    } == expected["parquet"]


def test_bundle_schema_separation_replay_and_cli_opt_in(tmp_path, capsys):
    base = load_inertial_project()
    p = InertialProject(**(base.model_dump() | {"acquisition_duration": q(0.3, "s")}))
    path = tmp_path / "project.yaml"
    save_project(p, path)
    assert (
        main(
            [
                "sensors",
                "generate",
                str(path),
                "--barometer",
                "--vio",
                "--uwb",
                "--context",
                "--output-root",
                str(tmp_path),
                "--run-id",
                "optional",
            ]
        )
        == 0
    )
    assert "SYNTHETIC" in capsys.readouterr().out
    a = tmp_path / "optional"
    p = InertialProject(
        **(p.model_dump() | {"optional_sensors": config("barometer", "vio", "uwb", "context")})
    )
    b = write_inertial(p, output_root=tmp_path)
    for f in a.glob("*.parquet"):
        assert f.read_bytes() == (b / f.name).read_bytes()
    table = pq.read_table(a / "sensor_log.parquet")
    assert table.schema.metadata[b"thesisim.schema_version"] == b"6"
    rows = table.to_pylist()
    keys = [(r["report_time_s"], r["sensor"], r["index"]) for r in rows]
    assert keys == sorted(keys)
    summary = json.loads((a / "summary.json").read_text())
    assert len(rows) == summary["observations"]
    assert not {"indoor", "ideal", "hidden_error", "nlos", "zone_ids"} & set(table.column_names)
    assert (
        b"forbidden for ordinary inference"
        in pq.read_schema(a / "optional_audit.parquet").metadata[b"thesisim.product"]
    )
    off = InertialProject(**(p.model_dump() | {"optional_sensors": default_optional_sensors()}))
    o = write_inertial(off, output_root=tmp_path)
    assert pq.read_schema(o / "sensor_log.parquet").metadata[b"thesisim.schema_version"] == b"1"
    assert not (o / "optional_audit.parquet").exists()
    with pytest.raises(ConfigError, match="expanded"):
        write_inertial(p, output_root=tmp_path, max_attempts=2)
