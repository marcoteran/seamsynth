"""Native adapter byte compatibility and explicit custom-sensor extension contracts."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from pydantic import ValidationError
import pytest

from thesisim.core.config import ConfigModel, save_project
from thesisim.core.errors import ConfigError, PluginError
from thesisim.core.measurements import (
    PluginObservation,
    StepObservation,
    StepQuality,
    VectorObservation,
)
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.rng import RandomStreams
from thesisim.magnetic.field import MagneticField
from thesisim.pedestrian.project import PedestrianProject, plan_pedestrian
from thesisim.sensors.clock import AcquisitionAttempt
from thesisim.sensors.faults import FaultRule
from thesisim.sensors.generate import write_inertial
from thesisim.sensors.optional_config import default_optional_sensors, OptionalSensorsConfig
from thesisim.sensors.plugin_config import NATIVE_SENSORS, PluginSelection, PluginSensorConfig
from thesisim.sensors.plugins import (
    ClockedSensorPlugin,
    GnssPlugin,
    OptionalPlugin,
    PdrPlugin,
    SensorContext,
    SensorPlugin,
    StepPlugin,
    VectorPlugin,
    WifiPlugin,
    build_extension,
    build_sensor,
    extension_sources,
    sensor_registry,
)
from thesisim.sensors.project import InertialProject, load_inertial_project
from thesisim.world.composition import compose_world


def q(value, unit):
    return PhysicalParameter(
        value=value,
        unit=unit,
        provenance=Provenance(kind="declared_assumption", note="Plugin test fixture"),
    )


class LevelConfig(PluginSensorConfig):
    """Synthetic level fixture; no physical device calibration is claimed."""

    level: PhysicalParameter


class LevelPlugin(ClockedSensorPlugin):
    """Fixture plugin, intentionally in a local source file hashed by the bundle."""

    def ideal(self, event, state):
        return {"level": (self.config.level.value,)}


def configured(sensor="test_level", enabled=True):
    raw = default_optional_sensors().barometer.clock.model_dump()
    raw.update(id=sensor, enabled=enabled)
    raw["rate"] = q(10, "Hz")
    return LevelConfig(
        clock=raw,
        channels=(
            {
                "id": "level",
                "dimension": 1,
                "instrument": {
                    "sigma": q(0.2, "m"),
                    "quantum": q(0.001, "m"),
                    "minimum": q(-10, "m"),
                    "maximum": q(10, "m"),
                },
            },
        ),
        level=q(2, "m"),
    )


def registered():
    r = sensor_registry()
    r.register(
        "test_level",
        config_model=LevelConfig,
        inputs=("synthesis_state",),
        outputs=("level",),
        documentation="reference/sensor_plugins.md",
    )(LevelPlugin)
    return r


def selection(c=None, name="test_level"):
    c = c or configured()
    return PluginSelection(plugin=name, sensor_id=c.clock.id, config=c.model_dump(mode="json"))


@pytest.fixture(scope="module")
def fixture():
    p = load_inertial_project()
    world = compose_world(p.world)
    pedestrian = PedestrianProject(**p.model_dump(include=set(PedestrianProject.model_fields)))
    plan = plan_pedestrian(world, pedestrian)
    magnetic = MagneticField(world, p.magnetic, RandomStreams(p.survey_seed))
    return p, world, plan.at(0), magnetic


def context(fixture, rules=()):
    p, world, state, magnetic = fixture
    return SensorContext(world, rules, RandomStreams(123), magnetic, p.gravity)


def event(i=0, dropped=False):
    return AcquisitionAttempt("test_level", i, i * 0.1, i * 0.1 - 0.005, i * 0.1 + 0.02, dropped)


def test_instance_owned_complete_registry_and_base_entrypoints(fixture):
    a, b = sensor_registry(), registered()
    assert set(a.names()) == NATIVE_SENSORS
    assert "test_level" not in a.names() and "test_level" in b.names()
    for name in a.names():
        spec = a.get(name)
        assert (
            spec.inputs and spec.outputs == (name,) and spec.documentation.startswith("reference/")
        )
        assert issubclass(spec.implementation, SensorPlugin)
    base = SensorPlugin(ConfigModel(), context(fixture))
    assert base.clocks == () and not base.observe(None).observations
    assert not base.prepare(1, lambda t: fixture[2], 10).observations
    with pytest.raises(PluginError):
        base.capture(event(), fixture[2])
    for method in ("radio", "optional"):
        with pytest.raises(PluginError):
            getattr(context(fixture), method)()
    for cls in (
        VectorPlugin,
        GnssPlugin,
        StepPlugin,
        PdrPlugin,
        ClockedSensorPlugin,
        WifiPlugin,
        OptionalPlugin,
    ):
        with pytest.raises(PluginError):
            cls(ConfigModel(), context(fixture))


def test_custom_noise_drop_unavailable_and_fault_advancement(fixture):
    a = build_extension(registered(), selection(), context(fixture))
    b = build_extension(registered(), selection(), context(fixture))
    assert a.clocks == (configured().clock,)
    for i in range(20):
        x = a.capture(event(i), fixture[2])
        y = b.capture(event(i, i % 3 == 1), fixture[2])
        if i % 3 == 1:
            assert not y.observations
        else:
            assert x.observations == y.observations
        assert x.archive == "plugin" and x.audit[0]["ideal"] == (2.0,)
    missing = build_extension(registered(), selection(), context(fixture))
    original = missing.ideal
    missing.ideal = lambda e, s: {}
    row = missing.capture(event(), fixture[2])
    assert not row.observations and row.audit[0]["ideal"] is None
    missing.ideal = original
    baseline = build_extension(registered(), selection(), context(fixture))
    baseline.capture(event(), fixture[2])
    assert (
        missing.capture(event(1), fixture[2]).observations
        == baseline.capture(event(1), fixture[2]).observations
    )
    f = FaultRule(
        id="stop",
        sensor_id="test_level",
        channel_id="level",
        mode="hard",
        start=q(0, "s"),
        end=q(0.1, "s"),
    )
    lost = build_extension(registered(), selection(), context(fixture, (f,)))
    assert lost.capture(event(), fixture[2]).observations == ()
    clean = build_extension(registered(), selection(), context(fixture))
    clean.capture(event(), fixture[2])
    assert (
        lost.capture(event(1), fixture[2]).observations
        == clean.capture(event(1), fixture[2]).observations
    )


@pytest.mark.parametrize(
    "bad",
    [{"other": (1.0,)}, {"level": (1.0, 2.0)}, {"level": (float("nan"),)}, {"level": [1.0]}, []],
)
def test_malformed_ideal_rejected(fixture, bad):
    p = build_extension(registered(), selection(), context(fixture))
    p.ideal = lambda e, s: bad
    with pytest.raises(PluginError):
        p.capture(event(), fixture[2])


def test_clock_attempt_and_config_rejection(fixture):
    p = build_extension(registered(), selection(), context(fixture))
    for e in (
        event(1),
        replace(event(), sensor_id="other"),
        replace(event(), acquisition_time_s=float("nan")),
    ):
        with pytest.raises(ConfigError):
            p.capture(e, fixture[2])
    p.capture(event(), fixture[2])
    with pytest.raises(ConfigError):
        p.capture(event(), fixture[2])
    assert p.validate_budget(1, 11) == 11
    with pytest.raises(ConfigError):
        p.validate_budget(1, 10)
    with pytest.raises(ValidationError):
        configured("gnss")
    with pytest.raises(ValidationError):
        configured("sensor_log")
    with pytest.raises(ValidationError):
        PluginSelection(plugin="test_level", sensor_id="gnss", config={})
    c = configured()
    with pytest.raises(ValidationError):
        LevelConfig(**(c.model_dump() | {"channels": (c.channels[0], c.channels[0])}))
    off = build_extension(registered(), selection(configured(enabled=False)), context(fixture))
    with pytest.raises(ConfigError):
        off.capture(event(), fixture[2])
    with pytest.raises(PluginError):
        ClockedSensorPlugin(c, context(fixture)).capture(event(), fixture[2])


def test_registry_type_resolution_and_overridden_capture(fixture):
    ctx = context(fixture)
    with pytest.raises(PluginError):
        build_sensor(sensor_registry(), "accelerometer", ConfigModel(), ctx)
    with pytest.raises(PluginError, match="kind"):
        build_sensor(sensor_registry(), "accelerometer", fixture[0].instruments[1], ctx)
    with pytest.raises(PluginError):
        build_extension(registered(), selection(name="unknown"), ctx)
    with pytest.raises(PluginError):
        build_extension(
            registered(),
            PluginSelection(
                plugin="test_level", sensor_id="other", config=configured().model_dump(mode="json")
            ),
            ctx,
        )
    r = sensor_registry()
    r.register("wrong", config_model=ConfigModel, inputs=(), outputs=("x",), documentation="x")(
        SensorPlugin
    )
    with pytest.raises(PluginError):
        build_extension(r, PluginSelection(plugin="wrong", sensor_id="x", config={}), ctx)
    r.register("bad_impl", config_model=LevelConfig, inputs=(), outputs=("x",), documentation="x")(
        SensorPlugin
    )
    with pytest.raises(PluginError):
        build_extension(r, selection(name="bad_impl"), ctx)

    class Override(LevelPlugin):
        def capture(self, event, state):
            return super().capture(event, state)

    r.register("override", config_model=LevelConfig, inputs=(), outputs=("x",), documentation="x")(
        Override
    )
    with pytest.raises(PluginError, match="ideal"):
        build_extension(r, selection(name="override"), ctx)
    r.register("object", config_model=ConfigModel, inputs=(), outputs=("x",), documentation="x")(
        object
    )
    with pytest.raises(PluginError):
        build_sensor(r, "object", ConfigModel(), ctx)


def test_source_provenance_errors_and_measurement_firewall(fixture, monkeypatch, tmp_path):
    p = build_extension(registered(), selection(), context(fixture))
    assert Path(__file__).resolve() in extension_sources(p, Path.cwd())
    with pytest.raises(PluginError):
        extension_sources(p, tmp_path)

    def unavailable(cls):
        raise TypeError("not inspectable")

    monkeypatch.setattr("thesisim.sensors.plugins.inspect.getfile", unavailable)
    with pytest.raises(PluginError):
        extension_sources(p, Path.cwd())
    row = p.capture(event(), fixture[2]).observations[0].model_dump()
    for change in (
        {"truth": 0.0},
        {"zone_ids": []},
        {"clipped": (False, False)},
        {"value": (float("inf"),)},
    ):
        with pytest.raises(ValidationError):
            PluginObservation(**(row | change))


def test_optional_mismatch_and_observation_driven_no_truth(fixture):
    from thesisim.sensors.pdr import default_pdr
    from thesisim.sensors.steps import default_steps

    ctx = context(fixture)
    ctx.optional_config = default_optional_sensors()
    p = OptionalPlugin(ctx.optional_config, ctx)
    assert p.clocks == ()
    with pytest.raises(PluginError):
        p.capture(event(), fixture[2])
    step = StepPlugin(default_steps(), ctx)
    pdr = PdrPlugin(default_pdr(), ctx)
    unrelated = VectorObservation(
        sensor="magnetometer",
        index=0,
        timestamp_s=0.0,
        report_time_s=0.0,
        value=(1.0, 2.0, 3.0),
        unit="uT",
        clipped=(False, False, False),
    )
    assert not step.observe(unrelated).observations
    assert not pdr.observe(unrelated).observations


def test_derived_adapters_match_direct_measured_stream_algorithms(fixture):
    from thesisim.sensors.pdr import PdrOdometry, default_pdr
    from thesisim.sensors.steps import StepDetector, default_steps

    ctx = context(fixture)
    settings = default_steps()
    adapter, direct = StepPlugin(settings, ctx), StepDetector(settings)
    for i, magnitude in enumerate([9.8] * 5 + [12.0] * 3 + [9.8] * 10):
        obs = VectorObservation(
            sensor="accelerometer",
            index=i,
            timestamp_s=i * 0.01,
            report_time_s=i * 0.01,
            value=(0.0, 0.0, magnitude),
            unit="m/s2",
            clipped=(False, False, False),
        )
        expected = direct.sample(obs)
        assert adapter.observe(obs).observations == ((expected,) if expected else ())
    assert adapter.runtime.count > 0
    a, b = PdrPlugin(default_pdr(), ctx), PdrOdometry(default_pdr())
    inputs = [
        VectorObservation(
            sensor="accelerometer",
            index=0,
            timestamp_s=0.0,
            report_time_s=0.0,
            value=(0.0, 0.0, 9.8),
            unit="m/s2",
            clipped=(False, False, False),
        ),
        VectorObservation(
            sensor="gyroscope",
            index=0,
            timestamp_s=0.0,
            report_time_s=0.0,
            value=(0.0, 0.0, 0.1),
            unit="rad/s",
            clipped=(False, False, False),
        ),
        StepObservation(
            index=0,
            timestamp_s=0.01,
            report_time_s=0.01,
            step=StepQuality(count=1, prominence_mps2=0.1),
        ),
    ]
    for obs in inputs:
        expected = b.sample(obs)
        assert a.observe(obs).observations == ((expected,) if expected else ())
    assert a.runtime.count == 1
    assert "context" not in vars(a) and "context" not in vars(adapter)


def test_schema6_pre_refactor_digest(tmp_path):
    expected = json.loads(
        (Path(__file__).parent / "golden/sensor_schema_6_hashes.json").read_text()
    )["6"]
    p = load_inertial_project()
    raw = default_optional_sensors().model_dump()
    for k in ("barometer", "vio", "uwb", "context"):
        raw[k]["clock"]["enabled"] = True
    p = InertialProject(
        **(
            p.model_dump()
            | {
                "optional_sensors": OptionalSensorsConfig(**raw),
                "acquisition_duration": p.acquisition_duration.model_copy(update={"value": 0.3}),
            }
        )
    )
    assert p.computation_hash() == expected["config_hash"]
    out = write_inertial(p, output_root=tmp_path)
    assert {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob("*.parquet")
    } == expected["parquet"]


def test_extension_bundle_injection_replay_hashes_and_fault_validation(tmp_path):
    base = load_inertial_project()
    p = InertialProject(
        **(
            base.model_dump()
            | {"plugin_sensors": (selection(),), "acquisition_duration": q(0.3, "s")}
        )
    )
    saved = tmp_path / "plugin.yaml"
    save_project(p, saved)
    loaded = load_inertial_project(saved)
    assert loaded.computation_hash() == p.computation_hash()
    with pytest.raises(PluginError):
        write_inertial(p, output_root=tmp_path)
    a = write_inertial(p, output_root=tmp_path, registry=registered())
    b = write_inertial(loaded, output_root=tmp_path, registry=registered())
    for f in a.glob("*.parquet"):
        assert f.read_bytes() == (b / f.name).read_bytes()
    table = pq.read_table(a / "sensor_log.parquet")
    assert table.schema.metadata[b"thesisim.schema_version"] == b"7"
    source = json.loads((a / "source_hashes.json").read_text())
    assert (
        source[Path(__file__).resolve().relative_to(Path.cwd()).as_posix()]
        == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    )
    manifest = json.loads((a / "run_manifest.json").read_text())
    for f, h in manifest["artifact_hashes"].items():
        assert hashlib.sha256((a / f).read_bytes()).hexdigest() == h
    summary = json.loads((a / "summary.json").read_text())
    assert summary["observations"] == table.num_rows
    assert summary["plugin_reports"]["test_level"] == 4
    audit = pq.read_table(a / "plugin_audit.parquet")
    assert b"forbidden for ordinary inference" in audit.schema.metadata[b"thesisim.product"]
    f = FaultRule(
        id="bad",
        sensor_id="test_level",
        channel_id="unknown",
        mode="hard",
        start=q(0, "s"),
        end=q(1, "s"),
    )
    bad = InertialProject(**(p.model_dump() | {"faults": (f,)}))
    with pytest.raises(ConfigError, match="channel"):
        write_inertial(bad, output_root=tmp_path, registry=registered())
    with pytest.raises(ConfigError, match="expanded"):
        write_inertial(p, output_root=tmp_path, registry=registered(), max_attempts=1)
    with pytest.raises(ValidationError):
        InertialProject(**(p.model_dump() | {"plugin_sensors": (selection(), selection())}))
    off = InertialProject(
        **(p.model_dump() | {"plugin_sensors": (selection(configured(enabled=False)),)})
    )
    out = write_inertial(off, output_root=tmp_path, registry=registered())
    assert pq.read_schema(out / "sensor_log.parquet").metadata[b"thesisim.schema_version"] == b"1"
    assert not (out / "plugin_audit.parquet").exists()
