"""Wi-Fi dwell/throttle, BLE duty cycle, faults, replay and schema-3 radio logs."""

import json

import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from thesisim.cli import main
from thesisim.core.config import save_project
from thesisim.core.errors import ConfigError
from thesisim.core.measurements import RadioIdentity, RadioObservation
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.rng import RandomStreams
from thesisim.pedestrian.project import PedestrianProject, plan_pedestrian
from thesisim.sensors.faults import FaultRule
from thesisim.sensors.generate import write_inertial
from thesisim.sensors.project import InertialProject, load_inertial_project
from thesisim.sensors.radio import (
    RadioScanners,
    RadioSensorConfig,
    channel_frequency_mhz,
    default_radio_sensors,
)
from thesisim.world.composition import compose_world


def q(x, u):
    return PhysicalParameter(
        value=float(x),
        unit=u,
        provenance=Provenance(kind="declared_assumption", note="radio scanner fixture"),
    )


@pytest.fixture(scope="module")
def setting():
    project = load_inertial_project()
    world = compose_world(project.world)
    plan = plan_pedestrian(
        world, PedestrianProject(**project.model_dump(include=set(PedestrianProject.model_fields)))
    )
    return world, plan


def radio(wifi=None, ble=None, **changes):
    base = default_radio_sensors()
    data = base.model_dump()
    if wifi:
        data["wifi"] = data["wifi"] | wifi
    if ble:
        data["ble"] = data["ble"] | ble
    return RadioSensorConfig(**(data | changes))


def scanners(setting, config=None, rules=(), seed=5):
    world, _ = setting
    return RadioScanners(world, config or radio(), rules, RandomStreams(seed))


def clock(**changes):
    return default_radio_sensors().wifi.clock.model_dump() | changes


def test_channel_frequencies_and_guards():
    assert channel_frequency_mhz("ble", 37) == 2402
    assert channel_frequency_mhz("ble", 39) == 2480
    assert channel_frequency_mhz("wifi", 1) == 2412
    assert channel_frequency_mhz("wifi", 13) == 2472
    assert channel_frequency_mhz("wifi", 14) == 2484
    assert channel_frequency_mhz("wifi", 36) == 5180
    for technology, channel in (("ble", 1), ("wifi", 15), ("wifi", 200)):
        with pytest.raises(ConfigError):
            channel_frequency_mhz(technology, channel)


@pytest.mark.parametrize(
    "wifi, ble",
    [
        (dict(channels=(1, 1)), None),
        (dict(channels=(15,)), None),
        (dict(channel_dwell=q(0.2, "s")), None),  # 13 x 0.2 s exceeds the 2 s period.
        (dict(clock=clock(id="ble")), None),
        (None, dict(scan_window=q(5, "s"))),
        (None, dict(packet_loss_probability=q(1.5, "1"))),
        (None, dict(latency=q(1, "Hz"))),
    ],
)
def test_scanner_parameter_guards(wifi, ble):
    with pytest.raises(ValidationError):
        radio(wifi, ble)


def test_observation_identity_contract():
    wifi = RadioIdentity(
        technology="wifi",
        transmitter_id="ap",
        channel=1,
        frequency_mhz=2412,
        bssid="02:00:00:00:00:01",
        ssid="x",
    )
    observation = RadioObservation(
        sensor="wifi", index=0, timestamp_s=0.1, report_time_s=0.2, value=(-60.0,), radio=wifi
    )
    for changes in ({"sensor": "ble"}, {"position_enu_m": (0.0, 0.0, 0.0)}, {"unit": "dB"}):
        with pytest.raises(ValidationError):
            RadioObservation(**(observation.model_dump() | changes))
    with pytest.raises(ValidationError):
        RadioIdentity(**(wifi.model_dump() | {"uuid": "u"}))
    with pytest.raises(ValidationError):
        RadioIdentity(**(wifi.model_dump() | {"technology": "ble"}))


def test_wifi_scan_timing_identity_and_shared_report(setting):
    _, plan = setting
    s = scanners(setting)
    observations, audit = s.wifi(10.0, plan.at, 100_000)
    c = s.config.wifi
    assert observations and audit
    for o in observations:
        start = c.clock.offset.value + o.index / c.clock.rate.value
        dwell_start = start + c.channels.index(o.radio.channel) * c.channel_dwell.value
        end = start + len(c.channels) * c.channel_dwell.value
        assert o.report_time_s == pytest.approx(end + c.clock.latency.value)
        jitter = c.clock.timestamp_jitter.value
        assert dwell_start - jitter <= o.timestamp_s < dwell_start + c.channel_dwell.value + jitter
        assert o.radio.bssid and o.radio.ssid and o.radio.uuid is None
        assert o.radio.frequency_mhz == channel_frequency_mhz("wifi", o.radio.channel)
        assert o.value[0] == round(o.value[0])  # 1 dB receiver quantization.
    by_scan = {}
    for o in observations:
        by_scan.setdefault(o.index, set()).add(o.report_time_s)
    assert all(len(times) == 1 for times in by_scan.values())
    assert {r["scan_status"] for r in audit} == {"scanned"}
    assert sum(r["reported"] for r in audit) == len(observations)
    ids = [o.radio.transmitter_id for o in observations if o.index == 0]
    assert len(ids) == len(set(ids))


def test_wifi_unscanned_channel_and_android_throttle(setting):
    _, plan = setting
    unscanned = scanners(setting, radio(dict(channels=(6, 11))))
    assert unscanned.wifi(10.0, plan.at, 100_000) == ([], [])
    throttled = scanners(setting, radio(dict(throttle="android_throttle")))
    observations, audit = throttled.wifi(60.0, plan.at, 100_000)
    statuses = {r["scan_index"]: r["scan_status"] for r in audit}
    scanned = sorted(i for i, status in statuses.items() if status == "scanned")
    assert scanned == [0, 1, 2, 3]
    assert set(statuses.values()) == {"scanned", "throttled"}
    assert {o.index for o in observations} <= set(scanned)


def test_wifi_dropout_does_not_shift_surviving_values(setting):
    _, plan = setting
    base = scanners(setting).wifi(20.0, plan.at, 100_000)[0]
    lossy = scanners(setting, radio(dict(clock=clock(dropout_probability=q(0.5, "1"))))).wifi(
        20.0, plan.at, 100_000
    )[0]
    assert 0 < len(lossy) < len(base)
    reference = {(o.index, o.radio.transmitter_id): o.value for o in base}
    assert all(reference[o.index, o.radio.transmitter_id] == o.value for o in lossy)


def test_ble_duty_cycle_rate_cap_loss_and_order(setting):
    _, plan = setting
    config = radio(
        ble=dict(
            scan_window=q(0.5, "s"),
            scan_interval=q(1.0, "s"),
            packet_loss_probability=q(0, "1"),
            report_min_interval=q(0.3, "s"),
        )
    )
    s = scanners(setting, config)
    observations, audit = s.ble(9.0, plan.at, 1_000_000)
    assert observations and audit
    for row in audit:
        cycle, phase = divmod(row["acquisition_time_s"], 1.0)
        assert phase < 0.5 and row["channel"] == (37, 38, 39)[int(cycle) % 3]
    last = {}
    for row in sorted(audit, key=lambda r: r["acquisition_time_s"]):
        if row["reported"]:
            previous = last.get(row["transmitter_id"])
            assert previous is None or row["acquisition_time_s"] - previous >= 0.3 - 1e-12
            last[row["transmitter_id"]] = row["acquisition_time_s"]
    assert any(r["rate_limited"] for r in audit)
    assert [o.index for o in observations] == list(range(len(observations)))
    times = [o.report_time_s for o in observations]
    assert times == sorted(times)
    assert all(o.radio.uuid and o.radio.tx_power_dbm is not None for o in observations)
    silent = scanners(setting, radio(ble=dict(packet_loss_probability=q(1, "1"))))
    assert silent.ble(5.0, plan.at, 1_000_000)[0] == []
    disabled = scanners(setting, radio(ble=dict(enabled=False)))
    assert disabled.ble(5.0, plan.at, 1_000_000) == ([], [])
    with pytest.raises(ConfigError, match="max_attempts"):
        s.ble(9.0, plan.at, 10)


def test_ble_advertising_interval_must_exceed_event(setting):
    _, plan = setting
    s = scanners(setting, radio(ble=dict(advertising_delay_max=q(0.2, "s"))))
    with pytest.raises(ConfigError, match="interval"):
        s.ble(1.0, plan.at, 1_000_000)


def test_radio_faults_hard_bias_and_guards(setting):
    _, plan = setting
    s = scanners(setting)
    tx = next(t.id for t in s.transmitters if t.technology == "ble")
    ap = next(t.id for t in s.transmitters if t.technology == "wifi")
    hard = FaultRule(
        id="off", sensor_id="ble", channel_id=tx, mode="hard", start=q(0, "s"), end=q(99, "s")
    )
    observations = scanners(setting, rules=(hard,)).ble(5.0, plan.at, 1_000_000)[0]
    assert observations and all(o.radio.transmitter_id != tx for o in observations)
    shift = FaultRule(
        id="shift",
        sensor_id="wifi",
        channel_id=ap,
        mode="bias_jump",
        start=q(0, "s"),
        end=q(99, "s"),
        vector=(q(10, "dB"),),
    )
    base = {
        o.index: o.value[0]
        for o in s.wifi(10.0, plan.at, 100_000)[0]
        if o.radio.transmitter_id == ap
    }
    shifted = {
        o.index: o.value[0]
        for o in scanners(setting, rules=(shift,)).wifi(10.0, plan.at, 100_000)[0]
        if o.radio.transmitter_id == ap
    }
    assert base and base.keys() == shifted.keys()
    assert all(shifted[i] == min(-20.0, base[i] + 10) for i in base)
    bad = (
        FaultRule(id="d", sensor_id="ble", mode="degrade", zones=("canyon",), parameter=q(2, "1")),
        FaultRule(id="u", sensor_id="ble", channel_id="nope", mode="hard", zones=("canyon",)),
        FaultRule(
            id="v",
            sensor_id="wifi",
            mode="bias_jump",
            zones=("canyon",),
            vector=(q(1, "m"),),
        ),
    )
    for rule in bad:
        with pytest.raises(ConfigError):
            scanners(setting, rules=(rule,))


def test_project_rejects_radio_degrade_and_untargeted_radio_faults():
    base = load_inertial_project()
    degrade = FaultRule(
        id="d", sensor_id="wifi", mode="degrade", zones=("canyon",), parameter=q(2, "1")
    )
    with pytest.raises(ValidationError):
        InertialProject(
            **(base.model_dump() | {"radio": default_radio_sensors(), "faults": (degrade,)})
        )
    hard = FaultRule(id="h", sensor_id="wifi", mode="hard", zones=("canyon",))
    with pytest.raises(ValidationError):
        InertialProject(**(base.model_dump() | {"faults": (hard,)}))


@pytest.mark.parametrize("value,unit", [(-1.0, "dB"), (1.0, "dBm")])
def test_readout_noise_parameter_guards(value, unit):
    with pytest.raises(ValidationError):
        radio(receiver_white_sigma=q(value, unit))


@pytest.mark.parametrize("technology", ["wifi", "ble"])
def test_readout_noise_degrade_audit_and_dropout(setting, technology):
    from thesisim.sensors.radio import default_radio_readout_noise

    _, plan = setting
    sigma = default_radio_readout_noise()
    assert sigma.unit == "dB" and sigma.provenance.kind == "declared_assumption"
    c = radio(receiver_white_sigma=sigma)
    rule = FaultRule(
        id="readout",
        sensor_id=technology,
        mode="degrade",
        start=q(0.0, "s"),
        end=q(100.0, "s"),
        parameter=q(3.0, "1"),
    )
    for zero in (None, q(0.0, "dB")):
        with pytest.raises(ConfigError, match="separable"):
            scanners(setting, radio(receiver_white_sigma=zero), (rule,))
    # Remove ADC rounding only at the final readout to isolate its additive component.
    engines = [
        scanners(setting, cfg, rules) for cfg, rules in ((radio(), ()), (c, ()), (c, (rule,)))
    ]
    for s in engines:
        for link in s.links.values():
            link.quantize = lambda value: value
    outputs = [getattr(s, technology)(20.0, plan.at, 100_000) for s in engines]

    def key(o):
        return o.index, o.radio.transmitter_id, o.radio.channel

    mappings = [{key(o): o.value[0] for o in result[0]} for result in outputs]
    clean, noisy, degraded = mappings
    assert clean and clean.keys() == noisy.keys() == degraded.keys()
    for k in clean:
        assert degraded[k] - clean[k] == pytest.approx(3 * (noisy[k] - clean[k]), abs=1e-12)
    assert all("receiver_white_sigma_db" not in r for r in outputs[0][1])
    assert all(r["receiver_noise_sigma_scale"] == 3 for r in outputs[2][1])
    for old, new in zip(outputs[0][1], outputs[2][1], strict=True):
        assert old["mean_rss_dbm"] == new["mean_rss_dbm"]
        assert old["detected"] == new["detected"]
        assert old["detection_probability"] == new["detection_probability"]
    if technology == "wifi":
        lossy = radio(
            dict(clock=clock(dropout_probability=q(0.5, "1"))), receiver_white_sigma=sigma
        )
    else:
        # BLE indices enumerate delivered rows; compare physical packet receipt
        # identities instead, with no report cap that could change later eligibility.
        c = radio(
            ble=dict(packet_loss_probability=q(0, "1"), report_min_interval=q(0, "s")),
            receiver_white_sigma=sigma,
        )
        lossy = radio(
            ble=dict(packet_loss_probability=q(0.5, "1"), report_min_interval=q(0, "s")),
            receiver_white_sigma=sigma,
        )
    baseline = getattr(scanners(setting, c), technology)(20.0, plan.at, 100_000)[0]
    remaining = getattr(scanners(setting, lossy), technology)(20.0, plan.at, 100_000)[0]
    mapping = {(o.report_time_s, o.radio.transmitter_id, o.radio.channel): o for o in baseline}
    assert 0 < len(remaining) < len(baseline)
    for o in remaining:
        expected = mapping[o.report_time_s, o.radio.transmitter_id, o.radio.channel]
        assert o.model_dump(exclude={"index"}) == expected.model_dump(exclude={"index"})


def test_readout_audit_version_and_project_acceptance(tmp_path):
    from thesisim.sensors.generate import radio_audit_schema

    old, new = radio_audit_schema(), radio_audit_schema(True)
    assert old.metadata[b"thesisim.schema_version"] == b"1"
    assert new.metadata[b"thesisim.schema_version"] == b"2"
    assert new.names == old.names + ["receiver_white_sigma_db", "receiver_noise_sigma_scale"]
    base = load_inertial_project()
    rule = FaultRule(
        id="readout",
        sensor_id="wifi",
        mode="degrade",
        start=q(0.0, "s"),
        end=q(1.0, "s"),
        parameter=q(2.0, "1"),
    )
    project = InertialProject(
        **(
            base.model_dump()
            | {
                "radio": radio(receiver_white_sigma=q(0.5, "dB")),
                "faults": (rule,),
                "acquisition_duration": q(0.3, "s"),
            }
        )
    )
    out = write_inertial(project, output_root=tmp_path)
    table = pq.read_table(out / "radio_audit.parquet")
    assert table.schema == new
    assert table.num_rows > 0


def test_radio_bundle_schema3_replay_and_legacy_hash(tmp_path, capsys):
    base = load_inertial_project()
    assert (
        base.computation_hash()
        == "e5fb8688a6275c69cb0f30cf001c0b3b64db4beb062ad0e82fc624fa4e1c9bc7"
    )
    assert "radio" not in base.model_dump()
    project = InertialProject(**(base.model_dump() | dict(acquisition_duration=q(3, "s"))))
    path = tmp_path / "project.yaml"
    save_project(project, path)
    args = ["sensors", "generate", str(path), "--radio", "--output-root", str(tmp_path)]
    assert main([*args, "--run-id", "one"]) == 0
    capsys.readouterr()
    enabled = InertialProject(**(project.model_dump() | {"radio": default_radio_sensors()}))
    replay = write_inertial(enabled, output_root=tmp_path, run_id="two")
    first = tmp_path / "one"
    for name in ("sensor_log.parquet", "wifi.parquet", "ble.parquet", "radio_audit.parquet"):
        assert (first / name).read_bytes() == (replay / name).read_bytes()
    table = pq.read_table(first / "sensor_log.parquet")
    assert table.schema.metadata[b"thesisim.schema_version"] == b"3"
    assert not {"position_enu_m", "mean_rss_dbm", "los"} & set(table.schema.names)
    rows = table.to_pylist()
    radio_rows = [r for r in rows if r["sensor"] in ("wifi", "ble")]
    assert radio_rows and all(r["gnss"] is None and r["clipped"] is None for r in radio_rows)
    assert all(r["radio"] is None for r in rows if r["sensor"] not in ("wifi", "ble"))
    for row in radio_rows[:20]:
        payload = {k: v for k, v in row.items() if k not in ("clipped", "gnss")}
        RadioObservation.model_validate_json(json.dumps(payload))
    report = [r["report_time_s"] for r in rows]
    assert report == sorted(report)
    summary = json.loads((first / "summary.json").read_text("utf-8"))
    assert summary["radio_reports"]["ble"] == pq.read_table(first / "ble.parquet").num_rows
    assert summary["radio_reports"]["wifi"] == pq.read_table(first / "wifi.parquet").num_rows
    audit = pq.read_table(first / "radio_audit.parquet")
    assert {"mean_rss_dbm", "los", "detection_probability"} <= set(audit.schema.names)
    legacy = write_inertial(project, output_root=tmp_path, run_id="legacy")
    legacy_table = pq.read_table(legacy / "sensor_log.parquet")
    assert legacy_table.schema.metadata[b"thesisim.schema_version"] == b"1"
    assert not (legacy / "radio_audit.parquet").exists()
