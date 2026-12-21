"""IPIN-style, CSV and NMEA-like exports: exact field layouts, round trips and isolation."""

import csv
import hashlib
import importlib.util
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import pyarrow.parquet as pq
from pydantic import ValidationError
import pytest

from thesisim.cli import main
from thesisim.core.errors import ConfigError, OutputExistsError
from thesisim.core.measurements import GnssObservation, GnssQuality
from thesisim.io.export import (
    CSV_BASE,
    IPIN_TAGS,
    ExportConfig,
    csv_tables,
    derived_mac,
    ipin_records,
    merge_records,
    nmea_checksum,
    nmea_sentences,
    number,
    write_exports,
)
from thesisim.sensors.generate import write_inertial

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[3]
# Total semicolon-separated fields per record, tag included (annex V2 pp. 5-6;
# MAGN follows the example, BLE4 the nine-field format; see ipin_format_review.md).
FIELDS = {
    "ACCE": 7,
    "GYRO": 7,
    "MAGN": 7,
    "PRES": 5,
    "LIGH": 5,
    "STEP": 4,
    "WIFI": 7,
    "BLE4": 9,
    "GNSS": 11,
    "POSI": 6,
}


def _replay_module():
    spec = importlib.util.spec_from_file_location(
        "thesisim_paired_replay", ROOT / "04_codebase/scripts/thesisim_paired_replay.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    """Eight seconds of the all-products f2 scenario, generated once for this module."""
    replay = _replay_module()
    project, registry = replay.scenario_project("f2_transport")
    root = tmp_path_factory.mktemp("export_bundle")
    return write_inertial(replay.with_duration(project, 8.0), output_root=root, registry=registry)


@pytest.fixture(scope="module")
def exported(bundle, tmp_path_factory):
    root = tmp_path_factory.mktemp("exports")
    return write_exports(bundle, ExportConfig(include_truth=True), output_root=root)


def _records(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    comments = [x for x in lines if x.startswith("%")]
    assert lines[: len(comments)] == comments  # Comments only at the top.
    return comments, [x.split(";") for x in lines[len(comments) :]]


def _valid_fix(index=0, t=12.5, lat=4.7112345, lon=-74.0723456):
    return GnssObservation(
        index=index,
        timestamp_s=t,
        report_time_s=t + 0.2,
        value=(10.0, 20.0, 0.5),
        gnss=GnssQuality(
            valid=True,
            fix_type="3d",
            latitude_deg=lat,
            longitude_deg=lon,
            altitude_m=2600.25,
            horizontal_sigma_m=3.5,
            satellites_in_view=12,
            satellites_in_use=9,
            mean_cn0_dbhz=38.0,
        ),
    ).model_dump(mode="json")


def test_number_is_exact_and_rejects_nonfinite():
    for value in (0.1, -1.80044, 1e-300, 2472.0, -91.0, 7.1499999999999995, 3):
        text = number(value)
        assert float(text) == value and ";" not in text
    assert number(2472.0) == "2472" and number(-0.5) == "-0.5"
    for bad in (math.nan, math.inf, True):
        with pytest.raises(ConfigError):
            number(bad)


def test_derived_mac_is_local_unicast_deterministic_and_distinct():
    macs = {derived_mac(f"B_ble_{i:03d}") for i in range(64)}
    assert len(macs) == 64 and derived_mac("x") == derived_mac("x")
    for mac in macs:
        first = int(mac[:2], 16)
        assert first & 0x02 and not first & 0x01 and mac == mac.upper()


@pytest.mark.parametrize(
    "changes",
    [
        {"formats": ()},
        {"formats": ("ipin", "ipin")},
        {"utc_epoch": "2026-09-17 12:00:00"},
        {"utc_epoch": "1970-01-01T00:00:00Z"},
        {"accuracy": {"ACCE": 3}},
        {"accuracy": {"ACCE": 9, "GYRO": 3, "MAGN": 3, "PRES": 0, "LIGH": 0}},
        {"ble_mac": {"a": "02:00:00:00:00:0g"}},
        {"ble_mac": {"a": "02:00:00:00:00:01", "b": "02:00:00:00:00:01"}},
        {"floor_id": 5},
    ],
)
def test_invalid_export_config(changes):
    with pytest.raises(ValidationError):
        ExportConfig(**changes)


def test_known_nmea_checksum_and_gga_fields():
    # Widely published GGA example; its checksum 47 is an independent cross-check.
    body = "GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,"
    assert nmea_checksum(body) == "47"
    config = ExportConfig(utc_epoch="2026-09-17T12:00:00Z")
    invalid_fix = GnssObservation(
        index=1,
        timestamp_s=13.0,
        report_time_s=13.2,
        value=None,
        gnss=GnssQuality(valid=False, fix_type="none", satellites_in_view=3, satellites_in_use=0),
    ).model_dump(mode="json")
    rows = [_valid_fix(t=12.5), invalid_fix]
    valid, invalid = nmea_sentences(rows, config)
    for sentence in (valid, invalid):
        body, checksum = sentence[1:].split("*")
        assert sentence[0] == "$" and checksum == nmea_checksum(body)
        assert len(body.split(",")) == 15
    fields = valid[1:].split("*")[0].split(",")
    assert fields[:2] == ["GNGGA", "120012.50"]
    lat = int(fields[2][:2]) + float(fields[2][2:]) / 60
    lon = int(fields[4][:3]) + float(fields[4][3:]) / 60
    assert fields[3] == "N" and fields[5] == "W"
    assert lat == pytest.approx(4.7112345, abs=1e-8) and lon == pytest.approx(74.0723456, abs=1e-8)
    assert fields[6:10] == ["1", "09", "", "2600.250"] and fields[11] == ""
    assert invalid[1:].split(",")[1:8] == ["120013.00", "", "", "", "", "0", "00"]
    south = nmea_sentences([_valid_fix(lat=-4.5, lon=74.25)], config)[0].split(",")
    assert south[2:6] == ["0430.000000", "S", "07415.000000", "E"]


def test_gnss_ipin_record_uses_declared_epoch_and_empty_unreported_fields():
    config = ExportConfig(utc_epoch="2026-09-17T12:00:00Z")
    (record,), counts = ipin_records([_valid_fix(t=12.5)], config)
    fields = record[1].split(";")
    assert len(fields) == FIELDS["GNSS"] and counts == {"GNSS": 1}
    epoch = datetime(2026, 9, 17, 12, tzinfo=timezone.utc).timestamp()
    assert fields[0] == "GNSS" and float(fields[1]) == 12.7
    assert [float(f) for f in fields[2:5]] == [4.7112345, -74.0723456, 2600.25]
    assert fields[5] == "" and fields[7] == "" and float(fields[6]) == 3.5
    assert int(fields[8]) == round(epoch * 1000) + 12500 and fields[9:] == ["12", "9"]
    invalid = GnssObservation(
        index=1,
        timestamp_s=1.0,
        report_time_s=1.0,
        value=None,
        gnss=GnssQuality(valid=False, fix_type="none", satellites_in_view=0, satellites_in_use=0),
    ).model_dump(mode="json")
    assert ipin_records([invalid], config) == ([], {"skipped:gnss": 1})


def test_merge_keeps_posi_first_on_ties_and_sensor_order():
    sensor = [(1.0, "B"), (1.0, "C"), (2.0, "D")]
    assert merge_records(sensor, [(1.0, "A"), (1.5, "X")]) == ["A", "B", "C", "X", "D"]


def test_ipin_layout_round_trip_and_truth_isolation(bundle, exported):
    rows = pq.read_table(bundle / "sensor_log.parquet").to_pylist()
    comments, records = _records(exported / "ipin_logfile.txt")
    assert any("SYNTHETIC" in c and "E0" in c for c in comments)
    assert any("S3-R1" in c for c in comments)
    tags = {r[0] for r in records}
    assert tags <= set(IPIN_TAGS) and "POSI" not in tags
    assert {"ACCE", "GYRO", "MAGN", "PRES", "LIGH", "WIFI", "BLE4"} <= tags
    for r in records:
        assert len(r) == FIELDS[r[0]], r
    times = [float(r[1]) for r in records]
    assert times == sorted(times)  # Application-receipt order.
    exported_rows = iter(
        row
        for row in rows
        if row["sensor"] in ("accelerometer", "gyroscope", "magnetometer", "wifi", "ble")
        or row["sensor"] == "step_detector"
        or (row["sensor"] == "barometer" and row["channel_id"] == "pressure")
        or (row["sensor"] == "context" and row["channel_id"] == "ambient_light")
        or (row["sensor"] == "gnss" and row["gnss"]["valid"])
    )
    config = ExportConfig()
    for r in records:
        row = next(exported_rows)
        assert float(r[1]) == row["report_time_s"]
        if r[0] in ("ACCE", "GYRO", "MAGN"):
            assert float(r[2]) == row["timestamp_s"]
            assert [float(v) for v in r[3:6]] == row["value"]
            assert int(r[6]) == config.accuracy[r[0]]
        elif r[0] == "PRES":
            assert float(r[3]) == row["value"][0] / 100.0
        elif r[0] == "LIGH":
            assert float(r[3]) == row["value"][0]
        elif r[0] == "STEP":
            assert float(r[2]) == row["timestamp_s"] and int(r[3]) == row["step"]["count"]
        elif r[0] == "WIFI":
            radio = row["radio"]
            assert r[3:5] == [radio["ssid"], radio["bssid"]]
            assert float(r[5]) == radio["frequency_mhz"] and float(r[6]) == row["value"][0]
        elif r[0] == "BLE4":
            radio = row["radio"]
            assert r[2] == "iBeacon" and r[3] == derived_mac(radio["transmitter_id"])
            assert float(r[4]) == row["value"][0] and float(r[5]) == radio["tx_power_dbm"]
            assert [int(r[6]), int(r[7]), r[8]] == [radio["major"], radio["minor"], radio["uuid"]]
    assert next(exported_rows, None) is None
    manifest = json.loads((exported / "export_manifest.json").read_text())
    counts = manifest["counts"]["ipin_logfile.txt"]
    assert sum(v for k, v in counts.items() if not k.startswith("skipped:")) == len(records)
    assert sum(counts.values()) == len(rows)
    assert {"skipped:pdr", "skipped:vio", "skipped:uwb", "skipped:tutorial_level"} <= set(counts)
    truth_comments, truth = _records(exported / "ipin_logfile_truth.txt")
    assert any("TRUTH-BEARING" in c and "forbidden" in c for c in truth_comments)
    posi = [r for r in truth if r[0] == "POSI"]
    assert [r for r in truth if r[0] != "POSI"] == records
    assert len(posi) == manifest["counts"]["ipin_logfile_truth.txt"]["POSI"] == 9
    assert all(len(r) == 6 and r[4] == "0" and r[5] in ("0", "1", "") for r in posi)
    assert [float(r[1]) for r in posi] == [float(i) for i in range(9)]
    assert all(4.70 < float(r[2]) < 4.72 and -74.08 < float(r[3]) < -74.06 for r in posi)
    assert manifest["truth_bearing_files"] == ["ipin_logfile_truth.txt"]
    assert manifest["evidence_label"] == "E0" and manifest["synthetic"] is True
    for name, digest in manifest["artifact_hashes"].items():
        assert hashlib.sha256((exported / name).read_bytes()).hexdigest() == digest


def test_csv_bundle_round_trip(bundle, exported):
    rows = pq.read_table(bundle / "sensor_log.parquet").to_pylist()
    with (exported / "csv/sensor_log.csv").open(encoding="utf-8", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert len(table) == len(rows)
    for parsed, row in zip(table, rows, strict=True):
        assert parsed["sensor"] == row["sensor"] and int(parsed["index"]) == row["index"]
        assert float(parsed["report_time_s"]) == row["report_time_s"]
        for i, v in enumerate(row["value"] or ()):
            assert float(parsed[f"value_{i}"]) == v
        if row["gnss"] is not None:
            assert parsed["gnss.valid"] == ("true" if row["gnss"]["valid"] else "false")
        if row["radio"] is not None:
            assert parsed["radio.transmitter_id"] == row["radio"]["transmitter_id"]
    sensors = sorted({r["sensor"] for r in rows})
    files = sorted(p.name for p in (exported / "csv").glob("*.csv"))
    assert files == sorted([f"{s}.csv" for s in sensors] + ["sensor_log.csv"])
    with (exported / "csv/wifi.csv").open(encoding="utf-8", newline="") as handle:
        wifi = list(csv.DictReader(handle))
    assert len(wifi) == sum(r["sensor"] == "wifi" for r in rows)
    assert "gnss.valid" not in wifi[0] and "radio.bssid" in wifi[0]


def test_csv_tables_stay_linear_without_channel_ids():
    """Regression: schema<6 logs lack channel_id; the header scan must not run per row."""
    rows = [
        {
            "sensor": "accelerometer",
            "index": i,
            "timestamp_s": i / 100,
            "report_time_s": i / 100,
            "unit": "m/s2",
            "value": [0.0, 0.0, 9.8],
            "clipped": [False, False, False],
            "gnss": None,
        }
        for i in range(40_000)
    ]
    start = time.perf_counter()
    tables = csv_tables(rows)
    assert time.perf_counter() - start < 20  # the per-row scan took minutes here
    header = tables["accelerometer.csv"].split("\n", 1)[0].split(",")
    assert "channel_id" not in header and header[:5] == list(CSV_BASE[:5])


def test_wide_tables_round_trip_types_and_isolation(bundle, exported):
    log = pq.read_table(bundle / "sensor_log.parquet")
    rows = log.to_pylist()
    sensors = sorted({r["sensor"] for r in rows})
    files = sorted(p.name for p in (exported / "wide").glob("*.parquet"))
    assert files == [f"{s}.parquet" for s in sensors]
    manifest = json.loads((exported / "export_manifest.json").read_text())
    assert manifest["counts"]["wide"] == {s: sum(r["sensor"] == s for r in rows) for s in sensors}
    for sensor in sensors:
        expected = [r for r in rows if r["sensor"] == sensor]
        table = pq.read_table(exported / "wide" / f"{sensor}.parquet")
        meta = table.schema.metadata
        assert meta[b"thesisim.source_sensor_log_sha256"] == (
            hashlib.sha256((bundle / "sensor_log.parquet").read_bytes()).hexdigest().encode()
        )
        assert meta[b"thesisim.evidence_label"] == b"E0 synthetic"
        wide = table.to_pylist()
        assert len(wide) == len(expected)
        for row, original in zip(wide, expected, strict=True):
            assert (row["sensor"], row["index"]) == (original["sensor"], original["index"])
            assert row["timestamp_s"] == original["timestamp_s"]
            assert row["report_time_s"] == original["report_time_s"]
            values = [row[f"value_{i}"] for i in range(len(original["value"] or ()))]
            assert values == list(original["value"] or ())
            for i, flag in enumerate(original["clipped"] or ()):
                assert row[f"clipped_{i}"] == flag
            for struct in ("gnss", "radio", "step", "odometry", "relative_pose"):
                if original[struct] is not None:
                    for key, value in original[struct].items():
                        assert row.get(f"{struct}.{key}") == value
        for name in table.column_names:
            assert table.column(name).null_count < table.num_rows  # empty columns dropped
            parent = name.split(".")[0] if "." in name else name.removesuffix(name[-2:])
            assert name in log.schema.names or parent in log.schema.names
        types = dict(zip(table.column_names, table.schema.types, strict=True))
        assert str(types["report_time_s"]) == "double" and str(types["index"]) == "int64"
    assert "gnss.valid" in pq.read_schema(exported / "wide/gnss.parquet").names
    assert "radio.bssid" in pq.read_schema(exported / "wide/wifi.parquet").names
    assert "gnss.valid" not in pq.read_schema(exported / "wide/wifi.parquet").names


def test_nmea_file_covers_every_gnss_report(bundle, exported):
    rows = pq.read_table(bundle / "sensor_log.parquet").to_pylist()
    sentences = (exported / "gnss_nmea.txt").read_text(encoding="utf-8").splitlines()
    assert len(sentences) == sum(r["sensor"] == "gnss" for r in rows) > 0
    for sentence in sentences:
        body, checksum = sentence[1:].split("*")
        assert sentence.startswith("$GNGGA,") and nmea_checksum(body) == checksum


def test_exports_are_deterministic_and_never_overwrite(bundle, exported, tmp_path):
    again = write_exports(
        bundle, ExportConfig(include_truth=True), output_root=tmp_path, export_id="again"
    )
    for name in ("ipin_logfile.txt", "ipin_logfile_truth.txt", "gnss_nmea.txt"):
        assert (again / name).read_bytes() == (exported / name).read_bytes()
    for path in (exported / "csv").glob("*.csv"):
        assert (again / "csv" / path.name).read_bytes() == path.read_bytes()
    wide = sorted((exported / "wide").glob("*.parquet"))
    assert wide
    for path in wide:
        assert (again / "wide" / path.name).read_bytes() == path.read_bytes()
    with pytest.raises(OutputExistsError):
        write_exports(bundle, ExportConfig(), output_root=tmp_path, export_id="again")
    shifted = write_exports(
        bundle,
        ExportConfig(formats=("nmea",), utc_epoch="2027-01-01T00:00:00Z"),
        output_root=tmp_path,
    )
    assert sorted(p.name for p in shifted.iterdir()) == ["export_manifest.json", "gnss_nmea.txt"]
    assert (shifted / "gnss_nmea.txt").read_bytes() != (exported / "gnss_nmea.txt").read_bytes()
    with pytest.raises(ConfigError, match="restricted"):
        write_exports(bundle, output_root=ROOT / "04_codebase")
    with pytest.raises(ConfigError, match="export_id"):
        write_exports(bundle, output_root=tmp_path, export_id="../escape")


def test_exports_refuse_tampered_or_foreign_bundles(bundle, tmp_path):
    copy = tmp_path / "copy"
    copy.mkdir()
    for path in bundle.iterdir():
        (copy / path.name).write_bytes(path.read_bytes())
    log = copy / "sensor_log.parquet"
    log.write_bytes(log.read_bytes() + b"\0")
    with pytest.raises(ConfigError, match="does not match"):
        write_exports(copy, output_root=tmp_path / "out")
    with pytest.raises(ConfigError, match="not a published"):
        write_exports(tmp_path, output_root=tmp_path / "out")


def test_cli_export(bundle, tmp_path, capsys):
    assert (
        main(
            [
                "sensors",
                "export",
                str(bundle),
                "--output-root",
                str(tmp_path),
                "--formats",
                "ipin",
                "--truth",
            ]
        )
        == 0
    )
    destination = Path(capsys.readouterr().out.split(": ", 1)[1].strip())
    assert sorted(p.name for p in destination.iterdir()) == [
        "export_manifest.json",
        "ipin_logfile.txt",
        "ipin_logfile_truth.txt",
    ]
    assert main(["sensors", "export", str(bundle), "--utc-epoch", "yesterday"]) == 2
    assert "Invalid export settings" in capsys.readouterr().err


def test_separator_rounding_and_non_e0_guards(bundle, tmp_path):
    wifi = {
        "sensor": "wifi",
        "report_time_s": 1.0,
        "timestamp_s": 0.5,
        "value": [-70.0],
        "radio": {"ssid": "a;b", "bssid": "02:00:00:00:00:01", "frequency_mhz": 2412.0},
    }
    with pytest.raises(ConfigError, match="separator"):
        ipin_records([wifi], ExportConfig())
    edge = nmea_sentences([_valid_fix(lat=4.9999999999, lon=-74.99999999999)], ExportConfig())
    assert edge[0].split(",")[2:6] == ["0500.000000", "N", "07500.000000", "W"]
    copy = tmp_path / "copy"
    copy.mkdir()
    for path in bundle.iterdir():
        (copy / path.name).write_bytes(path.read_bytes())
    manifest = json.loads((copy / "run_manifest.json").read_text())
    (copy / "run_manifest.json").write_text(json.dumps(manifest | {"evidence_label": "E3"}))
    with pytest.raises(ConfigError, match="synthetic E0"):
        write_exports(copy, output_root=tmp_path / "out")
