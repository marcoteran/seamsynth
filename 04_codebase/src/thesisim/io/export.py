"""IPIN-style logfile, CSV bundle, NMEA-like GNSS and wide Parquet exports of a sensor bundle.

Exports are derived E0 products written to a separate non-overwriting directory.
They read only the published bundle (whose hashes are checked first), never the
wall clock, and never put truth into ordinary sensor files. Formats follow
``docs/thesisim/reference/ipin_format_review.md`` (IPIN 2025 Track 3 Technical
Annex V2, printed pages 5-6) and ``reference/exporters.md``; every deviation is
documented there. No competition compliance or NMEA 0183 conformance is claimed.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import tempfile
from collections import Counter
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Self

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from pydantic import Field, model_validator
import yaml

from thesisim import __version__
from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError, OutputExistsError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.io.preview import CROSSING_LIMIT, SYNTHETIC, _json, repository_root
from thesisim.io.publish import publish_directory
from thesisim.world.composition import WorldConfig, compose_world
from thesisim.world.geodesy import LocalFrame

ExportFormat = Literal["ipin", "csv", "nmea", "wide"]
IPIN_TAGS: tuple[str, ...] = (
    "ACCE",
    "GYRO",
    "MAGN",
    "PRES",
    "LIGH",
    "STEP",
    "WIFI",
    "BLE4",
    "GNSS",
)
"""Sensor tags this exporter writes; ``POSI`` exists only in the truth-bearing variant."""
VECTOR_TAGS = {"accelerometer": "ACCE", "gyroscope": "GYRO", "magnetometer": "MAGN"}
_MAC = re.compile(r"[0-9A-F]{2}(:[0-9A-F]{2}){5}")
_DECLARED = Provenance(
    kind="declared_assumption",
    note="Export-boundary convention for synthetic logs; not a phone or competition setting.",
)


def _declared(value: float, unit: str) -> PhysicalParameter:
    return PhysicalParameter(value=value, unit=unit, provenance=_DECLARED)


class ExportConfig(ConfigModel):
    """Declared export conventions; changing any field changes the export hash.

    ``utc_epoch`` is the synthetic UTC instant of simulation time zero, used for
    GNSS UTC milliseconds and NMEA times; the machine clock is never read.
    ``accuracy`` holds the integer written in the annex ``Accuracy`` field: a
    declared constant, not an Android calibration status. BLE MAC addresses come
    from ``ble_mac`` or, for unlisted transmitters, a declared rule: a locally
    administered unicast address made from the SHA-256 of the transmitter ID.
    """

    formats: tuple[ExportFormat, ...] = ("ipin", "csv", "nmea", "wide")
    include_truth: bool = False
    utc_epoch: str = "2026-09-17T12:00:00Z"
    posi_interval: PhysicalParameter = Field(default_factory=lambda: _declared(1.0, "s"))
    accuracy: dict[str, int] = Field(
        default_factory=lambda: {"ACCE": 3, "GYRO": 3, "MAGN": 3, "PRES": 0, "LIGH": 0}
    )
    ble_protocol: Literal["iBeacon", "Eddystone", "CustomBLE"] = "iBeacon"
    ble_mac: dict[str, str] = Field(default_factory=dict)
    floor_id: int = Field(default=0, ge=0, le=4)

    @model_validator(mode="after")
    def valid_export(self) -> Self:
        """Reject duplicate/empty formats, bad epochs, intervals, codes and MACs."""
        if not self.formats or len(set(self.formats)) != len(self.formats):
            raise ValueError("Export formats must be a nonempty set")
        epoch = _parse_epoch(self.utc_epoch)
        if epoch.year < 1980:
            raise ValueError("Synthetic UTC epoch must not precede 1980")
        if self.posi_interval.unit != "s" or not self.posi_interval.value > 0:
            raise ValueError("POSI interval must be a positive time in seconds")
        if set(self.accuracy) != {"ACCE", "GYRO", "MAGN", "PRES", "LIGH"}:
            raise ValueError("Accuracy codes must name exactly ACCE, GYRO, MAGN, PRES and LIGH")
        if any(not -1 <= v <= 3 for v in self.accuracy.values()):
            raise ValueError("Accuracy codes must lie in [-1, 3]")
        if any(not _MAC.fullmatch(mac) for mac in self.ble_mac.values()):
            raise ValueError("BLE MAC addresses must be six uppercase hex octets separated by ':'")
        if len(set(self.ble_mac.values())) != len(self.ble_mac):
            raise ValueError("BLE MAC addresses must be unique")
        return self

    def computation_hash(self) -> str:
        """SHA-256 of the canonical JSON configuration."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


def _parse_epoch(text: str) -> datetime:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z", text):
        raise ValueError("utc_epoch must be ISO 8601 UTC, for example 2026-09-17T12:00:00Z")
    return datetime.fromisoformat(text[:-1]).replace(tzinfo=timezone.utc)


def number(value: float | int) -> str:
    """Shortest exact text: integral floats without a fraction, others by ``repr``."""
    if isinstance(value, bool):
        raise ConfigError("Booleans are not numeric export fields")
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise ConfigError("Exported numbers must be finite")
    if value.is_integer() and abs(value) < 2**53:
        return str(int(value))
    return repr(float(value))


def derived_mac(transmitter_id: str) -> str:
    """Declared synthetic MAC: SHA-256 octets with the local bit set and multicast cleared."""
    digest = bytearray(hashlib.sha256(transmitter_id.encode()).digest()[:6])
    digest[0] = (digest[0] | 0x02) & 0xFE
    return ":".join(f"{b:02X}" for b in digest)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verified(bundle: Path, name: str, manifest: dict[str, Any]) -> Path:
    path = bundle / name
    if manifest["artifact_hashes"].get(name) != _sha256(path):
        raise ConfigError(f"{name} does not match its bundle manifest; refuse to export")
    return path


def ipin_records(
    rows: Iterable[dict[str, Any]], config: ExportConfig
) -> tuple[list[tuple[float, str]], Counter[str]]:
    """Convert receipt-ordered sensor-log rows to (AppTimestamp, record); count skips.

    AppTimestamp is the simulated application receipt time and SensorTimestamp
    the observed sensor clock, both seconds since simulation start. Rows that the
    annex cannot carry (PDR, VIO, UWB, most context channels, plugins, invalid
    GNSS fixes) are counted under ``skipped:<sensor>``; nothing is approximated.
    """
    records: list[tuple[float, str]] = []
    counts: Counter[str] = Counter()
    epoch_ms = round(_parse_epoch(config.utc_epoch).timestamp() * 1000)
    for row in rows:
        sensor, app, stamp, value = (
            row["sensor"],
            row["report_time_s"],
            row["timestamp_s"],
            row["value"],
        )
        fields: list[str] | None = None
        if sensor in VECTOR_TAGS:
            tag = VECTOR_TAGS[sensor]
            fields = [tag, number(app), number(stamp), *map(number, value)]
            fields.append(str(config.accuracy[tag]))
        elif sensor == "barometer" and row.get("channel_id") == "pressure":
            fields = ["PRES", number(app), number(stamp), number(value[0] / 100.0)]
            fields.append(str(config.accuracy["PRES"]))
        elif sensor == "context" and row.get("channel_id") == "ambient_light":
            fields = ["LIGH", number(app), number(stamp), number(value[0])]
            fields.append(str(config.accuracy["LIGH"]))
        elif sensor == "step_detector":
            fields = ["STEP", number(app), number(stamp), str(row["step"]["count"])]
        elif sensor == "wifi":
            radio = row["radio"]
            fields = [
                "WIFI",
                number(app),
                number(stamp),
                radio["ssid"],
                radio["bssid"],
                number(radio["frequency_mhz"]),
                number(value[0]),
            ]
        elif sensor == "ble":
            radio = row["radio"]
            fields = [
                "BLE4",
                number(app),
                config.ble_protocol,
                config.ble_mac.get(radio["transmitter_id"], derived_mac(radio["transmitter_id"])),
                number(value[0]),
                number(radio["tx_power_dbm"]),
                str(radio["major"]),
                str(radio["minor"]),
                radio["uuid"],
            ]
        elif sensor == "gnss" and row["gnss"]["valid"]:
            gnss = row["gnss"]
            fields = [
                "GNSS",
                number(app),
                number(gnss["latitude_deg"]),
                number(gnss["longitude_deg"]),
                number(gnss["altitude_m"]),
                "",
                number(gnss["horizontal_sigma_m"]),
                "",
                str(epoch_ms + round(stamp * 1000)),
                str(gnss["satellites_in_view"]),
                str(gnss["satellites_in_use"]),
            ]
        if fields is None:
            counts[f"skipped:{sensor}"] += 1
            continue
        if any(";" in f or "\n" in f for f in fields):
            raise ConfigError("Export field contains the record separator")
        counts[fields[0]] += 1
        records.append((app, ";".join(fields)))
    return records, counts


def _header(kind: str, log_sha256: str, config_hash: str, config: ExportConfig) -> list[str]:
    """Comment rows identify content by hash, never by run ID or wall-clock time."""
    return [
        f"% thesisim {__version__} {kind}; SYNTHETIC E0 engineering export, not IPIN competition data",
        f"% {SYNTHETIC}",
        f"% {CROSSING_LIMIT}",
        f"% source sensor_log.parquet sha256 {log_sha256}; project config hash {config_hash}",
        f"% export config hash {config.computation_hash()}; synthetic UTC epoch {config.utc_epoch}",
        "% times in seconds since simulation start; AppTimestamp = simulated receipt time",
        "% conventions and deviations: docs/thesisim/reference/exporters.md",
    ]


def posi_records(
    bundle: Path, manifest: dict[str, Any], config: ExportConfig
) -> list[tuple[float, str]]:
    """Truth positions every ``posi_interval`` seconds, as annex semicolon records.

    Latitude/longitude come from the saved world's ENU frame; the floor is the
    declared ``floor_id`` (2D world); buildings are numbered by sorted world ID,
    with an empty building field outdoors.
    """
    saved = yaml.safe_load((bundle / "project.thesisim.yaml").read_text(encoding="utf-8"))
    world = compose_world(WorldConfig.model_validate_json(json.dumps(saved["world"])))
    frame = LocalFrame(
        anchor=world.config.geodesy.anchor.position(),
        ellipsoid=world.config.geodesy.ellipsoid,
        anchor_provenance=world.config.geodesy.anchor.latitude.provenance,
    )
    numbers = {b: i for i, b in enumerate(sorted(b.id for b in world.buildings))}
    table = pq.read_table(
        _verified(bundle, "truth_log.parquet", manifest),
        columns=["time_s", "body_position_enu_m", "building_id"],
    ).to_pylist()
    records: list[tuple[float, str]] = []
    step, next_time = config.posi_interval.value, 0.0
    for row in table:
        if row["time_s"] + 1e-9 < next_time:
            continue
        geo = frame.to_geodetic(tuple(row["body_position_enu_m"]))
        building = row["building_id"]
        fields = [
            "POSI",
            number(row["time_s"]),
            number(math.degrees(geo.latitude_rad)),
            number(math.degrees(geo.longitude_rad)),
            str(config.floor_id),
            "" if building is None else str(numbers[building]),
        ]
        records.append((row["time_s"], ";".join(fields)))
        next_time = row["time_s"] + step
    return records


def nmea_checksum(body: str) -> str:
    """XOR of the characters between '$' and '*', two uppercase hex digits."""
    value = 0
    for char in body.encode("ascii"):
        value ^= char
    return f"{value:02X}"


def _angle(degrees: float, width: int, hemispheres: str) -> tuple[str, str]:
    hemisphere = hemispheres[0] if degrees >= 0 else hemispheres[1]
    magnitude = abs(degrees)
    whole = int(magnitude)
    minutes = (magnitude - whole) * 60
    text = f"{whole:0{width}d}{minutes:09.6f}"
    if text.endswith("60.000000"):  # Rounded up to a full minute.
        text = f"{whole + 1:0{width}d}{0.0:09.6f}"
    return text, hemisphere


def nmea_sentences(rows: Iterable[dict[str, Any]], config: ExportConfig) -> list[str]:
    """One GGA-like sentence per GNSS report, valid or not, in receipt order.

    The altitude field holds the WGS84 ellipsoidal height and the geoid
    separation and HDOP fields are empty: the synthetic receiver has no geoid
    model and reports a horizontal sigma rather than a dilution of precision.
    """
    epoch = _parse_epoch(config.utc_epoch).timestamp()
    sentences = []
    for row in rows:
        if row["sensor"] != "gnss":
            continue
        gnss = row["gnss"]
        utc = datetime.fromtimestamp(epoch + row["timestamp_s"], tz=timezone.utc)
        clock = f"{utc:%H%M%S}.{utc.microsecond // 10000:02d}"
        if gnss["valid"]:
            lat, ns = _angle(gnss["latitude_deg"], 2, "NS")
            lon, ew = _angle(gnss["longitude_deg"], 3, "EW")
            fields = [
                "GNGGA",
                clock,
                lat,
                ns,
                lon,
                ew,
                "1",
                f"{gnss['satellites_in_use']:02d}",
                "",
                f"{gnss['altitude_m']:.3f}",
                "M",
                "",
                "M",
                "",
                "",
            ]
        else:
            fields = ["GNGGA", clock, "", "", "", "", "0", "00", "", "", "M", "", "M", "", ""]
        body = ",".join(fields)
        sentences.append(f"${body}*{nmea_checksum(body)}")
    return sentences


CSV_BASE = ("sensor", "index", "timestamp_s", "report_time_s", "unit", "channel_id")
CSV_STRUCTS = ("gnss", "radio", "step", "odometry", "relative_pose")


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return number(value)
    return str(value)


def csv_tables(rows: list[dict[str, Any]]) -> dict[str, str]:
    """Flatten the long log to one CSV per sensor and an all-sensor file.

    Value/clipped vectors become ``value_0..`` and ``clipped_0..`` columns; nested
    quality structures become ``<struct>.<field>`` columns present when any row of
    that file carries the structure. Missing values are empty cells.
    """

    def table(selected: list[dict[str, Any]]) -> str:
        width = max((len(r["value"] or ()) for r in selected), default=0)
        clipped = max((len(r.get("clipped") or ()) for r in selected), default=0)
        structs = [
            (s, sorted(next(r[s] for r in selected if r.get(s) is not None)))
            for s in CSV_STRUCTS
            if any(r.get(s) is not None for r in selected)
        ]
        # Computed once: a per-row scan is quadratic when a column such as channel_id
        # is absent from every row (schemas before 6).
        base_columns = [c for c in CSV_BASE if any(c in r for r in selected)]
        header = [
            *base_columns,
            *(f"value_{i}" for i in range(width)),
            *(f"clipped_{i}" for i in range(clipped)),
            *(f"{s}.{f}" for s, fields in structs for f in fields),
        ]
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(header)
        for r in selected:
            value = list(r["value"] or ()) + [None] * (width - len(r["value"] or ()))
            clip = list(r.get("clipped") or ()) + [None] * (clipped - len(r.get("clipped") or ()))
            nested = [
                None if r.get(s) is None else r[s][f] for s, fields in structs for f in fields
            ]
            base = [r.get(c) for c in base_columns]
            writer.writerow([_cell(v) for v in (*base, *value, *clip, *nested)])
        return buffer.getvalue()

    tables = {"sensor_log.csv": table(rows)}
    for sensor in sorted({r["sensor"] for r in rows}):
        tables[f"{sensor}.csv"] = table([r for r in rows if r["sensor"] == sensor])
    return tables


WIDE_LISTS = ("value", "clipped")


def wide_tables(table: Any) -> dict[str, Any]:
    """Typed wide table per sensor from the long log, rows kept in receipt order.

    ``value``/``clipped`` become ``value_<i>``/``clipped_<i>`` columns with the list's
    element type; quality structures become ``<struct>.<field>`` columns with the
    child types. Columns without any value for that sensor are dropped. Rows are not
    pivoted across transmitters or channels, whose scan and report times differ.
    """
    sensors = table.column("sensor").to_pylist()
    tables: dict[str, Any] = {}
    for sensor in sorted(set(sensors)):
        part = table.filter(pa.array([s == sensor for s in sensors]))
        names: list[str] = []
        arrays: list[Any] = []
        for field in table.schema:
            rows = part.column(field.name).to_pylist()
            if field.name in WIDE_LISTS:
                width = max((len(v) for v in rows if v is not None), default=0)
                for i in range(width):
                    names.append(f"{field.name}_{i}")
                    arrays.append(
                        pa.array(
                            [v[i] if v is not None and i < len(v) else None for v in rows],
                            type=field.type.value_type,
                        )
                    )
            elif pa.types.is_struct(field.type):
                for child in field.type:
                    values = [None if r is None else r[child.name] for r in rows]
                    if any(v is not None for v in values):
                        names.append(f"{field.name}.{child.name}")
                        arrays.append(pa.array(values, type=child.type))
            elif any(r is not None for r in rows):
                names.append(field.name)
                arrays.append(pa.array(rows, type=field.type))
        tables[sensor] = pa.Table.from_arrays(arrays, names=names)
    return tables


def _write_wide(path: Path, table: Any, log_hash: str) -> None:
    """Deterministic writer options shared with the truth/trajectory Parquet products."""
    table = table.replace_schema_metadata(
        {
            b"thesisim.product": b"wide per-sensor table derived from sensor_log.parquet",
            b"thesisim.source_sensor_log_sha256": log_hash.encode(),
            b"thesisim.evidence_label": b"E0 synthetic",
        }
    )
    with path.open("xb") as stream:
        pq.write_table(
            table,
            stream,
            version="2.6",
            compression="NONE",
            use_dictionary=False,
            write_statistics=True,
            data_page_version="1.0",
            store_schema=True,
        )


def _write(path: Path, lines: Iterable[str]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for line in lines:
            handle.write(line + "\n")


def merge_records(sensor: list[tuple[float, str]], truth: list[tuple[float, str]]) -> list[str]:
    """Interleave POSI with sensor records by time; POSI first on equal times."""
    keyed = [(t, 1, i, line) for i, (t, line) in enumerate(sensor)]
    keyed += [(t, 0, i, line) for i, (t, line) in enumerate(truth)]
    return [line for *_, line in sorted(keyed)]


def write_exports(
    bundle: Path,
    config: ExportConfig | None = None,
    *,
    output_root: Path | None = None,
    export_id: str | None = None,
) -> Path:
    """Export a published sensor bundle to a new directory and return its path.

    The directory holds the selected products and ``export_manifest.json`` with
    per-file hashes, counts and the synthetic statements. The truth-bearing
    ``ipin_logfile_truth.txt`` is written only when ``include_truth`` is set and
    is marked as forbidden for ordinary inference.
    """
    config = config or ExportConfig()
    bundle = bundle.resolve()
    if not (bundle / "run_manifest.json").is_file():
        raise ConfigError(f"{bundle} is not a published thesisim sensor bundle")
    manifest = json.loads((bundle / "run_manifest.json").read_text(encoding="utf-8"))
    card = yaml.safe_load(_verified(bundle, "data_card.yaml", manifest).read_text("utf-8"))
    if manifest.get("evidence_label") != "E0" or manifest.get("synthetic") is not True:
        raise ConfigError("Only synthetic E0 thesisim bundles can be exported")
    log = _verified(bundle, "sensor_log.parquet", manifest)
    log_hash = manifest["artifact_hashes"]["sensor_log.parquet"]
    log_table = pq.read_table(log)
    rows = log_table.to_pylist()
    repo = repository_root()
    root = (output_root or repo / "data/thesisim/exports").resolve()
    if (
        root.is_relative_to(repo) and not root.is_relative_to(repo / "data/thesisim")
    ) or repo.is_relative_to(root):
        raise ConfigError("Repository outputs are restricted to data/thesisim")
    identifier = export_id or f"{bundle.name}_export_{config.computation_hash()[:10]}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,159}", identifier):
        raise ConfigError("export_id must contain 1..160 letters, digits, underscores or hyphens")
    destination = root / identifier
    if destination.exists():
        raise OutputExistsError(f"{destination} exists; choose another export ID")
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".incomplete-{identifier}-", dir=root))
    counts: dict[str, dict[str, int]] = {}
    truth_bearing: list[str] = []
    if "ipin" in config.formats:
        records, tally = ipin_records(rows, config)
        header = _header("IPIN-style sensor logfile", log_hash, card["config_hash"], config)
        _write(work / "ipin_logfile.txt", [*header, *(line for _, line in records)])
        counts["ipin_logfile.txt"] = dict(sorted(tally.items()))
        if config.include_truth:
            posi = posi_records(bundle, manifest, config)
            truth_header = _header(
                "IPIN-style TRUTH-BEARING logfile (POSI) - forbidden for ordinary inference",
                log_hash,
                card["config_hash"],
                config,
            )
            _write(work / "ipin_logfile_truth.txt", [*truth_header, *merge_records(records, posi)])
            counts["ipin_logfile_truth.txt"] = dict(sorted((tally | {"POSI": len(posi)}).items()))
            truth_bearing.append("ipin_logfile_truth.txt")
    if "csv" in config.formats:
        (work / "csv").mkdir()
        for name, text in csv_tables(rows).items():
            with (work / "csv" / name).open("x", encoding="utf-8", newline="") as handle:
                handle.write(text)
        counts["csv"] = dict(sorted(Counter(r["sensor"] for r in rows).items()))
    if "nmea" in config.formats:
        sentences = nmea_sentences(rows, config)
        _write(work / "gnss_nmea.txt", sentences)
        counts["gnss_nmea.txt"] = {"GGA": len(sentences)}
    if "wide" in config.formats:
        (work / "wide").mkdir()
        wide = wide_tables(log_table)
        for sensor, table in wide.items():
            _write_wide(work / "wide" / f"{sensor}.parquet", table, log_hash)
        counts["wide"] = {sensor: table.num_rows for sensor, table in wide.items()}
    hashes = {
        p.relative_to(work).as_posix(): _sha256(p) for p in sorted(work.rglob("*")) if p.is_file()
    }
    _json(
        work / "export_manifest.json",
        {
            "product": "thesisim sensor-bundle exports",
            "generator_version": __version__,
            "source_bundle": bundle.name,
            "source_sensor_log_sha256": log_hash,
            "source_git_commit": manifest["git_commit"],
            "export_config": config.model_dump(mode="json"),
            "export_config_hash": config.computation_hash(),
            "counts": counts,
            "truth_bearing_files": truth_bearing,
            "evidence_label": "E0",
            "synthetic": True,
            "statements": [SYNTHETIC, CROSSING_LIMIT],
            "artifact_hashes": hashes,
        },
    )
    if destination.exists():
        raise OutputExistsError("Destination appeared during export")
    publish_directory(work, destination)
    return destination
