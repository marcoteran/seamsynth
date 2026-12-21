"""Truth-free S4 reader of a published ``sensor_log.parquet`` (REQ-MDL-006).

The reader opens one file only: the bundle's sensor log, after checking its SHA-256
against the bundle manifest. It refuses any table whose columns or product metadata
belong to truth, synthesis or radio audits, so a model cannot be handed hidden state by
pointing it at the wrong file. Rows are kept in receipt order and windows are cut by
report time, so a window never contains a report delivered after its end.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.compute as pc  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from thesisim.core.errors import ConfigError, LeakageError
from thesisim.models.interface import FloatArray, RadioReports, SensorWindow, VectorReports

SENSOR_LOG = "sensor_log.parquet"
ALLOWED_COLUMNS = frozenset(
    {
        "sensor",
        "index",
        "timestamp_s",
        "report_time_s",
        "value",
        "unit",
        "clipped",
        "gnss",
        "radio",
        "step",
        "odometry",
        "channel_id",
        "relative_pose",
    }
)
_FORBIDDEN_PRODUCT_WORDS = ("truth", "audit", "forbidden")


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def verified_artifact(bundle: Path, name: str) -> tuple[Path, str]:
    """Return a bundle artifact path and hash after checking it against the manifest."""
    manifest_path = bundle / "run_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest["artifact_hashes"][name]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConfigError(f"{bundle}: no published manifest hash for {name}") from exc
    path = bundle / name
    if not path.is_file():
        raise ConfigError(f"{bundle}: {name} is missing")
    actual = sha256_file(path)
    if actual != expected:
        raise ConfigError(f"{path}: SHA-256 {actual} does not match the manifest")
    return path, actual


def _empty_vectors() -> VectorReports:
    return VectorReports(np.empty(0), np.empty(0), np.empty((0, 3)))


@dataclass(frozen=True, slots=True)
class SensorLog:
    """Receipt-ordered radio and vector reports of one published sensor log."""

    sha256: str
    schema_version: int
    radio: RadioReports
    magnetometer: VectorReports
    accelerometer: VectorReports
    last_report_s: float

    @classmethod
    def from_bundle(cls, bundle: Path) -> SensorLog:
        """Load the verified sensor log of a sensor bundle directory."""
        path, digest = verified_artifact(bundle, SENSOR_LOG)
        return cls.from_table(pq.read_table(path), digest)

    @classmethod
    def from_table(cls, table: Any, sha256: str) -> SensorLog:
        """Validate a sensor-log Arrow table and split it into modality arrays."""
        names = set(table.schema.names)
        if names - ALLOWED_COLUMNS:
            raise LeakageError(
                f"Not an inference-safe sensor log; forbidden columns {sorted(names - ALLOWED_COLUMNS)}"
            )
        metadata = table.schema.metadata or {}
        product = metadata.get(b"thesisim.product", b"").decode("utf-8", "replace").lower()
        if any(word in product for word in _FORBIDDEN_PRODUCT_WORDS):
            raise LeakageError(f"Refusing a truth or audit product as a sensor log: {product!r}")
        if not {"sensor", "report_time_s", "timestamp_s", "value"} <= names:
            raise ConfigError("Sensor log lacks sensor/report_time_s/timestamp_s/value columns")
        report = table.column("report_time_s").to_numpy()
        if report.size and np.any(np.diff(report) < 0):
            raise ConfigError("Sensor log rows must be ordered by report time")
        version = int(metadata.get(b"thesisim.schema_version", b"0"))
        sensor = table.column("sensor")

        def vectors(kind: str) -> VectorReports:
            rows = table.filter(pc.equal(sensor, kind))
            if rows.num_rows == 0:
                return _empty_vectors()
            values = np.asarray(rows.column("value").to_pylist(), dtype=np.float64)
            if values.ndim != 2 or values.shape[1] != 3:
                raise ConfigError(f"{kind} reports must have three components")
            return VectorReports(
                rows.column("report_time_s").to_numpy(),
                rows.column("timestamp_s").to_numpy(),
                values,
            )

        is_radio = pc.or_(pc.equal(sensor, "wifi"), pc.equal(sensor, "ble"))
        radio_rows = table.filter(is_radio)
        if radio_rows.num_rows and "radio" not in names:
            raise ConfigError("Radio rows need the radio identity column")
        if radio_rows.num_rows:
            identity = radio_rows.column("radio").combine_chunks()
            rssi = np.asarray(
                pc.list_element(radio_rows.column("value"), 0).to_numpy(zero_copy_only=False),
                dtype=np.float64,
            )
            radio = RadioReports(
                radio_rows.column("report_time_s").to_numpy(),
                radio_rows.column("timestamp_s").to_numpy(),
                np.asarray(radio_rows.column("sensor").to_pylist(), dtype=np.str_),
                np.asarray(pc.struct_field(identity, "transmitter_id").to_pylist(), dtype=np.str_),
                rssi,
            )
        else:
            empty: FloatArray = np.empty(0)
            radio = RadioReports(
                empty, empty, np.empty(0, np.str_), np.empty(0, np.str_), np.empty(0)
            )
        if not np.isfinite(radio.rssi_dbm).all():
            raise ConfigError("Radio RSSI must be finite; absence is a missing row, not a value")
        return cls(
            sha256=sha256,
            schema_version=version,
            radio=radio,
            magnetometer=vectors("magnetometer"),
            accelerometer=vectors("accelerometer"),
            last_report_s=float(report.max()) if report.size else 0.0,
        )

    def window(self, time_s: float, window_s: float) -> SensorWindow:
        """Every report received in ``(time_s - window_s, time_s]``."""
        start = time_s - window_s

        def cut(times: FloatArray) -> slice:
            return slice(
                int(np.searchsorted(times, start, side="right")),
                int(np.searchsorted(times, time_s, side="right")),
            )

        r = cut(self.radio.report_time_s)
        m = cut(self.magnetometer.report_time_s)
        a = cut(self.accelerometer.report_time_s)
        return SensorWindow(
            time_s=time_s,
            start_s=start,
            radio=RadioReports(
                self.radio.report_time_s[r],
                self.radio.timestamp_s[r],
                self.radio.technology[r],
                self.radio.transmitter_id[r],
                self.radio.rssi_dbm[r],
            ),
            magnetometer=VectorReports(
                self.magnetometer.report_time_s[m],
                self.magnetometer.timestamp_s[m],
                self.magnetometer.value[m],
            ),
            accelerometer=VectorReports(
                self.accelerometer.report_time_s[a],
                self.accelerometer.timestamp_s[a],
                self.accelerometer.value[a],
            ),
        )


def sensor_log_from_rows(rows: list[dict[str, Any]], schema: Any) -> SensorLog:
    """Build a log from in-memory rows (tests and examples); hashes the Arrow IPC bytes."""
    table = pa.Table.from_pylist(rows, schema=schema)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return SensorLog.from_table(table, hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest())
