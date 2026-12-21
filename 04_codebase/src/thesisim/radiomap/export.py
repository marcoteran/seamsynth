"""Documented synthetic UJI/Tampere-style views; sentinels exist only at this boundary."""

from __future__ import annotations

import csv
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import pyarrow.parquet as pq  # type: ignore[import-untyped]

from thesisim.core.errors import ConfigError
from thesisim.io.preview import _json
from thesisim.rf.config import Transmitter


def export_compatibility(bundle: Path, radios: tuple[Transmitter, ...]) -> None:
    """Stream row-aligned split files without changing canonical Arrow missingness.

    Synthetic Wi-Fi columns are variable in count; these files intentionally
    cannot masquerade as the measured 520/992-transmitter public datasets.
    Mapping records ENU coordinates, elapsed time and unknown semantic fields.
    """
    wifi = [tx for tx in radios if tx.technology == "wifi"]
    root = bundle / "exports"
    root.mkdir()
    mapping: dict[str, object] = {
        "synthetic": True,
        "evidence_label": "E0",
        "missing_rss": 100,
        "columns": {f"WAP{i + 1:03d}": tx.id for i, tx in enumerate(wifi)},
        "deviations": [
            "Wi-Fi only, variable transmitter count; BLE remains in Parquet.",
            "LONGITUDE/LATITUDE mean local ENU east/north meters, not geographic degrees or the UJI projected CRS.",
            "FLOOR is synthetic 0 indoors and -1 outdoors; RELATIVEPOSITION=0 and USERID=0 are unspecified placeholders.",
            "TIMESTAMP is synthetic session elapsed seconds, not Unix acquisition time.",
            "Tampere coordinates use actual ENU up meters, not floor multiplied by 3.7 m; variable WAP count.",
            "Empty splits contain headers in UJI and zero rows in Tampere files; consult split_rows.",
            "sequences.csv is an added row-aligned identity sidecar. Use burst_id for contiguous split fragments; never join fragments across gaps. trajectory_id/time identify the complete physical walk when present.",
            "These are documented style-compatible views, not inputs to manifest-gated thesisloc public dataset loaders.",
        ],
    }
    if not wifi:
        _json(
            root / "mapping.json",
            {**mapping, "status": "No Wi-Fi transmitters; compatibility CSVs omitted"},
        )
        return
    references = pq.read_table(bundle / "reference_points.parquet").to_pylist()
    buildings = {
        value: i
        for i, value in enumerate(
            sorted({p["building_id"] for p in references if p["building_id"] is not None})
        )
    }
    spaces = {
        value: i
        for i, value in enumerate(
            sorted(
                {(p["building_id"], p["room_id"]) for p in references if p["room_id"] is not None}
            )
        )
    }
    devices: dict[str, int] = {}
    counts: Counter[str] = Counter()
    with ExitStack() as stack:
        writers = {}
        for split in ("train", "validation", "test"):
            target = root / split
            target.mkdir()
            streams = [
                stack.enter_context((target / name).open("x", encoding="utf-8", newline=""))
                for name in ("uji.csv", "rss.csv", "coordinates.csv", "device.csv", "sequences.csv")
            ]
            uji, rss, coordinates, device, sequences = [csv.writer(stream) for stream in streams]
            sequences.writerow(["burst_id", "trajectory_id", "trajectory_time_s", "sample_index"])
            uji.writerow(
                [f"WAP{i + 1:03d}" for i in range(len(wifi))]
                + [
                    "LONGITUDE",
                    "LATITUDE",
                    "FLOOR",
                    "BUILDINGID",
                    "SPACEID",
                    "RELATIVEPOSITION",
                    "USERID",
                    "PHONEID",
                    "TIMESTAMP",
                ]
            )
            writers[split] = uji, rss, coordinates, device, sequences
        for batch in pq.ParquetFile(bundle / "fingerprints.parquet").iter_batches(batch_size=4096):
            for row in batch.to_pylist():
                values = [row[f"rss_{tx.id}"] for tx in wifi]
                if any(value == 100 for value in values if value is not None):
                    raise ConfigError(
                        "Detected +100 dBm collides with export missing sentinel; revise receiver configuration"
                    )
                encoded = [100 if value is None else value for value in values]
                phone = devices.setdefault(row["device_id"], len(devices))
                uji, rss, coordinates, device, sequences = writers[row["split"]]
                east, north, up = row["position_enu_m"]
                uji.writerow(
                    encoded
                    + [
                        east,
                        north,
                        0 if row["building_id"] is not None else -1,
                        buildings.get(row["building_id"], -1),
                        spaces.get((row["building_id"], row["room_id"]), -1),
                        0,
                        0,
                        phone,
                        row["time_s"],
                    ]
                )
                rss.writerow(encoded)
                coordinates.writerow([east, north, up])
                device.writerow([phone])
                sequences.writerow(
                    [
                        row["burst_id"],
                        row.get("trajectory_id", ""),
                        row.get("trajectory_time_s", ""),
                        row["sample_index"],
                    ]
                )
                counts[row["split"]] += 1
    _json(
        root / "mapping.json",
        {
            **mapping,
            "status": "exported",
            "building_ids": buildings,
            "space_ids": [{"building": b, "room": r, "id": i} for (b, r), i in spaces.items()],
            "device_ids": devices,
            "split_rows": {split: counts[split] for split in ("train", "validation", "test")},
        },
    )
