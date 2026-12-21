"""Verified public-dataset loaders for EXP-ML-07.

The loaders never download or substitute data. They require a tracked dataset
manifest, verify the downloaded archive SHA-256 on every load, and then parse
the extracted UCI files. Real public observations support an E3 reproducible
experiment here; E4 remains reserved for project-owned acquisition data/logs.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
MANIFESTS_DIR = REPO_ROOT / "08_evidence" / "manifests"
EARTH_RADIUS_M = 6_371_000.0


class DatasetVerificationError(RuntimeError):
    """Raised when local public data do not match their tracked manifest."""


@dataclass(frozen=True)
class LocalizationDataset:
    """One parsed localization split with modality-specific raw features."""

    features: np.ndarray
    positions_m: np.ndarray
    building: np.ndarray | None
    floor: np.ndarray | None
    sequence_ids: np.ndarray
    missing_mask: np.ndarray | None
    modality: str
    split: str
    manifest: dict

    def subset(self, indices: np.ndarray) -> LocalizationDataset:
        """Return an index subset without changing provenance."""
        idx = np.asarray(indices, dtype=int)
        return LocalizationDataset(
            features=self.features[idx],
            positions_m=self.positions_m[idx],
            building=None if self.building is None else self.building[idx],
            floor=None if self.floor is None else self.floor[idx],
            sequence_ids=self.sequence_ids[idx],
            missing_mask=None if self.missing_mask is None else self.missing_mask[idx],
            modality=self.modality,
            split=self.split,
            manifest=self.manifest,
        )


def _manifest_slug(dataset_name: str) -> str:
    normalized = dataset_name.strip().lower().replace("-", "_")
    aliases = {
        "ujiindoorloc": "ujiindoorloc",
        "ujiindoorloc_mag": "ujiindoorloc_mag",
        "tamperecrowdsourcedwifi": "tampere_crowdsourced_wifi",
        "tampere_crowdsourced_wifi": "tampere_crowdsourced_wifi",
    }
    if normalized not in aliases:
        raise DatasetVerificationError(f"unsupported public dataset {dataset_name!r}")
    return aliases[normalized]


def verified_dataset_manifest(dataset_name: str) -> dict:
    """Load a verified manifest and recheck its archive SHA-256."""
    slug = _manifest_slug(dataset_name)
    path = MANIFESTS_DIR / f"{slug}.json"
    if not path.exists():
        raise DatasetVerificationError(f"dataset manifest is missing: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    required = {"name", "version", "source_url", "license", "sha256", "local_path"}
    missing = sorted(required - set(manifest))
    if missing or manifest.get("verified") is not True:
        raise DatasetVerificationError(
            f"dataset manifest {path} is not verified; missing={missing}"
        )
    archive = REPO_ROOT / str(manifest["local_path"])
    if not archive.is_file():
        raise DatasetVerificationError(
            f"verified dataset archive is absent: {archive}; download from "
            f"{manifest['source_url']} without substituting another dataset"
        )
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest.lower() != str(manifest["sha256"]).lower():
        raise DatasetVerificationError(
            f"SHA-256 mismatch for {archive}: expected {manifest['sha256']}, got {digest}"
        )
    extracted = REPO_ROOT / str(manifest.get("extracted_path", ""))
    if not extracted.is_dir():
        raise DatasetVerificationError(f"verified archive is not extracted at {extracted}")
    return manifest


def load_ujiindoorloc(split: str) -> LocalizationDataset:
    """Load the official 520-WAP UJIIndoorLoc train or validation split."""
    manifest = verified_dataset_manifest("ujiindoorloc")
    names = {"train": "trainingData.csv", "validation": "validationData.csv"}
    if split not in names:
        raise ValueError(f"UJIIndoorLoc split must be one of {sorted(names)}, got {split!r}")
    path = REPO_ROOT / manifest["extracted_path"] / names[split]
    frame = pd.read_csv(path)
    wap_columns = [f"WAP{i:03d}" for i in range(1, 521)]
    if frame.shape[1] != 529 or not all(column in frame for column in wap_columns):
        raise DatasetVerificationError(f"unexpected UJIIndoorLoc table structure: {path}")
    features = frame[wap_columns].to_numpy(dtype=np.float32)
    return LocalizationDataset(
        features=features,
        positions_m=frame[["LONGITUDE", "LATITUDE"]].to_numpy(dtype=np.float64),
        building=frame["BUILDINGID"].to_numpy(dtype=np.int64),
        floor=frame["FLOOR"].to_numpy(dtype=np.int64),
        sequence_ids=frame["USERID"].astype(str).to_numpy(),
        missing_mask=features == 100.0,
        modality="rssi",
        split=split,
        manifest=manifest,
    )


_SEGMENT_MARKER = re.compile(r"<(\d+)>")


def parse_magnetic_trajectory(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse one magnetic file and interpolate segment positions by index."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    marker_index = -1
    n_segments = -1
    sensor_lines: list[str] = []
    for index, line in enumerate(lines):
        match = _SEGMENT_MARKER.search(line.strip())
        if match:
            marker_index = index
            n_segments = int(match.group(1))
            prefix = line[: match.start()].strip()
            if prefix and len(prefix.split()) == 10:
                sensor_lines.append(prefix)
            elif prefix and not prefix.isdigit():
                raise DatasetVerificationError(
                    f"unrecognized text before magnetic segment marker in {path}: {prefix!r}"
                )
            break
        sensor_lines.append(line)
    if marker_index < 1 or n_segments < 1:
        raise DatasetVerificationError(f"invalid magnetic trajectory marker in {path}")
    sensor = np.asarray(
        [[float(value) for value in line.split()] for line in sensor_lines],
        dtype=np.float64,
    )
    if sensor.ndim != 2 or sensor.shape[1] != 10:
        raise DatasetVerificationError(f"expected ten sensor fields in {path}")
    segment_rows = [
        [float(value) for value in line.split()]
        for line in lines[marker_index + 1 : marker_index + 1 + n_segments]
    ]
    if len(segment_rows) != n_segments or any(len(row) != 6 for row in segment_rows):
        raise DatasetVerificationError(f"invalid segment metadata in {path}")
    positions = np.full((len(sensor), 2), np.nan, dtype=np.float64)
    for lat0, lon0, lat1, lon1, first_value, last_value in segment_rows:
        first, last = int(first_value), int(last_value)
        if last == len(sensor):
            last -= 1
        if first < 0 or last < first or last >= len(sensor):
            raise DatasetVerificationError(f"invalid segment sample range in {path}")
        positions[first : last + 1] = np.linspace((lat0, lon0), (lat1, lon1), last - first + 1)
    valid = np.flatnonzero(np.isfinite(positions[:, 0]))
    if not len(valid):
        raise DatasetVerificationError(f"trajectory has no positioned samples: {path}")
    positions[: valid[0]] = positions[valid[0]]
    positions[valid[-1] + 1 :] = positions[valid[-1]]
    for column in range(2):
        missing = np.flatnonzero(~np.isfinite(positions[:, column]))
        if len(missing):
            positions[missing, column] = np.interp(missing, valid, positions[valid, column])
    return sensor, positions


def _latlon_to_local_m(latlon: np.ndarray, origin: tuple[float, float]) -> np.ndarray:
    lat0, lon0 = origin
    latitude = np.deg2rad(latlon[:, 0])
    longitude = np.deg2rad(latlon[:, 1])
    x_east = EARTH_RADIUS_M * math.cos(math.radians(lat0)) * (longitude - math.radians(lon0))
    y_north = EARTH_RADIUS_M * (latitude - math.radians(lat0))
    return np.column_stack((x_east, y_north))


def load_ujiindoorloc_mag(split: str) -> LocalizationDataset:
    """Load magnetic captures using a shared data-derived local frame."""
    manifest = verified_dataset_manifest("ujiindoorloc_mag")
    root = REPO_ROOT / manifest["extracted_path"]
    train_files = sorted(path for path in root.rglob("*.txt") if path.parent.name != "tests")
    test_files = sorted((root / "tests").glob("*.txt"))
    if len(train_files) != 270 or len(test_files) != 11:
        raise DatasetVerificationError(
            f"unexpected magnetic file counts: {len(train_files)} train, {len(test_files)} test"
        )
    parsed: dict[str, list[tuple[Path, np.ndarray, np.ndarray]]] = {
        "train": [],
        "test": [],
    }
    for name, files in (("train", train_files), ("test", test_files)):
        for path in files:
            sensor, latlon = parse_magnetic_trajectory(path)
            parsed[name].append((path, sensor, latlon))
    train_latlon = np.vstack([entry[2] for entry in parsed["train"]])
    origin = (float(train_latlon[:, 0].min()), float(train_latlon[:, 1].min()))
    if split not in parsed:
        raise ValueError(f"UJIIndoorLoc-Mag split must be train or test, got {split!r}")
    entries = parsed[split]
    sensor_rows = np.vstack([entry[1] for entry in entries])
    latlon_rows = np.vstack([entry[2] for entry in entries])
    sequence_ids = np.concatenate([np.repeat(entry[0].stem, len(entry[1])) for entry in entries])
    return LocalizationDataset(
        features=sensor_rows[:, 1:].astype(np.float32),
        positions_m=_latlon_to_local_m(latlon_rows, origin),
        building=None,
        floor=None,
        sequence_ids=sequence_ids,
        missing_mask=None,
        modality="magnetic",
        split=split,
        manifest=manifest,
    )


TAMPERE_FLOOR_SPACING_M = 3.7


def parse_tampere_split(root: str | Path, prefix: str) -> dict[str, np.ndarray]:
    """Parse one row-synchronized Tampere split (headerless CSV quadruple).

    The archive stores per-split ``{prefix}_rss_21Aug17.csv`` (992 anonymized
    WAP columns, +100 = not detected), ``{prefix}_coordinates_21Aug17.csv``
    (local metric x/y/z; z encodes the floor at 3.7 m spacing), and a
    row-aligned device file used as sequence identifier.
    """
    root = Path(root)
    rss = pd.read_csv(root / f"{prefix}_rss_21Aug17.csv", header=None).to_numpy(
        dtype=np.float32
    )
    coordinates = pd.read_csv(
        root / f"{prefix}_coordinates_21Aug17.csv", header=None
    ).to_numpy(dtype=np.float64)
    device = pd.read_csv(
        root / f"{prefix}_device_21Aug17.csv", header=None
    )[0].astype(str).to_numpy()
    if rss.shape[1] != 992:
        raise DatasetVerificationError(
            f"expected 992 Tampere WAP columns, got {rss.shape[1]}"
        )
    if coordinates.shape != (len(rss), 3):
        raise DatasetVerificationError(
            f"Tampere coordinates must be (n, 3) row-aligned with rss: {coordinates.shape}"
        )
    if len(device) != len(rss):
        raise DatasetVerificationError("Tampere device file is not row-aligned with rss")
    floor_float = coordinates[:, 2] / TAMPERE_FLOOR_SPACING_M
    floor = np.rint(floor_float).astype(np.int64)
    if not np.allclose(floor_float, floor, atol=0.05):
        raise DatasetVerificationError(
            "Tampere z levels are not multiples of the documented 3.7 m spacing"
        )
    if floor.min() < 0 or floor.max() > 4:
        raise DatasetVerificationError(
            f"Tampere derived floors outside the documented 0..4 range: "
            f"{floor.min()}..{floor.max()}"
        )
    return {
        "rss": rss,
        "positions_m": coordinates[:, :2],
        "floor": floor,
        "sequence_ids": device,
    }


def load_tampere_crowdsourced(split: str) -> LocalizationDataset:
    """Load the external Tampere crowdsourced Wi-Fi split (DATA-009).

    Single building (no BUILDINGID); floor derived from z / 3.7 m. The native
    697-train/3951-test split is kept as published.
    """
    manifest = verified_dataset_manifest("tampere_crowdsourced_wifi")
    prefixes = {"train": "Training", "test": "Test"}
    if split not in prefixes:
        raise ValueError(f"Tampere split must be one of {sorted(prefixes)}, got {split!r}")
    parsed = parse_tampere_split(REPO_ROOT / manifest["extracted_path"], prefixes[split])
    expected_rows = {"train": 697, "test": 3951}[split]
    if len(parsed["rss"]) != expected_rows:
        raise DatasetVerificationError(
            f"unexpected Tampere {split} row count {len(parsed['rss'])} != {expected_rows}"
        )
    return LocalizationDataset(
        features=parsed["rss"],
        positions_m=parsed["positions_m"],
        building=None,
        floor=parsed["floor"],
        sequence_ids=parsed["sequence_ids"],
        missing_mask=parsed["rss"] == 100.0,
        modality="rssi",
        split=split,
        manifest=manifest,
    )


def load_verified_public_dataset(dataset_name: str, split: str) -> LocalizationDataset:
    """Dispatch a manifest-gated public dataset load."""
    slug = _manifest_slug(dataset_name)
    if slug == "ujiindoorloc":
        return load_ujiindoorloc(split)
    if slug == "tampere_crowdsourced_wifi":
        return load_tampere_crowdsourced(split)
    return load_ujiindoorloc_mag(split)
