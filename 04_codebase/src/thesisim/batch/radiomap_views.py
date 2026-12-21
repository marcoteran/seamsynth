"""M12 headless readers behind the Radio Map Studio's QA views; no Qt, no new numerics.

The studio shows (REQ-RMP-035): per-transmitter deterministic mean-RSS layers on the QA
heatmap (REQ-RMP-036, from ``mean_fields/<tx_id>.npz``), the RSS-versus-distance view with
the fitted path-loss exponent and sigma of the M3 recovery gate (REQ-RMP-040, from
``qa/recovery.json`` and ``recovery.npz``, the fit of ``radiomap.diagnostics``) and a
sample-count table (REQ-RMP-042, counts per split, building, device and session read from
``fingerprints.parquet`` and detections per transmitter from ``summary.json``). Everything
read here was written by ``write_radiomap``; the only computation is the existing
``fit_log_distance`` applied, descriptively, to one transmitter's world means. Synthetic E0.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from thesisim.core.errors import ConfigError
from thesisim.radiomap.diagnostics import LogDistanceFit, fit_log_distance

RSS_LAYER_PREFIX = "rss:"
"""Key prefix of a per-transmitter layer in the studio QA selector (``rss:<tx_id>``)."""


def _json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise ConfigError(f"Missing {path.name} in the bundle")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigError(f"{path.name} is not a JSON object")
    return value


@dataclass(frozen=True)
class RssLayers:
    """Deterministic baseline mean RSS per transmitter at the reference points (dBm)."""

    position_enu_m: np.ndarray
    """(N, 3) ENU meters, the reference points of the bundle (QA map order)."""
    mean_rss_dbm: dict[str, np.ndarray]
    """Transmitter ID -> (N,) mean RSS (dBm) of the baseline session, no noise."""
    transmitter_enu_m: dict[str, tuple[float, float, float]]


def transmitter_positions(bundle: Path) -> dict[str, tuple[float, float, float]]:
    """ENU position (m) of every transmitter of the bundle (``transmitters.parquet``)."""
    path = bundle / "transmitters.parquet"
    if not path.is_file():
        raise ConfigError(f"No transmitters.parquet in {bundle}")
    table = pq.read_table(path, columns=["id", "position_enu_m"]).to_pylist()
    positions: dict[str, tuple[float, float, float]] = {}
    for r in table:
        e, n, u = (float(v) for v in r["position_enu_m"])
        positions[str(r["id"])] = (e, n, u)
    return positions


def read_rss_layers(bundle: Path) -> RssLayers:
    """Read ``mean_fields/<tx_id>.npz`` of every baseline transmitter (the QA layers)."""
    folder = bundle / "mean_fields"
    if not folder.is_dir():
        raise ConfigError(f"No mean_fields in {bundle}")
    positions = transmitter_positions(bundle)
    layers: dict[str, np.ndarray] = {}
    points: np.ndarray | None = None
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            xyz = np.asarray(data["position_enu_m"], dtype=float)
            if points is None:
                points = xyz
            elif not np.array_equal(points, xyz):
                raise ConfigError(f"{path.name}: reference points differ between mean fields")
            layers[path.stem] = np.asarray(data["mean_rss_dbm"], dtype=float)
    if points is None:
        raise ConfigError(f"No mean fields in {bundle}")
    return RssLayers(points, layers, {k: positions[k] for k in layers if k in positions})


@dataclass(frozen=True)
class Recovery:
    """The M3 controlled log-distance recovery gate of a bundle (``qa/recovery.*``)."""

    transmitter_id: str
    reference_distance_m: float
    distance_m: np.ndarray
    observed_dbm: np.ndarray
    mean_dbm: np.ndarray
    fit: LogDistanceFit
    target: tuple[float, float, float]
    """Configured intercept (dBm), exponent (1) and sigma (dB)."""
    tolerances: tuple[float, float, float]
    passed: bool
    scope: str

    def fitted_dbm(self, distance_m: np.ndarray) -> np.ndarray:
        """The fitted line ``intercept - 10 n log10(d / d0)`` at ``distance_m`` (dBm)."""
        x = -10 * (np.log10(distance_m) - np.log10(self.reference_distance_m))
        return np.asarray(self.fit.intercept_dbm + self.fit.exponent * x, dtype=float)


def read_recovery(bundle: Path) -> Recovery:
    """Read the recovery control: iid draws, configured mean, OLS fit, target and gate."""
    meta = _json(bundle / "qa" / "recovery.json")
    path = bundle / "qa" / "recovery.npz"
    if not path.is_file():
        raise ConfigError(f"No recovery.npz in {bundle}")
    with np.load(path, allow_pickle=False) as data:
        distance = np.asarray(data["distance_m"], dtype=float)
        observed = np.asarray(data["observed_dbm"], dtype=float)
        mean = np.asarray(data["mean_dbm"], dtype=float)
    fit, config, transmitter = meta["fit"], meta["config"], meta["transmitter"]
    target, tolerances = meta["target"], meta["tolerances"]
    if not (
        isinstance(fit, dict)
        and isinstance(config, dict)
        and isinstance(transmitter, dict)
        and isinstance(target, list)
        and isinstance(tolerances, list)
        and len(target) == len(tolerances) == 3
    ):
        raise ConfigError("recovery.json does not have the M3 recovery layout")
    target = [float(v) for v in target]
    tolerances = [float(v) for v in tolerances]
    return Recovery(
        str(transmitter["id"]),
        float(config["reference_distance"]["value"]),
        distance,
        observed,
        mean,
        LogDistanceFit(float(fit["intercept_dbm"]), float(fit["exponent"]), float(fit["sigma_db"])),
        (target[0], target[1], target[2]),
        (tolerances[0], tolerances[1], tolerances[2]),
        bool(meta["passed"]),
        str(meta["scope"]),
    )


@dataclass(frozen=True)
class WorldScatter:
    """One transmitter's deterministic world means against slant range (descriptive)."""

    transmitter_id: str
    range_m: np.ndarray
    mean_rss_dbm: np.ndarray
    fit: LogDistanceFit | None
    """``fit_log_distance`` of the finite means, or ``None`` when not estimable."""
    note: str


def world_scatter(layers: RssLayers, tx_id: str, reference_distance_m: float) -> WorldScatter:
    """Slant range (m) and mean RSS (dBm) of one transmitter at the reference points.

    The OLS fit is descriptive: walls, antenna pattern and the propagation backend
    confound it, so it is not a recovery of the configured parameters (that is
    ``read_recovery``).
    """
    if tx_id not in layers.mean_rss_dbm or tx_id not in layers.transmitter_enu_m:
        raise ConfigError(f"No mean field for transmitter {tx_id!r}")
    ranges = np.linalg.norm(
        layers.position_enu_m - np.asarray(layers.transmitter_enu_m[tx_id]), axis=1
    )
    means = layers.mean_rss_dbm[tx_id]
    keep = np.isfinite(means) & (ranges >= reference_distance_m)
    try:
        fit: LogDistanceFit | None = fit_log_distance(
            ranges[keep], means[keep], reference_distance_m
        )
        note = (
            f"Descriptive OLS of {int(keep.sum())} world means (walls, antenna and backend "
            "confound it; not a recovery)"
        )
    except ConfigError as exc:
        fit, note = None, f"No descriptive fit: {exc}"
    return WorldScatter(tx_id, ranges, means, fit, note)


@dataclass(frozen=True)
class CountRow:
    """One row of the studio's sample-count table."""

    group: str
    key: str
    samples: int
    share: float
    """``samples`` divided by the bundle's fingerprint rows (NaN where not a row count)."""


COUNT_GROUPS = ("split", "building_id", "device_id", "session_id", "carrying_mode")
"""Fingerprint label columns counted per value by ``sample_counts``."""


def sample_counts(bundle: Path) -> list[CountRow]:
    """Fingerprint rows per split, building, device, session and carrying mode, plus the
    samples in which each transmitter was detected (``summary.json``).

    Raises:
        ConfigError: missing products, or split counts that disagree with ``summary.json``
            (the data card's ``split.counts``).
    """
    summary = _json(bundle / "summary.json")
    path = bundle / "fingerprints.parquet"
    if not path.is_file():
        raise ConfigError(f"No fingerprints.parquet in {bundle}")
    table = pq.read_table(path, columns=list(COUNT_GROUPS))
    total = table.num_rows
    rows = [CountRow("total", "fingerprint rows", total, 1.0)]
    rows.append(
        CountRow("total", "reference points", int(str(summary["reference_points"])), math.nan)
    )
    for column in COUNT_GROUPS:
        counts = Counter(
            "outdoor" if v is None and column == "building_id" else str(v)
            for v in table.column(column).to_pylist()
        )
        if column == "split" and dict(counts) != summary.get("split_counts"):
            raise ConfigError("Split counts disagree with summary.json")
        rows += [
            CountRow(column.removesuffix("_id"), key, n, n / total if total else 0.0)
            for key, n in sorted(counts.items())
        ]
    detected = summary.get("detected_counts", {})
    assert isinstance(detected, dict)
    rows += [
        CountRow("detected", str(tx), int(n), int(n) / total if total else 0.0)
        for tx, n in sorted(detected.items())
    ]
    return rows
