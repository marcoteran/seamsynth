"""Training-free position models over a published radio map (REQ-MDL-021, REQ-MDL-022).

- :class:`KnnMatcher` uses kNN or distance-weighted kNN in encoded-RSS feature space. Its
  references are the radio map's fingerprints, optionally averaged per reference point in
  dBm over detected samples. Map and query are encoded by the same ``encode_rssi``.
- :class:`Multilateration` inverts window-mean RSS to ranges with ``thesisloc``
  ``invert_rss_to_distance_m``, then solves ``multilaterate`` from the map's surveyed
  transmitter positions. Both helpers are reused unchanged.

Neither model learns anything. The map is read from disk and checked against its manifest
before use. The leakage guard requires it to come from a survey seed other than the run's
seed (:mod:`thesisim.models.leakage`). Transmitter positions are installation knowledge
from the map bundle, not run truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from numpy.typing import NDArray
from pydantic import Field, model_validator
from thesisloc.preprocessing.rssi import encode_rssi
from thesisloc.simulation.sensors import invert_rss_to_distance_m, multilaterate

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter
from thesisim.models.card import ModelCard, TrainingDataset
from thesisim.models.interface import (
    FloatArray,
    Features,
    InputSpec,
    ModelOutput,
    PositionModel,
    SensorWindow,
    Stage,
)
from thesisim.models.leakage import RadioMapIdentity, radiomap_identity
from thesisim.models.preprocessing import RssEncoding
from thesisim.models.sensor_log import verified_artifact


@dataclass(frozen=True, slots=True)
class RadioMap:
    """Fingerprints (NaN = not detected) and surveyed transmitters of one map bundle."""

    identity: RadioMapIdentity
    transmitter_ids: tuple[str, ...]
    technology: dict[str, str]
    transmitter_xy: dict[str, tuple[float, float]]
    reference_ids: NDArray[np.str_]
    position_xy: FloatArray
    rss_dbm: FloatArray
    split: NDArray[np.str_]

    @classmethod
    def from_bundle(cls, bundle: Path) -> RadioMap:
        """Read a verified radio-map bundle."""
        identity = radiomap_identity(bundle)
        tx_path, _ = verified_artifact(bundle, "transmitters.parquet")
        fp_path, _ = verified_artifact(bundle, "fingerprints.parquet")
        transmitters = pq.read_table(tx_path).to_pylist()
        ids = tuple(str(t["id"]) for t in transmitters)
        table = pq.read_table(
            fp_path, columns=["reference_id", "split", "position_enu_m", *(f"rss_{i}" for i in ids)]
        )
        rss = (
            np.column_stack(
                [
                    np.asarray(table.column(f"rss_{i}").to_pylist(), dtype=np.float64)
                    if table.num_rows
                    else np.empty(0)
                    for i in ids
                ]
            )
            if ids
            else np.empty((table.num_rows, 0))
        )
        position = np.asarray(table.column("position_enu_m").to_pylist(), dtype=np.float64)
        return cls(
            identity=identity,
            transmitter_ids=ids,
            technology={str(t["id"]): str(t["technology"]) for t in transmitters},
            transmitter_xy={
                str(t["id"]): (float(t["position_enu_m"][0]), float(t["position_enu_m"][1]))
                for t in transmitters
            },
            reference_ids=np.asarray(table.column("reference_id").to_pylist(), dtype=np.str_),
            position_xy=position[:, :2] if position.size else np.empty((0, 2)),
            rss_dbm=rss,
            split=np.asarray(table.column("split").to_pylist(), dtype=np.str_),
        )

    def select(self, technologies: tuple[str, ...], ids: tuple[str, ...]) -> tuple[str, ...]:
        """Requested transmitters, or every map transmitter of those technologies."""
        chosen = ids or tuple(t for t in self.transmitter_ids if self.technology[t] in technologies)
        unknown = [t for t in chosen if t not in self.technology]
        wrong = [
            t for t in chosen if t in self.technology and self.technology[t] not in technologies
        ]
        if unknown or wrong or not chosen:
            raise ConfigError(f"Radio-map transmitters unknown {unknown}, wrong technology {wrong}")
        return chosen

    def reference(self) -> TrainingDataset:
        """Card entry for the map consulted at inference time."""
        return TrainingDataset(
            dataset_id=self.identity.dataset_id,
            sha256=self.identity.sha256,
            world_hash=self.identity.world_hash,
            survey_seed=self.identity.survey_seed,
        )


def aggregate(
    window: SensorWindow,
    technologies: tuple[str, ...],
    ids: tuple[str, ...],
    aggregation: str,
) -> FloatArray:
    """Per-transmitter RSS over the window in dBm (NaN when not heard)."""
    radio = window.radio
    rows = radio.select(np.isin(radio.technology, technologies))
    values = np.full(len(ids), np.nan)
    for j, tx in enumerate(ids):
        heard = rows.rssi_dbm[rows.transmitter_id == tx]
        if heard.size:
            values[j] = (
                heard[-1]
                if aggregation == "last"
                else heard.mean()
                if aggregation == "mean"
                else heard.max()
            )
    return values


class KnnConfig(ConfigModel):
    """Training-free (W)kNN settings; distances are in encoded feature units."""

    name: str = Field(default="knn_matcher", pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    technologies: tuple[Literal["ble", "wifi"], ...] = Field(min_length=1)
    transmitter_ids: tuple[str, ...] = ()
    k: int = Field(default=3, ge=1, le=64)
    weighting: Literal["uniform", "inverse_distance"] = "inverse_distance"
    metric: Literal["euclidean", "manhattan"] = "euclidean"
    reference: Literal["point_mean", "samples"] = "point_mean"
    splits: tuple[str, ...] = ()
    aggregation: Literal["last", "mean", "max"] = "mean"
    window_s: float = Field(default=4.0, gt=0, le=600)
    rate_hz: float = Field(default=1.0, gt=0, le=100)
    latency_s: float = Field(default=0.0, ge=0, le=60)
    min_detected: int = Field(default=1, ge=1)
    distance_floor: float = Field(default=1e-6, gt=0)
    encoding: RssEncoding

    @model_validator(mode="after")
    def unique(self) -> Self:
        """No duplicated technologies or transmitters."""
        if len(set(self.technologies)) != len(self.technologies):
            raise ValueError("kNN technologies must be unique")
        if len(set(self.transmitter_ids)) != len(self.transmitter_ids):
            raise ValueError("kNN transmitter IDs must be unique")
        return self


class KnnMatcher(PositionModel):
    """kNN / weighted kNN against a radio map; no parameter is learnt from any data."""

    label = "kNN matcher (training-free)"

    def __init__(self, config: KnnConfig, radio_map: RadioMap) -> None:
        self.config, self.map, self.name = config, radio_map, config.name
        self.ids = radio_map.select(config.technologies, config.transmitter_ids)
        if config.min_detected > len(self.ids):
            raise ConfigError("kNN min_detected exceeds the number of transmitters")
        columns = [radio_map.transmitter_ids.index(t) for t in self.ids]
        keep = (
            np.isin(radio_map.split, config.splits)
            if config.splits
            else np.ones(len(radio_map.split), dtype=bool)
        )
        rss = radio_map.rss_dbm[keep][:, columns]
        positions = radio_map.position_xy[keep]
        refs = radio_map.reference_ids[keep]
        if config.reference == "point_mean" and len(refs):
            order, inverse = np.unique(refs, return_inverse=True)
            means = np.full((len(order), len(columns)), np.nan)
            xy = np.zeros((len(order), 2))
            for g in range(len(order)):
                members = inverse == g
                block = rss[members]
                detected = ~np.isnan(block)
                counts = detected.sum(axis=0)
                sums = np.where(detected, block, 0.0).sum(axis=0)
                means[g] = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
                xy[g] = positions[members][0]
            rss, positions = means, xy
        if len(rss) < config.k:
            raise ConfigError(f"Radio map has {len(rss)} references, fewer than k={config.k}")
        self.positions = positions
        self.references = self._encode(rss)

    def _encode(self, rss: FloatArray) -> FloatArray:
        missing = np.isnan(rss)
        encoded = encode_rssi(
            np.where(missing, 0.0, rss), missing, self.config.encoding.as_thesisloc()
        )
        return np.asarray(encoded, dtype=np.float64)

    def input_spec(self) -> InputSpec:
        c = self.config
        return InputSpec(
            modalities=c.technologies,
            transmitter_ids=self.ids,
            window_s=c.window_s,
            rate_hz=c.rate_hz,
            latency_s=c.latency_s,
        )

    def model_card(self) -> ModelCard:
        return ModelCard(
            name=self.name,
            version="1",
            framework="knn_matcher",
            input=self.input_spec(),
            reference_data=(self.map.reference(),),
            description=f"{self.config.weighting} {self.config.metric} kNN, k={self.config.k}",
        )

    def preprocess(self, window: SensorWindow) -> Features:
        values = aggregate(window, self.config.technologies, self.ids, self.config.aggregation)
        trace = [Stage("aggregated_dbm", self.ids, tuple(float(v) for v in values))]
        detected = int((~np.isnan(values)).sum())
        if detected < self.config.min_detected:
            return Features(
                window.time_s,
                np.empty(0, np.float32),
                False,
                f"{detected} of {self.config.min_detected} transmitters",
                tuple(trace),
            )
        encoded = self._encode(values[None, :])[0].astype(np.float32)
        trace.append(Stage("encoded", self.ids, tuple(float(v) for v in encoded)))
        return Features(window.time_s, encoded, True, None, tuple(trace))

    def predict(self, features: Features) -> ModelOutput:
        if not features.valid:
            return self.invalid(features, features.reason or "invalid features")
        delta = self.references - features.vector.astype(np.float64)[None, :]
        distance = (
            np.sqrt((delta**2).sum(axis=1))
            if self.config.metric == "euclidean"
            else np.abs(delta).sum(axis=1)
        )
        nearest = np.argsort(distance, kind="stable")[: self.config.k]
        weights = (
            np.ones(len(nearest))
            if self.config.weighting == "uniform"
            else 1.0 / np.maximum(distance[nearest], self.config.distance_floor)
        )
        position = (weights[:, None] * self.positions[nearest]).sum(axis=0) / weights.sum()
        return ModelOutput(
            model=self.name,
            label=self.label,
            time_s=features.time_s,
            report_time_s=features.time_s + self.config.latency_s,
            valid=True,
            position_enu_m=(float(position[0]), float(position[1])),
        )


class MultilaterationConfig(ConfigModel):
    """Log-distance range inversion and Gauss-Newton multilateration settings."""

    name: str = Field(default="rss_multilateration", pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    technologies: tuple[Literal["ble", "wifi"], ...] = ("ble",)
    transmitter_ids: tuple[str, ...] = ()
    rss_at_d0: PhysicalParameter
    d0: PhysicalParameter
    path_loss_exponent: PhysicalParameter
    min_anchors: int = Field(default=3, ge=3)
    min_geometry_ratio: float = Field(default=0.05, gt=0, le=1)
    max_iterations: int = Field(default=10, ge=1, le=100)
    max_extrapolation_m: float = Field(default=50.0, gt=0, le=10_000)
    aggregation: Literal["last", "mean", "max"] = "mean"
    window_s: float = Field(default=2.0, gt=0, le=600)
    rate_hz: float = Field(default=1.0, gt=0, le=100)
    latency_s: float = Field(default=0.0, ge=0, le=60)

    @model_validator(mode="after")
    def units(self) -> Self:
        """dBm reference, metre distance and a positive exponent."""
        if (
            self.rss_at_d0.unit != "dBm"
            or self.d0.unit != "m"
            or self.path_loss_exponent.unit != "1"
        ):
            raise ValueError("Multilateration needs rss_at_d0 [dBm], d0 [m], exponent [1]")
        if self.d0.value <= 0 or self.path_loss_exponent.value <= 0:
            raise ValueError("d0 and the path-loss exponent must be positive")
        return self


class Multilateration(PositionModel):
    """RSS multilateration reusing the ``thesisloc`` helpers unchanged."""

    label = "RSS multilateration"

    def __init__(self, config: MultilaterationConfig, radio_map: RadioMap) -> None:
        self.config, self.map, self.name = config, radio_map, config.name
        self.ids = radio_map.select(config.technologies, config.transmitter_ids)
        self.anchors = np.array([radio_map.transmitter_xy[t] for t in self.ids], dtype=np.float64)

    def input_spec(self) -> InputSpec:
        c = self.config
        return InputSpec(
            modalities=c.technologies,
            transmitter_ids=self.ids,
            window_s=c.window_s,
            rate_hz=c.rate_hz,
            latency_s=c.latency_s,
        )

    def model_card(self) -> ModelCard:
        c = self.config
        return ModelCard(
            name=self.name,
            version="1",
            framework="multilateration",
            input=self.input_spec(),
            reference_data=(self.map.reference(),),
            description=(
                f"log-distance inversion RSS(d0)={c.rss_at_d0.value} dBm, "
                f"d0={c.d0.value} m, n={c.path_loss_exponent.value}"
            ),
        )

    def preprocess(self, window: SensorWindow) -> Features:
        c = self.config
        values = aggregate(window, c.technologies, self.ids, c.aggregation)
        heard = ~np.isnan(values)
        trace = [Stage("aggregated_dbm", self.ids, tuple(float(v) for v in values))]
        if int(heard.sum()) < c.min_anchors:
            return Features(
                window.time_s,
                np.empty(0, np.float32),
                False,
                f"{int(heard.sum())} of {c.min_anchors} anchors",
                tuple(trace),
            )
        anchors = self.anchors[heard]
        centred = anchors - anchors.mean(axis=0)
        singular = np.linalg.svd(centred, compute_uv=False)
        if singular[0] == 0 or singular[-1] / singular[0] < c.min_geometry_ratio:
            return Features(
                window.time_s,
                np.empty(0, np.float32),
                False,
                "anchor geometry too close to collinear",
                tuple(trace),
            )
        ranges = np.array(
            [
                invert_rss_to_distance_m(
                    float(v), c.rss_at_d0.value, c.d0.value, c.path_loss_exponent.value
                )
                for v in values[heard]
            ]
        )
        trace.append(
            Stage("ranges_m", tuple(np.asarray(self.ids)[heard]), tuple(float(r) for r in ranges))
        )
        vector = np.concatenate((heard.astype(np.float64), np.where(heard, values, 0.0))).astype(
            np.float32
        )
        return Features(window.time_s, vector, True, None, tuple(trace))

    def predict(self, features: Features) -> ModelOutput:
        if not features.valid:
            return self.invalid(features, features.reason or "invalid features")
        c = self.config
        n = len(self.ids)
        heard = features.vector[:n] > 0.5
        values = features.vector[n:].astype(np.float64)[heard]
        ranges = np.array(
            [
                invert_rss_to_distance_m(
                    float(v), c.rss_at_d0.value, c.d0.value, c.path_loss_exponent.value
                )
                for v in values
            ]
        )
        position = np.asarray(
            multilaterate(self.anchors[heard], ranges, max_iterations=c.max_iterations),
            dtype=np.float64,
        )
        if position.shape != (2,) or not np.isfinite(position).all():
            return self.invalid(features, "multilateration did not converge to a finite position")
        # The unchanged Gauss-Newton has no damping; biased ranges can send it far away.
        low = self.anchors[heard].min(axis=0) - c.max_extrapolation_m
        high = self.anchors[heard].max(axis=0) + c.max_extrapolation_m
        if (position < low).any() or (position > high).any():
            return self.invalid(features, "multilateration diverged beyond the anchor extent")
        return ModelOutput(
            model=self.name,
            label=self.label,
            time_s=features.time_s,
            report_time_s=features.time_s + c.latency_s,
            valid=True,
            position_enu_m=(float(position[0]), float(position[1])),
        )
