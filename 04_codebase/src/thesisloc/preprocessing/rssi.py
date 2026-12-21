"""UJIIndoorLoc missing-RSSI encodings and conditioning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .conditioning import Conditioner, smooth_sequences


def encode_rssi(values: np.ndarray, missing_mask: np.ndarray, config: dict) -> np.ndarray:
    """Map +100 missing entries below sensitivity, then apply an RSS encoding."""
    x = np.asarray(values, dtype=np.float64).copy()
    missing = np.asarray(missing_mask, dtype=bool)
    if x.shape != missing.shape:
        raise ValueError("RSSI values and missing_mask must have equal shape")
    floor_dbm = float(config["sensitivity_floor_dbm"])
    margin_db = float(config["below_floor_margin_db"])
    replacement = floor_dbm - margin_db
    x[missing] = replacement
    encoding = str(config["encoding"])
    if encoding == "sentinel":
        return x.astype(np.float32)
    c_dbm = float(config["c_dbm"])
    normalized = np.clip((x - c_dbm) / (-c_dbm), 0.0, 1.0)
    if encoding == "powed":
        return np.power(normalized, float(config["beta"])).astype(np.float32)
    if encoding == "exponential":
        alpha = float(config["alpha"])
        if alpha <= 0:
            raise ValueError("RSSI exponential alpha must be positive")
        numerator = np.exp((x - c_dbm) / alpha)
        denominator = np.exp((-c_dbm) / alpha)
        return (numerator / denominator).astype(np.float32)
    raise ValueError(f"unknown RSSI encoding {encoding!r}")


@dataclass
class RSSIPreprocessor:
    """Fitted RSSI preprocessing pipeline."""

    config: dict
    conditioner: Conditioner | None = None

    def fit_transform(
        self,
        values: np.ndarray,
        missing_mask: np.ndarray,
        sequence_ids: np.ndarray,
    ) -> np.ndarray:
        encoded = encode_rssi(values, missing_mask, self.config)
        smoothed = smooth_sequences(encoded, sequence_ids, self.config["smoothing"])
        self.conditioner = Conditioner.from_config(self.config["conditioning"])
        return self.conditioner.fit_transform(smoothed)

    def transform(
        self,
        values: np.ndarray,
        missing_mask: np.ndarray,
        sequence_ids: np.ndarray,
    ) -> np.ndarray:
        if self.conditioner is None:
            raise RuntimeError("RSSI preprocessor must be fitted before transform")
        encoded = encode_rssi(values, missing_mask, self.config)
        smoothed = smooth_sequences(encoded, sequence_ids, self.config["smoothing"])
        return self.conditioner.transform(smoothed)
