"""Magnetic-field feature extraction, denoising, and conditioning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pywt

from .conditioning import Conditioner, smooth_sequences


def magnetic_features(values: np.ndarray, config: dict) -> np.ndarray:
    """Derive configured magnetic components from the nine UCI sensor fields.

    Input columns are magnetometer xyz, linear-acceleration xyz, and Android
    orientation azimuth/pitch/roll in degrees. Horizontal and vertical fields
    use pitch/roll; normalized absolute components are orientation-invariant.
    """
    raw = np.asarray(values, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 9:
        raise ValueError("magnetic input must have nine sensor columns")
    magnetic = raw[:, :3]
    pitch = np.deg2rad(raw[:, 7])
    roll = np.deg2rad(raw[:, 8])
    magnitude = np.linalg.norm(magnetic, axis=1)
    vertical = (
        -magnetic[:, 0] * np.sin(pitch)
        + magnetic[:, 1] * np.sin(roll) * np.cos(pitch)
        + magnetic[:, 2] * np.cos(roll) * np.cos(pitch)
    )
    horizontal = np.sqrt(np.maximum(magnitude**2 - vertical**2, 0.0))
    epsilon = float(config["epsilon"])
    blocks: list[np.ndarray] = []
    for name in config["features"]:
        if name == "raw_axes":
            blocks.append(magnetic)
        elif name == "magnitude":
            blocks.append(magnitude[:, None])
        elif name == "horizontal":
            blocks.append(horizontal[:, None])
        elif name == "vertical":
            blocks.append(vertical[:, None])
        elif name == "orientation_invariant":
            denominator = np.maximum(magnitude, epsilon)
            blocks.append(
                np.column_stack(
                    (magnitude, horizontal / denominator, np.abs(vertical) / denominator)
                )
            )
        else:
            raise ValueError(f"unknown magnetic feature block {name!r}")
    if not blocks:
        raise ValueError("at least one magnetic feature block is required")
    return np.column_stack(blocks).astype(np.float32)


def wavelet_denoise_sequences(
    values: np.ndarray,
    sequence_ids: np.ndarray,
    config: dict,
) -> np.ndarray:
    """Optional db4-style wavelet shrinkage, independently per trajectory."""
    if not bool(config["enabled"]):
        return np.asarray(values, dtype=np.float32).copy()
    wavelet = pywt.Wavelet(str(config["wavelet"]))
    requested_level = int(config["level"])
    threshold_scale = float(config["threshold_scale"])
    output = np.asarray(values, dtype=np.float64).copy()
    ids = np.asarray(sequence_ids)
    for sequence_id in np.unique(ids):
        indices = np.flatnonzero(ids == sequence_id)
        for column in range(output.shape[1]):
            signal = output[indices, column]
            max_level = pywt.dwt_max_level(len(signal), wavelet.dec_len)
            level = min(requested_level, max_level)
            if level < 1:
                continue
            coeffs = pywt.wavedec(signal, wavelet, level=level, mode="symmetric")
            detail = coeffs[-1]
            sigma = np.median(np.abs(detail - np.median(detail))) / 0.6745
            threshold = threshold_scale * sigma * np.sqrt(2.0 * np.log(max(len(signal), 2)))
            if not np.isfinite(threshold) or threshold <= np.finfo(float).eps:
                continue
            filtered = [coeffs[0]] + [pywt.threshold(c, threshold, mode="soft") for c in coeffs[1:]]
            reconstructed = pywt.waverec(filtered, wavelet, mode="symmetric")
            output[indices, column] = reconstructed[: len(signal)]
    return output.astype(np.float32)


@dataclass
class MagneticPreprocessor:
    """Fitted magnetic DSP pipeline."""

    config: dict
    conditioner: Conditioner | None = None

    def _features(self, values: np.ndarray, sequence_ids: np.ndarray) -> np.ndarray:
        derived = magnetic_features(values, self.config)
        denoised = wavelet_denoise_sequences(
            derived, sequence_ids, self.config["wavelet_denoising"]
        )
        return smooth_sequences(denoised, sequence_ids, self.config["smoothing"])

    def fit_transform(self, values: np.ndarray, sequence_ids: np.ndarray) -> np.ndarray:
        features = self._features(values, sequence_ids)
        self.conditioner = Conditioner.from_config(self.config["conditioning"])
        return self.conditioner.fit_transform(features)

    def transform(self, values: np.ndarray, sequence_ids: np.ndarray) -> np.ndarray:
        if self.conditioner is None:
            raise RuntimeError("magnetic preprocessor must be fitted before transform")
        return self.conditioner.transform(self._features(values, sequence_ids))
