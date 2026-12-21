"""CORAL alignment, latent diagnostics, and seeded low-label sampling."""

from __future__ import annotations

import hashlib

import numpy as np
import torch


def coral_loss(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Deep CORAL covariance discrepancy in a shared latent space."""
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
        raise ValueError("CORAL inputs must be two matrices with equal feature width")
    source_centered = source - source.mean(dim=0, keepdim=True)
    target_centered = target - target.mean(dim=0, keepdim=True)
    source_cov = source_centered.T @ source_centered / max(len(source) - 1, 1)
    target_cov = target_centered.T @ target_centered / max(len(target) - 1, 1)
    dimension = source.shape[1]
    return torch.sum((source_cov - target_cov) ** 2) / (4.0 * dimension**2)


def coral_distance(source: np.ndarray, target: np.ndarray) -> float:
    """CORAL covariance distance for reporting, evaluated in PyTorch."""
    source_tensor = torch.as_tensor(source, dtype=torch.float64)
    target_tensor = torch.as_tensor(target, dtype=torch.float64)
    source_centered = source_tensor - source_tensor.mean(dim=0, keepdim=True)
    target_centered = target_tensor - target_tensor.mean(dim=0, keepdim=True)
    source_cov = source_centered.T @ source_centered / max(len(source_tensor) - 1, 1)
    target_cov = target_centered.T @ target_centered / max(len(target_tensor) - 1, 1)
    return float(torch.linalg.matrix_norm(source_cov - target_cov, ord="fro"))


def _rbf_mmd(source: np.ndarray, target: np.ndarray, bandwidth: float) -> float:
    source_tensor = torch.as_tensor(source, dtype=torch.float64)
    target_tensor = torch.as_tensor(target, dtype=torch.float64)

    def kernel(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        squared = torch.cdist(left, right).pow(2)
        return torch.exp(-squared / (2.0 * bandwidth**2))

    value = (
        kernel(source_tensor, source_tensor).mean()
        + kernel(target_tensor, target_tensor).mean()
        - 2.0 * kernel(source_tensor, target_tensor).mean()
    )
    return float(value)


def latent_alignment_metrics(
    source: np.ndarray,
    target: np.ndarray,
    config: dict,
    seed: int,
) -> dict[str, float]:
    """Report covariance and RBF-MMD distances on seeded bounded samples."""
    rng = np.random.default_rng(seed)
    max_samples = int(config["max_samples"])
    source_idx = rng.choice(len(source), min(len(source), max_samples), replace=False)
    target_idx = rng.choice(len(target), min(len(target), max_samples), replace=False)
    sampled_source = np.asarray(source[source_idx], dtype=np.float64)
    sampled_target = np.asarray(target[target_idx], dtype=np.float64)
    return {
        "coral_distance": coral_distance(sampled_source, sampled_target),
        "mmd_rbf": _rbf_mmd(sampled_source, sampled_target, float(config["mmd_bandwidth"])),
        "source_samples": float(len(sampled_source)),
        "target_samples": float(len(sampled_target)),
    }


def label_subset_indices(
    labels: np.ndarray | None,
    n_samples: int,
    fraction: float,
    seed: int,
    min_samples: int,
) -> np.ndarray:
    """Select a deterministic target-label subset, stratified when labels exist."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("label fraction must be in (0, 1]")
    desired = min(n_samples, max(int(round(n_samples * fraction)), int(min_samples)))
    if labels is None:
        rng = np.random.default_rng(seed)
        return np.sort(rng.permutation(n_samples)[:desired])
    y = np.asarray(labels)
    per_class: list[np.ndarray] = []
    for label in np.unique(y):
        members = np.flatnonzero(y == label)
        digest = hashlib.sha256(f"{seed}::{label}".encode()).digest()
        class_seed = int.from_bytes(digest[:8], "big")
        per_class.append(np.random.default_rng(class_seed).permutation(members))
    ordering: list[int] = []
    offset = 0
    while len(ordering) < n_samples:
        added = False
        for members in per_class:
            if offset < len(members):
                ordering.append(int(members[offset]))
                added = True
        if not added:
            break
        offset += 1
    return np.sort(np.asarray(ordering[:desired], dtype=int))
