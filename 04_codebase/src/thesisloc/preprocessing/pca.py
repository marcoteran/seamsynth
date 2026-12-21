"""PCA representation baseline for EXP-ML-07."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA


@dataclass
class PCABaseline:
    """Config-driven PCA wrapper with deterministic randomized SVD support."""

    n_components: int
    whiten: bool
    svd_solver: str
    seed: int
    model: PCA | None = None

    @classmethod
    def from_config(cls, config: dict, seed: int) -> PCABaseline:
        return cls(
            n_components=int(config["n_components"]),
            whiten=bool(config["whiten"]),
            svd_solver=str(config["svd_solver"]),
            seed=int(seed),
        )

    def fit_transform(self, values: np.ndarray) -> np.ndarray:
        self.model = PCA(
            n_components=min(self.n_components, values.shape[0], values.shape[1]),
            whiten=self.whiten,
            svd_solver=self.svd_solver,
            random_state=self.seed,
        )
        return self.model.fit_transform(values).astype(np.float32)

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("PCA baseline must be fitted before transform")
        return self.model.transform(values).astype(np.float32)
