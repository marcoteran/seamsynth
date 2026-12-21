"""CPU-friendly denoising, stacked, and variational autoencoders for EXP-ML-07."""

from __future__ import annotations

import copy
import hashlib
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def seed_torch(seed: int, deterministic: bool) -> None:
    """Seed NumPy/PyTorch and request deterministic CPU kernels."""
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def _activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"unknown activation {name!r}")


class LocalizationAutoencoder(nn.Module):
    """Modality adapter + shared latent encoder + localization task heads."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims: list[int],
        model_type: str,
        activation: str,
        dropout: float,
        n_buildings: int,
        n_floors: int,
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims must be non-empty")
        if model_type not in {"dae", "stacked", "vae"}:
            raise ValueError(f"unknown autoencoder model_type {model_type!r}")
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.model_type = model_type
        self.input_adapter = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            _activation(activation),
            nn.Dropout(dropout),
        )
        shared: list[nn.Module] = []
        for before, after in zip(hidden_dims[:-1], hidden_dims[1:]):
            shared.extend([nn.Linear(before, after), _activation(activation), nn.Dropout(dropout)])
        self.shared_encoder = nn.Sequential(*shared) if shared else nn.Identity()
        self.latent_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.latent_logvar = nn.Linear(hidden_dims[-1], latent_dim) if model_type == "vae" else None
        decoder: list[nn.Module] = []
        reversed_dims = [latent_dim, *reversed(hidden_dims)]
        for before, after in zip(reversed_dims[:-1], reversed_dims[1:]):
            decoder.extend([nn.Linear(before, after), _activation(activation)])
        decoder.append(nn.Linear(hidden_dims[0], input_dim))
        self.decoder = nn.Sequential(*decoder)
        self.position_head = nn.Linear(latent_dim, 2)
        self.building_head = nn.Linear(latent_dim, max(int(n_buildings), 1))
        self.floor_head = nn.Linear(latent_dim, max(int(n_floors), 1))

    def encode_distribution(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden = self.shared_encoder(self.input_adapter(values))
        mean = self.latent_mu(hidden)
        logvar = self.latent_logvar(hidden) if self.latent_logvar is not None else None
        return mean, logvar

    def encode(self, values: torch.Tensor) -> torch.Tensor:
        """Deterministic encoder-only inference feature vector."""
        return self.encode_distribution(values)[0]

    def forward(self, values: torch.Tensor) -> dict[str, torch.Tensor | None]:
        mean, logvar = self.encode_distribution(values)
        if logvar is not None and self.training:
            latent = mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)
        else:
            latent = mean
        return {
            "reconstruction": self.decoder(latent),
            "latent": latent,
            "mean": mean,
            "logvar": logvar,
            "position": self.position_head(latent),
            "building_logits": self.building_head(latent),
            "floor_logits": self.floor_head(latent),
        }


@dataclass
class EmpiricalMissingnessCorruptor:
    """Corrupt RSSI batches with complete masks sampled from real scans."""

    mask_pool: torch.Tensor
    fill_values: torch.Tensor
    seed: int
    probability: float
    _generator: torch.Generator | None = None

    @classmethod
    def from_arrays(
        cls,
        mask_pool: np.ndarray,
        fill_values: np.ndarray,
        seed: int,
        probability: float,
    ) -> EmpiricalMissingnessCorruptor:
        return cls(
            mask_pool=torch.as_tensor(mask_pool, dtype=torch.bool),
            fill_values=torch.as_tensor(fill_values, dtype=torch.float32),
            seed=int(seed),
            probability=float(probability),
        )

    def __post_init__(self) -> None:
        if self.mask_pool.ndim != 2:
            raise ValueError("empirical mask pool must be two-dimensional")
        if self.fill_values.shape != (self.mask_pool.shape[1],):
            raise ValueError("fill_values must have one value per input feature")
        self._generator = torch.Generator().manual_seed(self.seed)

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        if self._generator is None:
            raise RuntimeError("corruptor generator is not initialized")
        rows = torch.randint(len(self.mask_pool), (len(batch),), generator=self._generator)
        masks = self.mask_pool[rows]
        if self.probability < 1.0:
            apply = torch.rand(masks.shape, generator=self._generator) < self.probability
            masks = masks & apply
        return torch.where(masks, self.fill_values.expand_as(batch), batch)


def empirical_missing_fill(values: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Infer the conditioned missing value per feature from real missing cells."""
    x = np.asarray(values, dtype=np.float64)
    missing = np.asarray(masks, dtype=bool)
    fill = np.zeros(x.shape[1], dtype=np.float32)
    for column in range(x.shape[1]):
        observed_missing = x[missing[:, column], column]
        fill[column] = float(np.median(observed_missing)) if len(observed_missing) else 0.0
    return fill


def clone_autoencoder(model: LocalizationAutoencoder) -> LocalizationAutoencoder:
    """Deep-copy a pretrained model for an independent adaptation regime."""
    return copy.deepcopy(model)


def transfer_shared_encoder(
    source: LocalizationAutoencoder,
    target: LocalizationAutoencoder,
) -> None:
    """Copy modality-independent encoder weights, leaving adapters/heads fresh."""
    target.shared_encoder.load_state_dict(source.shared_encoder.state_dict())
    target.latent_mu.load_state_dict(source.latent_mu.state_dict())
    if source.latent_logvar is not None and target.latent_logvar is not None:
        target.latent_logvar.load_state_dict(source.latent_logvar.state_dict())


def encoder_fingerprint(model: LocalizationAutoencoder) -> dict[str, float | str]:
    """Hash and norm the representation path so weight transfer is provable.

    The shared fingerprint covers the modality-independent path copied by
    :func:`transfer_shared_encoder` (shared encoder, latent mean, latent
    logvar); the input adapter is normed separately because cross-modality
    transfer legitimately re-initializes it.
    """
    shared_digest = hashlib.sha256()
    shared_square_sum = 0.0
    modules: list[nn.Module] = [model.shared_encoder, model.latent_mu]
    if model.latent_logvar is not None:
        modules.append(model.latent_logvar)
    for module in modules:
        state = module.state_dict()
        for key in sorted(state):
            tensor = state[key].detach().cpu().to(torch.float32)
            shared_digest.update(key.encode("utf-8"))
            shared_digest.update(tensor.numpy().tobytes())
            shared_square_sum += float(tensor.pow(2).sum())
    adapter_square_sum = sum(
        float(parameter.detach().cpu().to(torch.float32).pow(2).sum())
        for parameter in model.input_adapter.parameters()
    )
    return {
        "shared_sha256": shared_digest.hexdigest(),
        "shared_l2_norm": math.sqrt(shared_square_sum),
        "input_adapter_l2_norm": math.sqrt(adapter_square_sum),
    }


def set_encoder_trainable(
    model: LocalizationAutoencoder,
    trainable: bool,
    include_input_adapter: bool = True,
) -> None:
    """Freeze/unfreeze the representation path for head-only adaptation."""
    modules: list[nn.Module] = [model.shared_encoder, model.latent_mu]
    if include_input_adapter:
        modules.append(model.input_adapter)
    if model.latent_logvar is not None:
        modules.append(model.latent_logvar)
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = trainable


def effective_epochs(
    epochs: int,
    n_samples: int,
    batch_size: int,
    min_total_steps: int,
) -> int:
    """Equalize optimizer-step budgets across arms of very different sizes.

    Fixed epoch counts silently starve small labeled subsets (20 samples at
    batch 128 is one step per epoch), so arms are compared at a pre-registered
    minimum number of gradient steps instead.
    """
    if min_total_steps <= 0:
        return int(epochs)
    batches_per_epoch = max(1, math.ceil(n_samples / max(1, batch_size)))
    return max(int(epochs), math.ceil(min_total_steps / batches_per_epoch))


def _tensor_or_default(
    values: np.ndarray | None,
    length: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    if values is None:
        return torch.zeros(length, dtype=dtype)
    return torch.as_tensor(values, dtype=dtype)


def train_autoencoder(
    model: LocalizationAutoencoder,
    features: np.ndarray,
    positions: np.ndarray,
    building: np.ndarray | None,
    floor: np.ndarray | None,
    config: dict,
    seed: int,
    corruptor: EmpiricalMissingnessCorruptor | None = None,
    source_features_for_coral: np.ndarray | None = None,
    source_latent_for_coral: np.ndarray | None = None,
) -> list[dict[str, float]]:
    """Train reconstruction and task heads, returning per-epoch loss logs."""
    from ..transfer.domain_adaptation import coral_loss

    seed_torch(seed, bool(config["deterministic"]))
    model.train()
    x = torch.as_tensor(features, dtype=torch.float32)
    y_position = torch.as_tensor(positions, dtype=torch.float32)
    y_building = _tensor_or_default(building, len(x), torch.long)
    y_floor = _tensor_or_default(floor, len(x), torch.long)
    dataset = TensorDataset(x, y_position, y_building, y_floor)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        generator=generator,
        drop_last=False,
    )
    source_tensor = (
        torch.as_tensor(source_features_for_coral, dtype=torch.float32)
        if source_features_for_coral is not None
        else None
    )
    source_latent_tensor = (
        torch.as_tensor(source_latent_for_coral, dtype=torch.float32)
        if source_latent_for_coral is not None
        else None
    )
    if source_tensor is not None and source_latent_tensor is not None:
        raise ValueError("provide raw source features or source latent values, not both")
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    weights = config["loss_weights"]
    n_epochs = effective_epochs(
        int(config["epochs"]),
        len(x),
        int(config["batch_size"]),
        int(config.get("min_total_steps", 0)),
    )
    history: list[dict[str, float]] = []
    for epoch in range(n_epochs):
        totals = {
            name: 0.0
            for name in ("total", "reconstruction", "position", "building", "floor", "kl", "coral")
        }
        n_batches = 0
        for batch_x, batch_position, batch_building, batch_floor in loader:
            optimizer.zero_grad(set_to_none=True)
            corrupted = corruptor(batch_x) if corruptor is not None else batch_x
            output = model(corrupted)
            reconstruction = nn.functional.mse_loss(output["reconstruction"], batch_x)
            position_loss = nn.functional.mse_loss(output["position"], batch_position)
            building_loss = (
                nn.functional.cross_entropy(output["building_logits"], batch_building)
                if building is not None
                else torch.zeros((), dtype=torch.float32)
            )
            floor_loss = (
                nn.functional.cross_entropy(output["floor_logits"], batch_floor)
                if floor is not None
                else torch.zeros((), dtype=torch.float32)
            )
            if output["logvar"] is None:
                kl_loss = torch.zeros((), dtype=torch.float32)
            else:
                mean = output["mean"]
                logvar = output["logvar"]
                kl_loss = -0.5 * torch.mean(1.0 + logvar - mean.pow(2) - logvar.exp())
            coral_value = torch.zeros((), dtype=torch.float32)
            if source_tensor is not None and float(weights["coral"]) > 0.0:
                source_indices = torch.randint(
                    len(source_tensor), (len(batch_x),), generator=generator
                )
                coral_value = coral_loss(
                    model.encode(source_tensor[source_indices]), output["latent"]
                )
            elif source_latent_tensor is not None and float(weights["coral"]) > 0.0:
                source_indices = torch.randint(
                    len(source_latent_tensor), (len(batch_x),), generator=generator
                )
                coral_value = coral_loss(source_latent_tensor[source_indices], output["latent"])
            loss = (
                float(weights["reconstruction"]) * reconstruction
                + float(weights["position"]) * position_loss
                + float(weights["building"]) * building_loss
                + float(weights["floor"]) * floor_loss
                + float(weights["kl"]) * kl_loss
                + float(weights["coral"]) * coral_value
            )
            loss.backward()
            optimizer.step()
            n_batches += 1
            for name, value in (
                ("total", loss),
                ("reconstruction", reconstruction),
                ("position", position_loss),
                ("building", building_loss),
                ("floor", floor_loss),
                ("kl", kl_loss),
                ("coral", coral_value),
            ):
                totals[name] += float(value.detach())
        history.append(
            {
                "epoch": float(epoch + 1),
                **{name: value / n_batches for name, value in totals.items()},
            }
        )
    return history


def encode_array(
    model: LocalizationAutoencoder,
    features: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    """Run deterministic encoder-only inference."""
    model.eval()
    batches: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            values = torch.as_tensor(features[start : start + batch_size], dtype=torch.float32)
            batches.append(model.encode(values).cpu().numpy())
    return np.vstack(batches).astype(np.float32)


def predict_array(
    model: LocalizationAutoencoder,
    features: np.ndarray,
    batch_size: int,
) -> dict[str, np.ndarray]:
    """Predict normalized position plus optional building/floor classes."""
    model.eval()
    position: list[np.ndarray] = []
    building: list[np.ndarray] = []
    floor: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            values = torch.as_tensor(features[start : start + batch_size], dtype=torch.float32)
            output = model(values)
            position.append(output["position"].cpu().numpy())
            building.append(output["building_logits"].argmax(dim=1).cpu().numpy())
            floor.append(output["floor_logits"].argmax(dim=1).cpu().numpy())
    return {
        "position": np.vstack(position),
        "building": np.concatenate(building),
        "floor": np.concatenate(floor),
    }


def encoder_inference_time_ms(
    model: LocalizationAutoencoder,
    features: np.ndarray,
    batch_size: int,
    repeats: int,
) -> dict[str, float]:
    """Measure encoder-only wall time after one untimed warm-up."""
    sample = torch.as_tensor(features[:batch_size], dtype=torch.float32)
    model.eval()
    with torch.inference_mode():
        _ = model.encode(sample)
        durations = []
        for _ in range(repeats):
            started = time.perf_counter()
            _ = model.encode(sample)
            durations.append((time.perf_counter() - started) * 1000.0 / len(sample))
    return {
        "mean_ms_per_sample": float(np.mean(durations)),
        "std_ms_per_sample": float(np.std(durations)),
        "repeats": float(repeats),
    }


def model_metadata(model: LocalizationAutoencoder) -> dict[str, Any]:
    """Machine-readable architecture and trainable-parameter count."""
    return {
        "model_type": model.model_type,
        "input_dim": model.input_dim,
        "latent_dim": model.latent_dim,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
