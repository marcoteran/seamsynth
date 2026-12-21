"""Headless point-map QA; no calibration, estimator performance or evidence promotion."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from thesisim.render.world import _scene
from thesisim.rf.config import Transmitter
from thesisim.rf.placement import geometric_dop
from thesisim.rf.propagation import FloatArray
from thesisim.rf.stochastic import ReceiverProfile
from thesisim.world.composition import World


def write_qa(
    root: Path,
    world: World,
    points: FloatArray,
    means: FloatArray,
    magnetic: FloatArray,
    radios: tuple[Transmitter, ...],
    receiver: ReceiverProfile,
) -> None:
    """Plot sampled deterministic fields with walls; keep unsampled areas blank.

    Coverage and GDOP use the first declared receiver, baseline session and
    deterministic mean only. GDOP is equal-unit-range-noise horizontal geometry,
    not RSS localization precision. Infinite GDOP is stored, masked in figures.
    """
    root.mkdir()
    response = receiver.gain.value * means + receiver.offset.value
    floors = np.array(
        [
            receiver.ble_sensitivity.value
            if tx.technology == "ble"
            else receiver.wifi_sensitivity.value
            for tx in radios
        ]
    )
    visible = response >= floors
    coverage = visible.sum(axis=1)
    best = np.where(coverage > 0, np.argmax(np.where(visible, response, -np.inf), axis=1), np.nan)
    tx_positions = np.array([tx.position_enu_m for tx in radios])
    gdop = np.array(
        [
            geometric_dop(tx_positions[mask], point[None, :])[0]
            for point, mask in zip(points, visible, strict=True)
        ]
    )
    magnitude = np.linalg.norm(magnetic, axis=1)
    np.savez_compressed(
        root / "maps.npz",
        position_enu_m=points,
        coverage_count=coverage,
        best_server_index=best,
        transmitter_ids=np.array([tx.id for tx in radios]),
        geometric_dop=gdop,
        magnetic_magnitude_ut=magnitude,
    )
    fig = Figure(figsize=(12, 10), layout="constrained")
    FigureCanvasAgg(fig)
    for ax, values, title, unit in zip(
        fig.subplots(2, 2).ravel(),
        (best, coverage, gdop, magnitude),
        (
            "Best detected server (index in maps.npz)",
            "Deterministic mean above sensitivity",
            "Unit-range horizontal GDOP (finite only)",
            "Magnetic field at t = 0 s",
        ),
        ("Transmitter index", "Transmitter count", "Dimensionless", "Magnitude (microtesla)"),
        strict=True,
    ):
        _scene(ax, world, detail=False)
        valid = np.isfinite(values)
        scatter = ax.scatter(
            points[valid, 0], points[valid, 1], c=values[valid], s=15, cmap="viridis", zorder=4
        )
        if (~valid).any():
            ax.scatter(
                points[~valid, 0], points[~valid, 1], color="#909090", marker="x", s=12, zorder=4
            )
        fig.colorbar(scatter, ax=ax, label=unit, shrink=0.75)
        ax.set(title=title, xlabel="East (m)", ylabel="North (m)", aspect="equal")
    fig.suptitle(
        "SYNTHETIC E0: baseline point maps; no field calibration\nFirst receiver; no stochastic noise/body loss; gray = unavailable/singular",
        fontsize=12,
    )
    fig.savefig(root / "overview.png", dpi=130)
    fig.clear()
    for j, tx in enumerate(radios):
        fig = Figure(figsize=(7, 6), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        _scene(ax, world, detail=False)
        scatter = ax.scatter(
            points[:, 0], points[:, 1], c=means[:, j], s=18, zorder=4, cmap="viridis"
        )
        ax.scatter(*tx.position_enu_m[:2], marker="*", s=100, color="red", zorder=5)
        fig.colorbar(scatter, ax=ax, label="Deterministic mean RSS (dBm)", shrink=0.75)
        ax.set(
            title=f"SYNTHETIC E0: {tx.id}, {tx.band}\nSampled field, baseline session",
            xlabel="East (m)",
            ylabel="North (m)",
            aspect="equal",
        )
        fig.savefig(root / f"rss_{tx.id}.png", dpi=120)
        fig.clear()
