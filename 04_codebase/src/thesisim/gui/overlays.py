"""Canvas heatmap-overlay controls (REQ-GUI-025): kind, transmitter, opacity and legend.

The raster is computed headlessly by ``thesisim.render.overlay.overlay_raster`` in a worker
thread and cached per (kind, transmitter); this module only colours and places it.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pyqtgraph as pg  # type: ignore[import-untyped]
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSlider, QWidget

from thesisim.render.overlay import OverlayKind, OverlayRaster
from thesisim.render.scene import PlaybackScene

KIND_LABELS: tuple[tuple[str, OverlayKind | None], ...] = (
    ("No overlay", None),
    ("RSS of one transmitter", "rss"),
    ("Coverage (transmitters above sensitivity)", "coverage"),
    ("GNSS quality (σ scale)", "gnss_quality"),
    ("Magnetic magnitude |B|", "magnetic"),
)
COLORMAP = "viridis"
"""Perceptually uniform, colorblind-safe colormap of every overlay."""


def overlay_rgba(raster: OverlayRaster, opacity: float) -> npt.NDArray[np.ubyte]:
    """``(east, north, 4)`` RGBA bytes for ``pg.ImageItem``; NaN cells are transparent."""
    values = raster.values
    low, high = raster.finite_range
    span = high - low if np.isfinite(high - low) and high > low else 1.0
    scaled = np.where(np.isfinite(values), (values - low) / span, 0.0)
    rgba = pg.colormap.get(COLORMAP).map(np.clip(scaled, 0.0, 1.0).ravel(), mode="byte")
    rgba = np.asarray(rgba, dtype=np.ubyte).reshape(*values.shape, 4)
    rgba[..., 3] = np.where(np.isfinite(values), int(round(255 * opacity)), 0)
    return np.ascontiguousarray(np.transpose(rgba, (1, 0, 2)))


class OverlayBar(QWidget):
    """One row above the canvas: overlay kind, transmitter, opacity and the legend text."""

    requested = Signal(object, object)
    """``(kind: OverlayKind | None, transmitter_id: str | None)``."""
    opacity_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.kind = QComboBox()
        for text, kind in KIND_LABELS:
            self.kind.addItem(text, kind)
        self.kind.setToolTip(
            "Heatmap of a hidden generator field of the saved project (synthetic E0): mean RSS "
            "of one transmitter [dBm], coverage count, GNSS σ scale [× nominal] or |B| [µT]. "
            "Estimators never see these fields."
        )
        self.transmitter = QComboBox()
        self.transmitter.setToolTip("Transmitter of the RSS overlay.")
        self.transmitter.setEnabled(False)
        self.opacity = QSlider()
        self.opacity.setOrientation(pg.QtCore.Qt.Orientation.Horizontal)
        self.opacity.setRange(10, 100)
        self.opacity.setValue(70)
        self.opacity.setFixedWidth(110)
        self.opacity.setToolTip("Overlay opacity, 10–100 %.")
        self.legend = QLabel("")
        self.legend.setStyleSheet("font-size: 8pt;")
        self.legend.setWordWrap(True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.addWidget(QLabel("Overlay:"))
        layout.addWidget(self.kind)
        layout.addWidget(self.transmitter)
        layout.addWidget(QLabel("Opacity"))
        layout.addWidget(self.opacity)
        layout.addWidget(self.legend, 1)
        self.kind.currentIndexChanged.connect(self._changed)
        self.transmitter.currentIndexChanged.connect(self._changed)
        self.opacity.valueChanged.connect(lambda v: self.opacity_changed.emit(v / 100))

    def set_scene(self, scene: PlaybackScene) -> None:
        """Reset to "No overlay" and list the scene's transmitters."""
        self.kind.blockSignals(True)
        self.transmitter.blockSignals(True)
        self.kind.setCurrentIndex(0)
        self.transmitter.clear()
        for tx in scene.transmitters:
            self.transmitter.addItem(f"{tx.id} ({tx.technology})", tx.id)
        self.transmitter.setEnabled(False)
        self.kind.blockSignals(False)
        self.transmitter.blockSignals(False)
        self.legend.setText("")

    def _changed(self) -> None:
        kind = self.kind.currentData()
        self.transmitter.setEnabled(kind == "rss")
        tx = self.transmitter.currentData() if kind == "rss" else None
        self.requested.emit(kind, tx)

    def show_legend(self, raster: OverlayRaster | None, message: str = "") -> None:
        """Describe the shown raster: range, unit, cell size and its generator note."""
        if raster is None:
            self.legend.setText(message)
            self.legend.setToolTip("")
            return
        low, high = raster.finite_range
        self.legend.setText(
            f"{raster.title}: {low:.1f} → {high:.1f} {raster.unit} ({COLORMAP}); "
            f"{raster.spacing_m:g} m cells at {raster.height_m:.2f} m"
        )
        self.legend.setToolTip(raster.note)
