"""Snapshot export of the canvas or any panel (REQ-GUI-055): PNG at a chosen dpi, SVG, PDF."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyqtgraph as pg  # type: ignore[import-untyped]
import pyqtgraph.exporters as exporters  # type: ignore[import-untyped]
from PySide6.QtCore import QMarginsF, QSizeF
from PySide6.QtGui import QPageSize, QPainter, QPdfWriter

from thesisim.core.errors import ConfigError, OutputExistsError
from thesisim.render.scene import SYNTHETIC_BADGE

SCREEN_DPI = 96.0
FORMATS = ("png", "svg", "pdf")


def snapshot_plot(
    plot_widget: Any,
    path: Path,
    *,
    dpi: int = 300,
    legend: list[tuple[str, str]] | None = None,
    stamp: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Export a pyqtgraph ``PlotWidget`` to ``path`` (format from its suffix).

    Args:
        plot_widget: The canvas or a panel's ``PlotWidget``.
        path: Destination ``.png``, ``.svg`` or ``.pdf``; never overwritten silently.
        dpi: PNG resolution (72–600); the image width is the on-screen width × dpi / 96.
        legend: Optional ``(name, color)`` entries drawn as a temporary legend.
        stamp: Optional overlay text (for example the playback time); the synthetic badge
            is always appended.
        overwrite: Explicit permission to replace an existing file.

    Returns:
        The written path.
    """
    fmt = path.suffix.lower().lstrip(".")
    if fmt not in FORMATS:
        raise ConfigError(f"Snapshot format must be one of {FORMATS}, not {path.suffix!r}")
    if not 72 <= dpi <= 600:
        raise ConfigError("Snapshot dpi must lie in 72–600")
    if path.exists() and not overwrite:
        raise OutputExistsError(f"{path} exists; choose another name or confirm overwrite")
    plot = plot_widget.getPlotItem()
    temporary: list[Any] = []
    if legend:
        box = pg.LegendItem(offset=(10, 10), labelTextSize="8pt")
        box.setParentItem(plot.getViewBox())
        for name, color in legend:
            sample = pg.PlotDataItem(
                [0], [0], pen=pg.mkPen(color, width=2), symbol="o", symbolBrush=color
            )
            box.addItem(sample, name)
        temporary.append(box)
    text = f"{stamp} · {SYNTHETIC_BADGE}" if stamp else SYNTHETIC_BADGE
    # Bottom-left: the canvas keeps its own top-left badge, so the two never overlap.
    overlay = pg.TextItem(text, color="#b00020", anchor=(0, 1))
    view = plot.getViewBox().viewRange()
    overlay.setPos(view[0][0], view[1][0])
    plot.addItem(overlay)
    temporary.append(overlay)
    try:
        if fmt == "png":
            exporter = exporters.ImageExporter(plot)
            exporter.parameters()["width"] = int(plot_widget.width() * dpi / SCREEN_DPI)
            exporter.export(str(path))
        elif fmt == "svg":
            exporters.SVGExporter(plot).export(str(path))
        else:
            writer = QPdfWriter(str(path))
            size = plot_widget.size()
            writer.setPageSize(QPageSize(QSizeF(size.width(), size.height()), QPageSize.Unit.Point))
            writer.setPageMargins(QMarginsF(0, 0, 0, 0))
            writer.setResolution(int(SCREEN_DPI))
            painter = QPainter(writer)
            plot_widget.render(painter)
            painter.end()
    finally:
        for item in temporary:
            if isinstance(item, pg.LegendItem):
                if item.scene() is not None:
                    item.scene().removeItem(item)
            else:
                plot.removeItem(item)
    return path
