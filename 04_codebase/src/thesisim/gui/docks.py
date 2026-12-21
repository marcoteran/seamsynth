"""Synchronized live panels with a playhead cursor (REQ-GUI-039..042, 050, 054)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyqtgraph as pg  # type: ignore[import-untyped]
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from thesisim.gui.layers import DEFAULT_DOCK_LAYERS, LayerStyle
from thesisim.render.scene import PlaybackScene

AVAILABILITY_BIN_S = 0.5
"""Availability-raster bin width [s]: a cell is filled when the layer output a valid estimate."""


class PlotPanel(QWidget):
    """Base panel: a pyqtgraph plot, a playhead cursor and an estimator chooser.

    Subclasses may add a right-hand axis (``right_view``) and a playhead readout
    (``readout_at``), refreshed only while the panel is visible.
    """

    title = ""
    y_label = ""
    right_label = ""
    time_axis = True
    empty_text = "Load a run to see this panel."
    readout_period_s = 0.25

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.widget = pg.PlotWidget()
        self.plot = self.widget.getPlotItem()
        for name in ("left", "bottom"):
            self.plot.getAxis(name).setStyle(maxTickLevel=1)
        self.set_grid(False)
        self.plot.setLabel("bottom", "Elapsed time [s]")
        self.plot.setLabel("left", self.y_label)
        self.playhead = pg.InfiniteLine(angle=90, pen=pg.mkPen("#1d232a", width=1.5))
        self.chooser = QToolButton()
        self.chooser.setText("Estimators…")
        self.chooser.setToolTip("Choose which layers this panel plots.")
        self.chooser.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.menu = QMenu(self.chooser)
        self.chooser.setMenu(self.menu)
        self.empty = QLabel(self.empty_text)
        head = QHBoxLayout()
        head.addWidget(self.empty, 1)
        head.addWidget(self.chooser)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addLayout(head)
        layout.addWidget(self.widget)
        self.readout = QLabel("")
        self.readout.setWordWrap(True)
        self.readout.setStyleSheet("font-size: 8pt;")
        self.readout.setVisible(False)
        layout.addWidget(self.readout)
        self.scene: PlaybackScene | None = None
        self.styles: dict[str, LayerStyle] = {}
        self.selected: list[str] = []
        self._right: Any = None
        self._readout_t: float | None = None
        if not self.time_axis:
            self.plot.setLabel("bottom", "")

    def set_grid(self, on: bool) -> None:
        """Panel grid lines (off by default: they dominated the software paint time)."""
        self.plot.showGrid(x=on, y=on, alpha=0.2 if on else 0.0)

    def right_view(self) -> Any:
        """A second y axis on the right, x-linked to the main plot (created once)."""
        if self._right is None:
            view = pg.ViewBox()
            self.plot.showAxis("right")
            self.plot.scene().addItem(view)
            self.plot.getAxis("right").linkToView(view)
            self.plot.getAxis("right").setLabel(self.right_label)
            view.setXLink(self.plot)
            main = self.plot.getViewBox()

            def sync() -> None:
                view.setGeometry(main.sceneBoundingRect())
                view.linkedViewChanged(main, view.XAxis)

            main.sigResized.connect(sync)
            sync()
            self._right = view
        return self._right

    def default_selection(self, names: list[str]) -> list[str]:
        """Layers ticked when a scene loads."""
        return [n for n in DEFAULT_DOCK_LAYERS if n in names] or names[:5]

    def candidates(self, scene: PlaybackScene) -> list[str]:
        """Layers this panel can plot."""
        return sorted(scene.errors)

    def set_scene(self, scene: PlaybackScene, styles: dict[str, LayerStyle]) -> None:
        """Rebuild the chooser and the curves for a new scene."""
        self.scene, self.styles = scene, styles
        names = self.candidates(scene)
        self.selected = self.default_selection(names)
        self.menu.clear()
        for name in names:
            action = QAction(name, self.menu)
            action.setCheckable(True)
            action.setChecked(name in self.selected)
            action.toggled.connect(lambda on, n=name: self._toggle(n, on))
            self.menu.addAction(action)
        self.empty.setText(self.title if names else self.empty_text)
        self._readout_t = None
        self.redraw()

    def _toggle(self, name: str, on: bool) -> None:
        if on and name not in self.selected:
            self.selected.append(name)
        if not on and name in self.selected:
            self.selected.remove(name)
        self.redraw()

    def redraw(self) -> None:
        """Draw the static curves of the selected layers, then the cursor."""
        self.plot.clear()
        if self._right is not None:
            self._right.clear()
        if self.plot.legend is None:
            self.plot.addLegend(offset=(5, 5), labelTextSize="7pt")
        else:
            self.plot.legend.clear()
        if self.scene is not None:
            self.draw(self.scene)
        if self.time_axis:
            self.plot.addItem(self.playhead)
        self._readout_t = None

    def draw(self, scene: PlaybackScene) -> None:
        """Subclasses add their curves."""

    def color(self, name: str) -> str:
        style = self.styles.get(name)
        return style.color if style is not None else "#7f7f7f"

    def readout_at(self, scene: PlaybackScene, t: float) -> str | None:
        """Text shown under the plot for playhead ``t``; ``None`` hides the readout."""
        return None

    def set_time(self, t: float) -> None:
        """Move the playhead cursor; refresh the readout when visible and due."""
        if self.time_axis:
            self.playhead.setValue(t)
        if self.scene is None or not self.isVisible() or self.visibleRegion().isEmpty():
            return
        if self._readout_t is not None and abs(t - self._readout_t) < self.readout_period_s:
            return
        self._readout_t = t
        self.update_at(self.scene, t)

    def update_at(self, scene: PlaybackScene, t: float) -> None:
        """Per-playhead work of a visible panel (default: the text readout)."""
        text = self.readout_at(scene, t)
        self.readout.setVisible(text is not None)
        if text is not None:
            self.readout.setText(text)


class ErrorPanel(PlotPanel):
    """Horizontal error versus time (REQ-GUI-040)."""

    title = "Horizontal error vs time (scored outputs; synthetic E0)"
    y_label = "Horizontal error [m]"

    def draw(self, scene: PlaybackScene) -> None:
        for name in self.selected:
            s = scene.errors.get(name)
            if s is not None:
                self.plot.plot(
                    s.time, s.error, pen=pg.mkPen(self.color(name), width=1.5), name=name
                )


class NeesPanel(PlotPanel):
    """Position NEES (2 degrees of freedom) with the run's ANEES chi-square band (REQ-GUI-041)."""

    title = "Position NEES (2 dof) with the ANEES χ² band of the first selected layer"
    y_label = "NEES [-]"

    def draw(self, scene: PlaybackScene) -> None:
        for name in self.selected:
            s = scene.errors.get(name)
            if s is not None and np.isfinite(s.nees).any():
                self.plot.plot(s.time, s.nees, pen=pg.mkPen(self.color(name), width=1), name=name)
        for name in self.selected:
            band = scene.anees_bands.get(name)
            if band is not None:
                for value in band:
                    self.plot.addItem(
                        pg.InfiniteLine(
                            value, angle=0, pen=pg.mkPen("#7f7f7f", style=Qt.PenStyle.DashLine)
                        )
                    )
                break
        self.plot.setLogMode(y=True)


class AvailabilityPanel(PlotPanel):
    """Availability raster: valid outputs per layer and 0.5 s bin (REQ-GUI-042)."""

    title = "Availability raster (valid outputs per 0.5 s bin)"
    y_label = "Layer"

    def candidates(self, scene: PlaybackScene) -> list[str]:
        return sorted(scene.tracks)

    def draw(self, scene: PlaybackScene) -> None:
        names = self.selected
        if not names:
            return
        edges = np.arange(scene.start, scene.end + AVAILABILITY_BIN_S, AVAILABILITY_BIN_S)
        raster = np.zeros((len(edges), len(names)))
        for j, name in enumerate(names):
            track = scene.tracks[name]
            counts, _ = np.histogram(
                track.time[track.valid], bins=np.append(edges, edges[-1] + AVAILABILITY_BIN_S)
            )
            raster[:, j] = counts > 0
        image = pg.ImageItem(raster)
        image.setRect(scene.start, 0, edges[-1] - scene.start + AVAILABILITY_BIN_S, len(names))
        image.setLookupTable(np.array([[236, 239, 242], [0, 114, 178]], dtype=np.ubyte))
        self.plot.addItem(image)
        axis = self.plot.getAxis("left")
        axis.setTicks([[(j + 0.5, n[:22]) for j, n in enumerate(names)]])


class GammaPanel(PlotPanel):
    """EQ-008/EQ-009 diagnostic γ per local filter, with the frozen boundary (REQ-GUI-050)."""

    title = "EQ-008/EQ-009 γ_i per local filter (diagnostic; adopted criterion)"
    y_label = "γ [-]"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.boundary = QLabel("")
        self.boundary.setWordWrap(True)
        self.boundary.setStyleSheet("color: #8a4b00; font-size: 8pt;")
        layout = self.layout()
        if layout is not None:
            layout.addWidget(self.boundary)

    def candidates(self, scene: PlaybackScene) -> list[str]:
        return sorted({g.estimator for g in scene.gammas})

    def draw(self, scene: PlaybackScene) -> None:
        labels: list[str] = []
        palette = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9")
        for i, g in enumerate(x for x in scene.gammas if x.estimator in self.selected):
            dash = Qt.PenStyle.DashLine if g.representation != "base" else Qt.PenStyle.SolidLine
            pen = pg.mkPen(palette[i % len(palette)], width=1.5, style=dash)
            self.plot.plot(g.time, g.gamma, pen=pen, name=f"{g.estimator} · {g.local}")
            if g.label not in labels:
                labels.append(g.label)
        self.boundary.setText(" | ".join(labels))


class MetricsTable(QWidget):
    """Live running metrics per layer up to the playhead (REQ-GUI-054)."""

    COLUMNS = ("Layer", "Group", "Current [m]", "Running RMSE [m]", "Running P75 [m]", "n")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(list(self.COLUMNS))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.setSortingEnabled(True)
        self.table.setToolTip(
            "Running statistics of the scored horizontal error up to the playhead "
            "(thesisim.evaluation.metrics.error_statistics); synthetic E0, ranks nothing."
        )
        note = QLabel("Synthetic E0 run · statistics up to the playhead · no ranking implied")
        note.setStyleSheet("font-size: 8pt;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addWidget(note)
        layout.addWidget(self.table)
        self.rows: list[dict[str, Any]] = []
        self._order: dict[str, int] = {}

    def update_rows(self, rows: list[dict[str, Any]]) -> None:
        """Show ``PlaybackScene.running_metrics`` rows; items are created once and reused."""
        self.rows = rows
        sorting = self.table.isSortingEnabled()
        self.table.setSortingEnabled(False)
        self.table.setUpdatesEnabled(False)
        if self.table.rowCount() != len(rows):
            self.table.setRowCount(len(rows))
            for i in range(len(rows)):
                for j in range(len(self.COLUMNS)):
                    self.table.setItem(i, j, QTableWidgetItem())
            self._order = {row["estimator"]: i for i, row in enumerate(rows)}
        for row in rows:
            index = self._order.get(row["estimator"])
            if index is None:
                continue
            values = [
                row["label"],
                row["category"],
                row["current_m"],
                row["rmse_m"],
                row["p75_m"],
                row["n"],
            ]
            for j, value in enumerate(values):
                item = self.table.item(index, j)
                if item is None:
                    continue
                if isinstance(value, float):
                    item.setData(Qt.ItemDataRole.DisplayRole, round(value, 3))
                elif value is None:
                    item.setData(Qt.ItemDataRole.DisplayRole, "—")
                else:
                    item.setData(Qt.ItemDataRole.DisplayRole, value)
        self.table.setUpdatesEnabled(True)
        self.table.setSortingEnabled(sorting)
