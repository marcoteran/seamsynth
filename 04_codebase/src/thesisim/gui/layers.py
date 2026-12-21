"""Layer styles and the grouped layer panel (REQ-GUI-026..037).

Styles are display settings only: they never reach the computation (§5.1 principle 3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from thesisim.gui.theme import SYMBOLS, layer_color
from thesisim.render.scene import CATEGORIES, PlaybackScene, Track

Display = Literal["points", "line", "points+line"]
Ellipse = Literal["off", "1σ", "2σ", "95%"]
ELLIPSE_SCALE = {"off": 0.0, "1σ": 1.0, "2σ": 2.0, "95%": math.sqrt(5.991464547107979)}
"""Semi-axis multipliers of the 2-D covariance ellipse; 95 % uses √χ²₂(0.95) = 2.4477."""

TRUTH = "ground truth"
DEFAULT_DOCK_LAYERS = (
    "pdr_ekf/detector_switching",
    "map_pf",
    "factor_graph",
    "federated/observability_weighted",
    "pdr_only",
)


@dataclass(frozen=True)
class LayerStyle:
    """Display options of one layer (canvas only)."""

    visible: bool
    color: str
    symbol: str
    display: Display = "points+line"
    marker_size: float = 6.0
    line_width: float = 1.5
    trail_s: float | None = 30.0
    ellipse: Ellipse = "off"
    error_vector: bool = False
    particles: bool = False
    fgo_nodes: bool = False
    solo: bool = False
    mute: bool = False


def default_styles(scene: PlaybackScene) -> dict[str, LayerStyle]:
    """Initial styles: every ordinary layer visible; probes and oracle arms hidden."""
    styles = {TRUTH: LayerStyle(True, "#000000", "o", "line", 5.0, 2.5, None)}
    counts: dict[str, int] = {}
    for name, track in sorted(scene.tracks.items()):
        k = counts.get(track.category, 0)
        counts[track.category] = k + 1
        styles[name] = track_style(track, k)
    return styles


def track_style(track: Track, k: int) -> LayerStyle:
    """Default style of the ``k``-th layer of its group; probes and oracle arms hidden."""
    return LayerStyle(
        visible=not (track.probe or track.oracle),
        color=layer_color(track.category, k),
        symbol=SYMBOLS[k % len(SYMBOLS)],
        display="points" if track.layer == "source" else "line",
        marker_size=5.0 if track.layer == "source" else 6.0,
    )


def effective_visible(styles: dict[str, LayerStyle], name: str) -> bool:
    """Visibility after solo/mute: any solo layer hides every non-solo layer."""
    style = styles[name]
    if any(s.solo for s in styles.values()):
        return style.solo
    return style.visible and not style.mute


class LayerPanel(QWidget):
    """Tree of layers grouped by category, with a per-layer style editor."""

    changed = Signal(object)
    """Emitted with the full ``dict[str, LayerStyle]`` after any edit."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.styles: dict[str, LayerStyle] = {}
        self._items: dict[str, QTreeWidgetItem] = {}
        self._updating = False
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Layer", "Group"])
        self.tree.setMinimumHeight(240)
        self.tree.setColumnWidth(0, 260)
        self.tree.setToolTip("Tick a layer to show it on the canvas; select it to edit its style.")
        self.tree.itemChanged.connect(self._item_changed)
        self.tree.currentItemChanged.connect(lambda *_: self._load_editor())
        self.only_selected = QCheckBox("Show only selected")
        self.only_selected.setToolTip("Quick filter: hide every layer except the selected one.")
        self.only_selected.toggled.connect(lambda _: self._emit())
        self.empty = QLabel("No run loaded. Open a run or press Run in the Project tab.")
        self.empty.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self.empty)
        layout.addWidget(self.tree, 3)
        layout.addWidget(self.only_selected)
        layout.addLayout(self._editor(), 2)

    def _editor(self) -> QFormLayout:
        form = QFormLayout()
        self.color = QPushButton("Color…")
        self.color.setToolTip("Layer color (default: Okabe–Ito category hue).")
        self.color.clicked.connect(self._pick_color)
        self.display = QComboBox()
        self.display.addItems(["points", "line", "points+line"])
        self.display.setToolTip("Display style of the trail.")
        self.marker = QDoubleSpinBox()
        self.marker.setRange(1.0, 30.0)
        self.marker.setSuffix(" px")
        self.marker.setToolTip("Marker size in screen pixels (1–30 px).")
        self.line_width_spin = QDoubleSpinBox()
        self.line_width_spin.setRange(0.5, 10.0)
        self.line_width_spin.setSuffix(" px")
        self.line_width_spin.setToolTip("Line width in screen pixels (0.5–10 px).")
        self.trail = QDoubleSpinBox()
        self.trail.setRange(0.0, 3600.0)
        self.trail.setSuffix(" s")
        self.trail.setSpecialValueText("full")
        self.trail.setToolTip("Trail length: last N seconds of simulated time; 0 = full trail.")
        self.ellipse = QComboBox()
        self.ellipse.addItems(list(ELLIPSE_SCALE))
        self.ellipse.setToolTip(
            "Horizontal covariance ellipse of the current output: 1σ, 2σ or 95 % (√χ²₂)."
        )
        self.vector = QCheckBox("Error vector to truth")
        self.vector.setToolTip("Line from the current output to the truth at the output time.")
        self.particles = QCheckBox("Particle cloud (PF only)")
        self.particles.setToolTip("Nearest earlier particle snapshot; only PF layers have one.")
        self.fgo = QCheckBox("Factor-graph nodes and edges (FGO only)")
        self.fgo.setToolTip("Poses of the current smoothing window as nodes joined by edges.")
        row = QHBoxLayout()
        self.solo = QPushButton("Solo")
        self.solo.setCheckable(True)
        self.solo.setToolTip("Show only solo layers.")
        self.mute = QPushButton("Mute")
        self.mute.setCheckable(True)
        self.mute.setToolTip("Hide this layer without unticking it.")
        row.addWidget(self.solo)
        row.addWidget(self.mute)
        for widget in (self.display, self.ellipse):
            widget.currentTextChanged.connect(lambda _: self._store())
        for spin in (self.marker, self.line_width_spin, self.trail):
            spin.valueChanged.connect(lambda _: self._store())
        for box in (self.vector, self.particles, self.fgo, self.solo, self.mute):
            box.toggled.connect(lambda _: self._store())
        form.addRow("Color", self.color)
        form.addRow("Display", self.display)
        form.addRow("Marker size", self.marker)
        form.addRow("Line width", self.line_width_spin)
        form.addRow("Trail", self.trail)
        form.addRow("Covariance", self.ellipse)
        form.addRow(self.vector)
        form.addRow(self.particles)
        form.addRow(self.fgo)
        form.addRow(row)
        return form

    def set_scene(self, scene: PlaybackScene, styles: dict[str, LayerStyle]) -> None:
        """Rebuild the tree for ``scene`` with ``styles``."""
        self._updating = True
        self.styles = dict(styles)
        self.tree.clear()
        self._items.clear()
        groups: dict[str, QTreeWidgetItem] = {}
        for category in CATEGORIES:
            group = QTreeWidgetItem([category, ""])
            group.setFlags(group.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            groups[category] = group
        truth = QTreeWidgetItem(["Ground truth (high contrast)", "Ground truth"])
        groups["Ground truth"].addChild(truth)
        self._items[TRUTH] = truth
        for name, track in sorted(scene.tracks.items()):
            label = track.label + (" — probe, illustration only" if track.probe else "")
            item = QTreeWidgetItem([label, track.category])
            item.setToolTip(0, f"{name} ({track.layer}); E0 synthetic output")
            groups[track.category].addChild(item)
            self._items[name] = item
        for name, item in self._items.items():
            item.setData(0, Qt.ItemDataRole.UserRole, name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                0, Qt.CheckState.Checked if self.styles[name].visible else Qt.CheckState.Unchecked
            )
            item.setForeground(0, QColor(self.styles[name].color))
        for category in CATEGORIES:
            if groups[category].childCount():
                self.tree.addTopLevelItem(groups[category])
                groups[category].setExpanded(True)
        self.empty.setVisible(False)
        self._updating = False
        self.tree.setCurrentItem(truth)
        self._emit()

    def add_layer(self, track: Track, style: LayerStyle, note: str = "") -> None:
        """Add one layer to the tree in its group, keeping selection and other items.

        Used for the estimator catch-up (REQ-GUI-018); ``note`` is appended to the tooltip.
        """
        if track.name in self._items:
            return
        self._updating = True
        self.styles[track.name] = style
        group = None
        for i in range(self.tree.topLevelItemCount()):
            if self.tree.topLevelItem(i).text(0) == track.category:
                group = self.tree.topLevelItem(i)
                break
        if group is None:
            group = QTreeWidgetItem([track.category, ""])
            group.setFlags(group.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            order = CATEGORIES.index(track.category)
            position = sum(
                CATEGORIES.index(self.tree.topLevelItem(i).text(0)) < order
                for i in range(self.tree.topLevelItemCount())
            )
            self.tree.insertTopLevelItem(position, group)
            group.setExpanded(True)
        label = track.label + (" — probe, illustration only" if track.probe else "")
        item = QTreeWidgetItem([label, track.category])
        item.setToolTip(0, f"{track.name} ({track.layer}); E0 synthetic output{note}")
        item.setData(0, Qt.ItemDataRole.UserRole, track.name)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(0, Qt.CheckState.Checked if style.visible else Qt.CheckState.Unchecked)
        item.setForeground(0, QColor(style.color))
        group.addChild(item)
        self._items[track.name] = item
        self._updating = False
        self._emit()

    def group_size(self, category: str) -> int:
        """Layers currently listed in ``category`` (the colour index of the next one)."""
        for i in range(self.tree.topLevelItemCount()):
            if self.tree.topLevelItem(i).text(0) == category:
                return int(self.tree.topLevelItem(i).childCount())
        return 0

    def current(self) -> str | None:
        """Name of the selected layer, if any."""
        item = self.tree.currentItem()
        value = item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None
        return str(value) if value is not None else None

    def visible_names(self) -> list[str]:
        """Layers shown on the canvas after solo/mute and the quick filter."""
        names = [n for n in self.styles if effective_visible(self.styles, n)]
        selected = self.current()
        if self.only_selected.isChecked() and selected is not None:
            return [n for n in names if n in (selected, TRUTH)]
        return names

    def set_style(self, name: str, style: LayerStyle) -> None:
        """Replace one layer's style (used by undo/redo) and refresh the panel."""
        self.styles[name] = style
        item = self._items.get(name)
        if item is not None:
            self._updating = True
            item.setCheckState(
                0, Qt.CheckState.Checked if style.visible else Qt.CheckState.Unchecked
            )
            item.setForeground(0, QColor(style.color))
            self._updating = False
        if name == self.current():
            self._load_editor()
        self._emit()

    def _emit(self) -> None:
        if not self._updating:
            self.changed.emit(dict(self.styles))

    edited = Signal(str, object, object)
    """Emitted with ``(name, old_style, new_style)`` for the undo stack."""

    def _apply(self, name: str, style: LayerStyle) -> None:
        old = self.styles[name]
        if old != style:
            self.styles[name] = style
            self.edited.emit(name, old, style)
            self._emit()

    def _item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        name = item.data(0, Qt.ItemDataRole.UserRole)
        if self._updating or column != 0 or name is None:
            return
        checked = item.checkState(0) == Qt.CheckState.Checked
        self._apply(str(name), replace(self.styles[str(name)], visible=checked))

    def _load_editor(self) -> None:
        name = self.current()
        if name is None:
            return
        s = self.styles[name]
        self._updating = True
        self.display.setCurrentText(s.display)
        self.marker.setValue(s.marker_size)
        self.line_width_spin.setValue(s.line_width)
        self.trail.setValue(0.0 if s.trail_s is None else s.trail_s)
        self.ellipse.setCurrentText(s.ellipse)
        for box, value in (
            (self.vector, s.error_vector),
            (self.particles, s.particles),
            (self.fgo, s.fgo_nodes),
            (self.solo, s.solo),
            (self.mute, s.mute),
        ):
            box.setChecked(value)
        self.color.setStyleSheet(f"background-color: {s.color};")
        self._updating = False

    def _store(self) -> None:
        name = self.current()
        if name is None or self._updating:
            return
        trail = self.trail.value()
        style = replace(
            self.styles[name],
            display=self.display.currentText(),  # type: ignore[arg-type]
            marker_size=self.marker.value(),
            line_width=self.line_width_spin.value(),
            trail_s=None if trail == 0.0 else trail,
            ellipse=self.ellipse.currentText(),  # type: ignore[arg-type]
            error_vector=self.vector.isChecked(),
            particles=self.particles.isChecked(),
            fgo_nodes=self.fgo.isChecked(),
            solo=self.solo.isChecked(),
            mute=self.mute.isChecked(),
        )
        self._apply(name, style)

    def _pick_color(self) -> None:
        name = self.current()
        if name is None:
            return
        color = QColorDialog.getColor(QColor(self.styles[name].color), self, "Layer color")
        if color.isValid():
            self._apply(name, replace(self.styles[name], color=str(color.name())))
            self._load_editor()
