"""M9 editor tabs, block 3: Radio Map Studio (REQ-GUI-016; REQ-RMP generation through M3).

The studio edits its own radio-map survey (a ``RadioMapProject``, the S2 file
``thesisim radiomap generate`` runs), not the inertial run project: transmitters per
building, placement strategy, propagation model and stochastic toggles, survey design,
sampling dimensions and split. Every change calls a headless function of
``thesisim.batch.radiomap_edits`` and emits ``edited(label, new_survey)``; the main window
pushes it onto the studio's undo stack (active while this tab is shown) and hands the survey
back through ``set_survey``. **Generate dataset** runs ``write_radiomap`` in a worker thread;
the finished bundle's QA maps, compatibility exports and data card are shown here. Every
dataset is synthetic E0; nothing here trains a model or calibrates a channel (ADR-064).

M12 additions: the transmitter table is an editor (position, RSS at d0, transmit power,
band, channels, interval, on/off, add/remove, ambient radios) with a plan view whose
transmitter markers can be dragged (``thesisim.batch.radiomap_editor``); a device-model
selector and the optional GNSS quality column; and the QA views per-transmitter RSS layers,
RSS versus distance with the recovery fit, and a sample-count table
(``thesisim.batch.radiomap_views``). Every edit goes through ``request`` and so onto the
survey's own undo stack.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg  # type: ignore[import-untyped]
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from thesisim.batch import project_edits as edits
from thesisim.batch import radiomap_edits as studio
from thesisim.batch import radiomap_editor as txedit
from thesisim.batch import radiomap_views as views
from thesisim.core.errors import ConfigError, ThesisimError
from thesisim.core.provenance import Provenance
from thesisim.gui.canvas import add_world
from thesisim.gui.editors import ERROR_STYLE, OK_STYLE
from thesisim.gui.parameter_help import (
    UNVERIFIED_MARK,
    UNVERIFIED_TEXT,
    mark_unverified,
    parameter_tooltip,
)
from thesisim.gui.workers import CallWorker, start_worker
from thesisim.radiomap.project import RadioMapProject
from thesisim.sensors.project import InertialProject
from thesisim.world.composition import World

SurveyEdit = Callable[[RadioMapProject], RadioMapProject]

TABLE_COLUMNS = (
    "On",
    "ID",
    "Building",
    "Tech",
    "Band",
    "Channels",
    "East [m]",
    "North [m]",
    "Up [m]",
    "RSS at d0 [dBm]",
    "Tx power [dBm]",
    "Interval [s]",
)
"""Columns of the transmitter editor table (M12, REQ-RMP-004)."""
NUMERIC_COLUMNS = {
    6: "east",
    7: "north",
    8: "up",
    9: "reference_rss",
    10: "transmit_power",
    11: "interval",
}
"""Editable numeric columns and their ``radiomap_editor.FIELDS`` keys."""
WARN_STYLE = "color: #8a5a00;"

MANUAL = "manual"
"""Placement combo entry for a building whose radios are explicit (edited here)."""
AMBIENT_TARGET = "ambient (outside)"
"""Add-target entry for an ambient radio outside every building (REQ-RF-015)."""
TECH_COLORS = {"ble": "#1f77b4", "wifi": "#d62728"}


def provenance_tooltip(
    name: str, unit: str, provenance: Provenance, meaning: str, accepted: str
) -> str:
    """Transmitter-cell tooltip in the layout of `gui.parameter_help.parameter_tooltip`:
    meaning, unit, valid range (the editor's input guard) and provenance with the marker."""
    source = provenance.reference or provenance.kind
    marker = "" if provenance.verified else f" ({UNVERIFIED_TEXT})"
    return "\n".join(
        (
            f"{name} [{unit}]",
            f"Meaning: {meaning}",
            f"Valid range: {accepted} (studio input guard; the schema is checked on edit)",
            provenance.note,
            f"Provenance: {source}{marker}",
        )
    )


def _marked(text: str, provenance: Provenance) -> str:
    return text if provenance.verified else f"{UNVERIFIED_MARK} {text}"


def _number(text: str) -> float:
    try:
        return float(text.replace(UNVERIFIED_MARK, "").strip())
    except ValueError as exc:
        raise ConfigError(f"Not a number: {text!r}") from exc


class SurveyForm(QWidget):
    """Spin boxes for every physical parameter directly under one survey section."""

    def __init__(self, tab: RadioMapStudio, section: edits.Path, title: str) -> None:
        super().__init__()
        self.tab, self.section, self.title = tab, section, title
        self.form = QFormLayout(self)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.boxes: dict[edits.Path, QDoubleSpinBox] = {}

    def refresh(self, survey: RadioMapProject) -> None:
        """Create the rows once, then show the current values."""
        if not self.boxes:
            for name, path in edits.parameter_fields(survey, self.section):
                box = QDoubleSpinBox()
                box.setDecimals(4)
                box.setRange(-1e6, 1e6)
                box.setKeyboardTracking(False)
                box.setSuffix(f" {edits.get_parameter(survey, path).unit}")
                box.valueChanged.connect(lambda v, p=path, n=name: self._edit(p, n, v))
                self.form.addRow(name.replace("_", " "), box)
                self.boxes[path] = box
        for path, box in self.boxes.items():
            p = edits.get_parameter(survey, path)
            box.blockSignals(True)
            box.setValue(p.value)
            mark_unverified(box, p)
            box.setToolTip(parameter_tooltip(survey, path))
            box.blockSignals(False)

    def _edit(self, path: edits.Path, name: str, value: float) -> None:
        self.tab.request(
            f"{self.title}: {name} = {value:g}", lambda s: edits.set_parameter(s, path, value)
        )


class QaMap(QWidget):
    """pyqtgraph point map of one QA layer of a generated bundle over the survey world."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.layer = QComboBox()
        for key, label in studio.QA_LAYERS.items():
            self.layer.addItem(label, key)
        self.layer.setToolTip(
            "Deterministic baseline means of the first survey device (M3 QA product); "
            "no stochastic noise, body loss or calibration."
        )
        self.range = QLabel("")
        self.widget = pg.PlotWidget()
        self.plot = self.widget.getPlotItem()
        self.plot.setAspectLocked(True)
        self.plot.setLabel("bottom", "East [m]")
        self.plot.setLabel("left", "North [m]")
        self.scatter = pg.ScatterPlotItem(size=7, pen=None)
        self.scatter.setZValue(5)
        self.plot.addItem(self.scatter)
        self.world_items: list[Any] = []
        self.maps: studio.QaMaps | None = None
        self.rss: views.RssLayers | None = None
        self.star = pg.ScatterPlotItem(size=16, symbol="star", brush=pg.mkBrush("#d62728"))
        self.star.setZValue(6)
        self.plot.addItem(self.star)
        top = QHBoxLayout()
        top.addWidget(QLabel("Layer"))
        top.addWidget(self.layer, 1)
        top.addWidget(self.range)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self.widget, 1)
        self.layer.currentIndexChanged.connect(lambda _: self.draw())

    def set_maps(
        self, maps: studio.QaMaps | None, world: Any = None, rss: views.RssLayers | None = None
    ) -> None:
        """Show the QA maps of a bundle (``None`` clears the view).

        ``rss`` adds one selectable layer per transmitter (deterministic baseline mean RSS,
        dBm, REQ-RMP-036), drawn over the same walls with the transmitter as a red star.
        """
        self.maps, self.rss = maps, rss
        self.layer.blockSignals(True)
        current = self.layer.currentData()
        while self.layer.count() > len(studio.QA_LAYERS):
            self.layer.removeItem(self.layer.count() - 1)
        if rss is not None:
            for tx_id in rss.mean_rss_dbm:
                self.layer.addItem(f"RSS {tx_id} (dBm)", views.RSS_LAYER_PREFIX + tx_id)
        index = self.layer.findData(current)
        self.layer.setCurrentIndex(max(index, 0))
        self.layer.blockSignals(False)
        for item in self.world_items:
            self.plot.removeItem(item)
        self.world_items = add_world(self.plot, world) if world is not None else []
        self.draw()

    def draw(self) -> None:
        """Colour the reference points by the selected layer (non-finite values gray)."""
        self.star.setData([], [])
        if self.maps is None:
            self.scatter.setData([], [])
            self.range.setText("")
            return
        key = str(self.layer.currentData())
        if key.startswith(views.RSS_LAYER_PREFIX) and self.rss is not None:
            tx_id = key.removeprefix(views.RSS_LAYER_PREFIX)
            values = self.rss.mean_rss_dbm[tx_id]
            xy = self.rss.position_enu_m[:, :2]
            if tx_id in self.rss.transmitter_enu_m:
                e, n, _ = self.rss.transmitter_enu_m[tx_id]
                self.star.setData([e], [n])
        else:
            values = self.maps.layers[key]
            xy = self.maps.position_enu_m[:, :2]
        finite = np.isfinite(values)
        cmap = pg.colormap.get("viridis")
        brushes: list[Any] = [pg.mkBrush("#909090")] * len(values)
        if finite.any():
            lo, hi = float(values[finite].min()), float(values[finite].max())
            scaled = (values - lo) / (hi - lo) if hi > lo else np.zeros_like(values)
            colors = cmap.map(np.clip(np.nan_to_num(scaled), 0, 1), mode="qcolor")
            brushes = [
                pg.mkBrush(c) if f else pg.mkBrush("#909090")
                for c, f in zip(colors, finite, strict=True)
            ]
            self.range.setText(f"{lo:.3g} … {hi:.3g}")
        else:
            self.range.setText("no finite values")
        self.scatter.setData(x=xy[:, 0], y=xy[:, 1], brush=brushes)
        self.plot.autoRange()


class RssDistanceView(QWidget):
    """RSS versus distance (REQ-RMP-040): the M3 recovery control with its fitted exponent
    and sigma against the configured values, or one transmitter's descriptive world means."""

    RECOVERY = "recovery"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.source = QComboBox()
        self.source.setToolTip(
            "Recovery control: iid native log-distance draws whose OLS fit must recover the "
            "configured exponent and sigma within the M3 tolerance. A transmitter: its "
            "deterministic world means (walls, antenna and backend confound any fit)."
        )
        self.fit_label = QLabel("")
        self.fit_label.setWordWrap(True)
        self.widget = pg.PlotWidget()
        self.plot = self.widget.getPlotItem()
        self.plot.setLogMode(x=True, y=False)
        self.plot.setLabel("bottom", "Slant range [m] (log)")
        self.plot.setLabel("left", "RSS [dBm]")
        self.plot.addLegend()
        self.recovery: views.Recovery | None = None
        self.rss: views.RssLayers | None = None
        self.scatter: views.WorldScatter | None = None
        top = QHBoxLayout()
        top.addWidget(QLabel("Data"))
        top.addWidget(self.source, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self.fit_label)
        layout.addWidget(self.widget, 1)
        self.source.currentIndexChanged.connect(lambda _: self.draw())

    def set_bundle(self, recovery: views.Recovery | None, rss: views.RssLayers | None) -> None:
        """Show a bundle's recovery control and transmitter means (``None`` clears)."""
        self.recovery, self.rss = recovery, rss
        self.source.blockSignals(True)
        self.source.clear()
        if recovery is not None:
            self.source.addItem(f"Recovery control ({recovery.transmitter_id})", self.RECOVERY)
        for tx_id in rss.mean_rss_dbm if rss is not None else ():
            self.source.addItem(f"World means: {tx_id}", tx_id)
        self.source.blockSignals(False)
        self.draw()

    def draw(self) -> None:
        """Plot the selected data with its fitted line and write the fit summary."""
        self.plot.clear()
        self.scatter = None
        key = self.source.currentData()
        recovery = self.recovery
        if key is None:
            self.fit_label.setText("No bundle loaded.")
            return
        if key == self.RECOVERY and recovery is not None:
            d = recovery.distance_m
            self.plot.plot(
                d,
                recovery.observed_dbm,
                pen=None,
                symbol="o",
                symbolSize=3,
                symbolPen=None,
                symbolBrush=(31, 119, 180, 60),
                name="iid control",
            )
            self.plot.plot(d, recovery.mean_dbm, pen=pg.mkPen("k", width=2), name="configured mean")
            self.plot.plot(
                d,
                recovery.fitted_dbm(d),
                pen=pg.mkPen("r", width=2, style=Qt.PenStyle.DashLine),
                name="OLS fit",
            )
            (a, n, s), (ta, tn, ts) = (
                (recovery.fit.intercept_dbm, recovery.fit.exponent, recovery.fit.sigma_db),
                recovery.target,
            )
            ea, en, es = recovery.tolerances
            self.fit_label.setText(
                f"{'✓ PASS' if recovery.passed else '✗ FAIL'} — fitted n = {n:.4f} "
                f"(configured {tn:g} ± {en:.3g}), σ = {s:.4f} dB (configured {ts:g} ± "
                f"{es:.3g}), RSS(d0) = {a:.3f} dBm (configured {ta:g} ± {ea:.3g}). "
                "SYNTHETIC E0 engineering check, not a calibration."
            )
            self.fit_label.setStyleSheet(OK_STYLE if recovery.passed else ERROR_STYLE)
            return
        if self.rss is None:
            return
        d0 = recovery.reference_distance_m if recovery is not None else 1.0
        scatter = views.world_scatter(self.rss, str(key), d0)
        self.scatter = scatter
        finite = np.isfinite(scatter.mean_rss_dbm) & (scatter.range_m > 0)
        self.plot.plot(
            scatter.range_m[finite],
            scatter.mean_rss_dbm[finite],
            pen=None,
            symbol="o",
            symbolSize=5,
            symbolPen=None,
            name="world means",
        )
        if scatter.fit is not None:
            fit = scatter.fit
            d = np.sort(scatter.range_m[finite & (scatter.range_m >= d0)])
            x = -10 * (np.log10(d) - math.log10(d0))
            self.plot.plot(
                d,
                fit.intercept_dbm + fit.exponent * x,
                pen=pg.mkPen("r", width=2, style=Qt.PenStyle.DashLine),
                name="descriptive OLS",
            )
            text = f"n = {fit.exponent:.3f}, σ = {fit.sigma_db:.3f} dB. {scatter.note}."
        else:
            text = scatter.note
        self.fit_label.setText(text)
        self.fit_label.setStyleSheet("")


class CountsView(QTableWidget):
    """Sample-count table of a bundle (REQ-RMP-042): rows per split, building, device,
    session and carrying mode, and detections per transmitter."""

    COLUMNS = ("Group", "Value", "Samples", "Share")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(0, len(self.COLUMNS), parent)
        self.setHorizontalHeaderLabels(self.COLUMNS)
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.verticalHeader().setVisible(False)
        self.rows: list[views.CountRow] = []

    def set_rows(self, rows: list[views.CountRow]) -> None:
        """Fill the table (an empty list clears it)."""
        self.rows = rows
        self.setRowCount(len(rows))
        for r, row in enumerate(rows):
            share = "" if math.isnan(row.share) else f"{100 * row.share:.1f} %"
            for c, text in enumerate((row.group, row.key, str(row.samples), share)):
                self.setItem(r, c, QTableWidgetItem(text))
        self.resizeColumnsToContents()


class TransmitterPlan(QWidget):
    """Plan view of the survey world with one draggable marker per active transmitter
    (REQ-RF-003 manual drag). A drop moves the radio (snapped to the grid when set)."""

    def __init__(self, editor: TransmitterEditor) -> None:
        super().__init__()
        self.editor = editor
        self.widget = pg.PlotWidget()
        self.plot = self.widget.getPlotItem()
        self.plot.setAspectLocked(True)
        self.plot.setLabel("bottom", "East [m]")
        self.plot.setLabel("left", "North [m]")
        self.widget.setToolTip(
            "Drag a transmitter marker to move it; the building switches to an explicit "
            "(manual) placement. Building radios must stay inside their building, ambient "
            "radios outside every building."
        )
        self.snap = QDoubleSpinBox()
        self.snap.setRange(0.0, 5.0)
        self.snap.setDecimals(2)
        self.snap.setSingleStep(0.25)
        self.snap.setSuffix(" m")
        self.snap.setToolTip("Grid pitch a dropped marker snaps to (0: no snapping).")
        self.world: World | None = None
        self._world_source: Any = None
        self.world_items: list[Any] = []
        self.markers: dict[str, Any] = {}
        top = QHBoxLayout()
        top.addWidget(QLabel("Snap grid"))
        top.addWidget(self.snap)
        top.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self.widget, 1)

    def show_rows(self, survey: RadioMapProject, rows: list[txedit.EditorRow]) -> None:
        """Redraw the world (when it changed) and the markers of the active radios."""
        if self._world_source != survey.world:
            for item in self.world_items:
                self.plot.removeItem(item)
            try:
                self.world = txedit.survey_world(survey)
            except ConfigError:
                self.world = None
            self._world_source = survey.world
            self.world_items = add_world(self.plot, self.world) if self.world else []
        for marker in self.markers.values():
            self.plot.removeItem(marker)
        self.markers = {}
        for row in rows:
            if not row.enabled:
                continue
            marker = pg.TargetItem(
                pos=(row.east_m, row.north_m),
                size=11,
                movable=True,
                pen=pg.mkPen(TECH_COLORS[row.technology], width=2),
                label=row.id,
                labelOpts={"color": TECH_COLORS[row.technology], "offset": (6, -6)},
            )
            marker.setZValue(20)
            marker.setToolTip(f"{row.id}: drag to move")
            marker.sigPositionChangeFinished.connect(
                lambda m, tx=row.id: self.drop(tx, float(m.pos().x()), float(m.pos().y()))
            )
            self.plot.addItem(marker)
            self.markers[row.id] = marker

    def drop(self, tx_id: str, east_m: float, north_m: float) -> bool:
        """Move ``tx_id`` to the dropped position through the survey undo stack."""
        snap = self.snap.value()
        tab = self.editor.tab
        done = tab.request(
            f"Move {tx_id} to ({east_m:.2f}, {north_m:.2f}) m",
            lambda s: txedit.move_transmitter(s, tx_id, east_m, north_m, snap_m=snap),
        )
        if not done and tab.survey is not None:
            tab.refresh()  # put the marker back
        return done


class TransmitterEditor(QWidget):
    """Per-transmitter table editor (REQ-RMP-004) with add/remove and the plan view.

    Editing a cell of a generated building freezes that building as an explicit
    (``manual``) placement first; ``Placement`` in the per-building panel goes back to a
    generated strategy. Invalid values are refused inline and the table is restored.
    """

    def __init__(self, tab: RadioMapStudio) -> None:
        super().__init__()
        self.tab = tab
        self.rows: list[txedit.EditorRow] = []
        self._filling = False
        self.table = QTableWidget(0, len(TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels(TABLE_COLUMNS)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.itemChanged.connect(self._item_changed)
        self.target = QComboBox()
        self.target.setToolTip("Where a new radio is added: a building, or outside (ambient).")
        self.add_ble = QPushButton("Add BLE")
        self.add_wifi = QPushButton("Add Wi-Fi")
        self.remove = QPushButton("Remove selected")
        for button, tech in ((self.add_ble, "ble"), (self.add_wifi, "wifi")):
            button.clicked.connect(lambda _c=False, t=tech: self.add(t))
        self.remove.clicked.connect(self.remove_selected)
        note = QLabel(
            f"Editable: On, Band (Wi-Fi), Channels, position, RSS at d0, Tx power, interval. "
            f"{UNVERIFIED_MARK} marks unverified values (see the cell tooltip)."
        )
        note.setWordWrap(True)
        buttons = QHBoxLayout()
        buttons.addWidget(QLabel("Add to"))
        buttons.addWidget(self.target, 1)
        buttons.addWidget(self.add_ble)
        buttons.addWidget(self.add_wifi)
        buttons.addWidget(self.remove)
        upper = QWidget()
        ul = QVBoxLayout(upper)
        ul.setContentsMargins(0, 0, 0, 0)
        ul.addWidget(self.table, 1)
        ul.addLayout(buttons)
        ul.addWidget(note)
        self.plan = TransmitterPlan(self)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(upper)
        splitter.addWidget(self.plan)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)

    # -------------------------------------------------------------- refresh
    def refresh(self, survey: RadioMapProject) -> None:
        """Show the survey's radios (active, then disabled) and the add targets."""
        try:
            rows = txedit.editor_rows(survey)
            buildings = tuple(b.id for b in txedit.survey_world(survey).buildings)
        except ConfigError as exc:
            self.rows = []
            self.table.setRowCount(0)
            self.tab.show_error(str(exc))
            return
        targets = [*buildings, AMBIENT_TARGET]
        if [self.target.itemText(i) for i in range(self.target.count())] != targets:
            current = self.target.currentText()
            self.target.clear()
            self.target.addItems(targets)
            if current in targets:
                self.target.setCurrentText(current)
        self.rows = rows
        self._fill(rows)
        self.plan.show_rows(survey, rows)

    def _fill(self, rows: list[txedit.EditorRow]) -> None:
        self._filling = True
        try:
            if self.table.rowCount() != len(rows):
                self.table.setRowCount(len(rows))
            for r, row in enumerate(rows):
                self._fill_row(r, row)
            self.table.resizeColumnsToContents()
        finally:
            self._filling = False

    def _cell(self, r: int, c: int, text: str, editable: bool, tip: str = "") -> None:
        item = self.table.item(r, c)
        if item is None:
            item = QTableWidgetItem()
            self.table.setItem(r, c, item)
        item.setText(text)
        flags = Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled
        item.setFlags(flags | Qt.ItemFlag.ItemIsEditable if editable else flags)
        item.setToolTip(tip)

    def _fill_row(self, r: int, row: txedit.EditorRow) -> None:
        on = self.table.item(r, 0)
        if on is None:
            on = QTableWidgetItem()
            self.table.setItem(r, 0, on)
        on.setText("")
        on.setFlags(
            Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsUserCheckable
        )
        on.setCheckState(Qt.CheckState.Checked if row.enabled else Qt.CheckState.Unchecked)
        on.setToolTip("Unticked: kept in the survey (disabled_transmitters), never generated.")
        on.setData(Qt.ItemDataRole.UserRole, row.id)
        where = row.building_id or "ambient"
        origin = "explicit" if row.manual else "generated (an edit freezes the building)"
        self._cell(r, 1, row.id, False, f"{row.id}: {origin}")
        self._cell(r, 2, where, False)
        self._cell(r, 3, row.technology, False)
        self._cell(
            r,
            4,
            row.band,
            row.technology == "wifi",
            "Wi-Fi band: 2.4GHz or 5GHz (switching sets channel 1 or 36); BLE is 2.4GHz.",
        )
        self._cell(
            r,
            5,
            ",".join(str(c) for c in row.channels),
            True,
            "BLE: a subset of the advertising channels 37,38,39. Wi-Fi: one channel of its "
            "band (2.4GHz: 1-14, 5GHz: 32-177).",
        )
        values = {
            "east": (row.east_m, row.position_provenance),
            "north": (row.north_m, row.position_provenance),
            "up": (row.up_m, row.position_provenance),
            "reference_rss": (row.reference_rss.value, row.reference_rss.provenance),
            "transmit_power": (row.transmit_power.value, row.transmit_power.provenance),
            "interval": (row.interval.value, row.interval.provenance),
        }
        for c, name in NUMERIC_COLUMNS.items():
            value, provenance = values[name]
            info = txedit.FIELDS[name]
            self._cell(
                r,
                c,
                _marked(f"{value:.3f}" if c <= 8 else f"{value:g}", provenance),
                True,
                provenance_tooltip(
                    info.label, info.unit, provenance, info.meaning, info.range_text()
                ),
            )

    # -------------------------------------------------------------- edits
    def _item_changed(self, item: QTableWidgetItem) -> None:
        if self._filling or self.tab._loading:
            return
        r, c = item.row(), item.column()
        if r >= len(self.rows):
            return
        row = self.rows[r]
        edit: SurveyEdit
        try:
            if c == 0:
                on = item.checkState() == Qt.CheckState.Checked
                label = f"{row.id}: {'on' if on else 'off'}"
                edit = lambda s: txedit.set_enabled(s, row.id, on)  # noqa: E731
            elif c == 4:
                band = item.text().strip()
                label = f"{row.id}: band {band}"
                edit = lambda s: txedit.set_band(s, row.id, band)  # noqa: E731
            elif c == 5:
                channels = txedit.parse_channels(item.text())
                label = f"{row.id}: channels {','.join(map(str, channels))}"
                edit = lambda s: txedit.set_channels(s, row.id, channels)  # noqa: E731
            elif c in NUMERIC_COLUMNS:
                name, value = NUMERIC_COLUMNS[c], _number(item.text())
                label = f"{row.id}: {txedit.FIELDS[name].label} = {value:g}"
                edit = self._numeric_edit(row, name, value)
            else:
                return
        except ConfigError as exc:
            self.tab.show_error(str(exc))
            self.tab.refresh()
            return
        self.tab.request(label, edit)

    @staticmethod
    def _numeric_edit(row: txedit.EditorRow, name: str, value: float) -> SurveyEdit:
        if name in ("east", "north", "up"):
            east, north, up = row.east_m, row.north_m, row.up_m
            if name == "east":
                east = value
            elif name == "north":
                north = value
            else:
                up = value
            return lambda s: txedit.set_position(s, row.id, east, north, up)
        if name == "interval":
            return lambda s: txedit.set_interval(s, row.id, value)
        return lambda s: txedit.set_power(s, row.id, name, value)

    def add(self, technology: str) -> bool:
        """Add a radio of ``technology`` to the selected building (or outside)."""
        target = self.target.currentText()
        building = None if target == AMBIENT_TARGET else target
        where = target if building else "ambient"
        return self.tab.request(
            f"Add {technology} radio ({where})",
            lambda s: txedit.add_transmitter(s, building, technology),
        )

    def selected_ids(self) -> list[str]:
        """IDs of the selected table rows."""
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.rows[r].id for r in rows if r < len(self.rows)]

    def remove_selected(self) -> bool:
        """Delete the selected radio (one undoable edit per click)."""
        ids = self.selected_ids()
        if not ids:
            self.tab.show_error("Select a transmitter row first")
            return False

        def edit(s: RadioMapProject) -> RadioMapProject:
            for tx_id in ids:
                s = txedit.remove_transmitter(s, tx_id)
            return s

        return self.tab.request(f"Remove {', '.join(ids)}", edit)


class RadioMapStudio(QWidget):
    """Radio Map Studio tab: survey editing, background generation and bundle views."""

    edited = Signal(str, object)
    """``(label, RadioMapProject)`` of one accepted survey edit."""
    generated = Signal(object)
    """Path of a finished bundle."""

    def __init__(self, output_root: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.output_root = output_root
        self.survey: RadioMapProject | None = None
        self.run_project: InertialProject | None = None
        self.bundle: Path | None = None
        self.stale = True
        self._loading = False
        self._thread: QThread | None = None
        self._worker: CallWorker | None = None
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        controls = QWidget()
        cl = QVBoxLayout(controls)

        source = QGroupBox("Survey file (separate from the run project)")
        sl = QVBoxLayout(source)
        self.sync_label = QLabel("")
        self.sync_label.setWordWrap(True)
        self.copy_button = QPushButton("Copy world and radios from the run project")
        self.copy_button.setToolTip(
            "Take the run project's world, seeds, magnetic field and radio section; the survey "
            "design, sampling and split stay as they are. One way only (ADR-064)."
        )
        self.copy_button.clicked.connect(self.copy_from_project)
        files = QHBoxLayout()
        self.open_button = QPushButton("Open survey…")
        self.open_button.clicked.connect(self.open_dialog)
        self.save_button = QPushButton("Save survey as…")
        self.save_button.setToolTip(
            "Writes the S2 survey YAML; `thesisim radiomap generate <file>` reproduces the dataset."
        )
        self.save_button.clicked.connect(self.save_dialog)
        files.addWidget(self.open_button)
        files.addWidget(self.save_button)
        sl.addWidget(self.sync_label)
        sl.addWidget(self.copy_button)
        sl.addLayout(files)
        cl.addWidget(source)

        radios = QGroupBox("Transmitters per building")
        self.radio_grid = QGridLayout(radios)
        for column, text in enumerate(("Building", "BLE", "Wi-Fi", "Placement")):
            self.radio_grid.addWidget(QLabel(f"<b>{text}</b>"), 0, column)
        self.count_boxes: dict[str, tuple[QSpinBox, QSpinBox, QComboBox]] = {}
        self._radio_widgets: list[QWidget] = []
        cl.addWidget(radios)

        propagation = QGroupBox("Propagation (deterministic mean)")
        pl = QFormLayout(propagation)
        self.model = QComboBox()
        self.model.addItems(studio.PROPAGATION_MODELS)
        self.model.setToolTip(
            "Native log-distance, dual-slope and multi-wall models; the ITU-style model only "
            "inside its verified domain (M3). Synthetic and uncalibrated."
        )
        self.model.currentTextChanged.connect(
            lambda m: self.request(
                f"Propagation model = {m}", lambda s: studio.set_propagation_model(s, m)
            )
        )
        pl.addRow("Model", self.model)
        self.propagation_form = SurveyForm(self, ("propagation",), "Propagation")
        pl.addRow(self.propagation_form)
        cl.addWidget(propagation)

        noise = QGroupBox("Stochastic components")
        nl = QVBoxLayout(noise)
        self.noise_boxes: dict[str, QCheckBox] = {}
        for name in studio.NOISE_SWITCHES:
            box = QCheckBox(name.removesuffix("_enabled").replace("_", " "))
            box.toggled.connect(
                lambda on, n=name: self.request(
                    f"{n} = {on}", lambda s: studio.set_noise_switch(s, n, on)
                )
            )
            nl.addWidget(box)
            self.noise_boxes[name] = box
        self.noise_form = SurveyForm(self, ("rf_noise",), "RF noise")
        nl.addWidget(self.noise_form)
        cl.addWidget(noise)

        design = QGroupBox("Survey design")
        dl = QFormLayout(design)
        self.method = QComboBox()
        self.method.addItems(studio.SURVEY_METHODS)
        self.method.setToolTip(
            "grid and random: static reference points; walk_survey: one seeded continuous "
            "centerline walk (needs a spatial-block, device or session split)."
        )
        self.method.currentTextChanged.connect(
            lambda m: self.request(f"Survey method = {m}", lambda s: studio.set_survey_method(s, m))
        )
        dl.addRow("Method", self.method)
        self.design_form = SurveyForm(self, ("survey",), "Survey")
        dl.addRow(self.design_form)
        self.random_count = QSpinBox()
        self.random_count.setRange(1, 10000)
        self.random_count.setKeyboardTracking(False)
        self.random_count.valueChanged.connect(
            lambda v: self.request(f"Random points = {v}", lambda s: studio.set_random_count(s, v))
        )
        dl.addRow("Random points", self.random_count)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2**31 - 1)
        self.seed.setKeyboardTracking(False)
        self.seed.setToolTip("Survey seed: independent of the run seed (M3 stream separation).")
        self.seed.valueChanged.connect(
            lambda v: self.request(f"Survey seed = {v}", lambda s: studio.set_survey_seed(s, v))
        )
        dl.addRow("Survey seed", self.seed)
        cl.addWidget(design)

        sampling = QGroupBox("Sampling dimensions")
        ml = QFormLayout(sampling)
        self.samples = QSpinBox()
        self.samples.setRange(1, 10000)
        self.samples.setKeyboardTracking(False)
        self.samples.valueChanged.connect(
            lambda v: self.request(
                f"Samples per point = {v}", lambda s: studio.set_samples_per_point(s, v)
            )
        )
        ml.addRow("Samples per point", self.samples)
        self.headings = QSpinBox()
        self.headings.setRange(1, studio.MAX_HEADINGS)
        self.headings.setKeyboardTracking(False)
        self.headings.setToolTip("Evenly spaced capture headings 2πk/n.")
        self.headings.valueChanged.connect(
            lambda v: self.request(f"Headings = {v}", lambda s: studio.set_heading_count(s, v))
        )
        ml.addRow("Headings", self.headings)
        self.collection_form = SurveyForm(self, ("collection",), "Collection")
        ml.addRow(self.collection_form)
        self.mode_boxes: dict[str, QCheckBox] = {}
        modes = QHBoxLayout()
        for mode in studio.CARRYING_MODES:
            box = QCheckBox(mode.replace("_", " "))
            box.toggled.connect(lambda _on: self._modes_changed())
            modes.addWidget(box)
            self.mode_boxes[mode] = box
        ml.addRow("Carrying modes", modes)
        self.device_row = QHBoxLayout()
        self.device_boxes: dict[str, QCheckBox] = {}
        ml.addRow("Device models", self.device_row)
        self.axes_label = QLabel("")
        self.axes_label.setToolTip("Sessions (and custom devices) are edited in the survey YAML.")
        ml.addRow("Devices / sessions", self.axes_label)
        self.split = QComboBox()
        self.split.addItems(studio.SPLIT_METHODS)
        self.split.currentTextChanged.connect(
            lambda m: self.request(f"Split = {m}", lambda s: studio.set_split_method(s, m))
        )
        ml.addRow("Split", self.split)
        self.split_form = SurveyForm(self, ("split",), "Split")
        ml.addRow(self.split_form)
        self.size_label = QLabel("")
        ml.addRow("Size", self.size_label)
        self.gnss_box = QCheckBox("GNSS availability/quality columns (optional)")
        self.gnss_box.setToolTip(
            "Adds gnss_regime, gnss_availability, gnss_sigma_scale and gnss_horizontal_sigma_m "
            "to every fingerprint row: deterministic proxies of the declared GNSS quality-zone "
            "model at the capture position (entrances, canyon zones). Off by default; no "
            "sampled fixes. Synthetic E0."
        )
        self.gnss_box.toggled.connect(
            lambda on: self.request(
                f"GNSS quality columns = {on}", lambda s: txedit.set_gnss_column(s, on)
            )
        )
        ml.addRow("Modalities", self.gnss_box)
        cl.addWidget(sampling)

        generate = QGroupBox("Generate")
        gl = QFormLayout(generate)
        self.max_rows = QSpinBox()
        self.max_rows.setRange(1, 2_000_000_000)
        self.max_rows.setValue(studio.DEFAULT_MAX_ROWS)
        self.max_rows.setToolTip("Generation refuses surveys above this row count.")
        gl.addRow("Row cap", self.max_rows)
        self.generate_button = QPushButton("Generate dataset")
        self.generate_button.setToolTip(
            "Writes one synthetic (E0) radio-map bundle in a background worker: fingerprints, "
            "QA maps, rasters, UJI/Tampere-style exports and a data card."
        )
        self.generate_button.clicked.connect(self.generate)
        self.open_bundle_button = QPushButton("Open bundle…")
        self.open_bundle_button.clicked.connect(self.open_bundle_dialog)
        buttons = QHBoxLayout()
        buttons.addWidget(self.generate_button)
        buttons.addWidget(self.open_bundle_button)
        gl.addRow(buttons)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        gl.addRow(self.progress)
        cl.addWidget(generate)
        cl.addWidget(self.status)
        cl.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        scroll.setMinimumWidth(430)

        self.views = QTabWidget()
        self.editor = TransmitterEditor(self)
        self.table = self.editor.table
        self.plan = self.editor.plan
        self.qa_map = QaMap()
        self.rss_view = RssDistanceView()
        self.counts = CountsView()
        self.exports = QListWidget()
        self.card = QPlainTextEdit()
        self.card.setReadOnly(True)
        self.views.addTab(self.editor, "Transmitters")
        self.views.addTab(self.qa_map, "QA heatmaps")
        self.views.addTab(self.rss_view, "RSS vs distance")
        self.views.addTab(self.counts, "Sample counts")
        self.views.addTab(self.exports, "Exports")
        self.views.addTab(self.card, "Data card")
        self.bundle_label = QLabel("No dataset generated in this session.")
        self.bundle_label.setWordWrap(True)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(QLabel("<b>Radio Map Studio</b> — SYNTHETIC (E0) datasets; no training."))
        rl.addWidget(self.bundle_label)
        rl.addWidget(self.views, 1)

        splitter = QSplitter()
        splitter.addWidget(scroll)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        layout = QVBoxLayout(self)
        layout.addWidget(splitter)

    # ------------------------------------------------------------------ editing
    def request(self, label: str, edit: SurveyEdit) -> bool:
        """Apply ``edit`` headlessly; emit it, or show why it was rejected."""
        if self.survey is None or self._loading:
            return False
        try:
            new = edit(self.survey)
        except ConfigError as exc:
            self.show_error(str(exc))
            self.refresh()
            return False
        if new is self.survey or new == self.survey:
            return False
        self.edited.emit(label, new)
        return True

    def show_error(self, message: str) -> None:
        """Inline error message (REQ-GUI-060)."""
        self.status.setText(f"✗ {message}")
        self.status.setStyleSheet(ERROR_STYLE)

    def set_survey(self, survey: RadioMapProject) -> None:
        """Show ``survey`` (after an edit, an undo, a redo, a copy or an open)."""
        self.survey = survey
        self.stale = False
        self.refresh()

    def set_run_project(self, project: InertialProject) -> None:
        """Remember the run project (the copy source); the survey itself does not change."""
        self.run_project = project
        self.stale = True

    def ensure_survey(self) -> RadioMapProject | None:
        """Create the survey from the run project the first time the tab is shown."""
        if self.survey is None and self.run_project is not None:
            try:
                self.survey = studio.survey_from_project(self.run_project)
            except ConfigError as exc:
                self.survey = studio.default_survey()
                self.show_error(f"Run project not copied, shipped defaults used: {exc}")
        return self.survey

    def copy_from_project(self) -> None:
        """Copy world, seeds, magnetic field and radio section of the run project (undoable)."""
        project = self.run_project
        if project is None:
            self.show_error("No run project loaded")
            return
        self.request(
            "Copy world and radios from the run project",
            lambda s: studio.survey_from_project(project, s),
        )

    def _modes_changed(self) -> None:
        modes = tuple(m for m, box in self.mode_boxes.items() if box.isChecked())
        self.request(
            f"Carrying modes = {', '.join(modes) or 'none'}",
            lambda s: studio.set_carrying_modes(s, modes),
        )

    def _counts_changed(self, building: str) -> None:
        ble, wifi, _ = self.count_boxes[building]
        b, w = ble.value(), wifi.value()
        self.request(
            f"{building}: {b} BLE + {w} Wi-Fi",
            lambda s: studio.set_building_counts(s, building, b, w),
        )

    def _strategy_changed(self, building: str, strategy: str) -> None:
        if strategy == MANUAL:
            self.request(
                f"{building}: placement = manual (explicit radios)",
                lambda s: txedit.freeze_manual(s, building),
            )
            return
        self.request(
            f"{building}: placement = {strategy}",
            lambda s: txedit.use_generated(s, building, strategy),
        )

    def _devices_changed(self) -> None:
        ids = tuple(d for d, box in self.device_boxes.items() if box.isChecked())
        self.request(
            f"Device models = {', '.join(ids) or 'none'}",
            lambda s: txedit.set_devices(s, ids),
        )

    def _refresh_devices(self, survey: RadioMapProject) -> None:
        choices = txedit.device_choices(survey)
        if tuple(self.device_boxes) != choices:
            for box in self.device_boxes.values():
                self.device_row.removeWidget(box)
                box.deleteLater()
            self.device_boxes = {}
            for device_id in choices:
                box = QCheckBox(device_id)
                box.setToolTip(
                    txedit.DEVICE_PRESETS.get(device_id, "Device declared in the survey YAML")
                    + ". One row set per selected device model (REQ-RMP-006)."
                )
                box.toggled.connect(lambda _on: self._devices_changed())
                self.device_row.addWidget(box)
                self.device_boxes[device_id] = box
        selected = {d.id for d in survey.collection.devices}
        for device_id, box in self.device_boxes.items():
            box.setChecked(device_id in selected)

    # ------------------------------------------------------------------ refresh
    def refresh(self) -> None:
        """Redraw every widget from ``self.survey`` without emitting edits."""
        survey = self.survey
        if survey is None:
            return
        self._loading = True
        try:
            self._refresh_sync(survey)
            self._refresh_radios(survey)
            self.model.setCurrentText(survey.propagation.model)
            self.propagation_form.refresh(survey)
            for name, box in self.noise_boxes.items():
                box.setChecked(bool(getattr(survey.rf_noise, name)))
            self.noise_form.refresh(survey)
            self.method.setCurrentText(survey.survey.method)
            self.design_form.refresh(survey)
            self.random_count.setValue(survey.survey.random_count)
            self.random_count.setEnabled(survey.survey.method == "random")
            self.seed.setValue(survey.survey_seed)
            c = survey.collection
            self.samples.setValue(c.samples_per_point)
            self.headings.setValue(len(c.headings))
            static = survey.walking is None
            self.samples.setEnabled(static)
            self.headings.setEnabled(static)
            self.collection_form.refresh(survey)
            for mode, box in self.mode_boxes.items():
                box.setChecked(mode in c.carrying_modes)
            self.axes_label.setText(
                f"{len(c.devices)} device(s): {', '.join(d.id for d in c.devices)}; "
                f"{len(c.sessions)} session(s): {', '.join(s.id for s in c.sessions)}"
            )
            self._refresh_devices(survey)
            self.split.setCurrentText(survey.split.method)
            self.split_form.refresh(survey)
            size = studio.survey_size(survey)
            self.size_label.setText(size.message)
            self.size_label.setStyleSheet(ERROR_STYLE if size.message.startswith("✗") else "")
            self.gnss_box.setChecked(survey.gnss_quality is not None)
            self.editor.refresh(survey)
        finally:
            self._loading = False

    def _refresh_sync(self, survey: RadioMapProject) -> None:
        if self.run_project is None:
            self.sync_label.setText("No run project loaded.")
            self.sync_label.setStyleSheet("")
        elif studio.matches_project(survey, self.run_project):
            self.sync_label.setText("✓ World, seeds and radios match the run project.")
            self.sync_label.setStyleSheet(OK_STYLE)
        else:
            self.sync_label.setText(
                "⚠ The survey's world, seeds or radios differ from the run project "
                "(edited here, or the project changed). Copy to align them."
            )
            self.sync_label.setStyleSheet(WARN_STYLE)

    def _refresh_radios(self, survey: RadioMapProject) -> None:
        try:
            buildings = tuple(b.id for b in txedit.survey_world(survey).buildings)
        except ConfigError as exc:
            self.show_error(str(exc))
            return
        if tuple(self.count_boxes) != buildings:
            for widget in self._radio_widgets:
                self.radio_grid.removeWidget(widget)
                widget.deleteLater()
            self._radio_widgets = []
            self.count_boxes = {}
            for row, building in enumerate(buildings, start=1):
                ble, wifi = QSpinBox(), QSpinBox()
                for box, tech in ((ble, "BLE beacons"), (wifi, "Wi-Fi access points")):
                    box.setRange(0, 128)
                    box.setKeyboardTracking(False)
                    box.setToolTip(f"{tech} placed in building {building} (default 4).")
                    box.valueChanged.connect(lambda _v, b=building: self._counts_changed(b))
                strategy = QComboBox()
                strategy.addItems((*studio.STRATEGIES, MANUAL))
                strategy.setToolTip(
                    "Deterministic placement (greedy over a finite grid for max_coverage and "
                    "min_gdop; not a global optimum). manual: the current radios become "
                    "explicit and are edited in the Transmitters table and plan view; "
                    "choosing a generated strategy again discards them."
                )
                strategy.currentTextChanged.connect(
                    lambda s, b=building: self._strategy_changed(b, s)
                )
                name = QLabel(building)
                self._radio_widgets += [name, ble, wifi, strategy]
                self.radio_grid.addWidget(name, row, 0)
                self.radio_grid.addWidget(ble, row, 1)
                self.radio_grid.addWidget(wifi, row, 2)
                self.radio_grid.addWidget(strategy, row, 3)
                self.count_boxes[building] = (ble, wifi, strategy)
        for building, (ble, wifi, strategy) in self.count_boxes.items():
            placement = studio.effective_placement(survey, building)
            ble.setValue(placement.ble_count)
            wifi.setValue(placement.wifi_count)
            strategy.setCurrentText(placement.strategy)
            manual = placement.strategy == MANUAL
            for box in (ble, wifi):  # explicit radios: counts follow the table (add/remove)
                box.setEnabled(not manual)

    # ------------------------------------------------------------------ files
    def open_dialog(self) -> None:
        """Open a saved survey YAML (undoable through the studio stack)."""
        name, _ = QFileDialog.getOpenFileName(
            self, "Open radio-map survey", str(self.output_root), "Survey (*.yaml *.yml)"
        )
        if name:
            self.open_survey(Path(name))

    def open_survey(self, path: Path) -> bool:
        """Load ``path`` as the studio survey; errors are shown inline."""
        try:
            loaded = studio.load_survey(path)
        except ThesisimError as exc:
            self.show_error(f"Cannot open {path.name}: {exc}")
            return False
        return self.request(f"Open survey {path.name}", lambda _s: loaded)

    def save_dialog(self) -> None:
        """Save the survey YAML under a new name."""
        name, _ = QFileDialog.getSaveFileName(
            self, "Save radio-map survey", str(self.output_root), "Survey (*.radiomap.yaml)"
        )
        if name:
            self.save_survey(Path(name), overwrite=True)

    def save_survey(self, path: Path, *, overwrite: bool = False) -> bool:
        """Write the survey YAML; the result is shown inline."""
        if self.survey is None:
            return False
        try:
            studio.save_survey(self.survey, path, overwrite=overwrite)
        except (ThesisimError, OSError) as exc:
            self.show_error(f"Cannot save: {exc}")
            return False
        self.status.setText(f"✓ Saved {path.name} (thesisim radiomap generate {path.name})")
        self.status.setStyleSheet(OK_STYLE)
        return True

    # ------------------------------------------------------------------ generation
    @property
    def running(self) -> bool:
        """Whether a generation worker is running."""
        return self._thread is not None

    def generate(self) -> None:
        """Generate one dataset from the current survey in a background worker."""
        survey = self.survey
        if survey is None or self.running:
            return
        root, cap = self.output_root, self.max_rows.value()
        worker = CallWorker(lambda: studio.generate(survey, root, cap))
        worker.finished.connect(self._generated)
        worker.failed.connect(self._failed)
        self._worker = worker
        self._thread = start_worker(worker)
        self._thread.finished.connect(self._thread_done)
        self.generate_button.setEnabled(False)
        self.progress.setRange(0, 0)  # busy: write_radiomap reports no fractions
        self.status.setText("Generating the synthetic radio map in the background…")
        self.status.setStyleSheet("")

    def _thread_done(self) -> None:
        self._thread, self._worker = None, None
        self.generate_button.setEnabled(True)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)

    def _generated(self, bundle: Path) -> None:
        self.show_bundle(bundle)
        self.status.setText(f"✓ SYNTHETIC radio map (E0): {bundle}")
        self.status.setStyleSheet(OK_STYLE)
        self.generated.emit(bundle)

    def _failed(self, message: str) -> None:
        self.show_error(f"Generation failed: {message}")

    def open_bundle_dialog(self) -> None:
        """Show the QA maps, exports and data card of an existing bundle."""
        name = QFileDialog.getExistingDirectory(
            self, "Open radio-map bundle", str(self.output_root)
        )
        if name:
            self.show_bundle(Path(name))

    def show_bundle(self, bundle: Path) -> bool:
        """Load the QA maps, export list and data card of ``bundle`` into the views."""
        try:
            maps = studio.read_qa(bundle)
            card = studio.read_data_card(bundle)
            exports = studio.export_files(bundle)
        except (ThesisimError, OSError, KeyError, ValueError) as exc:
            self.show_error(f"Not a radio-map bundle: {exc}")
            return False
        try:
            world = studio.bundle_world(bundle)
        except ThesisimError:
            world = None  # the points are still drawn; the outline is optional
        self.bundle = bundle
        notes: list[str] = []
        rss: views.RssLayers | None = None
        recovery: views.Recovery | None = None
        counts: list[views.CountRow] = []
        try:
            rss = views.read_rss_layers(bundle)
        except (ThesisimError, OSError, KeyError, ValueError) as exc:
            notes.append(f"RSS layers: {exc}")
        try:
            recovery = views.read_recovery(bundle)
        except (ThesisimError, OSError, KeyError, ValueError) as exc:
            notes.append(f"RSS vs distance: {exc}")
        try:
            counts = views.sample_counts(bundle)
        except (ThesisimError, OSError, KeyError, ValueError) as exc:
            notes.append(f"Sample counts: {exc}")
        self.qa_map.set_maps(maps, world, rss)
        self.rss_view.set_bundle(recovery, rss)
        self.counts.set_rows(counts)
        if notes:
            self.show_error("Bundle shown without " + "; ".join(notes))
        self.card.setPlainText(card)
        self.exports.clear()
        self.exports.addItems(exports)
        self.bundle_label.setText(f"Bundle: {bundle} — {len(maps.position_enu_m)} reference points")
        return True
