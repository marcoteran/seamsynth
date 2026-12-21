"""M9 editor tab, block 2: Sensors (REQ-GUI-015).

Enable/disable and configure each configured sensor (rates, noise, latency, dropout, with
provenance tooltips) and script time- or zone-based faults with a timeline preview. Like
the block-1 tabs it only *requests* headless edits from ``thesisim.batch.project_edits``;
the main window applies them through the project undo stack. Nothing here simulates:
the timeline draws the saved fault rules, not their activation along a trajectory.
"""

from __future__ import annotations

import math

import pyqtgraph as pg  # type: ignore[import-untyped]
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from thesisim.batch import project_edits as edits
from thesisim.core.measurements import SENSOR_UNITS
from thesisim.gui.editors import EditorTab, ParameterForm

MODE_COLORS = {
    "hard": "#b00020",
    "degrade": "#e69f00",
    "intermittent": "#56b4e9",
    "stuck": "#7f7f7f",
    "bias_jump": "#cc79a7",
    "outlier_burst": "#009e73",
}
"""Okabe-Ito-like colours of the fault modes on the timeline."""

NOT_LISTED = (
    "Optional sensors (barometer, VIO, UWB, context) and plugin sensors are configured in "
    "the project YAML; they are not listed here."
)


def vector_unit(sensor_id: str) -> str:
    """Default unit of a bias/outlier vector for ``sensor_id`` (editable in the form)."""
    return {
        **{str(k): v for k, v in SENSOR_UNITS.items()},
        "gnss": "m",
        "pdr": "m",
        "step_detector": "m/s2",
        "wifi": "dB",
        "ble": "dB",
    }.get(sensor_id, "")


class SensorsTab(EditorTab):
    """Sensor list with switches, per-sensor parameter forms, fault script and timeline."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.entries: list[edits.SensorEntry] = []
        self.forms: list[ParameterForm] = []
        self.form_sensor: str | None = None
        # Sensor list (checkable)
        self.sensor_list = QListWidget()
        self.sensor_list.setToolTip("Configured sensors; untick to disable one.")
        self.sensor_list.itemChanged.connect(self._toggled)
        self.sensor_list.currentRowChanged.connect(lambda _: self._show_forms())
        self.form_title = QLabel("")
        self.form_host = QWidget()
        self.form_layout = QVBoxLayout(self.form_host)
        forms = QScrollArea()
        forms.setWidgetResizable(True)
        forms.setWidget(self.form_host)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.addWidget(QLabel("Sensors"))
        ll.addWidget(self.sensor_list, 1)
        hint = QLabel(NOT_LISTED)
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #666666; font-size: 8pt;")
        ll.addWidget(hint)
        middle = QWidget()
        ml = QVBoxLayout(middle)
        ml.addWidget(self.form_title)
        ml.addWidget(forms, 1)
        # Fault script editor
        script = QGroupBox("Fault / dropout script")
        fl = QFormLayout(script)
        self.fault_sensor = QComboBox()
        self.fault_sensor.currentTextChanged.connect(lambda _: self._fault_sensor_changed())
        self.fault_mode = QComboBox()
        self.fault_mode.addItems(edits.FAULT_MODES)
        self.fault_mode.currentTextChanged.connect(lambda _: self._mode_changed())
        self.timed = QCheckBox("Time window")
        self.timed.setChecked(True)
        self.fault_start = self._seconds()
        self.fault_end = self._seconds()
        self.fault_end.setValue(10.0)
        window = QHBoxLayout()
        window.addWidget(self.timed)
        window.addWidget(self.fault_start)
        window.addWidget(QLabel("to"))
        window.addWidget(self.fault_end)
        self.fault_zones = QListWidget()
        self.fault_zones.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self.fault_zones.setMaximumHeight(90)
        self.fault_zones.setToolTip(
            "Zones (optional): the fault applies only inside them; with a time window, "
            "both restrictions apply."
        )
        self.fault_parameter = QDoubleSpinBox()
        self.fault_parameter.setDecimals(3)
        self.fault_parameter.setRange(0.0, 1e3)
        self.fault_parameter.setToolTip(
            "degrade: noise sigma scale (>= 1); intermittent: report probability (<= 1)."
        )
        self.fault_vector = QLineEdit()
        self.fault_vector.setPlaceholderText("e.g. 0.5, 0, 0")
        self.fault_vector.setToolTip("bias_jump: offsets; outlier_burst: standard deviations.")
        self.fault_unit = QLineEdit()
        add = QPushButton("Add fault")
        add.clicked.connect(self._add_fault)
        fl.addRow("sensor", self.fault_sensor)
        fl.addRow("mode", self.fault_mode)
        fl.addRow("window [s]", window)
        fl.addRow("zones", self.fault_zones)
        fl.addRow("parameter", self.fault_parameter)
        fl.addRow("vector", self.fault_vector)
        fl.addRow("vector unit", self.fault_unit)
        fl.addRow(add)
        self.fault_list = QListWidget()
        self.fault_list.setToolTip("Saved fault rules (project ``faults``).")
        remove = QPushButton("Remove selected fault")
        remove.clicked.connect(self._remove_fault)
        # Timeline preview
        self.timeline = pg.PlotWidget()
        self.timeline_plot = self.timeline.getPlotItem()
        self.timeline_plot.setLabel("bottom", "Time [s]")
        self.timeline_plot.showGrid(x=True, alpha=0.2)
        self.timeline.setToolTip(
            "Fault timeline preview: bars are time windows; dashed bars are zone-only rules "
            "(active whenever the pedestrian is inside the zones). Configuration only."
        )
        self.timeline.setMinimumHeight(150)
        self.bars: dict[str, tuple[float, float, float]] = {}
        """Drawn bars: fault ID -> (row, start, end) on the preview."""
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.addWidget(self.status)
        rl.addWidget(script)
        rl.addWidget(self.fault_list, 1)
        rl.addWidget(remove)
        top = QSplitter(Qt.Orientation.Horizontal)
        for w in (left, middle, right):
            top.addWidget(w)
        body = QVBoxLayout(self)
        body.addWidget(top, 3)
        body.addWidget(self.timeline, 1)
        self._mode_changed()

    @staticmethod
    def _seconds() -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setRange(0.0, 1e6)
        box.setDecimals(2)
        box.setSuffix(" s")
        return box

    # ------------------------------------------------------------------ refresh
    def refresh(self) -> None:
        project = self.project
        if project is None:
            return
        self._loading = True
        try:
            self.entries = edits.sensor_entries(project)
            current = self.selected_sensor()
            self.sensor_list.clear()
            for entry in self.entries:
                item = QListWidgetItem(entry.id)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(
                    Qt.CheckState.Checked if entry.enabled else Qt.CheckState.Unchecked
                )
                self.sensor_list.addItem(item)
            ids = [e.id for e in self.entries]
            self.sensor_list.setCurrentRow(ids.index(current) if current in ids else 0)
            self._show_forms(force=True)
            chosen = self.fault_sensor.currentText()
            self.fault_sensor.clear()
            self.fault_sensor.addItems(ids)
            if chosen in ids:
                self.fault_sensor.setCurrentText(chosen)
            self._fault_sensor_changed()
            self.fault_list.clear()
            for span in edits.fault_timeline(project):
                window = (
                    f"{span.start_s:g}–{span.end_s:g} s"
                    if span.start_s is not None and span.end_s is not None
                    else "zone-based"
                )
                self.fault_list.addItem(f"{span.fault_id}  {span.sensor_id}  {span.mode}  {window}")
            self._draw_timeline()
        finally:
            self._loading = False

    def selected_sensor(self) -> str | None:
        """ID of the sensor whose forms are shown."""
        item = self.sensor_list.currentItem()
        return item.text() if item is not None else None

    def _show_forms(self, force: bool = False) -> None:
        sensor = self.selected_sensor()
        if self.project is None or sensor is None:
            return
        entry = next(e for e in self.entries if e.id == sensor)
        if force or sensor != self.form_sensor:
            for form in self.forms:
                self.form_layout.removeWidget(form)
                form.deleteLater()
            self.forms = [
                ParameterForm(self, section, f"{sensor} {'.'.join(map(str, section[1:]))}")
                for section in entry.sections
            ]
            for form in self.forms:
                self.form_layout.addWidget(form)
            self.form_sensor = sensor
        self.form_title.setText(
            f"<b>{sensor}</b> ({'enabled' if entry.enabled else 'disabled'}); "
            "hover a value for its provenance."
        )
        was = self._loading
        self._loading = True
        try:
            for form in self.forms:
                form.refresh(self.project)
        finally:
            self._loading = was

    def _draw_timeline(self) -> None:
        project = self.project
        assert project is not None
        plot = self.timeline_plot
        plot.clear()
        self.bars = {}
        spans = edits.fault_timeline(project)
        rows = [e.id for e in self.entries]
        for s in spans:
            if s.sensor_id not in rows:
                rows.append(s.sensor_id)
        ends = [s.end_s for s in spans if s.end_s is not None]
        horizon = (
            project.acquisition_duration.value
            if project.acquisition_duration is not None
            else max([60.0, *ends])
        )
        for span in spans:
            row = float(rows.index(span.sensor_id))
            start = 0.0 if span.start_s is None else span.start_s
            end = horizon if span.end_s is None else span.end_s
            color = MODE_COLORS.get(span.mode, "#444444")
            style = Qt.PenStyle.DashLine if span.start_s is None else Qt.PenStyle.SolidLine
            plot.plot(
                [start, end], [row, row], pen=pg.mkPen(color, width=8, style=style), name=span.label
            )
            text = pg.TextItem(span.label, color=color, anchor=(0, 1))
            text.setPos(start, row)
            plot.addItem(text)
            self.bars[span.fault_id] = (row, start, end)
        axis = plot.getAxis("left")
        axis.setTicks([[(float(i), name) for i, name in enumerate(rows)]])
        plot.setYRange(-0.8, max(len(rows) - 0.2, 0.8))
        plot.setXRange(0.0, horizon if math.isfinite(horizon) else 60.0)

    # ------------------------------------------------------------------ edits
    def _toggled(self, item: QListWidgetItem) -> None:
        if self._loading:
            return
        on = item.checkState() == Qt.CheckState.Checked
        sensor = item.text()
        self.request(
            f"{sensor} {'enabled' if on else 'disabled'}",
            lambda p: edits.set_sensor_enabled(p, sensor, on),
        )

    def _fault_sensor_changed(self) -> None:
        sensor = self.fault_sensor.currentText()
        self.fault_unit.setText(vector_unit(sensor))
        self.fault_zones.clear()
        if self.project is not None and sensor:
            self.fault_zones.addItems(edits.fault_zone_choices(self.project, sensor))

    def _mode_changed(self) -> None:
        mode = self.fault_mode.currentText()
        self.fault_parameter.setEnabled(mode in ("degrade", "intermittent"))
        self.fault_parameter.setValue(2.0 if mode == "degrade" else 0.5)
        vector = mode in ("bias_jump", "outlier_burst")
        self.fault_vector.setEnabled(vector)
        self.fault_unit.setEnabled(vector)

    def _add_fault(self) -> None:
        sensor = self.fault_sensor.currentText()
        mode = self.fault_mode.currentText()
        zones = [i.text() for i in self.fault_zones.selectedItems()]
        timed = self.timed.isChecked()
        vector: list[float] = []
        if mode in ("bias_jump", "outlier_burst"):
            try:
                vector = [float(v) for v in self.fault_vector.text().split(",") if v.strip()]
            except ValueError:
                self.show_error(
                    f"Fault not added: the vector {self.fault_vector.text()!r} is not "
                    "comma-separated numbers; type for example 0.1, 0, -0.2 (one value per axis)"
                )
                return
        self.request(
            f"Fault {mode} on {sensor}",
            lambda p: edits.add_fault(
                p,
                sensor,
                mode,
                start_s=self.fault_start.value() if timed else None,
                end_s=self.fault_end.value() if timed else None,
                zones=zones,
                parameter=(
                    self.fault_parameter.value() if mode in ("degrade", "intermittent") else None
                ),
                vector=vector,
                vector_unit=self.fault_unit.text().strip(),
            ),
        )

    def selected_fault(self) -> str | None:
        """ID of the fault rule selected in the list."""
        item = self.fault_list.currentItem()
        return item.text().split()[0] if item is not None else None

    def _remove_fault(self) -> None:
        fault = self.selected_fault()
        if fault is not None:
            self.request(f"Remove {fault}", lambda p: edits.remove_fault(p, fault))
