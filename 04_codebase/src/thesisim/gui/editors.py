"""M9 editor tabs: World and Route & Pedestrian (REQ-GUI-013, 014; REQ-GNS-009).

Block 1 (ADR-062) built both tabs; block 5 (ADR-067) adds the World tab's free-form
floor plans and materials table (``thesisim.gui.floorplan_editor``).

Each tab shows the current project and *requests* edits: it calls a headless function of
``thesisim.batch.project_edits`` and emits ``edited(label, new_project)``; the main window
pushes that replacement onto the project undo stack (Ctrl+Z / Ctrl+Y) and hands the
project back through ``set_project``. A rejected edit leaves the project unchanged and is
shown inline in red. Nothing here simulates; the maps draw configuration only.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pyqtgraph as pg  # type: ignore[import-untyped]
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGraphicsPathItem,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from shapely import Polygon

from thesisim.batch import project_edits as edits
from thesisim.batch.single_run import speed_commands, with_speed_command
from thesisim.core.errors import ConfigError
from thesisim.gui.canvas import _path, add_world
from thesisim.gui.floorplan_editor import FloorPlanPanel, MaterialsTable
from thesisim.gui.parameter_help import mark_unverified, parameter_tooltip
from thesisim.sensors.project import InertialProject

Edit = Callable[[InertialProject], InertialProject]

SLIDERS = {
    ("world", "street", "canyon_start"): (0.0, 120.0),
    ("world", "street", "canyon_length"): (1.0, 120.0),
    ("world", "street", "transition_width"): (0.5, 20.0),
}
"""Street-zone size sliders [m] (REQ-GUI-013 "zones with size sliders"); range checks
beyond these bounds are the schema validators' job."""

ERROR_STYLE = "color: #b00020;"
OK_STYLE = "color: #1b7f3b;"
REFUSED_HINT = (
    "the edit was not applied and the project is unchanged; enter a value in the valid range "
    "(see the field's tooltip)"
)
"""What to do after a refused edit (M12 error-message review)."""


def _tooltip(project: InertialProject, path: edits.Path) -> str:
    """Meaning, unit, valid range and provenance (``gui.parameter_help``, REQ-GUI-059)."""
    return parameter_tooltip(project, path)


def _show_parameter(box: QDoubleSpinBox, project: InertialProject, path: edits.Path) -> None:
    """Tooltip plus the unverified marker as the spin-box prefix (REQ-PRV-006)."""
    box.setToolTip(_tooltip(project, path))
    mark_unverified(box, edits.get_parameter(project, path))


class EditorTab(QWidget):
    """Base of an editor tab: current project, inline status and the ``edited`` signal."""

    edited = Signal(str, object)
    """``(label, InertialProject)`` of one accepted edit."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.project: InertialProject | None = None
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self._loading = False
        self.stale = True
        """The project changed since the last ``refresh`` (refreshed when the tab is shown)."""

    def request(self, label: str, edit: Edit) -> bool:
        """Apply ``edit`` headlessly; emit it, or show why it was rejected."""
        if self.project is None or self._loading:
            return False
        try:
            new = edit(self.project)
        except ConfigError as exc:
            self.show_error(f"{exc} — {REFUSED_HINT}")
            self.refresh()  # put the widgets back to the unchanged project
            return False
        if new is self.project:
            return False
        self.edited.emit(label, new)
        return True

    def show_error(self, message: str) -> None:
        """Inline error message (REQ-GUI-060: invalid inputs are highlighted inline)."""
        self.status.setText(f"✗ {message}")
        self.status.setStyleSheet(ERROR_STYLE)

    def set_project(self, project: InertialProject) -> None:
        """Show ``project`` (after a load, an edit, an undo or a redo)."""
        self.project = project
        self.refresh()

    def refresh(self) -> None:  # pragma: no cover - overridden
        """Redraw every widget from ``self.project`` without emitting edits."""


class ParameterForm(QWidget):
    """Spin boxes for every physical parameter directly under one project section."""

    def __init__(self, tab: EditorTab, section: edits.Path, title: str) -> None:
        super().__init__()
        self.tab, self.section, self.title = tab, section, title
        self.form = QFormLayout(self)
        self.boxes: dict[edits.Path, QDoubleSpinBox] = {}

    def refresh(self, project: InertialProject) -> None:
        """Create the rows once, then show the current values."""
        if not self.boxes:
            for name, path in edits.parameter_fields(project, self.section):
                box = QDoubleSpinBox()
                box.setDecimals(4)
                box.setRange(-1e6, 1e6)
                box.setKeyboardTracking(False)
                box.setSuffix(f" {edits.get_parameter(project, path).unit}")
                box.valueChanged.connect(lambda v, p=path, n=name: self._edit(p, n, v))
                self.form.addRow(name.replace("_", " "), box)
                self.boxes[path] = box
        for path, box in self.boxes.items():
            box.blockSignals(True)
            box.setValue(edits.get_parameter(project, path).value)
            _show_parameter(box, project, path)
            box.blockSignals(False)

    def _edit(self, path: edits.Path, name: str, value: float) -> None:
        self.tab.request(
            f"{self.title}: {name} = {value:g}", lambda p: edits.set_parameter(p, path, value)
        )


class EditorMap(QWidget):
    """pyqtgraph map of the composed world with validation and route overlays."""

    clicked = Signal(float, float)
    """ENU position [m] of a left click on the map."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.widget = pg.PlotWidget()
        self.plot = self.widget.getPlotItem()
        self.plot.setAspectLocked(True)
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        self.plot.setLabel("bottom", "East [m]")
        self.plot.setLabel("left", "North [m]")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.widget)
        self.world_key: int | None = None
        self.dynamic: list[Any] = []
        self.issue_points: list[tuple[float, float]] = []
        self.widget.scene().sigMouseClicked.connect(self._clicked)

    def _clicked(self, event: Any) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        point = self.plot.getViewBox().mapSceneToView(event.scenePos())
        self.clicked.emit(float(point.x()), float(point.y()))

    def show_world(self, world: Any) -> None:
        """Redraw the static world when it changed; a world that cannot be composed keeps
        the last drawing (the validation text says why)."""
        if world is None:
            return
        key = hash(world.config.model_dump_json())
        if key == self.world_key:
            return
        self.plot.clear()
        self.dynamic.clear()
        self.world_key = key
        add_world(self.plot, world)
        self.plot.autoRange()

    def clear_dynamic(self) -> None:
        """Remove issue markers, zones, waypoints and paths drawn by the last refresh."""
        for item in self.dynamic:
            self.plot.removeItem(item)
        self.dynamic.clear()
        self.issue_points = []

    def add(self, item: Any) -> Any:
        """Add one overlay item that the next ``clear_dynamic`` removes."""
        self.plot.addItem(item)
        self.dynamic.append(item)
        return item

    def show_issues(self, issues: Any) -> None:
        """Red crosses at each validation highlight point, with the message as tooltip."""
        points = [(i.position, i) for i in issues if i.position is not None]
        if not points:
            return
        xs = [p[0][0] for p in points]
        ys = [p[0][1] for p in points]
        self.issue_points = list(zip(xs, ys, strict=True))
        marks = self.add(
            pg.ScatterPlotItem(xs, ys, symbol="x", size=18, brush="#b00020", pen="#b00020")
        )
        marks.setZValue(20)
        for (x, y), issue in points:
            label = self.add(pg.TextItem(f"{issue.code} {','.join(issue.element_ids)}", "#b00020"))
            label.setPos(x, y)

    def show_polygon(self, exterior: Any, color: str, alpha: float) -> None:
        """Translucent polygon overlay (custom GNSS zones)."""
        item = QGraphicsPathItem(_path(Polygon(exterior)))
        fill = QColor(color)
        fill.setAlphaF(alpha)
        item.setBrush(QBrush(fill))
        item.setPen(QPen(QColor(color)))
        item.setZValue(-5)
        self.add(item)


# ---------------------------------------------------------------------- World tab
class WorldTab(EditorTab):
    """Street and zone sizes, custom GNSS zones, office generator, free-form floor plans,
    materials, validation and measuring."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.map = EditorMap()
        self.map.widget.setToolTip(
            "World preview with the live validation overlay (red crosses: issues). "
            "Click: measuring point or custom zone when selected on the right; otherwise "
            "the Floor plan tool (select / drag, or draw)."
        )
        self.map.clicked.connect(self._map_clicked)
        self.check: edits.WorldCheck | None = None
        self.validation = QLabel("")
        self.validation.setWordWrap(True)
        # Street and zones
        street = QWidget()
        sl = QFormLayout(street)
        self.sliders: dict[edits.Path, tuple[QSlider, QDoubleSpinBox]] = {}
        for path, (low, high) in SLIDERS.items():
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(int(low * 10), int(high * 10))
            spin = QDoubleSpinBox()
            spin.setRange(low, high)
            spin.setDecimals(1)
            spin.setSuffix(" m")
            spin.setKeyboardTracking(False)
            slider.sliderReleased.connect(lambda p=path, s=slider: self._size(p, s.value() / 10))
            slider.valueChanged.connect(
                lambda v, s=spin: s.setValue(v / 10) if not s.hasFocus() else None
            )
            spin.editingFinished.connect(lambda p=path, s=spin: self._size(p, s.value()))
            row = QHBoxLayout()
            row.addWidget(slider, 1)
            row.addWidget(spin)
            sl.addRow(path[-1].replace("_", " "), row)
            self.sliders[path] = (slider, spin)
        self.rain = QCheckBox("Rain zone on sidewalk B (scenario proxy, no attenuation model)")
        self.rain.toggled.connect(
            lambda on: self.request(
                f"Rain {'on' if on else 'off'}",
                lambda p: edits.set_flag(p, ("world", "street", "rain_enabled"), on),
            )
        )
        sl.addRow(self.rain)
        self.street_form = ParameterForm(self, ("world", "street"), "Street")
        # Custom GNSS zones
        zones = QWidget()
        zl = QVBoxLayout(zones)
        self.zone_list = QListWidget()
        self.zone_list.setToolTip("Custom GNSS quality zones saved in the project (gnss).")
        self.zone_list.currentTextChanged.connect(lambda _: self._refresh_zone_form())
        self.place_zone = QCheckBox("Click on the map to add a zone (buffer of radius r)")
        self.radius = QSlider(Qt.Orientation.Horizontal)
        self.radius.setRange(5, 400)
        self.radius.setValue(40)
        self.radius_label = QLabel()
        self.radius.valueChanged.connect(lambda v: self.radius_label.setText(f"r = {v / 10:.1f} m"))
        self.radius.setToolTip("Buffer radius r of a new zone (0.5–40 m), REQ-GNS-009.")
        self.radius_label.setText(f"r = {self.radius.value() / 10:.1f} m")
        self.scale = QSlider(Qt.Orientation.Horizontal)
        self.scale.setRange(
            int(edits.ZONE_SCALE_RANGE[0] * 100), int(edits.ZONE_SCALE_RANGE[1] * 100)
        )
        self.scale.setValue(100)
        self.scale.setToolTip("Resize the selected zone about its centroid (release to apply).")
        self.scale.sliderReleased.connect(self._resize)
        remove = QPushButton("Remove selected zone")
        remove.clicked.connect(self._remove_zone)
        self.zone_form = QFormLayout()
        self.zone_boxes: dict[str, QDoubleSpinBox] = {}
        for name in edits.ZONE_FIELDS:
            box = QDoubleSpinBox()
            box.setDecimals(3)
            box.setRange(-1e3, 1e3)
            box.setKeyboardTracking(False)
            box.valueChanged.connect(lambda v, n=name: self._zone_value(n, v))
            self.zone_form.addRow(name.replace("_", " "), box)
            self.zone_boxes[name] = box
        for w in (self.zone_list, self.place_zone, self.radius_label, self.radius):
            zl.addWidget(w)
        zl.addWidget(QLabel("Resize selected (×0.2–×5)"))
        zl.addWidget(self.scale)
        zl.addLayout(self.zone_form)
        zl.addWidget(remove)
        # Office generator
        office = QWidget()
        ol = QFormLayout(office)
        self.occupants = QSpinBox()
        self.occupants.setRange(1, 200)
        self.occupants.setKeyboardTracking(False)
        self.occupants.valueChanged.connect(
            lambda v: self.request(
                f"Occupants = {v}",
                lambda p: edits.set_choice(p, ("world", "office", "occupants"), v),
            )
        )
        self.layout_box = QComboBox()
        self.layout_box.addItems(["clusters", "rows", "benching"])
        self.layout_box.currentTextChanged.connect(
            lambda v: self.request(
                f"Desk layout = {v}",
                lambda p: edits.set_choice(p, ("world", "office", "desk_layout"), v),
            )
        )
        self.seeds = {}
        for key in ("layout_seed_a", "layout_seed_b"):
            seed = QSpinBox()
            seed.setRange(0, 2**31 - 1)
            seed.setKeyboardTracking(False)
            seed.valueChanged.connect(
                lambda v, k=key: self.request(
                    f"{k} = {v}", lambda p: edits.set_choice(p, ("world", k), v)
                )
            )
            self.seeds[key] = seed
        ol.addRow("occupants", self.occupants)
        ol.addRow("desk layout", self.layout_box)
        for key, seed in self.seeds.items():
            ol.addRow(key.replace("_", " "), seed)
        self.office_form = ParameterForm(self, ("world", "office"), "Office")
        ol.addRow(self.office_form)
        # Measuring tool
        measure = QWidget()
        ml = QVBoxLayout(measure)
        self.measuring = QCheckBox("Click on the map to add measuring points")
        self.measure_points: list[tuple[float, float]] = []
        self.measure_label = QLabel("Distance and area appear here.")
        clear = QPushButton("Clear points")
        clear.clicked.connect(self._clear_measure)
        for widget_m in (self.measuring, self.measure_label, clear):
            ml.addWidget(widget_m)
        ml.addStretch(1)
        # Free-form floor plans and materials (block 5, ADR-067)
        self.floor = FloorPlanPanel(self, self.map)
        self.materials_table = MaterialsTable(self)
        self.tools = tools = QTabWidget()
        tools.addTab(self._scroll(street, self.street_form), "Street & zones")
        tools.addTab(zones, "Custom GNSS zones")
        tools.addTab(self._scroll(office), "Office generator")
        tools.addTab(self._scroll(self.floor), "Floor plan")
        tools.addTab(self.materials_table, "Materials")
        tools.addTab(measure, "Measure")
        right = QVBoxLayout()
        right.addWidget(self.validation)
        right.addWidget(self.status)
        right.addWidget(tools, 1)
        body = QHBoxLayout(self)
        body.addWidget(self.map, 3)
        side = QWidget()
        side.setLayout(right)
        body.addWidget(side, 2)

    @staticmethod
    def _scroll(*widgets: QWidget) -> QScrollArea:
        inner = QWidget()
        lay = QVBoxLayout(inner)
        for w in widgets:
            lay.addWidget(w)
        lay.addStretch(1)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(inner)
        return area

    # ------------------------------------------------------------------ refresh
    def refresh(self) -> None:
        project = self.project
        if project is None:
            return
        self._loading = True
        try:
            self.check = edits.world_check(project)
            self.map.show_world(self.check.world)
            self.map.clear_dynamic()
            self.map.show_issues(self.check.issues)
            for zone in project.gnss.quality_zones if project.gnss else ():
                self.map.show_polygon(zone.zone.footprint.exterior, "#cc79a7", 0.25)
            self._draw_measure()
            ok = self.check.valid
            lines = [("✓ " if ok else "✗ ") + self.check.message]
            lines += [f"   {i.code} {i.element_ids}: {i.message}" for i in self.check.issues[:6]]
            self.validation.setText("\n".join(lines))
            self.validation.setStyleSheet(OK_STYLE if ok else ERROR_STYLE)
            for path, (slider, spin) in self.sliders.items():
                value = edits.get_parameter(project, path).value
                for w in (slider, spin):
                    w.blockSignals(True)
                slider.setValue(int(round(value * 10)))
                spin.setValue(value)
                _show_parameter(spin, project, path)
                for w in (slider, spin):
                    w.blockSignals(False)
            self.rain.blockSignals(True)
            self.rain.setChecked(project.world.street.rain_enabled)
            self.rain.blockSignals(False)
            self.street_form.refresh(project)
            self.office_form.refresh(project)
            for spin_box, v in (
                (self.occupants, project.world.office.occupants),
                (self.seeds["layout_seed_a"], int(project.world.layout_seed_a)),
                (self.seeds["layout_seed_b"], int(project.world.layout_seed_b)),
            ):
                spin_box.blockSignals(True)
                spin_box.setValue(v)
                spin_box.blockSignals(False)
            self.layout_box.blockSignals(True)
            self.layout_box.setCurrentText(project.world.office.desk_layout)
            self.layout_box.blockSignals(False)
            current = self.zone_list.currentItem()
            selected = current.text() if current is not None else None
            self.zone_list.blockSignals(True)
            self.zone_list.clear()
            ids = edits.zone_ids(project)
            self.zone_list.addItems(ids)
            if selected in ids:
                self.zone_list.setCurrentRow(ids.index(selected))
            elif ids:
                self.zone_list.setCurrentRow(len(ids) - 1)
            self.zone_list.blockSignals(False)
            self._refresh_zone_form()
            self.floor.refresh()
            self.materials_table.refresh()
        finally:
            self._loading = False

    def _refresh_zone_form(self) -> None:
        zone_id = self.selected_zone()
        for name, box in self.zone_boxes.items():
            box.blockSignals(True)
            box.setEnabled(zone_id is not None)
            if zone_id is not None and self.project is not None:
                path = edits.zone_parameter_path(self.project, zone_id, name)
                box.setValue(edits.get_parameter(self.project, path).value)
            box.blockSignals(False)
        self.scale.blockSignals(True)
        self.scale.setValue(100)
        self.scale.blockSignals(False)

    def selected_zone(self) -> str | None:
        """ID of the selected custom zone, if any."""
        item = self.zone_list.currentItem()
        return item.text() if item is not None else None

    # ------------------------------------------------------------------ edits
    def _size(self, path: edits.Path, value: float) -> None:
        self.request(
            f"{path[-1]} = {value:g} m", lambda p: edits.set_parameter(p, path, round(value, 3))
        )

    def _map_clicked(self, x: float, y: float) -> None:
        if self.measuring.isChecked():
            self.measure_points.append((x, y))
            self.refresh()
        elif self.place_zone.isChecked() and self.project is not None:
            zone_id = f"zone-{len(edits.zone_ids(self.project)) + 1}"
            while zone_id in edits.zone_ids(self.project):
                zone_id += "b"
            radius = self.radius.value() / 10
            self.request(
                f"Add zone {zone_id}",
                lambda p: edits.add_buffer_zone(p, zone_id, [(x, y)], radius),
            )
        else:
            self.floor.clicked(x, y)

    def _resize(self) -> None:
        zone_id = self.selected_zone()
        factor = self.scale.value() / 100
        if zone_id is not None and factor != 1.0:
            self.request(
                f"Resize {zone_id} ×{factor:g}", lambda p: edits.resize_zone(p, zone_id, factor)
            )

    def _remove_zone(self) -> None:
        zone_id = self.selected_zone()
        if zone_id is not None:
            self.request(f"Remove {zone_id}", lambda p: edits.remove_zone(p, zone_id))

    def _zone_value(self, name: str, value: float) -> None:
        zone_id = self.selected_zone()
        if zone_id is None:
            return
        self.request(
            f"{zone_id}: {name} = {value:g}",
            lambda p: edits.set_parameter(p, edits.zone_parameter_path(p, zone_id, name), value),
        )

    # ------------------------------------------------------------------ measuring
    def _clear_measure(self) -> None:
        self.measure_points.clear()
        self.refresh()

    def _draw_measure(self) -> None:
        pts = self.measure_points
        self.measure_label.setText(measure_text(pts))
        if pts:
            xs, ys = zip(*pts, strict=True)
            self.map.add(
                pg.PlotDataItem(list(xs), list(ys), pen="#d55e00", symbol="o", symbolSize=6)
            )


def measure_text(points: list[tuple[float, float]]) -> str:
    """Polyline length and, from three points on, the enclosed polygon area."""
    if len(points) < 2:
        return f"{len(points)} point(s): add another to measure a distance."
    length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    text = f"Path length {length:.2f} m over {len(points)} points"
    if len(points) >= 3:
        area = 0.5 * abs(
            sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]))
        )
        text += f"; closed polygon area {area:.2f} m²"
    return text


# ---------------------------------------------------------------------- Route tab
class RouteTab(EditorTab):
    """Waypoints, planned-path preview with validity, speed profile, gait and carrying modes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.map = EditorMap()
        self.map.widget.setToolTip(
            "Drag a waypoint to move it; with 'Add on click', click to append one. "
            "Blue: planned path; red: the stop that cannot be planned."
        )
        self.map.clicked.connect(self._map_clicked)
        self.check: edits.RouteCheck | None = None
        self.targets: dict[str, Any] = {}
        self.validity = QLabel("")
        self.validity.setWordWrap(True)
        self.waypoints = QListWidget()
        self.waypoints.setToolTip("Ordered stops; drag to reorder.")
        self.waypoints.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        self.waypoints.model().rowsMoved.connect(self._rows_moved)
        self.waypoints.currentRowChanged.connect(lambda _: self._refresh_dwell())
        self.add_on_click = QCheckBox("Add on click (appends after the selected stop)")
        delete = QPushButton("Delete selected stop")
        delete.clicked.connect(self._delete)
        self.dwell = QDoubleSpinBox()
        self.dwell.setRange(0.0, 3600.0)
        self.dwell.setSuffix(" s")
        self.dwell.setKeyboardTracking(False)
        self.dwell.setToolTip("Dwell at the selected stop (0: none), seconds.")
        self.dwell.valueChanged.connect(self._dwell)
        route_box = QGroupBox("Waypoints / POIs")
        rl = QVBoxLayout(route_box)
        rl.addWidget(self.waypoints, 1)
        dwell_row = QHBoxLayout()
        dwell_row.addWidget(QLabel("Dwell"))
        dwell_row.addWidget(self.dwell)
        rl.addLayout(dwell_row)
        rl.addWidget(self.add_on_click)
        rl.addWidget(delete)
        # Speed profile
        speed = QWidget()
        spl = QFormLayout(speed)
        self.nominal = QDoubleSpinBox()
        self.nominal.setRange(0.1, 3.0)
        self.nominal.setDecimals(2)
        self.nominal.setSuffix(" m/s")
        self.nominal.setKeyboardTracking(False)
        self.nominal.valueChanged.connect(
            lambda v: self.request(
                f"Nominal speed = {v:g} m/s",
                lambda p: edits.set_parameter(p, ("motion", "nominal_speed"), v),
            )
        )
        self.commands = QListWidget()
        self.commands.setToolTip("Saved walking-speed commands (time → speed), decision 4b.")
        self.cmd_time = QDoubleSpinBox()
        self.cmd_time.setRange(0.0, 36000.0)
        self.cmd_time.setSuffix(" s")
        self.cmd_speed = QDoubleSpinBox()
        self.cmd_speed.setRange(0.5, 2.0)
        self.cmd_speed.setValue(1.3)
        self.cmd_speed.setSuffix(" m/s")
        add_cmd = QPushButton("Add command")
        add_cmd.clicked.connect(self._add_command)
        del_cmd = QPushButton("Remove selected command")
        del_cmd.clicked.connect(self._remove_command)
        spl.addRow("nominal speed", self.nominal)
        spl.addRow(self.commands)
        cmd_row = QHBoxLayout()
        for w in (self.cmd_time, self.cmd_speed, add_cmd):
            cmd_row.addWidget(w)
        spl.addRow(cmd_row)
        spl.addRow(del_cmd)
        self.motion_form = ParameterForm(self, ("motion",), "Motion")
        # Gait
        self.gait_form = ParameterForm(self, ("gait",), "Gait")
        # Carrying modes
        carry = QWidget()
        cl = QFormLayout(carry)
        self.initial_mode = QComboBox()
        self.initial_mode.addItems(edits.CARRYING_MODES)
        self.initial_mode.currentTextChanged.connect(
            lambda v: self.request(
                f"Initial carrying mode = {v}",
                lambda p: edits.set_choice(p, ("device", "initial_mode"), v),
            )
        )
        self.mode_events = QListWidget()
        self.mode_time = QDoubleSpinBox()
        self.mode_time.setRange(0.0, 36000.0)
        self.mode_time.setSuffix(" s")
        self.mode_duration = QDoubleSpinBox()
        self.mode_duration.setRange(0.1, 60.0)
        self.mode_duration.setValue(1.0)
        self.mode_duration.setSuffix(" s")
        self.mode_choice = QComboBox()
        self.mode_choice.addItems(edits.CARRYING_MODES)
        add_mode = QPushButton("Add change")
        add_mode.clicked.connect(self._add_mode)
        del_mode = QPushButton("Remove selected change")
        del_mode.clicked.connect(self._remove_mode)
        cl.addRow("initial mode", self.initial_mode)
        cl.addRow(self.mode_events)
        mode_row = QHBoxLayout()
        for widget_c in (self.mode_time, self.mode_duration, self.mode_choice, add_mode):
            mode_row.addWidget(widget_c)
        cl.addRow(mode_row)
        cl.addRow(del_mode)
        tools = QTabWidget()
        tools.addTab(route_box, "Route")
        tools.addTab(WorldTab._scroll(speed, self.motion_form), "Speed profile")
        tools.addTab(WorldTab._scroll(self.gait_form), "Gait")
        tools.addTab(carry, "Carrying mode")
        right = QVBoxLayout()
        right.addWidget(self.validity)
        right.addWidget(self.status)
        right.addWidget(tools, 1)
        body = QHBoxLayout(self)
        body.addWidget(self.map, 3)
        side = QWidget()
        side.setLayout(right)
        body.addWidget(side, 2)

    # ------------------------------------------------------------------ refresh
    def refresh(self) -> None:
        project = self.project
        if project is None:
            return
        self._loading = True
        try:
            world = edits.world_check(project)
            self.map.show_world(world.world)
            self.map.clear_dynamic()
            self.check = edits.route_check(project, world.world if world.valid else None)
            ok = self.check.valid
            self.validity.setText(("✓ " if ok else "✗ ") + self.check.message)
            self.validity.setStyleSheet(OK_STYLE if ok else ERROR_STYLE)
            if self.check.planned is not None:
                for leg in self.check.planned.legs:
                    xs, ys = zip(*leg.points, strict=True)
                    self.map.add(
                        pg.PlotDataItem(list(xs), list(ys), pen=pg.mkPen("#0072b2", width=2))
                    )
            self.targets.clear()
            for index, waypoint in enumerate(project.route.waypoints):
                bad = waypoint.id == self.check.waypoint_id
                target = pg.TargetItem(
                    pos=waypoint.position,
                    size=12,
                    movable=True,
                    pen=pg.mkPen("#b00020" if bad else "#222222", width=2),
                    label=str(index + 1),
                )
                target.setToolTip(f"{waypoint.id}: drag to move")
                target.setZValue(10)
                target.sigPositionChangeFinished.connect(
                    lambda t, w=waypoint.id: self._moved(w, t.pos())
                )
                self.map.add(target)
                self.targets[waypoint.id] = target
            row = self.waypoints.currentRow()
            self.waypoints.blockSignals(True)
            self.waypoints.clear()
            for index, waypoint in enumerate(project.route.waypoints):
                dwell = f", dwell {waypoint.dwell.value:g} s" if waypoint.dwell else ""
                self.waypoints.addItem(
                    f"{index + 1}. {waypoint.id} ({waypoint.position[0]:.1f}, "
                    f"{waypoint.position[1]:.1f}){dwell}"
                )
                if waypoint.id == self.check.waypoint_id:
                    item = self.waypoints.item(index)
                    item.setForeground(Qt.GlobalColor.red)
            self.waypoints.setCurrentRow(min(max(row, 0), self.waypoints.count() - 1))
            self.waypoints.blockSignals(False)
            self._refresh_dwell()
            self.nominal.blockSignals(True)
            self.nominal.setValue(project.motion.nominal_speed.value)
            _show_parameter(self.nominal, project, ("motion", "nominal_speed"))
            self.nominal.blockSignals(False)
            self.commands.clear()
            for t, v in speed_commands(project):
                self.commands.addItem(f"{t:g} s → {v:g} m/s")
            self.motion_form.refresh(project)
            self.gait_form.refresh(project)
            self.initial_mode.blockSignals(True)
            self.initial_mode.setCurrentText(project.device.initial_mode)
            self.initial_mode.blockSignals(False)
            self.mode_events.clear()
            for event in project.device.events:
                self.mode_events.addItem(
                    f"{event.time.value:g} s → {event.mode} (over {event.duration.value:g} s)"
                )
        finally:
            self._loading = False

    def _refresh_dwell(self) -> None:
        waypoint = self.selected_waypoint()
        self.dwell.blockSignals(True)
        self.dwell.setEnabled(waypoint is not None)
        if waypoint is not None and self.project is not None:
            stop = next(w for w in self.project.route.waypoints if w.id == waypoint)
            self.dwell.setValue(stop.dwell.value if stop.dwell is not None else 0.0)
        self.dwell.blockSignals(False)

    def selected_waypoint(self) -> str | None:
        """ID of the selected stop."""
        row = self.waypoints.currentRow()
        if self.project is None or not 0 <= row < len(self.project.route.waypoints):
            return None
        return self.project.route.waypoints[row].id

    # ------------------------------------------------------------------ edits
    def _moved(self, waypoint_id: str, pos: Any) -> None:
        x, y = float(pos.x()), float(pos.y())
        if not self.request(
            f"Move {waypoint_id}", lambda p: edits.move_waypoint(p, waypoint_id, (x, y))
        ):
            self.refresh()

    def _map_clicked(self, x: float, y: float) -> None:
        if not self.add_on_click.isChecked() or self.project is None:
            return
        row = self.waypoints.currentRow()
        index = None if row < 0 else row + 1
        self.request("Add waypoint", lambda p: edits.add_waypoint(p, (x, y), index))

    def _delete(self) -> None:
        waypoint = self.selected_waypoint()
        if waypoint is not None:
            self.request(f"Delete {waypoint}", lambda p: edits.delete_waypoint(p, waypoint))

    def _rows_moved(self, _parent: Any, start: int, _end: int, _dest: Any, row: int) -> None:
        if self.project is None or self._loading:
            return
        waypoint = self.project.route.waypoints[start].id
        new_index = row if row < start else row - 1
        self.request(
            f"Reorder {waypoint}", lambda p: edits.reorder_waypoint(p, waypoint, new_index)
        )

    def _dwell(self, value: float) -> None:
        waypoint = self.selected_waypoint()
        if waypoint is not None:
            self.request(
                f"Dwell of {waypoint} = {value:g} s",
                lambda p: edits.set_dwell(p, waypoint, value),
            )

    def _add_command(self) -> None:
        t, v = self.cmd_time.value(), self.cmd_speed.value()
        self.request(
            f"Speed {v:g} m/s from {t:g} s", lambda p: _config(lambda: with_speed_command(p, t, v))
        )

    def _remove_command(self) -> None:
        row = self.commands.currentRow()
        if row >= 0:
            self.request(
                f"Remove speed command #{row + 1}", lambda p: edits.remove_speed_command(p, row)
            )

    def _add_mode(self) -> None:
        t, d, m = self.mode_time.value(), self.mode_duration.value(), self.mode_choice.currentText()
        self.request(f"Carrying mode {m} at {t:g} s", lambda p: edits.add_mode_change(p, t, d, m))

    def _remove_mode(self) -> None:
        row = self.mode_events.currentRow()
        if row >= 0:
            self.request(
                f"Remove carrying-mode change #{row + 1}",
                lambda p: edits.remove_mode_change(p, row),
            )


def _config(call: Callable[[], InertialProject]) -> InertialProject:
    """Run a headless edit that may raise pydantic errors; normalize them to ConfigError."""
    try:
        return call()
    except ConfigError:
        raise
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
