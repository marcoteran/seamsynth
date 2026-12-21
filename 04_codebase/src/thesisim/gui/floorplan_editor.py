"""World tab, M9 block 5: free-form floor plans and the materials table (REQ-GUI-013).

``FloorPlanPanel`` draws walls, doors, windows, openings and furniture on the World map
from a palette, selects elements (map click or list) and drags them with a handle, with
snapping to wall ends and to the building's local grid. ``MaterialsTable`` shows and
edits the material catalog. Both only *request* headless edits
(``thesisim.batch.floorplan_edits`` / ``project_edits``) through the owning tab, so every
change is one undoable project replacement; nothing here simulates (ADR-067).
"""

from __future__ import annotations

from typing import Any

import pyqtgraph as pg  # type: ignore[import-untyped]
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from thesisim.batch import floorplan_edits as fp
from thesisim.batch import project_edits as edits
from thesisim.core.errors import ThesisimError
from thesisim.gui.parameter_help import mark_unverified, parameter_tooltip
from thesisim.sensors.project import InertialProject
from thesisim.world.geometry import Coordinate, FloorPlan, aperture_line

TOOLS = ("Select / drag", "Wall", "Door", "Window", "Opening", "Furniture")
"""Palette of the floor-plan editor; the first one only selects and drags."""
SNAP_ENDS_M = 0.3
"""Radius [m] within which a drawing click snaps to an existing wall end."""
HIGHLIGHT = "#e69f00"


def _spin(low: float, high: float, value: float, suffix: str, decimals: int = 2) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setDecimals(decimals)
    box.setValue(value)
    box.setSuffix(suffix)
    return box


class FloorPlanPanel(QWidget):
    """Palette, snapping, element list and drag handle of the free-form floor plans."""

    def __init__(self, tab: Any, plot_map: Any) -> None:
        super().__init__()
        self.tab, self.map = tab, plot_map
        self.selected: str | None = None
        self.wall_start: Coordinate | None = None
        self.items: list[Any] = []
        self.handle: Any = None
        self.building = QComboBox()
        self.building.addItems(fp.BUILDINGS)
        self.building.currentTextChanged.connect(lambda _: self._building_changed())
        self.mode = QLabel("")
        self.mode.setWordWrap(True)
        self.free_button = QPushButton("Draw this building freely (copy its generated plan)")
        self.free_button.clicked.connect(self._start_free)
        self.generator_button = QPushButton("Back to the office generator (discard the drawing)")
        self.generator_button.clicked.connect(self._use_generator)
        self.tool = QComboBox()
        self.tool.addItems(TOOLS)
        self.tool.setToolTip(
            "Select / drag: click an element, then drag its orange handle. Wall: two clicks. "
            "Door/Window/Opening: click on a wall. Furniture: click its center."
        )
        self.tool.currentTextChanged.connect(lambda _: self._tool_changed())
        self.material = QComboBox()
        self.thickness = _spin(0.02, 1.0, 0.12, " m", 3)
        self.opening_width = _spin(0.3, 5.0, 0.9, " m")
        self.state = QComboBox()
        self.state.addItems(fp.DOOR_STATES)
        self.kind = QComboBox()
        self.kind.addItems(fp.SOLID_KINDS)
        self.solid_w = _spin(0.1, 10.0, 1.2, " m")
        self.solid_d = _spin(0.1, 10.0, 0.6, " m")
        self.moment = _spin(0.0, 1e3, 0.0, " A m²", 3)
        self.moment.setToolTip("Magnetic dipole moment of the piece (user assumption; 0: none).")
        self.grid = _spin(0.0, 5.0, 0.5, " m")
        self.grid.setToolTip("Grid pitch in the building's local frame (0: no grid snapping).")
        self.snap_ends = QCheckBox(f"Snap to wall ends (within {SNAP_ENDS_M:g} m)")
        self.snap_ends.setChecked(True)
        self.elements = QListWidget()
        self.elements.setToolTip("Elements of the selected building; select one to edit it.")
        self.elements.currentTextChanged.connect(self._list_selected)
        delete = QPushButton("Delete selected (a wall takes its openings)")
        delete.clicked.connect(self._delete)
        assign = QPushButton("Give the selected element the current material")
        assign.clicked.connect(self._assign_material)
        door = QPushButton("Set the selected door to the current door state")
        door.clicked.connect(self._set_state)
        form = QFormLayout()
        form.addRow("building", self.building)
        form.addRow(self.mode)
        form.addRow(self.free_button)
        form.addRow(self.generator_button)
        form.addRow("tool", self.tool)
        form.addRow("material", self.material)
        form.addRow("wall thickness", self.thickness)
        form.addRow("opening width", self.opening_width)
        form.addRow("door state", self.state)
        form.addRow("furniture", self.kind)
        sizes = QHBoxLayout()
        sizes.addWidget(self.solid_w)
        sizes.addWidget(self.solid_d)
        form.addRow("width × depth", sizes)
        form.addRow("moment", self.moment)
        form.addRow("grid", self.grid)
        form.addRow(self.snap_ends)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.elements, 1)
        for button in (delete, assign, door):
            layout.addWidget(button)

    # ------------------------------------------------------------------ state
    @property
    def project(self) -> InertialProject | None:
        project: InertialProject | None = self.tab.project
        return project

    def current_building(self) -> str:
        """Letter of the building being edited."""
        return self.building.currentText()

    def plan(self) -> FloorPlan | None:
        """World-frame plan of the edited building, or ``None`` when it cannot be built
        (for example an office program that does not fit; the validation text says why)."""
        project = self.project
        if project is None:
            return None
        try:
            return fp.world_plan(project, self.current_building())
        except ThesisimError:
            return None

    def free_form(self) -> bool:
        """Whether the edited building has a drawn plan."""
        project = self.project
        return project is not None and fp.is_free_form(project, self.current_building())

    def refresh(self) -> None:
        """Show the project: mode, buttons, materials, element list and overlays."""
        project = self.project
        if project is None:
            return
        free = self.free_form()
        b = self.current_building()
        self.mode.setText(
            f"Building {b}: drawn floor plan (saved in world.floor_plans)."
            if free
            else f"Building {b}: generated by the office generator (seeded). "
            "Draw it freely to edit walls, openings and furniture."
        )
        self.free_button.setEnabled(not free)
        self.generator_button.setEnabled(free)
        names = [m.name for m in project.world.materials.materials]
        if [self.material.itemText(i) for i in range(self.material.count())] != names:
            current = self.material.currentText()
            self.material.blockSignals(True)
            self.material.clear()
            self.material.addItems(names)
            self.material.setCurrentText(current if current in names else "drywall")
            self.material.blockSignals(False)
        plan = self.plan()
        elements = [] if plan is None else fp.element_list(plan)
        if self.selected not in [e.id for e in elements]:
            self.selected = None
        self.elements.blockSignals(True)
        self.elements.clear()
        for element in elements:
            self.elements.addItem(f"{element.id} — {element.label}")
            if element.id == self.selected:
                self.elements.setCurrentRow(self.elements.count() - 1)
        self.elements.blockSignals(False)
        self.draw_overlays()

    def clear_overlays(self) -> None:
        """Remove this panel's selection, wall-start and handle items from the map."""
        for item in self.items:
            self.map.plot.removeItem(item)
        self.items.clear()
        self.handle = None

    def _add(self, item: Any) -> Any:
        self.map.plot.addItem(item)
        self.items.append(item)
        return item

    def draw_overlays(self) -> None:
        """Highlight the selection, mark a pending wall start and place the drag handle."""
        self.clear_overlays()
        plan = self.plan()
        if plan is None:
            return
        if self.wall_start is not None:
            mark = self._add(
                pg.ScatterPlotItem(
                    [self.wall_start[0]], [self.wall_start[1]], symbol="s", size=10, brush=HIGHLIGHT
                )
            )
            mark.setZValue(25)
        element = next((e for e in fp.element_list(plan) if e.id == self.selected), None)
        if element is None:
            return
        walls = {w.id: w for w in plan.walls}
        shape: Any = None
        if element.kind == "wall":
            shape = walls[element.id].line()
        elif element.kind == "aperture":
            a = next(a for a in plan.apertures if a.id == element.id)
            shape = aperture_line(a, walls[a.wall_id]) if a.wall_id in walls else None
        elif element.kind == "solid":
            shape = next(s for s in plan.solids if s.id == element.id).footprint.shape().exterior
        elif element.kind == "room":
            shape = next(r for r in plan.rooms if r.id == element.id).footprint.shape().exterior
        elif element.kind == "zone":
            shape = next(z for z in plan.zones if z.id == element.id).footprint.shape().exterior
        if shape is not None:
            xs, ys = shape.xy
            outline = self._add(
                pg.PlotDataItem(list(xs), list(ys), pen=pg.mkPen(HIGHLIGHT, width=4))
            )
            outline.setZValue(24)
        if self.free_form() and self.tool.currentText() == TOOLS[0]:
            self.handle = self._add(
                pg.TargetItem(
                    pos=element.anchor,
                    size=14,
                    movable=True,
                    pen=pg.mkPen(HIGHLIGHT, width=3),
                    label="drag",
                )
            )
            self.handle.setZValue(26)
            self.handle.setToolTip(f"Drag to move {element.id}")
            self.handle.sigPositionChangeFinished.connect(
                lambda t, anchor=element.anchor, eid=element.id: self._dragged(eid, anchor, t.pos())
            )

    # ------------------------------------------------------------------ interaction
    def _building_changed(self) -> None:
        self.selected, self.wall_start = None, None
        self.refresh()

    def _tool_changed(self) -> None:
        self.wall_start = None
        self.draw_overlays()

    def _snap(self, x: float, y: float) -> Coordinate:
        project = self.project
        assert project is not None
        return fp.snap_point(
            project,
            self.current_building(),
            (x, y),
            grid_m=self.grid.value(),
            vertex_tolerance_m=SNAP_ENDS_M if self.snap_ends.isChecked() else 0.0,
        )

    def select(self, element_id: str | None) -> None:
        """Select an element of the current building (or nothing) and redraw the overlays."""
        self.selected = element_id
        self.elements.blockSignals(True)
        for row in range(self.elements.count()):
            if self.elements.item(row).text().split(" — ")[0] == element_id:
                self.elements.setCurrentRow(row)
        self.elements.blockSignals(False)
        self.draw_overlays()

    def clicked(self, x: float, y: float) -> None:
        """Handle a map click with the current tool; a world that cannot be built is
        reported inline instead of raising."""
        try:
            self._clicked(x, y)
        except ThesisimError as exc:
            self.tab.show_error(str(exc))

    def _clicked(self, x: float, y: float) -> None:
        project = self.project
        if project is None:
            return
        tool = self.tool.currentText()
        b = self.current_building()
        if tool == TOOLS[0]:
            hit = fp.element_at(project, b, (x, y))
            if hit is None:
                other = next(o for o in fp.BUILDINGS if o != b)
                hit_other = fp.element_at(project, other, (x, y))
                if hit_other is not None:
                    self.building.setCurrentText(other)
                    hit = hit_other
            self.select(hit)
            return
        if not self.free_form():
            self.tab.show_error(f"Draw building {b} freely first (button above)")
            return
        material = self.material.currentText()
        if tool == "Wall":
            point = self._snap(x, y)
            if self.wall_start is None:
                self.wall_start = point
                self.draw_overlays()
                return
            start, self.wall_start = self.wall_start, None
            thickness = self.thickness.value()
            if not self.tab.request(
                f"Add wall to {b}",
                lambda p: fp.add_wall(p, b, start, point, thickness_m=thickness, material=material),
            ):
                self.draw_overlays()
        elif tool in ("Door", "Window", "Opening"):
            kind, width, state = tool.lower(), self.opening_width.value(), self.state.currentText()
            self.tab.request(
                f"Add {kind} to {b}",
                lambda p: fp.add_aperture(
                    p, b, kind, (x, y), width_m=width, material=material, state=state
                ),
            )
        else:
            kind, center = self.kind.currentText(), self._snap(x, y)
            w, d, m = self.solid_w.value(), self.solid_d.value(), self.moment.value()
            self.tab.request(
                f"Add {kind} to {b}",
                lambda p: fp.add_solid(
                    p,
                    b,
                    kind,
                    center,
                    width_m=w,
                    depth_m=d,
                    material=material,
                    magnetic_moment_a_m2=m,
                ),
            )

    def _dragged(self, element_id: str, anchor: Coordinate, pos: Any) -> None:
        dx, dy = float(pos.x()) - anchor[0], float(pos.y()) - anchor[1]
        grid = self.grid.value()
        if grid > 0:
            dx, dy = round(dx / grid) * grid, round(dy / grid) * grid
        b = self.current_building()
        if not self.tab.request(
            f"Move {element_id}", lambda p: fp.move_element(p, b, element_id, (dx, dy))
        ):
            self.draw_overlays()

    def _list_selected(self, text: str) -> None:
        self.select(text.split(" — ")[0] if text else None)

    def _start_free(self) -> None:
        b = self.current_building()
        self.tab.request(f"Draw building {b} freely", lambda p: fp.start_free_form(p, b))

    def _use_generator(self) -> None:
        b = self.current_building()
        self.tab.request(f"Building {b} back to the generator", lambda p: fp.use_generator(p, b))

    def _delete(self) -> None:
        element_id, b = self.selected, self.current_building()
        if element_id is not None:
            self.tab.request(f"Delete {element_id}", lambda p: fp.remove_element(p, b, element_id))

    def _assign_material(self) -> None:
        element_id, b, m = self.selected, self.current_building(), self.material.currentText()
        if element_id is not None:
            self.tab.request(
                f"{element_id}: material {m}",
                lambda p: fp.set_element_material(p, b, element_id, m),
            )

    def _set_state(self) -> None:
        element_id, b, s = self.selected, self.current_building(), self.state.currentText()
        if element_id is not None:
            self.tab.request(f"{element_id}: {s}", lambda p: fp.set_door_state(p, b, element_id, s))


class MaterialsTable(QWidget):
    """Material catalog: penetration losses and reflection editable, provenance shown."""

    COLUMNS = ("material", "loss 2.4 GHz [dB]", "loss 5 GHz [dB]", "reflection [1]", "magnetic")

    def __init__(self, tab: Any) -> None:
        super().__init__()
        self.tab = tab
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(list(self.COLUMNS))
        self.table.verticalHeader().setVisible(False)
        self.spins: dict[tuple[str, str], QDoubleSpinBox] = {}
        note = QLabel(
            "Catalog values are assumptions (see each tooltip); an edit is recorded as a user "
            "assumption with the previous value. Element materials are set in Floor plan."
        )
        note.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self.table, 1)
        layout.addWidget(note)

    def refresh(self) -> None:
        """Rebuild the rows when the catalog changes; otherwise update the values."""
        project: InertialProject | None = self.tab.project
        if project is None:
            return
        catalog = project.world.materials.materials
        names = [m.name for m in catalog]
        shown = [self.table.item(r, 0) for r in range(self.table.rowCount())]
        if [item.text() if item is not None else "" for item in shown] != names:
            self.table.setRowCount(len(catalog))
            self.spins.clear()
            for row, material in enumerate(catalog):
                self.table.setItem(row, 0, QTableWidgetItem(material.name))
                for col, field in enumerate(fp.MATERIAL_FIELDS, start=1):
                    high = 1.0 if field == "reflection_magnitude" else 200.0
                    box = _spin(0.0, high, 0.0, "", 3)
                    box.setKeyboardTracking(False)
                    box.valueChanged.connect(
                        lambda v, n=material.name, f=field: self._edit(n, f, v)
                    )
                    self.table.setCellWidget(row, col, box)
                    self.spins[(material.name, field)] = box
                self.table.setItem(
                    row, 4, QTableWidgetItem("yes" if material.magnetic_relevant else "no")
                )
            self.table.resizeColumnsToContents()
        for material in catalog:
            for field in fp.MATERIAL_FIELDS:
                box = self.spins[(material.name, field)]
                parameter = getattr(material, field)
                box.blockSignals(True)
                box.setValue(parameter.value)
                box.setToolTip(
                    parameter_tooltip(
                        project,
                        fp.material_path(project, material.name, field),
                        f"{material.name}.{field}",
                    )
                )
                mark_unverified(box, parameter)
                box.blockSignals(False)

    def _edit(self, name: str, field: str, value: float) -> None:
        self.tab.request(
            f"Material {name}: {field} = {value:g}",
            lambda p: edits.set_parameter(p, fp.material_path(p, name, field), value),
        )
