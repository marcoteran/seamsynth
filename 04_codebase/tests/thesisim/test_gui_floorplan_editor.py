"""M9 block 5: the World tab's Floor plan and Materials sub-tabs, driven offscreen.

Covers the free-form switch, drawing with snapping, selection by click and list, the drag
handle, deletion, the materials table, the live validation overlay of a half-drawn plan,
undo/redo of every step and the World tab's office-generator spin boxes (block 5 fix).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from thesisim.batch import floorplan_edits as fp  # noqa: E402


@pytest.fixture
def window(qtbot, tmp_path: Path):  # type: ignore[no-untyped-def]
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "ini"))
    from thesisim.gui.main_window import TABS, MainWindow

    w = MainWindow(tmp_path / "data", onboarding=False)
    qtbot.addWidget(w)
    w.project_tab.confirm_discard = lambda: True  # type: ignore[method-assign]
    w.nav.setCurrentRow([t for t, _ in TABS].index("World"))
    return w


def test_office_generator_boxes_show_the_project_values(window) -> None:  # type: ignore[no-untyped-def]
    tab = window.world_tab
    project = window.project_tab.project
    assert tab.occupants.value() == project.world.office.occupants
    assert tab.seeds["layout_seed_a"].value() == project.world.layout_seed_a
    assert tab.seeds["layout_seed_b"].value() == project.world.layout_seed_b
    transition = ("world", "street", "transition_width")
    assert tab.sliders[transition][1].value() == project.world.street.transition_width.value


def test_draw_select_drag_delete_with_undo(window) -> None:  # type: ignore[no-untyped-def]
    w = window
    tab, panel = w.world_tab, w.world_tab.floor
    original = w.project_tab.project
    assert panel.current_building() == "A" and not panel.free_form()
    assert panel.generator_button.isEnabled() is False
    panel.tool.setCurrentText("Wall")
    tab._map_clicked(5.0, 5.0)  # not free-form yet: refused inline, nothing edited
    assert tab.status.text().startswith("✗") and "freely first" in tab.status.text()
    assert w.project_undo.count() == 0
    panel.free_button.click()
    assert panel.free_form() and w.project_undo.count() == 1
    assert tab.check is not None and tab.check.valid  # the copy composes the same world
    # A wall with grid snapping: two clicks, the second end snaps to the 0.5 m grid.
    panel.material.setCurrentText("brick")
    tab._map_clicked(4.1, 3.05)
    assert panel.wall_start == (4.0, 3.0) and w.project_undo.count() == 1
    tab._map_clicked(9.9, 2.9)
    project = w.project_tab.project
    wall = project.world.floor_plans.a.walls[-1]
    assert (wall.id, wall.start, wall.end, wall.material) == (
        "A-wall-1",
        (4.0, 3.0),
        (10.0, 3.0),
        "brick",
    )
    assert w.project_undo.count() == 2
    assert tab.check is not None and not tab.check.valid  # cuts through desks: flagged
    assert tab.check.world is not None and tab.map.issue_points  # drawn with markers
    assert "✗" in tab.validation.text() and not w.project_tab.run_button.isEnabled()
    # A door on that wall, then furniture.
    panel.tool.setCurrentText("Door")
    tab._map_clicked(7.0, 3.2)
    assert w.project_tab.project.world.floor_plans.a.apertures[-1].wall_id == "A-wall-1"
    panel.tool.setCurrentText("Furniture")
    panel.kind.setCurrentText("plant")
    panel.solid_w.setValue(0.5)
    panel.solid_d.setValue(0.5)
    tab._map_clicked(16.2, 1.1)
    plant = w.project_tab.project.world.floor_plans.a.solids[-1]
    assert plant.kind == "plant" and plant.footprint.shape().centroid.x == pytest.approx(16.0)
    assert w.project_undo.count() == 4
    # Select by click, drag with the handle (delta rounded to the grid), delete.
    panel.tool.setCurrentText("Select / drag")
    tab._map_clicked(16.0, 1.0)
    assert panel.selected == plant.id and panel.handle is not None
    assert panel.elements.currentItem().text().startswith(plant.id)
    panel.handle.setPos(16.0 - 1.1, 1.0 + 0.4)
    panel.handle.sigPositionChangeFinished.emit(panel.handle)
    moved = next(s for s in w.project_tab.project.world.floor_plans.a.solids if s.id == plant.id)
    assert moved.footprint.shape().centroid.x == pytest.approx(15.0)
    assert moved.footprint.shape().centroid.y == pytest.approx(1.5)
    panel.select("A-wall-1")
    panel.material.setCurrentText("concrete")
    panel._assign_material()
    assert w.project_tab.project.world.floor_plans.a.walls[-1].material == "concrete"
    panel._delete()  # the wall takes its door with it
    project = w.project_tab.project
    assert "A-wall-1" not in {x.id for x in project.world.floor_plans.a.walls}
    assert all(a.wall_id != "A-wall-1" for a in project.world.floor_plans.a.apertures)
    assert tab.check is not None and tab.check.valid
    for _ in range(w.project_undo.count()):
        w.undo_group.undo()
    assert w.project_tab.project == original and not panel.free_form()
    w.undo_group.redo()
    assert panel.free_form()


def test_building_b_selection_by_click_and_back_to_the_generator(window) -> None:  # type: ignore[no-untyped-def]
    w = window
    tab, panel = w.world_tab, w.world_tab.floor
    project = w.project_tab.project
    door = next(a for a in fp.world_plan(project, "B").apertures if a.id == "B-entrance")
    tab._map_clicked(*door.center)  # a click on B switches the panel to building B
    assert panel.current_building() == "B" and panel.selected == "B-entrance"
    assert panel.handle is None  # generated plans are selectable, not draggable
    panel.free_button.click()
    assert panel.free_form() and panel.handle is not None
    panel.state.setCurrentText("locked")
    panel._set_state()
    assert (
        next(
            a for a in w.project_tab.project.world.floor_plans.b.apertures if a.id == "B-entrance"
        ).state
        == "locked"
    )
    panel.generator_button.click()
    assert not panel.free_form() and w.project_tab.project == project


def test_materials_table_edits_with_provenance_and_undo(window) -> None:  # type: ignore[no-untyped-def]
    w = window
    table = w.world_tab.materials_table
    original = w.project_tab.project
    names = [m.name for m in original.world.materials.materials]
    assert table.table.rowCount() == len(names)
    box = table.spins[("brick", "loss_24")]
    assert box.value() == original.world.materials.get("brick").loss_24.value
    assert "Provenance" in box.toolTip()
    box.setValue(11.5)
    edited = w.project_tab.project.world.materials.get("brick").loss_24
    assert edited.value == 11.5 and edited.provenance.kind == "declared_assumption"
    w.undo_group.undo()
    assert w.project_tab.project == original
    assert (
        table.spins[("brick", "loss_24")].value()
        == original.world.materials.get("brick").loss_24.value
    )


def test_panel_survives_a_world_the_generator_cannot_build(window) -> None:  # type: ignore[no-untyped-def]
    tab, panel = window.world_tab, window.world_tab.floor
    tab.office_form.boxes[("world", "office", "corridor_width")].setValue(0.05)
    assert tab.check is not None and tab.check.world is None
    assert panel.plan() is None and panel.elements.count() == 0
    panel.tool.setCurrentText("Furniture")
    tab._map_clicked(5.0, 5.0)  # reported inline, nothing raised
    assert tab.status.text().startswith("✗")
    window.undo_group.undo()
    assert panel.plan() is not None and panel.elements.count() > 0
