"""M12 Radio Map Studio, pytest-qt: transmitter table editor, plan-view drag, device models,
GNSS column and the QA views (per-transmitter RSS layers, RSS vs distance, sample counts).

REQ-RMP-004, REQ-RF-003, REQ-RF-015 (GUI), REQ-RMP-006, REQ-RMP-019 (GUI switch) and
REQ-RMP-035/036/040/042. The tab is driven offscreen inside the main window, so every edit
goes through the survey's own undo stack. Settings go to a temporary INI directory.
Everything is synthetic E0.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from thesisim.batch import radiomap_edits as studio  # noqa: E402
from thesisim.batch import radiomap_editor as ed  # noqa: E402
from thesisim.gui.parameter_help import UNVERIFIED_MARK  # noqa: E402
from thesisim.radiomap.project import RadioMapProject  # noqa: E402

pytestmark = pytest.mark.slow


@pytest.fixture
def window(qtbot, tmp_path: Path):  # type: ignore[no-untyped-def]
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "ini"))
    from thesisim.gui.main_window import TABS, MainWindow

    w = MainWindow(tmp_path / "data", onboarding=False)
    qtbot.addWidget(w)
    w.project_tab.confirm_discard = lambda: True  # type: ignore[method-assign]
    w.nav.setCurrentRow([t for t, _ in TABS].index("Radio Map Studio"))
    assert w.undo_group.activeStack() is w.survey_undo
    return w


def _row(tab, tx_id: str) -> int:  # type: ignore[no-untyped-def]
    return [r.id for r in tab.editor.rows].index(tx_id)


def _tx(survey: RadioMapProject, tx_id: str) -> ed.EditorRow:
    return next(r for r in ed.editor_rows(survey) if r.id == tx_id)


def test_table_editor_edits_validates_and_undoes(window, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from PySide6.QtCore import Qt

    w = window
    tab = w.radiomap_tab
    original = tab.survey
    assert original is not None
    rows = ed.editor_rows(original)
    assert tab.table.rowCount() == len(rows) == len(studio.transmitter_table(original))
    first = rows[0]
    r = _row(tab, first.id)
    rss_cell = tab.table.item(r, 9)
    # unverified values carry the marker, the tooltip states meaning, unit, range, provenance
    assert rss_cell.text().startswith(UNVERIFIED_MARK)
    tip = rss_cell.toolTip()
    for part in ("[dBm]", "Meaning:", "Valid range:", "Provenance:", "unverified"):
        assert part in tip
    assert tab.table.item(r, 1).flags() & Qt.ItemFlag.ItemIsEditable == Qt.ItemFlag(0)
    # a valid edit freezes the building and lands on the survey undo stack
    rss_cell.setText("-50")
    assert _tx(tab.survey, first.id).reference_rss.value == -50.0
    assert ed.is_manual(tab.survey, first.building_id)
    assert w.survey_undo.count() == 1 and w.project_undo.count() == 0
    _, _, strategy = tab.count_boxes[first.building_id]
    assert strategy.currentText() == "manual"
    assert not tab.count_boxes[first.building_id][0].isEnabled()  # counts follow the table
    # refused edits: shown inline, the table shows the unchanged survey again
    r = _row(tab, first.id)
    tab.table.item(r, 8).setText("0")  # mounting height must be above 0 m
    assert tab.status.text().startswith("✗") and "above 0" in tab.status.text()
    assert _tx(tab.survey, first.id).up_m == first.up_m
    assert float(tab.table.item(_row(tab, first.id), 8).text().lstrip(UNVERIFIED_MARK)) == (
        pytest.approx(first.up_m, abs=1e-3)
    )
    tab.table.item(_row(tab, first.id), 5).setText("37,x")
    assert "integers" in tab.status.text()
    assert w.survey_undo.count() == 1
    # channels, interval, Wi-Fi band
    tab.table.item(_row(tab, first.id), 5).setText("38")
    tab.table.item(_row(tab, first.id), 11).setText("0.5")
    wifi = next(r for r in rows if r.technology == "wifi")
    tab.table.item(_row(tab, wifi.id), 4).setText("5GHz")
    edited = {r.id: r for r in ed.editor_rows(tab.survey)}
    assert edited[first.id].channels == (38,) and edited[first.id].interval.value == 0.5
    assert (edited[wifi.id].band, edited[wifi.id].channels) == ("5GHz", (36,))
    # switch a radio off (kept in the survey) and on again
    tab.table.item(_row(tab, wifi.id), 0).setCheckState(Qt.CheckState.Unchecked)
    assert [t.id for t in tab.survey.disabled_transmitters] == [wifi.id]
    assert tab.table.rowCount() == len(rows)  # disabled rows stay listed
    tab.table.item(_row(tab, wifi.id), 0).setCheckState(Qt.CheckState.Checked)
    assert tab.survey.disabled_transmitters == ()
    count = w.survey_undo.count()
    assert count == 6
    # save / load round trip of the edited survey document
    path = tmp_path / "edited.radiomap.yaml"
    assert tab.save_survey(path)
    assert studio.load_survey(path) == tab.survey
    # undo everything: the survey is the original again
    for _ in range(count):
        w.undo_group.undo()
    assert tab.survey == original
    assert not ed.is_manual(tab.survey, first.building_id)
    assert tab.open_survey(path) and tab.survey == studio.load_survey(path)


def test_plan_view_drag_snap_add_remove_and_placement_modes(window) -> None:  # type: ignore[no-untyped-def]
    w = window
    tab = w.radiomap_tab
    original = tab.survey
    rows = ed.editor_rows(original)
    first = rows[0]
    assert set(tab.plan.markers) == {r.id for r in rows}
    marker = tab.plan.markers[first.id]
    # drag inside the building with a 0.5 m snap grid
    tab.plan.snap.setValue(0.5)
    target = (first.east_m + 0.6, first.north_m + 0.2)
    marker.setPos(*target)
    marker.sigPositionChangeFinished.emit(marker)
    moved = _tx(tab.survey, first.id)
    assert (moved.east_m, moved.north_m) == (
        round(target[0] / 0.5) * 0.5,
        round(target[1] / 0.5) * 0.5,
    )
    assert w.survey_undo.count() == 1
    # a drag outside the building is refused and the marker goes back
    marker = tab.plan.markers[first.id]
    marker.setPos(1e4, 1e4)
    marker.sigPositionChangeFinished.emit(marker)
    assert tab.status.text().startswith("✗") and w.survey_undo.count() == 1
    pos = tab.plan.markers[first.id].pos()
    assert (pos.x(), pos.y()) == pytest.approx((moved.east_m, moved.north_m))
    # add an ambient Wi-Fi AP outside the buildings, then remove it from the table
    tab.editor.target.setCurrentText("ambient (outside)")
    assert tab.editor.add("wifi")
    ambient = tab.survey.radios.ambient
    assert len(ambient) == 1 and ambient[0].id in tab.plan.markers
    tab.table.selectRow(_row(tab, ambient[0].id))
    assert tab.editor.remove_selected()
    assert tab.survey.radios.ambient == ()
    # add a BLE beacon to a building
    building = studio.building_ids(original)[1]
    tab.editor.target.setCurrentText(building)
    tab.editor.add_ble.click()
    assert studio.effective_placement(tab.survey, building).ble_count == 5
    assert tab.count_boxes[building][0].value() == 5
    # back to a generated strategy from the placement combo
    tab.count_boxes[building][2].setCurrentText("corners")
    assert not ed.is_manual(tab.survey, building)
    assert studio.effective_placement(tab.survey, building).ble_count == 5
    tab.count_boxes[building][2].setCurrentText("manual")
    assert ed.is_manual(tab.survey, building)
    tab.table.clearSelection()
    assert not tab.editor.remove_selected() and "Select" in tab.status.text()
    for _ in range(w.survey_undo.count()):
        w.undo_group.undo()
    assert tab.survey == original


def test_device_models_and_gnss_column_switch(window, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    w = window
    tab = w.radiomap_tab
    original = tab.survey
    assert list(tab.device_boxes) == list(ed.DEVICE_PRESETS)
    assert tab.device_boxes["declared_phone"].isChecked()
    assert not tab.device_boxes["uji_legacy_floor"].isChecked()
    tab.device_boxes["uji_legacy_floor"].setChecked(True)
    assert [d.id for d in tab.survey.collection.devices] == ["declared_phone", "uji_legacy_floor"]
    assert "2 device(s)" in tab.axes_label.text()
    tab.device_boxes["declared_phone"].setChecked(False)
    assert [d.id for d in tab.survey.collection.devices] == ["uji_legacy_floor"]
    tab.device_boxes["uji_legacy_floor"].setChecked(False)  # the last one is refused
    assert tab.status.text().startswith("✗") and tab.device_boxes["uji_legacy_floor"].isChecked()
    assert not tab.gnss_box.isChecked() and tab.survey.gnss_quality is None
    tab.gnss_box.setChecked(True)
    assert tab.survey.gnss_quality is not None
    path = tmp_path / "devices.radiomap.yaml"
    assert tab.save_survey(path) and studio.load_survey(path) == tab.survey
    assert w.survey_undo.count() == 3
    for _ in range(3):
        w.undo_group.undo()
    assert tab.survey == original and not tab.gnss_box.isChecked()


def test_qa_views_rss_layers_rss_distance_and_sample_counts(window, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    tab = window.radiomap_tab
    s = tab.survey
    for building in studio.building_ids(s):
        s = studio.set_building_counts(s, building, 1, 1)
    s = studio.set_heading_count(s, 1)
    s = studio.set_samples_per_point(s, 1)
    s = studio.edits.set_parameter(s, ("survey", "spacing"), 4.0)
    bundle = studio.generate(s, tmp_path / "out")
    assert tab.show_bundle(bundle)
    maps = studio.read_qa(bundle)
    layer = tab.qa_map.layer
    assert layer.count() == len(studio.QA_LAYERS) + len(maps.transmitter_ids)
    for i in range(layer.count()):
        layer.setCurrentIndex(i)  # every layer draws
    tx_id = maps.transmitter_ids[0]
    layer.setCurrentIndex(layer.findData("rss:" + tx_id))
    assert "dBm" in layer.currentText() and len(tab.qa_map.star.data) == 1
    assert tab.qa_map.range.text() and "no finite" not in tab.qa_map.range.text()
    # RSS versus distance: recovery control with fitted exponent and sigma
    view = tab.rss_view
    assert view.source.currentData() == view.RECOVERY
    assert view.fit_label.text().startswith("✓ PASS")
    assert "fitted n" in view.fit_label.text() and "σ" in view.fit_label.text()
    view.source.setCurrentIndex(view.source.findData(tx_id))
    assert view.scatter is not None and view.scatter.transmitter_id == tx_id
    assert "n =" in view.fit_label.text() or "No descriptive fit" in view.fit_label.text()
    # sample-count table
    counts = tab.counts
    groups = {counts.item(r, 0).text() for r in range(counts.rowCount())}
    assert {"total", "split", "building", "device", "session", "detected"} <= groups
    total = next(r.samples for r in counts.rows if r.key == "fingerprint rows")
    assert sum(r.samples for r in counts.rows if r.group == "split") == total
    assert tab.views.tabText(tab.views.indexOf(counts)) == "Sample counts"
    assert tab.views.tabText(tab.views.indexOf(view)) == "RSS vs distance"
