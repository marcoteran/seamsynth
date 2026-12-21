"""M9 block 1: headless project edits and the World / Route & Pedestrian editor tabs.

Headless tests cover every edit function (validation, immutability, provenance, save/load
round trips); pytest-qt tests drive the two tabs offscreen with undo/redo. Settings go to
a temporary INI directory.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from thesisim.batch import project_edits as edits  # noqa: E402
from thesisim.batch.single_run import save_inertial_project, with_duration  # noqa: E402
from thesisim.core.errors import ConfigError  # noqa: E402
from thesisim.sensors.project import InertialProject, load_inertial_project  # noqa: E402
from thesisim.sensors.suite import default_sensor_suite  # noqa: E402

CANYON = ("world", "street", "canyon_length")


@pytest.fixture(scope="module")
def base() -> InertialProject:
    return default_sensor_suite()


def _round_trip(project: InertialProject, tmp_path: Path, name: str) -> InertialProject:
    path = tmp_path / f"{name}.thesisim.yaml"
    save_inertial_project(project, path)
    loaded = load_inertial_project(path)
    assert loaded == project
    return loaded


# ---------------------------------------------------------------------- headless
def test_parameter_edit_is_immutable_validated_and_records_provenance(
    base: InertialProject, tmp_path: Path
) -> None:
    before = base.model_dump()
    edited = edits.set_parameter(base, CANYON, 30.0)
    assert base.model_dump() == before  # the input is never changed
    parameter = edited.world.street.canyon_length
    assert parameter.value == 30.0 and parameter.unit == "m"
    assert parameter.provenance.kind == "declared_assumption"
    assert not parameter.provenance.verified and "previous value 25 m" in parameter.provenance.note
    assert edits.set_parameter(base, CANYON, base.world.street.canyon_length.value) is base
    assert edits.world_check(edited).valid
    _round_trip(edited, tmp_path, "canyon")
    with pytest.raises(ConfigError, match="nominal_speed must lie between"):
        edits.set_parameter(base, ("motion", "nominal_speed"), 9.0)
    with pytest.raises(ConfigError, match="finite"):
        edits.set_parameter(base, CANYON, float("nan"))
    with pytest.raises(ConfigError, match="not a physical parameter"):
        edits.get_parameter(base, ("world", "street"))
    with pytest.raises(ConfigError, match="No project value"):
        edits.get_parameter(base, ("world", "nowhere", "x"))


def test_parameter_fields_list_only_direct_physical_parameters(base: InertialProject) -> None:
    fields = dict(edits.parameter_fields(base, ("world", "street")))
    assert {"canyon_start", "canyon_length", "canyon_sigma_scale"} <= set(fields)
    assert "rain_enabled" not in fields
    assert set(dict(edits.parameter_fields(base, ("gait",)))) >= {"body_height"}
    with pytest.raises(ConfigError):
        edits.parameter_fields(base, ("world", "street", "canyon_length", "unit"))


def test_flags_and_choices(base: InertialProject) -> None:
    rain = edits.set_flag(base, ("world", "street", "rain_enabled"), True)
    assert rain.world.street.rain_enabled
    check = edits.world_check(rain)
    assert check.valid and check.world is not None
    assert "rain" in {z.zone.id for z in check.world.outdoor.quality_zones}
    with pytest.raises(ConfigError, match="not a switch"):
        edits.set_flag(base, CANYON, True)
    phone = edits.set_choice(base, ("device", "initial_mode"), "phone_call")
    assert phone.device.initial_mode == "phone_call"
    with pytest.raises(ConfigError):
        edits.set_choice(base, ("device", "initial_mode"), "on_the_head")


def test_world_validation_reports_issues_with_highlight_points(base: InertialProject) -> None:
    broken = edits.set_parameter(base, ("world", "office", "corridor_width"), 0.05)
    check = edits.world_check(broken)
    assert not check.valid
    assert check.issues or check.world is None
    assert all(i.position is None or len(i.position) == 2 for i in check.issues)


def test_custom_buffer_zone_add_resize_edit_remove_round_trip(
    base: InertialProject, tmp_path: Path
) -> None:
    project = edits.add_buffer_zone(base, "z1", [(50.0, -5.0)], 4.0)
    assert edits.zone_ids(project) == ["z1"]
    zone = project.gnss.quality_zones[0]  # type: ignore[union-attr]
    xs = [x for x, _ in zone.zone.footprint.exterior]
    assert max(xs) - min(xs) == pytest.approx(8.0, rel=1e-6)
    assert "custom" in zone.zone.tags and not zone.sigma_scale.provenance.verified
    with pytest.raises(ConfigError, match="already exists"):
        edits.add_buffer_zone(project, "z1", [(0.0, 0.0)], 1.0)
    with pytest.raises(ConfigError, match="Cannot create"):
        edits.add_buffer_zone(project, "z2", [(0.0, 0.0)], -1.0)
    bigger = edits.resize_zone(project, "z1", 2.0)
    xs2 = [x for x, _ in bigger.gnss.quality_zones[0].zone.footprint.exterior]  # type: ignore[union-attr]
    assert max(xs2) - min(xs2) == pytest.approx(16.0, rel=1e-6)
    with pytest.raises(ConfigError, match="factor"):
        edits.resize_zone(project, "z1", 10.0)
    path = edits.zone_parameter_path(bigger, "z1", "sigma_scale")
    scaled = edits.set_parameter(bigger, path, 3.0)
    assert scaled.gnss.quality_zones[0].sigma_scale.value == 3.0  # type: ignore[union-attr]
    with pytest.raises(ConfigError, match="probabilities"):
        edits.set_parameter(
            scaled, edits.zone_parameter_path(scaled, "z1", "availability_probability"), 1.5
        )
    with pytest.raises(ConfigError, match="not an editable"):
        edits.zone_parameter_path(scaled, "z1", "zone")
    _round_trip(scaled, tmp_path, "zone")
    assert edits.zone_ids(edits.remove_zone(scaled, "z1")) == []
    with pytest.raises(ConfigError, match="No custom GNSS zone"):
        edits.remove_zone(base, "z1")


def test_waypoint_add_move_reorder_delete_dwell_and_route_check(
    base: InertialProject, tmp_path: Path
) -> None:
    ids = [w.id for w in base.route.waypoints]
    assert edits.route_check(base).valid
    bad = edits.add_waypoint(base, (-500.0, 0.0), index=3)
    assert [w.id for w in bad.route.waypoints][3] == "wp-1"
    check = edits.route_check(bad)
    assert not check.valid and check.waypoint_id == "wp-1" and "wp-1" in check.message
    good = edits.move_waypoint(bad, "wp-1", base.route.waypoints[3].position)
    assert edits.route_check(good).valid
    assert good.route.waypoints[3].provenance.note == "Waypoint moved in the thesisim GUI."
    moved = edits.reorder_waypoint(base, ids[1], 5)
    assert [w.id for w in moved.route.waypoints][5] == ids[1]
    assert edits.reorder_waypoint(moved, ids[1], 1).route == base.route
    shorter = edits.delete_waypoint(base, ids[-1])
    assert len(shorter.route.waypoints) == len(ids) - 1
    dwell = edits.set_dwell(base, ids[0], 12.5)
    assert dwell.route.waypoints[0].dwell.value == 12.5  # type: ignore[union-attr]
    assert edits.set_dwell(dwell, ids[0], 0).route.waypoints[0].dwell is None
    with pytest.raises(ConfigError):
        edits.set_dwell(base, ids[0], -1)
    with pytest.raises(ConfigError, match="No waypoint"):
        edits.move_waypoint(base, "missing", (0.0, 0.0))
    with pytest.raises(ConfigError, match="outside"):
        edits.reorder_waypoint(base, ids[0], 99)
    with pytest.raises(ConfigError, match="finite"):
        edits.add_waypoint(base, (float("inf"), 0.0))
    two = base
    for wid in ids[2:]:
        two = edits.delete_waypoint(two, wid)
    with pytest.raises(ConfigError, match="at least two"):
        edits.delete_waypoint(two, ids[0])
    _round_trip(good, tmp_path, "route")
    assert edits.new_waypoint_id(good) == "wp-2"


def test_carrying_modes_and_speed_profile(base: InertialProject, tmp_path: Path) -> None:
    project = edits.add_mode_change(base, 40.0, 1.0, "phone_call")
    project = edits.add_mode_change(project, 20.0, 1.0, "swinging_hand")
    assert [e.mode for e in project.device.events] == ["swinging_hand", "phone_call"]
    with pytest.raises(ConfigError, match="Unknown carrying mode"):
        edits.add_mode_change(base, 1.0, 1.0, "head")
    with pytest.raises(ConfigError, match="must change"):
        edits.add_mode_change(base, 10.0, 1.0, base.device.initial_mode)
    assert [e.mode for e in edits.remove_mode_change(project, 0).device.events] == ["phone_call"]
    with pytest.raises(ConfigError):
        edits.remove_mode_change(project, 5)
    from thesisim.batch.single_run import speed_commands, with_speed_command

    commanded = with_speed_command(project, 30.0, 1.6)
    assert speed_commands(edits.remove_speed_command(commanded, 0)) == []
    with pytest.raises(ConfigError):
        edits.remove_speed_command(project, 0)
    _round_trip(commanded, tmp_path, "modes")


def test_edits_never_touch_the_saved_duration(base: InertialProject) -> None:
    short = with_duration(base, 30.0)
    edited = edits.set_parameter(short, CANYON, 28.0)
    assert edited.acquisition_duration == short.acquisition_duration


def test_headless_edit_module_imports_no_qt() -> None:
    import subprocess
    import sys

    code = (
        "import sys, thesisim.batch.project_edits; "
        "print(any(m.startswith('PySide6') for m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# ---------------------------------------------------------------------- Qt
@pytest.fixture
def window(qtbot, tmp_path: Path):  # type: ignore[no-untyped-def]
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "ini"))
    from thesisim.gui.main_window import MainWindow

    w = MainWindow(tmp_path / "data", onboarding=False)
    qtbot.addWidget(w)
    # qtbot closes the window before fixture teardown: never block on the unsaved dialog
    w.project_tab.confirm_discard = lambda: True  # type: ignore[method-assign]
    return w


def _open(window, name: str) -> None:  # type: ignore[no-untyped-def]
    from thesisim.gui.main_window import TABS

    window.nav.setCurrentRow([t for t, _ in TABS].index(name))


def test_world_tab_slider_zone_and_measure_with_undo_redo(window, qtbot) -> None:  # type: ignore[no-untyped-def]
    w = window
    _open(w, "World")
    tab = w.world_tab
    assert tab.check is not None and tab.check.valid
    assert "✓" in tab.validation.text()
    original = w.project_tab.project
    slider, spin = tab.sliders[CANYON]
    slider.setValue(300)
    slider.sliderReleased.emit()
    assert w.project_tab.project.world.street.canyon_length.value == 30.0
    assert w.project_tab.dirty and w.project_undo.count() == 1
    assert spin.value() == 30.0
    tab.place_zone.setChecked(True)
    tab.radius.setValue(50)
    tab._map_clicked(60.0, -5.0)
    assert edits.zone_ids(w.project_tab.project) == ["zone-1"]
    assert tab.zone_list.count() == 1 and tab.selected_zone() == "zone-1"
    tab.zone_boxes["sigma_scale"].setValue(4.0)
    zone = w.project_tab.project.gnss.quality_zones[0]
    assert zone.sigma_scale.value == 4.0
    tab.zone_boxes["availability_probability"].setValue(2.0)  # invalid → inline error
    assert tab.status.text().startswith("✗") and "probabilit" in tab.status.text()
    assert w.project_tab.project.gnss.quality_zones[0].availability_probability.value == 1.0
    assert tab.zone_boxes["availability_probability"].value() == 1.0
    tab.place_zone.setChecked(False)
    tab.measuring.setChecked(True)
    for point in ((0.0, 0.0), (3.0, 0.0), (3.0, 4.0)):
        tab._map_clicked(*point)
    assert "Path length 7.00 m" in tab.measure_label.text() and "area 6.00 m²" in (
        tab.measure_label.text()
    )
    assert w.project_undo.count() == 3  # measuring is not an edit
    w.undo_group.undo()
    w.undo_group.undo()
    w.undo_group.undo()
    assert w.project_tab.project == original and not w.project_tab.dirty
    assert tab.sliders[CANYON][1].value() == 25.0 and tab.zone_list.count() == 0
    w.undo_group.redo()
    assert w.project_tab.project.world.street.canyon_length.value == 30.0


def test_world_tab_reports_an_uncomposable_world_and_draws_issue_markers(window, qtbot) -> None:  # type: ignore[no-untyped-def]
    from thesisim.world.validation import GeometryIssue

    w = window
    _open(w, "World")
    tab = w.world_tab
    key = tab.map.world_key
    tab.office_form.boxes[("world", "office", "corridor_width")].setValue(0.05)
    assert w.project_tab.project.world.office.corridor_width.value == 0.05
    assert tab.check is not None and tab.check.world is None and not tab.check.valid
    assert "cannot be composed" in tab.validation.text() and "✗" in tab.validation.text()
    assert tab.map.world_key == key  # the last valid drawing stays on screen
    assert not w.project_tab.run_button.isEnabled()  # Run is refused on an invalid world
    issue = GeometryIssue(code="W001", element_ids=("wall-1",), position=(1.0, 2.0), message="x")
    tab.map.show_issues((issue, issue.model_copy(update={"position": None})))
    assert tab.map.issue_points == [(1.0, 2.0)]
    w.undo_group.undo()
    assert tab.check.valid and "✓" in tab.validation.text()


def test_route_tab_add_move_reorder_dwell_modes_and_undo(window, qtbot, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    w = window
    _open(w, "Route & Pedestrian")
    tab = w.route_tab
    original = w.project_tab.project
    n = len(original.route.waypoints)
    assert tab.check is not None and tab.check.valid and "✓" in tab.validity.text()
    assert len(tab.targets) == n == tab.waypoints.count()
    tab.waypoints.setCurrentRow(2)
    tab.add_on_click.setChecked(True)
    tab._map_clicked(-500.0, 0.0)  # off the walkable space: added, flagged invalid
    project = w.project_tab.project
    assert len(project.route.waypoints) == n + 1 and project.route.waypoints[3].id == "wp-1"
    assert not tab.check.valid and tab.check.waypoint_id == "wp-1" and "✗" in tab.validity.text()
    target = tab.targets["wp-1"]
    target.setPos(*original.route.waypoints[3].position)
    target.sigPositionChangeFinished.emit(target)
    assert tab.check.valid
    tab.waypoints.setCurrentRow(0)
    tab.dwell.setValue(9.0)
    assert w.project_tab.project.route.waypoints[0].dwell.value == 9.0
    tab.mode_time.setValue(30.0)
    tab.mode_choice.setCurrentText("trouser_pocket")
    tab._add_mode()
    assert [e.mode for e in w.project_tab.project.device.events] == ["trouser_pocket"]
    tab.cmd_time.setValue(20.0)
    tab.cmd_speed.setValue(1.7)
    tab._add_command()
    assert tab.commands.count() == 1
    tab.nominal.setValue(9.0)  # outside the motion bounds: rejected inline
    assert tab.status.text().startswith("✗")
    assert tab.nominal.value() == original.motion.nominal_speed.value
    path = tmp_path / "edited.thesisim.yaml"
    w.project_tab.path = path
    assert w.project_tab.save() and not w.project_tab.dirty
    assert load_inertial_project(path) == w.project_tab.current_project()
    count = w.project_undo.count()
    assert count == 5
    w.undo_group.undo()
    assert w.project_tab.dirty  # one step before the saved state
    w.undo_group.redo()
    assert not w.project_tab.dirty  # back at the saved state
    for _ in range(count):
        w.undo_group.undo()
    assert w.project_tab.project == original


def test_undo_stack_follows_the_tab_and_loading_clears_history(window, qtbot) -> None:  # type: ignore[no-untyped-def]
    w = window
    _open(w, "World")
    assert w.undo_group.activeStack() is w.project_undo
    w.world_tab.rain.setChecked(True)
    assert w.project_undo.count() == 1
    _open(w, "Run & Playback")
    assert w.undo_group.activeStack() is w.undo
    _open(w, "Route & Pedestrian")
    assert w.route_tab.project is w.project_tab.project
    w.project_tab.new_project()
    assert w.project_undo.count() == 0 and not w.project_tab.project.world.street.rain_enabled
