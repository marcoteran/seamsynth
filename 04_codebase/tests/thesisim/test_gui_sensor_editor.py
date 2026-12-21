"""M9 block 2: headless sensor and fault-script edits and the Sensors editor tab.

Headless tests cover the sensor switches, the fault script (time- and zone-based rules),
the timeline spans and save/load round trips; pytest-qt tests drive the tab offscreen with
undo/redo. Settings go to a temporary INI directory.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from thesisim.batch import project_edits as edits  # noqa: E402
from thesisim.batch.single_run import save_inertial_project  # noqa: E402
from thesisim.core.errors import ConfigError  # noqa: E402
from thesisim.sensors.project import InertialProject, load_inertial_project  # noqa: E402
from thesisim.sensors.suite import DEFAULT_SUITE_SENSORS, default_sensor_suite  # noqa: E402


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
def test_sensor_entries_cover_the_default_suite_with_switches_and_forms(
    base: InertialProject,
) -> None:
    entries = edits.sensor_entries(base)
    assert {e.id for e in entries} == set(DEFAULT_SUITE_SENSORS)
    assert all(e.enabled for e in entries)
    for entry in entries:
        for section in entry.sections:
            assert edits.parameter_fields(base, section)  # every form has rows
    gyro = next(e for e in entries if e.id == "gyroscope")
    rate = dict(edits.parameter_fields(base, gyro.sections[0]))["rate"]
    assert edits.get_parameter(base, rate).unit == "Hz"


def test_sensor_switch_and_rate_edit_are_validated_and_round_trip(
    base: InertialProject, tmp_path: Path
) -> None:
    off = edits.set_sensor_enabled(base, "gnss", False)
    assert off.gnss is not None and not off.gnss.clock.enabled
    assert base.gnss is not None and base.gnss.clock.enabled  # immutable input
    ble_off = edits.set_sensor_enabled(off, "ble", False)
    assert ble_off.radio is not None and not ble_off.radio.ble.enabled
    _round_trip(ble_off, tmp_path, "switches")
    # the schema's dependency rule is reported inline: PDR needs the step detector
    with pytest.raises(ConfigError, match="PDR requires"):
        edits.set_sensor_enabled(base, "step_detector", False)
    with pytest.raises(ConfigError, match="No configured sensor"):
        edits.set_sensor_enabled(base, "barometer", True)
    i = [x.kind for x in base.instruments].index("accelerometer")
    fast = edits.set_parameter(base, ("instruments", i, "clock", "rate"), 200.0)
    rate = fast.instruments[i].clock.rate
    assert rate.value == 200.0 and rate.provenance.kind == "declared_assumption"
    with pytest.raises(ConfigError):
        edits.set_parameter(base, ("instruments", i, "clock", "dropout_probability"), 2.0)


def test_fault_script_time_and_zone_rules_timeline_and_round_trip(
    base: InertialProject, tmp_path: Path
) -> None:
    timed = edits.add_fault(base, "gyroscope", "hard", start_s=5.0, end_s=12.0)
    assert [r.id for r in timed.faults] == ["fault-1"] and base.faults == ()
    rule = timed.faults[0]
    assert rule.start is not None and rule.start.value == 5.0 and rule.start.unit == "s"
    assert rule.start.provenance.kind == "declared_assumption"
    zones = edits.fault_zone_choices(timed, "gnss")
    assert zones  # world zones exist in the default world
    zoned = edits.add_fault(timed, "gnss", "degrade", zones=[zones[0]], parameter=3.0)
    bias = edits.add_fault(
        zoned,
        "accelerometer",
        "bias_jump",
        start_s=1.0,
        end_s=2.0,
        vector=[0.5, 0.0, 0.0],
        vector_unit="m/s2",
    )
    spans = edits.fault_timeline(bias)
    assert [(s.fault_id, s.sensor_id) for s in spans] == [
        ("fault-3", "accelerometer"),
        ("fault-2", "gnss"),
        ("fault-1", "gyroscope"),
    ]
    zone_span = spans[1]
    assert zone_span.start_s is None and zone_span.zones == (zones[0],)
    assert "in " + zones[0] in zone_span.label
    moved = edits.set_fault_window(bias, "fault-1", 20.0, 30.0)
    assert moved.faults[0].end is not None and moved.faults[0].end.value == 30.0
    assert "previous value 12" in moved.faults[0].end.provenance.note
    _round_trip(moved, tmp_path, "faults")
    removed = edits.remove_fault(moved, "fault-1")
    assert [r.id for r in removed.faults] == ["fault-2", "fault-3"]
    assert edits.new_fault_id(removed) == "fault-1"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"sensor_id": "gyroscope", "mode": "melt", "start_s": 0.0, "end_s": 1.0},
            "Unknown fault mode",
        ),
        ({"sensor_id": "gyroscope", "mode": "hard", "start_s": 1.0}, "both start and end"),
        (
            {"sensor_id": "gyroscope", "mode": "hard", "start_s": 3.0, "end_s": 1.0},
            "end must follow",
        ),
        ({"sensor_id": "gyroscope", "mode": "hard"}, "time window or zones"),
        (
            {
                "sensor_id": "gyroscope",
                "mode": "degrade",
                "start_s": 0.0,
                "end_s": 1.0,
                "parameter": 0.5,
            },
            "sigma scale",
        ),
        ({"sensor_id": "gyroscope", "mode": "hard", "zones": ["nowhere"]}, "Unknown zone"),
        ({"sensor_id": "barometer", "mode": "hard", "start_s": 0.0, "end_s": 1.0}, "Fault target"),
        (
            {"sensor_id": "gyroscope", "mode": "hard", "start_s": float("nan"), "end_s": 1.0},
            "finite",
        ),
    ],
)
def test_invalid_fault_rules_are_rejected_with_a_readable_message(
    base: InertialProject, kwargs: dict, match: str
) -> None:
    with pytest.raises(ConfigError, match=match):
        edits.add_fault(base, **kwargs)


def test_fault_window_edits_reject_zone_rules_and_unknown_ids(base: InertialProject) -> None:
    zone = edits.fault_zone_choices(base, "gyroscope")[0]
    zoned = edits.add_fault(base, "gyroscope", "hard", zones=[zone])
    with pytest.raises(ConfigError, match="zone-based"):
        edits.set_fault_window(zoned, "fault-1", 0.0, 1.0)
    with pytest.raises(ConfigError, match="No fault rule"):
        edits.set_fault_window(zoned, "fault-9", 0.0, 1.0)
    with pytest.raises(ConfigError, match="No fault rule"):
        edits.remove_fault(zoned, "fault-9")


# ---------------------------------------------------------------------- Qt
@pytest.fixture
def window(qtbot, tmp_path: Path):  # type: ignore[no-untyped-def]
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "ini"))
    from thesisim.gui.main_window import MainWindow

    w = MainWindow(tmp_path / "data", onboarding=False)
    qtbot.addWidget(w)
    w.project_tab.confirm_discard = lambda: True  # type: ignore[method-assign]
    return w


def _open(window, name: str) -> None:  # type: ignore[no-untyped-def]
    from thesisim.gui.main_window import TABS

    window.nav.setCurrentRow([t for t, _ in TABS].index(name))


def test_sensors_tab_switch_form_fault_timeline_and_undo(window, qtbot, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from PySide6.QtCore import Qt

    w = window
    _open(w, "Sensors")
    tab = w.sensors_tab
    original = w.project_tab.project
    ids = [tab.sensor_list.item(i).text() for i in range(tab.sensor_list.count())]
    assert set(ids) == {e.id for e in edits.sensor_entries(original)}
    # disable GNSS by unticking it
    gnss = tab.sensor_list.item(ids.index("gnss"))
    gnss.setCheckState(Qt.CheckState.Unchecked)
    project = w.project_tab.project
    assert project.gnss is not None and not project.gnss.clock.enabled
    assert w.project_undo.count() == 1
    # a dependency violation is refused inline and the tick comes back
    steps = tab.sensor_list.item(ids.index("step_detector"))
    steps.setCheckState(Qt.CheckState.Unchecked)
    assert tab.status.text().startswith("✗") and "PDR requires" in tab.status.text()
    assert tab.sensor_list.item(ids.index("step_detector")).checkState() == Qt.CheckState.Checked
    assert w.project_undo.count() == 1
    # rate edit in the selected sensor's form, with provenance tooltip
    tab.sensor_list.setCurrentRow(ids.index("gyroscope"))
    assert tab.selected_sensor() == "gyroscope" and tab.forms
    i = [x.kind for x in original.instruments].index("gyroscope")
    box = tab.forms[0].boxes[("instruments", i, "clock", "rate")]
    assert "Provenance" in box.toolTip()
    box.setValue(150.0)
    assert w.project_tab.project.instruments[i].clock.rate.value == 150.0
    # scripted faults: one timed, one zone-based; timeline bars
    tab.fault_sensor.setCurrentText("gyroscope")
    tab.fault_mode.setCurrentText("hard")
    tab.timed.setChecked(True)
    tab.fault_start.setValue(4.0)
    tab.fault_end.setValue(9.0)
    tab._add_fault()
    tab.fault_sensor.setCurrentText("gnss")
    tab.fault_mode.setCurrentText("degrade")
    tab.timed.setChecked(False)
    assert tab.fault_zones.count() > 0
    tab.fault_zones.item(0).setSelected(True)
    tab.fault_parameter.setValue(3.0)
    tab._add_fault()
    faults = w.project_tab.project.faults
    assert [(r.id, r.sensor_id, r.mode) for r in faults] == [
        ("fault-1", "gyroscope", "hard"),
        ("fault-2", "gnss", "degrade"),
    ]
    assert tab.fault_list.count() == 2
    assert tab.bars["fault-1"][1:] == (4.0, 9.0)
    assert tab.bars["fault-2"][1] == 0.0  # zone-only: drawn over the whole horizon
    # an invalid fault is refused inline
    tab.fault_mode.setCurrentText("degrade")
    tab.fault_parameter.setValue(0.5)
    tab._add_fault()
    assert tab.status.text().startswith("✗") and len(w.project_tab.project.faults) == 2
    tab.fault_list.setCurrentRow(0)
    tab._remove_fault()
    assert len(w.project_tab.project.faults) == 1
    path = tmp_path / "sensors.thesisim.yaml"
    w.project_tab.path = path
    assert w.project_tab.save() and not w.project_tab.dirty
    assert load_inertial_project(path) == w.project_tab.current_project()
    count = w.project_undo.count()
    assert count == 5
    for _ in range(count):
        w.undo_group.undo()
    assert w.project_tab.project == original
    assert tab.fault_list.count() == 0 and not tab.bars
    w.undo_group.redo()
    assert not w.project_tab.project.gnss.clock.enabled


def test_sensors_tab_replaces_the_planned_placeholder(window) -> None:  # type: ignore[no-untyped-def]
    from thesisim.gui.main_window import TABS

    assert dict(TABS)["Sensors"] is None
    _open(window, "Sensors")
    assert window.pages.currentWidget() is window.sensors_tab
