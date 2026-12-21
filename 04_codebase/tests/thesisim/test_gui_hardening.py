"""M12 GUI hardening (pytest-qt, offscreen): autosave and crash recovery (REQ-GUI-012),
docs links (REQ-GUI-023), parameter tooltips with range and the unverified marker
(REQ-GUI-059, REQ-PRV-006) and the scalable UI font (REQ-GUI-065).

Settings and the autosave file go to a temporary INI directory, never to AppData.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

from thesisim.batch import project_edits as edits  # noqa: E402
from thesisim.batch.single_run import with_duration  # noqa: E402
from thesisim.gui.parameter_help import (  # noqa: E402
    UNVERIFIED_MARK,
    UNVERIFIED_TEXT,
    field_range,
    parameter_tooltip,
    probed_range,
)
from thesisim.sensors.suite import default_sensor_suite  # noqa: E402

pytest.importorskip("pytestqt")


@pytest.fixture
def ini(tmp_path: Path) -> Path:
    from PySide6.QtCore import QSettings

    folder = tmp_path / "ini"
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(folder))
    return folder


def _window(qtbot, tmp_path: Path, *, register: bool = True):  # type: ignore[no-untyped-def]
    from thesisim.gui.main_window import MainWindow

    w = MainWindow(tmp_path / "data", onboarding=False)
    if register:
        qtbot.addWidget(w)
    w.project_tab.confirm_discard = lambda: True  # type: ignore[method-assign]
    return w


# ---------------------------------------------------------------------- tooltips
def test_ranges_are_probed_from_the_schema_and_declared_constraints() -> None:
    from thesisim.models.dummy import DummyConfig
    from thesisim.models.preprocessing import RssEncoding

    project = default_sensor_suite()
    assert probed_range(project, ("world", "street", "canyon_length")) == "value > 0"
    assert probed_range(project, ("world", "street", "canyon_bias")) == "value ≥ 0"
    probability = ("world", "street", "canyon_outlier_probability")
    assert probed_range(project, probability) == "0 ≤ value ≤ 1"
    speed = probed_range(project, ("motion", "nominal_speed"))
    assert speed.startswith("about 0.5 ≤ value ≤ about 2")
    heading = probed_range(project, ("motion", "initial_heading"))
    assert heading.startswith("about -3.142 ≤ value ≤ about 3.142")
    assert probed_range(project, ("motion", "no_such_field")) == "checked on edit"
    assert field_range(DummyConfig, "window_s") == "0 < value ≤ 600"
    assert field_range(RssEncoding, "c_dbm") == "value < 0"
    assert field_range(DummyConfig, "name") is None
    tip = parameter_tooltip(project, probability)
    for part in ("[1]", "Meaning:", "Valid range: 0 ≤ value ≤ 1", "Provenance:", UNVERIFIED_TEXT):
        assert part in tip, part


def test_every_parameter_editor_shows_range_and_the_unverified_marker(  # type: ignore[no-untyped-def]
    qtbot, ini: Path, tmp_path: Path
) -> None:
    from thesisim.batch import run_edits as runs
    from thesisim.gui.main_window import TABS

    w = _window(qtbot, tmp_path)
    names = [t for t, _ in TABS]

    def check(box, label: str) -> None:  # type: ignore[no-untyped-def]
        tip = box.toolTip()
        for part in ("Meaning:", "Valid range:", "Provenance:", UNVERIFIED_TEXT):
            assert part in tip, (label, part, tip)
        assert box.prefix() == f"{UNVERIFIED_MARK} ", label

    w.nav.setCurrentRow(names.index("World"))
    check(w.world_tab.sliders[("world", "street", "canyon_length")][1], "street slider")
    check(next(iter(w.world_tab.street_form.boxes.values())), "street form")
    check(w.world_tab.materials_table.spins[("brick", "loss_24")], "materials table")
    w.nav.setCurrentRow(names.index("Route & Pedestrian"))
    check(w.route_tab.nominal, "nominal speed")
    w.nav.setCurrentRow(names.index("Sensors"))
    tab = w.sensors_tab
    ids = [tab.sensor_list.item(i).text() for i in range(tab.sensor_list.count())]
    tab.sensor_list.setCurrentRow(ids.index("gyroscope"))
    check(next(iter(tab.forms[0].boxes.values())), "sensor form")
    w.nav.setCurrentRow(names.index("Estimators"))
    estimators = w.estimators_tab
    from PySide6.QtCore import Qt

    for i in range(estimators.tree.topLevelItemCount()):
        group = estimators.tree.topLevelItem(i)
        for j in range(group.childCount()):
            if group.child(j).data(0, Qt.ItemDataRole.UserRole) == "pdr_ekf":
                estimators.tree.setCurrentItem(group.child(j))
    assert estimators.noise_boxes, "pdr_ekf has a noise form"
    check(next(iter(estimators.noise_boxes.values())), "estimator noise form")
    w.nav.setCurrentRow(names.index("Models"))
    models = w.models_tab
    models.list.setCurrentRow(0)
    targets = runs.dummy_config(models.document, runs.model_names(models.document)[0]).target
    assert targets is not None
    statistic = next(s for s, v in targets.values().items() if v)
    check(models.target_boxes[statistic], "dummy target")
    timing = models.timing["window_s"].toolTip()
    assert "Valid range: 0 < value ≤ 600 s" in timing and "no provenance record" in timing
    # an edited (user-assumption) value stays marked: GUI edits are never verified
    slider = w.world_tab.sliders[("world", "street", "canyon_length")][0]
    w.nav.setCurrentRow(names.index("World"))
    slider.setValue(300)
    slider.sliderReleased.emit()
    assert w.project_tab.project.world.street.canyon_length.value == 30.0
    check(w.world_tab.sliders[("world", "street", "canyon_length")][1], "edited slider")
    w.project_tab.dirty = False


def test_a_refused_edit_says_what_to_do(qtbot, ini: Path, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    w = _window(qtbot, tmp_path)
    tab = w.world_tab
    tab.project = w.project_tab.project
    path = ("world", "street", "canyon_outlier_probability")
    assert not tab.request("bad", lambda p: edits.set_parameter(p, path, 2.0))
    text = tab.status.text()
    assert text.startswith("✗") and "not applied" in text and "tooltip" in text


# ---------------------------------------------------------------------- autosave
def test_autosave_survives_a_crash_and_restores_the_exact_project(  # type: ignore[no-untyped-def]
    qtbot, ini: Path, tmp_path: Path
) -> None:
    import shiboken6

    from thesisim.gui.project_tab import AUTOSAVE_KEY, autosave_path, read_autosave

    first = _window(qtbot, tmp_path, register=False)
    tab = first.project_tab
    assert not tab.recovery_box.isVisibleTo(tab)
    path = autosave_path()
    assert path.is_relative_to(ini.resolve()) and not path.exists()
    edited = with_duration(default_sensor_suite(), 12.5)
    edited = edits.set_parameter(edited, ("motion", "nominal_speed"), 1.6)
    tab.set_project(edited, None, True)
    # the periodic autosave writes the dirty project (1 s period for the test)
    tab.autosave_interval.setValue(1)
    assert first.settings.value(AUTOSAVE_KEY, type=int) == 1
    timer = tab._autosave_timer
    assert timer.isActive() and timer.interval() == 1000
    # One period elapses. Emitting the timer's own signal (instead of waiting on the wall
    # clock) keeps the test deterministic: late in the full suite thousands of widgets leaked
    # by earlier tests slow the 16 ms playback tick so much that the 1 s WM_TIMER is starved.
    timer.timeout.emit()
    assert path.is_file()
    expected = tab.current_project().model_dump(mode="json")
    assert json.loads(path.read_text("utf-8"))["project"] == expected
    assert not list(path.parent.glob(".autosave-*"))  # atomic: no temporary file left
    # crash: the window is destroyed without a close event
    shiboken6.delete(first)
    assert path.is_file()
    second = _window(qtbot, tmp_path)
    tab = second.project_tab
    assert tab.recovery_box.isVisibleTo(tab) and "did not close normally" in (
        tab.recovery_text.text()
    )
    assert tab.autosave_now() is None  # paused while the offer is open
    assert tab.project != edited
    tab.restore_button.click()
    assert not tab.recovery_box.isVisibleTo(tab) and tab.dirty
    assert tab.current_project().model_dump(mode="json") == expected
    assert read_autosave(path)[0].model_dump(mode="json") == expected
    # a clean save removes the recovery copy
    tab.path = tmp_path / "saved.thesisim.yaml"
    assert tab.save() and not path.exists()
    # dirty again, autosaved, then a normal close removes it too
    tab.set_project(edited, tab.path, True)
    assert tab.autosave_now() == path and path.is_file()
    second.close()
    assert not path.exists()


def test_an_older_autosave_is_dropped_and_discard_deletes(  # type: ignore[no-untyped-def]
    qtbot, ini: Path, tmp_path: Path
) -> None:
    from thesisim.gui.project_tab import autosave_path, write_autosave

    path = autosave_path()
    saved = tmp_path / "p.thesisim.yaml"
    write_autosave(path, default_sensor_suite(), saved)
    saved.write_text("newer", encoding="utf-8")
    os.utime(path, (1_000_000, 1_000_000))
    w = _window(qtbot, tmp_path)
    assert not w.project_tab.recovery_box.isVisibleTo(w.project_tab) and not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")
    other = _window(qtbot, tmp_path)
    tab = other.project_tab
    assert tab.recovery_box.isVisibleTo(tab) and not tab.restore_button.isEnabled()
    assert "cannot be read" in tab.recovery_text.text()
    tab.discard_button.click()
    assert not path.exists() and not tab.recovery_box.isVisibleTo(tab)


# ---------------------------------------------------------------------- docs and font
def test_help_tab_links_to_the_local_docs(  # type: ignore[no-untyped-def]
    qtbot, ini: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtGui import QDesktopServices

    from thesisim.gui.help_links import docs_location, docs_sources, site_dir

    sources = tmp_path / "docs"
    sources.mkdir()
    (sources / "mkdocs.yml").write_text("site_name: x\nsite_dir: ../built  # out\n", "utf-8")
    (sources / "scientific_scope.md").write_text("# scope", "utf-8")
    assert site_dir(sources) == (tmp_path / "built").resolve()
    location = docs_location(sources)
    assert location.site is None and location.scope == sources / "scientific_scope.md"
    (tmp_path / "built" / "scientific_scope").mkdir(parents=True)
    (tmp_path / "built" / "index.html").write_text("<html></html>", "utf-8")
    (tmp_path / "built" / "scientific_scope" / "index.html").write_text("<html></html>", "utf-8")
    location = docs_location(sources)
    assert location.site == (tmp_path / "built" / "index.html").resolve()
    assert location.scope is not None and location.scope.suffix == ".html"
    # the repository checkout has its docs sources; the Help tab opens them
    repo_docs = docs_sources()
    assert repo_docs is not None and (repo_docs / "scientific_scope.md").is_file()
    opened: list[str] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url) or True)
    w = _window(qtbot, tmp_path)
    assert w.docs_buttons["sources"].isEnabled() and w.docs_buttons["scope"].isEnabled()
    assert w.open_docs("sources") == repo_docs
    assert w.open_docs("scope") is not None and len(opened) == 2
    target = w.open_docs("site")  # the built site, or the sources when not built
    assert target is not None and "Opened" in w.statusBar().currentMessage()
    assert "mkdocs build" in w.docs_hint.text() or "Local documentation site" in (
        w.docs_hint.text()
    )


def test_font_scale_is_applied_app_wide_persisted_and_bound_to_ctrl_keys(  # type: ignore[no-untyped-def]
    qtbot, ini: Path, tmp_path: Path
) -> None:
    from PySide6.QtGui import QKeySequence
    from PySide6.QtWidgets import QApplication

    from thesisim.gui.main_window import FONT_SCALE_KEY

    w = _window(qtbot, tmp_path)
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    base = app.font().pointSizeF()
    try:
        assert w.step_font_scale(1) == pytest.approx(1.1)
        assert app.font().pointSizeF() == pytest.approx(base * 1.1)
        assert w.set_font_scale(9.0) == 2.5  # clamped
        assert w.settings.value(FONT_SCALE_KEY, type=float) == pytest.approx(2.5)
        other = _window(qtbot, tmp_path)  # a new window restores the persisted scale
        assert other.font_scale == pytest.approx(2.5)
        assert w.step_font_scale(0) == 1.0 and app.font().pointSizeF() == pytest.approx(base)
        bound = {
            seq.toString()
            for action in w.actions()
            for seq in action.shortcuts()
            if action.text() in ("Larger text", "Smaller text", "Reset text size")
        }
        assert {"Ctrl+=", "Ctrl+-", "Ctrl+0"} <= bound
        # no clash with the §6.13 shortcuts (Space, arrows, +, −, Ctrl+S/Z/Y, F, S)
        reserved = {QKeySequence(k).toString() for k in ("Ctrl+S", "Ctrl+Z", "Ctrl+Y", "+", "-")}
        assert not bound & reserved
    finally:
        w.set_font_scale(1.0)
