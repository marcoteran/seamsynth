"""M9 block 3: headless radio-map survey edits and the Radio Map Studio tab.

Headless tests cover the copy from the run project, per-building transmitter counts and
strategies, propagation and stochastic switches, survey design, sampling dimensions, split,
the size preview, save/load round trips and one small generated bundle (QA maps, exports,
data card). pytest-qt tests drive the tab offscreen with undo/redo and background
generation. Settings go to a temporary INI directory. Everything is synthetic E0.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from thesisim.batch import radiomap_edits as studio  # noqa: E402
from thesisim.core.errors import ConfigError  # noqa: E402
from thesisim.radiomap.project import RadioMapProject  # noqa: E402
from thesisim.sensors.project import InertialProject  # noqa: E402
from thesisim.sensors.suite import default_sensor_suite  # noqa: E402

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def project() -> InertialProject:
    return default_sensor_suite()


@pytest.fixture(scope="module")
def survey(project: InertialProject) -> RadioMapProject:
    return studio.survey_from_project(project)


def _small(survey: RadioMapProject) -> RadioMapProject:
    """A quick static survey: 3 m grid, one heading, one sample per point."""
    s = studio.set_heading_count(survey, 1)
    s = studio.set_samples_per_point(s, 1)
    return studio.edits.set_parameter(s, ("survey", "spacing"), 3.0)


def _round_trip(survey: RadioMapProject, tmp_path: Path, name: str) -> RadioMapProject:
    path = tmp_path / f"{name}.radiomap.yaml"
    studio.save_survey(survey, path)
    loaded = studio.load_survey(path)
    assert loaded == survey
    return loaded


# ---------------------------------------------------------------------- headless
def test_survey_copies_world_seeds_and_radio_section_from_the_run_project(
    project: InertialProject, survey: RadioMapProject
) -> None:
    assert project.radio is not None
    assert survey.world == project.world
    assert (survey.run_seed, survey.survey_seed) == (project.run_seed, project.survey_seed)
    assert survey.radios == project.radio.radios
    assert survey.propagation == project.radio.propagation
    assert survey.collection.devices[0].receiver == project.radio.receiver
    assert studio.matches_project(survey, project)
    edited = studio.set_building_counts(survey, studio.building_ids(survey)[0], 2, 1)
    assert not studio.matches_project(edited, project)
    # the copy is one way and keeps the survey's own design, sampling and split
    sampled = studio.set_samples_per_point(edited, 5)
    back = studio.survey_from_project(project, sampled)
    assert studio.matches_project(back, project)
    assert back.collection.samples_per_point == 5


def test_counts_and_strategy_are_per_building_overrides_and_feed_the_table(
    survey: RadioMapProject, tmp_path: Path
) -> None:
    buildings = studio.building_ids(survey)
    assert len(buildings) >= 2
    first, second = buildings[:2]
    rows = studio.transmitter_table(survey)
    per_building = {b: [r for r in rows if r.building_id == b] for b in buildings}
    default = studio.effective_placement(survey, first)
    assert (default.ble_count, default.wifi_count) == (4, 4)  # spec default 4 BLE + 4 Wi-Fi
    assert len(per_building[first]) == 8
    edited = studio.set_building_counts(survey, first, 2, 1)
    assert studio.has_override(edited, first) and not studio.has_override(edited, second)
    assert studio.effective_placement(edited, second) == studio.effective_placement(survey, second)
    rows = studio.transmitter_table(edited)
    techs = sorted(r.technology for r in rows if r.building_id == first)
    assert techs == ["ble", "ble", "wifi"]
    assert len([r for r in rows if r.building_id == second]) == 8
    assert survey.radios.overrides == ()  # immutable input
    grid = studio.set_building_strategy(edited, first, "uniform_grid")
    assert studio.effective_placement(grid, first).strategy == "uniform_grid"
    assert studio.effective_placement(grid, first).ble_count == 2  # override keeps counts
    assert studio.set_building_counts(survey, first, 4, 4) is survey  # no-op edit
    _round_trip(grid, tmp_path, "radios")


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda s: studio.set_building_counts(s, "nowhere", 1, 1), "Unknown building"),
        (lambda s: studio.set_building_counts(s, studio.building_ids(s)[0], -1, 1), "Invalid"),
        (lambda s: studio.set_building_counts(s, studio.building_ids(s)[0], 1, 129), "Invalid"),
        (lambda s: studio.set_building_strategy(s, studio.building_ids(s)[0], "manual"), "YAML"),
        (lambda s: studio.set_propagation_model(s, "ray_tracing"), "Unknown propagation"),
        (lambda s: studio.set_noise_switch(s, "magic_enabled", True), "Unknown stochastic"),
        (lambda s: studio.set_survey_method(s, "custom"), "YAML"),
        (lambda s: studio.set_heading_count(s, 0), "Heading count"),
        (lambda s: studio.set_carrying_modes(s, ()), "at least one"),
        (lambda s: studio.set_carrying_modes(s, ("on_head",)), "Unknown carrying"),
        (lambda s: studio.set_split_method(s, "random_rows"), "Unknown split"),
        (lambda s: studio.set_samples_per_point(s, 0), "Invalid"),
        (lambda s: studio.edits.set_parameter(s, ("survey", "spacing"), 10.0), "spacing"),
    ],
)
def test_invalid_survey_edits_are_rejected_with_a_readable_message(
    survey: RadioMapProject, edit, message: str
) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ConfigError, match=message):
        edit(survey)


def test_zero_transmitters_everywhere_is_refused(survey: RadioMapProject) -> None:
    s = survey
    buildings = studio.building_ids(s)
    for b in buildings[:-1]:
        s = studio.set_building_counts(s, b, 0, 0)
    with pytest.raises(ConfigError, match="at least one transmitter"):
        studio.set_building_counts(s, buildings[-1], 0, 0)


def test_propagation_noise_design_sampling_and_split_edits_round_trip(
    survey: RadioMapProject, tmp_path: Path
) -> None:
    s = studio.set_propagation_model(survey, "log_distance")
    assert s.propagation.model == "log_distance"
    s = studio.set_noise_switch(s, "fading_enabled", not survey.rf_noise.fading_enabled)
    assert s.rf_noise.fading_enabled is not survey.rf_noise.fading_enabled
    s = studio.edits.set_parameter(s, ("rf_noise", "indoor_sigma"), 6.0)
    sigma = s.rf_noise.indoor_sigma
    assert sigma.value == 6.0 and sigma.provenance.kind == "declared_assumption"
    s = studio.set_survey_method(s, "random")
    s = studio.set_random_count(s, 40)
    assert (s.survey.method, s.survey.random_count) == ("random", 40)
    s = studio.set_heading_count(s, 3)
    assert [round(h.value, 9) for h in s.collection.headings] == [
        round(2 * math.pi * k / 3, 9) for k in range(3)
    ]
    s = studio.set_carrying_modes(s, ("trouser_pocket", "handheld_texting"))
    assert s.collection.carrying_modes == ("handheld_texting", "trouser_pocket")  # canonical
    s = studio.set_split_method(s, "device")
    s = studio.set_survey_seed(s, 12345)
    size = studio.survey_size(s)
    c = s.collection
    assert size.points == 40
    assert size.rows == 40 * c.samples_per_point * 3 * 2 * len(c.devices) * len(c.sessions)
    _round_trip(s, tmp_path, "design")


def test_walk_switch_replaces_and_restores_the_static_axes(survey: RadioMapProject) -> None:
    refused = studio.set_split_method(survey, "reference_point")
    with pytest.raises(ConfigError, match="split"):
        studio.set_survey_method(refused, "walk_survey")
    walk = studio.set_survey_method(survey, "walk_survey")
    assert walk.walking is not None and walk.collection.samples_per_point == 1
    assert len(walk.collection.headings) == 1
    assert studio.survey_size(walk).rows is None
    static = studio.set_survey_method(walk, "grid")
    assert static.walking is None and static.survey.method == "grid"
    shipped = studio.default_survey().collection
    assert static.collection.samples_per_point == shipped.samples_per_point
    assert static.collection.headings == shipped.headings


def test_generated_bundle_exposes_qa_maps_exports_and_data_card(
    survey: RadioMapProject, tmp_path: Path
) -> None:
    small = _small(survey)
    size = studio.survey_size(small)
    assert size.points is not None and size.rows == size.points * len(small.collection.sessions)
    with pytest.raises(ConfigError, match="max_rows"):
        studio.generate(small, tmp_path / "capped", max_rows=1)
    bundle = studio.generate(small, tmp_path / "out")
    maps = studio.read_qa(bundle)
    assert maps.position_enu_m.shape == (size.points, 3)
    assert set(maps.layers) == set(studio.QA_LAYERS)
    assert len(maps.transmitter_ids) == len(studio.transmitter_table(small))
    card = studio.read_data_card(bundle)
    assert "evidence_label: E0" in card and "no training performed" in card
    exports = studio.export_files(bundle)
    assert "exports/mapping.json" in exports and any(e.endswith("uji.csv") for e in exports)
    assert studio.bundle_world(bundle) == studio.survey_world(small)
    with pytest.raises(ConfigError, match="No QA maps"):
        studio.read_qa(tmp_path)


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


def test_studio_edits_undo_save_and_background_generation(window, qtbot, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from thesisim.gui.main_window import TABS

    w = window
    assert dict(TABS)["Radio Map Studio"] is None
    _open(w, "Radio Map Studio")
    tab = w.radiomap_tab
    assert w.pages.currentWidget() is tab
    assert w.undo_group.activeStack() is w.survey_undo
    original = tab.survey
    assert original is not None and studio.matches_project(original, w.project_tab.project)
    assert tab.sync_label.text().startswith("✓")
    buildings = studio.building_ids(original)
    assert list(tab.count_boxes) == list(buildings)
    assert tab.table.rowCount() == len(studio.transmitter_table(original))
    # per-building count spin box: an undoable survey edit, not a project edit
    ble, wifi, strategy = tab.count_boxes[buildings[0]]
    assert (ble.value(), wifi.value()) == (4, 4)
    ble.setValue(2)
    assert studio.effective_placement(tab.survey, buildings[0]).ble_count == 2
    assert w.survey_undo.count() == 1 and w.project_undo.count() == 0
    assert tab.table.rowCount() == len(studio.transmitter_table(original)) - 2
    assert tab.sync_label.text().startswith("⚠")
    # stochastic toggle, propagation model, heading count and a refused edit
    tab.noise_boxes["fading_enabled"].setChecked(not original.rf_noise.fading_enabled)
    tab.model.setCurrentText("log_distance")
    tab.headings.setValue(1)
    tab.samples.setValue(1)
    spacing = tab.design_form.boxes[("survey", "spacing")]
    assert "Provenance" in spacing.toolTip()
    spacing.setValue(3.0)
    assert tab.survey.survey.spacing.value == 3.0
    spacing.setValue(9.0)  # outside [0.25, 5] m: refused inline, value restored
    assert tab.status.text().startswith("✗") and tab.survey.survey.spacing.value == 3.0
    assert spacing.value() == 3.0
    for box in tab.mode_boxes.values():
        box.setChecked(False)  # the last untick is refused (at least one mode)
    assert tab.survey.collection.carrying_modes and tab.status.text().startswith("✗")
    edits_so_far = w.survey_undo.count()
    assert edits_so_far == 6
    assert "Rows" not in tab.size_label.text() and "fingerprint rows" in tab.size_label.text()
    # save the survey YAML and reload it
    path = tmp_path / "studio.radiomap.yaml"
    assert tab.save_survey(path)
    assert studio.load_survey(path) == tab.survey
    # background generation of the small survey; QA, exports and data card shown
    tab.generate()
    assert tab.running and not tab.generate_button.isEnabled()
    qtbot.waitUntil(lambda: not tab.running, timeout=180_000)
    assert tab.bundle is not None and tab.status.text().startswith("✓ SYNTHETIC")
    assert tab.exports.count() > 0 and "evidence_label: E0" in tab.card.toPlainText()
    assert tab.qa_map.maps is not None
    for i in range(tab.qa_map.layer.count()):
        tab.qa_map.layer.setCurrentIndex(i)  # every QA layer draws
    # undo everything, redo one; the run project never changed
    for _ in range(edits_so_far):
        w.undo_group.undo()
    assert tab.survey == original and ble.value() == 4
    w.undo_group.redo()
    assert studio.effective_placement(tab.survey, buildings[0]).ble_count == 2
    assert w.project_undo.count() == 0
    # copying from the run project is itself undoable
    tab.copy_from_project()
    assert studio.matches_project(tab.survey, w.project_tab.project)
    w.undo_group.undo()
    assert not studio.matches_project(tab.survey, w.project_tab.project)
    # opening the saved file is an undoable replacement as well
    assert tab.open_survey(path) and tab.survey == studio.load_survey(path)
    assert not tab.open_survey(tmp_path / "missing.yaml") and tab.status.text().startswith("✗")
    _open(w, "World")
    assert w.undo_group.activeStack() is w.project_undo


def test_studio_follows_project_changes_only_through_the_copy(window) -> None:  # type: ignore[no-untyped-def]
    from thesisim.batch import project_edits as edits

    w = window
    _open(w, "Radio Map Studio")
    tab = w.radiomap_tab
    before = tab.survey
    changed = edits.set_choice(w.project_tab.project, ("run_seed",), 777)
    w.apply_project_edit("Run seed = 777", changed)
    assert tab.survey == before  # the survey is separate (ADR-064)
    assert tab.sync_label.text().startswith("⚠")
    tab.copy_from_project()
    assert tab.survey.run_seed == 777 and tab.sync_label.text().startswith("✓")
    assert not tab.show_bundle(Path(w.data_root)) and tab.status.text().startswith("✗")
