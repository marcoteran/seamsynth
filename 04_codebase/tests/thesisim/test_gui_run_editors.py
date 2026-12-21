"""M9 block 4a: the Models and Estimators tabs offscreen (pytest-qt; ADR-065).

The tabs edit their own run documents through ``thesisim.batch.run_edits``; every accepted
change goes onto the tab's own undo stack. Settings go to a temporary INI directory.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402

from thesisim.batch import run_edits as runs  # noqa: E402
from thesisim.estimation.runner import default_estimation_project  # noqa: E402

pytest.importorskip("pytestqt")

ORACLE = "pdr_ekf/oracle_labels [ORACLE]"


@pytest.fixture
def window(qtbot, tmp_path: Path):  # type: ignore[no-untyped-def]
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "ini"))
    from thesisim.gui.main_window import MainWindow

    w = MainWindow(tmp_path / "data", onboarding=False)
    qtbot.addWidget(w)
    w.project_tab.confirm_discard = lambda: True  # type: ignore[method-assign]
    return w


def _toggle(qtbot, tab, name: str, on: bool) -> None:  # type: ignore[no-untyped-def]
    """Tick or untick a catalog box and let the deferred edit run (one event-loop turn)."""
    _item(tab, name).setCheckState(0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
    qtbot.wait(50)


def _open(window, name: str) -> None:  # type: ignore[no-untyped-def]
    from thesisim.gui.main_window import TABS

    window.nav.setCurrentRow([t for t, _ in TABS].index(name))


def _item(tab, name: str):  # type: ignore[no-untyped-def]
    for i in range(tab.tree.topLevelItemCount()):
        group = tab.tree.topLevelItem(i)
        for j in range(group.childCount()):
            child = group.child(j)
            if child.data(0, Qt.ItemDataRole.UserRole) == name:
                return child
    raise AssertionError(name)


def test_models_tab_edits_undo_preview_and_save(window, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from thesisim.gui.main_window import TABS

    w = window
    assert dict(TABS)["Models"] is None and dict(TABS)["Estimators"] is None
    _open(w, "Models")
    tab = w.models_tab
    assert w.pages.currentWidget() is tab and w.undo_group.activeStack() is w.models_undo
    default = tab.document
    assert default == runs.model_document_from_default()
    assert tab.list.count() == 4 and "DUMMY" in tab.list.item(0).text()
    # leakage guard lists every dummy as an oracle-channel model
    assert tab.leakage.rowCount() == 4
    assert all(tab.leakage.item(r, 1).text() == "WARNING" for r in range(4))
    # a target edit is a document edit with an undo entry and a live validation table
    tab.list.setCurrentRow(1)
    assert tab.dummy_box.isVisibleTo(tab) and not tab.encoding_box.isVisibleTo(tab)
    tab.target_boxes["rmse"].setValue(7.5)
    edited = runs.dummy_config(tab.document, "dummy_wifi")
    assert edited.target is not None and edited.target.rmse is not None
    assert edited.target.rmse.value == 7.5
    assert w.models_undo.count() == 1 and w.project_undo.count() == 0
    rows = [tab.validation.item(r, 0).text() for r in range(tab.validation.rowCount())]
    assert "rmse" in rows
    # an invalid family edit is refused inline and leaves the document unchanged
    tab.family.setCurrentText("student_t")
    tab.dof.setValue(2.5)
    assert runs.dummy_config(tab.document, "dummy_wifi").distribution.family == "student_t"
    # add, remove, undo, redo
    tab.dummy_type.setCurrentText("dummy_ble")
    tab.request("Add dummy_ble", lambda d: runs.add_dummy(d, "dummy_ble"))
    assert "dummy_ble_2" in runs.model_names(tab.document)
    w.undo_group.undo()
    assert "dummy_ble_2" not in runs.model_names(tab.document)
    w.undo_group.redo()
    assert "dummy_ble_2" in runs.model_names(tab.document)
    # save, reset (undoable), open
    path = tmp_path / "run.models.yaml"
    assert tab.save_document(path)
    assert not tab.save_document(path)  # never overwritten silently
    assert tab.status.text().startswith("✗")
    tab.reset()
    assert tab.document == default
    assert tab.open_document(path)
    assert runs.load_models(path) == tab.document


def test_models_tab_encoding_preview_follows_edits(window) -> None:  # type: ignore[no-untyped-def]
    import json

    from thesisim.models.dummy import default_dummies, preset_block
    from thesisim.models.matchers import KnnConfig
    from thesisim.models.preprocessing import RssEncoding
    from thesisim.models.runner import DummySpec, KnnSpec, ModelRunProject

    w = window
    _open(w, "Models")
    tab = w.models_tab
    encoding = RssEncoding.model_validate_json(json.dumps(preset_block("exp_ml_07_encoding")))
    doc = ModelRunProject(
        models=(
            DummySpec(config=default_dummies()[0]),
            KnnSpec(
                radio_map="missing_bundle",
                config=KnnConfig(technologies=("ble", "wifi"), encoding=encoding),
            ),
        )
    )
    tab.replace("Test document", doc)
    tab.list.setCurrentRow(1)
    assert tab.encoding_box.isVisibleTo(tab) and not tab.dummy_box.isVisibleTo(tab)
    xs, _ = tab.preview_curve.getData()
    assert xs is not None and xs.min() >= -104.0
    tab.encoding_numbers["sensitivity_floor_dbm"].setValue(-95.0)
    assert runs.encoding_of(tab.document, "knn_matcher").sensitivity_floor_dbm == -95.0
    xs, _ = tab.preview_curve.getData()
    assert xs.min() >= -95.0 and tab.preview_floor.value() == -95.0
    # the unreadable map is a leakage-guard error row, shown in red
    severities = {
        tab.leakage.item(r, 0).text(): tab.leakage.item(r, 1).text()
        for r in range(tab.leakage.rowCount())
    }
    assert severities["knn_matcher"] == "ERROR"


def test_estimators_tab_enable_policy_noise_presets_and_layers(
    window, qtbot, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    w = window
    _open(w, "Estimators")
    tab = w.estimators_tab
    assert w.undo_group.activeStack() is w.estimation_undo
    assert tab.document == default_estimation_project()
    assert tab.check.text().startswith("✓")
    oracle = _item(tab, ORACLE)
    assert oracle.foreground(0).color().name() == "#b00020"
    reference = _item(tab, "reference_pdr_ekf")
    assert not reference.flags() & Qt.ItemFlag.ItemIsEnabled  # pinned
    # disable by the check box: one undoable estimation edit
    _toggle(qtbot, tab, "pdr_ukf", False)
    assert "pdr_ukf" not in runs.enabled_names(tab.document)
    assert w.estimation_undo.count() == 1 and w.models_undo.count() == 0
    # a detector read by a policy cannot be disabled: refused inline, box restored
    _toggle(qtbot, tab, "extended", False)
    assert "extended" in runs.enabled_names(tab.document)
    assert tab.status.text().startswith("✗") and "read by" in tab.status.text()
    assert _item(tab, "extended").checkState(0) == Qt.CheckState.Checked
    # policy selector
    tab.tree.setCurrentItem(_item(tab, "pdr_ekf"))
    assert tab.policy.isEnabled() and "oracle_labels" not in [
        tab.policy.itemText(i) for i in range(tab.policy.count())
    ]
    tab.policy.setCurrentText("detector_switching")
    tab._policy()
    assert tab.document.filters[0].policy.kind == "detector_switching"
    tab.tree.setCurrentItem(_item(tab, ORACLE))
    assert not tab.policy.isEnabled() and tab.policy.currentText() == "oracle_labels"
    # noise form edits a declared parameter with a provenance record
    tab.tree.setCurrentItem(_item(tab, "pdr_ekf"))
    path, box = next(iter(tab.noise_boxes.items()))
    box.setValue(box.value() * 2)
    qtbot.wait(50)
    assert (
        "Edited in the thesisim GUI"
        in runs.entry_config(tab.document, "pdr_ekf")["noise"][path[-1]]["provenance"]["note"]
    )
    # preset and layer switch, both undoable
    before = w.estimation_undo.count()
    tab.preset.setCurrentText("Minimal: reference, PDR-EKF, complementary")
    tab.replace("preset", runs.ESTIMATION_PRESETS[tab.preset.currentText()]())
    assert [f.name for f in tab.document.filters] == ["pdr_ekf", "complementary"]
    tab.layer_boxes["gnss_layer"].setChecked(False)
    assert not tab.document.layers.gnss_layer
    assert w.estimation_undo.count() == before + 2
    # a disabled estimator stays in the catalog and comes back with its own configuration
    _toggle(qtbot, tab, "pdr_ukf", True)
    assert "pdr_ukf" in runs.enabled_names(tab.document)
    # save and open round trip
    path = tmp_path / "run.estimation.yaml"
    assert tab.save_document(path)
    assert runs.load_estimation(path) == tab.document


def test_models_edits_feed_the_estimators_source_check(window) -> None:  # type: ignore[no-untyped-def]
    w = window
    _open(w, "Models")
    models = w.models_tab
    models.request("Remove", lambda d: runs.remove_model(d, "dummy_ble_wifi"))
    _open(w, "Estimators")
    tab = w.estimators_tab
    assert tab.check.text().startswith("⚠") and "dummy_ble_wifi" in tab.check.text()
    _open(w, "Models")
    w.undo_group.undo()
    _open(w, "Estimators")
    assert tab.check.text().startswith("✓")


def test_run_uses_the_edited_documents_and_roster_drives_layers(
    window, qtbot, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    import json

    from thesisim.batch.single_run import with_duration

    w = window
    _open(w, "Models")
    w.models_tab.request("Remove", lambda d: runs.remove_model(d, "dummy_magnetic"))
    _open(w, "Estimators")
    tab = w.estimators_tab
    tab.replace("preset", runs.ESTIMATION_PRESETS["Minimal: reference, PDR-EKF, complementary"]())
    project = with_duration(w.project_tab.project, 8.0)
    w.run_project(project, tmp_path / "run")
    qtbot.waitUntil(lambda: w.bundles is not None, timeout=300_000)
    from thesisim.gui.workers import GuiThreadGc

    qtbot.waitUntil(lambda: GuiThreadGc.instance().active == 0, timeout=10_000)
    summary = json.loads((w.bundles.models / "summary.json").read_text(encoding="utf-8"))
    assert "dummy_magnetic" not in summary["models"]
    assert "complementary" in w.layers.styles and "pdr_ukf" not in w.layers.styles
    # live disable hides the layer at once; undo shows it again
    _open(w, "Estimators")
    _toggle(qtbot, tab, "complementary", False)
    assert not w.layers.styles["complementary"].visible
    w.undo_group.undo()
    assert w.layers.styles["complementary"].visible
    # M9 block 4b: an estimator the run did not compute is caught up in the background,
    # from t = 0 over the run's own bundles, then follows the playback live (REQ-GUI-018)
    w._seek(w.scene.start + 0.5 * (w.scene.end - w.scene.start))
    _toggle(qtbot, tab, "pdr_ukf", True)
    assert "pdr_ukf" in w.sync_layers_with_roster()
    assert "pdr_ukf" in w._catch
    qtbot.waitUntil(lambda: w._catch["pdr_ukf"].done, timeout=120_000)
    qtbot.waitUntil(lambda: GuiThreadGc.instance().active == 0, timeout=10_000)
    message = w.statusBar().currentMessage()
    assert "Catch-up (E0, not scored)" in message and "following live" in message
    assert "pdr_ukf" in w.scene.tracks and "pdr_ukf" not in w._run_layers
    assert w.layers.styles["pdr_ukf"].visible and "pdr_ukf" in w.canvas._layers
    assert "not scored" in w.layers._items["pdr_ukf"].toolTip(0)
    assert "pdr_ukf" not in w.scene.errors  # drawn, never scored here
    # the drawn layer is the headless catch-up over the same bundles
    import numpy as np

    from thesisim.estimation.catch_up import CatchUp
    from thesisim.render.scene import track_from_rows

    b = w.bundles
    rows = CatchUp(
        b.estimation, b.sensors, b.models, "filters", runs.entry_config(tab.document, "pdr_ukf")
    ).run()
    np.testing.assert_array_equal(
        w.scene.tracks["pdr_ukf"].xy, track_from_rows("pdr_ukf", rows["pdr_ukf"]).xy
    )
    # drawn up to the playhead; the published bundle is untouched
    w._seek(w.scene.end)
    assert not w.canvas._layers["pdr_ukf"].hidden
    import pyarrow.parquet as pq

    published = pq.read_table(b.estimation / "estimator_outputs.parquet", columns=["estimator"])
    assert "pdr_ukf" not in set(published.column("estimator").to_pylist())
    # untick hides, tick shows again without recomputing; a stale generation is ignored
    job = w._catch["pdr_ukf"]
    _toggle(qtbot, tab, "pdr_ukf", False)
    assert not w.layers.styles["pdr_ukf"].visible
    _toggle(qtbot, tab, "pdr_ukf", True)
    assert w.layers.styles["pdr_ukf"].visible and w._catch["pdr_ukf"] is job
    w._catch_up_progress(w._catch_generation - 1, "pdr_ukf", {}, 0.0)
    assert w._catch["pdr_ukf"].rows is job.rows
    # while behind the playhead the status says how far the catch-up has come
    job.done, job.time_s = False, 1.0
    w._catch_up_status()
    assert "catching up, t = 1.0 s of playhead" in w.statusBar().currentMessage()
    job.done = True
    # a detector-driven policy whose detector the loaded run did not compute is refused
    _toggle(qtbot, tab, "pdr_ekf/detector_switching", True)
    qtbot.waitUntil(
        lambda: w._catch["pdr_ekf/detector_switching"].error is not None, timeout=60_000
    )
    qtbot.waitUntil(lambda: GuiThreadGc.instance().active == 0, timeout=10_000)
    assert "refused" in w.statusBar().currentMessage()
    assert "pdr_ekf/detector_switching" not in w.scene.tracks
    # loading a run again drops the catch-ups of the previous one
    w.open_run(b.root)
    assert not w._catch and "pdr_ukf" not in w.scene.tracks
    assert "pdr_ukf" not in w.layers.styles
