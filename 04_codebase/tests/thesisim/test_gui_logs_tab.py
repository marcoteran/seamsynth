"""M12: the Logs & Provenance tab (REQ-GUI-011/022), headless helpers and pytest-qt.

Two short real runs (5 s and 6 s of the default route) are built once per module; a batch
run context is assembled from one of them (``runs/<run_id>/`` + ``run.json`` +
``batch_index.json``). Settings go to a temporary INI directory.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

from thesisim.batch.single_run import RunBundles, run_single, with_duration  # noqa: E402
from thesisim.gui.logs_tab import (  # noqa: E402
    config_diff,
    data_cards,
    manifests,
    resolve_run,
    seeds,
    unverified_parameters,
    warnings_list,
)
from thesisim.io.runlog import RUN_LOG, read_run_log  # noqa: E402
from thesisim.sensors.suite import default_sensor_suite  # noqa: E402

pytestmark = pytest.mark.slow

pytest.importorskip("pytestqt")


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> tuple[RunBundles, RunBundles]:
    root = tmp_path_factory.mktemp("logs_runs")
    first = run_single(with_duration(default_sensor_suite(), 5.0), root / "a")
    second = run_single(with_duration(default_sensor_suite(), 6.0), root / "b", log=False)
    return first, second


def test_headless_views_read_what_the_run_published(
    runs: tuple[RunBundles, RunBundles], tmp_path: Path
) -> None:
    first, second = runs
    source = resolve_run(first.root)
    assert set(source.bundles) == {"sensors", "models", "estimation", "evaluation"}
    assert source.run_log == first.root / RUN_LOG and source.batch_run is None
    assert [label.split(":")[0] for label, _, _ in manifests(source)] == [
        "sensors",
        "models",
        "estimation",
        "evaluation",
    ]
    cards = [label for label, _ in data_cards(source)]
    assert sum(label.endswith("data card: " + first.sensors.name) for label in cards) == 1
    assert {"model card: dummy_ble", "model card: dummy_wifi"} <= set(cards)
    log = read_run_log(first.root / RUN_LOG)
    rows = seeds(source, log)
    names = {(s, n) for s, n, _, _ in rows}
    assert ("sensors manifest", "run_seed") in names
    assert ("sensors project", "batch_master_seed") in names
    project = default_sensor_suite()
    values = {(s, n): v for s, n, v, _ in rows}
    assert values["sensors manifest", "run_seed"] == str(project.run_seed)
    assert values["sensors project", "survey_seed"] == str(project.survey_seed)
    kinds = {w.kind for w in warnings_list(source, log)}
    assert {"oracle", "dummy", "leakage", "unverified", "run log", "scope"} <= kinds
    unverified = next(w for w in warnings_list(source, log) if w.kind == "unverified")
    assert unverified.details and "declared_assumption" in unverified.details[0]
    # the diff names the changed acquisition prefix; identical stages say so
    other = resolve_run(second.root)
    text = config_diff(source, other, "sensors")
    assert text.startswith("--- A/sensors/") and "-  value: 5.0" in text and "+  value: 6.0" in text
    assert config_diff(source, source, "models").startswith("No difference")
    # a run without a log still resolves; a folder with nothing is refused
    assert other.run_log is None
    with pytest.raises(FileNotFoundError):
        resolve_run(tmp_path)
    assert (
        unverified_parameters(
            {
                "a": {
                    "value": 1.0,
                    "unit": "m",
                    "provenance": {"kind": "literature", "verified": True},
                }
            }
        )
        == []
    )


def _batch_copy(run: RunBundles, tmp_path: Path) -> Path:
    batch = tmp_path / "batch"
    target = batch / "runs" / "dp000_r0001"
    shutil.copytree(run.root, target)
    (target / "run.json").write_text(
        json.dumps({"run_id": "dp000_r0001", "replicate": 1, "seed": 123456789}), "utf-8"
    )
    (batch / "batch_index.json").write_text(
        json.dumps({"batch_master_seed": 20260919, "seed_rule": "common random numbers"}),
        "utf-8",
    )
    return target


def test_batch_run_seeds_carry_the_master_seed_and_derivation(
    runs: tuple[RunBundles, RunBundles], tmp_path: Path
) -> None:
    source = resolve_run(_batch_copy(runs[0], tmp_path))
    assert source.batch_run is not None and source.batch_index is not None
    rows = {(s, n): (v, note) for s, n, v, note in seeds(source)}
    assert rows["batch index", "batch_master_seed"][0] == "20260919"
    value, note = rows["batch run", "run seed of replicate 1"]
    assert value == "123456789" and "batch/replicate/1" in note
    assert [label for label, _, _ in manifests(source)][-2:] == [
        "batch run: run.json",
        "batch: batch_index.json",
    ]


@pytest.fixture
def window(qtbot, runs: tuple[RunBundles, RunBundles], tmp_path: Path):  # type: ignore[no-untyped-def]
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "ini"))
    from thesisim.gui.app import create_window

    w = create_window(tmp_path / "gui", runs[0].root, onboarding=False)
    qtbot.addWidget(w)
    yield w
    w.project_tab.dirty = False


def test_logs_tab_shows_log_manifests_cards_seeds_diff_and_warnings(  # type: ignore[no-untyped-def]
    window, runs: tuple[RunBundles, RunBundles]
) -> None:
    from thesisim.gui.main_window import TABS

    w = window
    first, second = runs
    assert dict(TABS)["Logs & Provenance"] is None
    tab = w.logs_tab
    w.nav.setCurrentRow([t for t, _ in TABS].index("Logs & Provenance"))
    assert w.pages.currentWidget() is tab
    # opening the tab loads the run shown in Run & Playback
    assert tab.source is not None and tab.source.root == first.root
    assert tab.status.text().startswith("✓") and "Synthetic E0" in tab.status.text()
    total = tab.log_table.rowCount()
    assert total == len(read_run_log(first.root / RUN_LOG).records) > 10
    tab.level.setCurrentIndex([tab.level.itemData(i) for i in range(4)].index("WARNING"))
    shown = tab.log_table.rowCount()
    assert 0 < shown < total
    assert {tab.log_table.item(r, 1).text() for r in range(shown)} <= {"WARNING", "ERROR"}
    assert "never hashed" in tab.log_note.text()
    assert tab.session.count() == 2  # "All sessions" and the one run_single call
    assert tab.manifest_tree.topLevelItemCount() == 4
    sensors = tab.manifest_tree.topLevelItem(0)
    keys = {sensors.child(i).text(0) for i in range(sensors.childCount())}
    assert {"seed", "survey_seed", "artifact_hashes", "evidence_label"} <= keys
    assert tab.card_list.topLevelItemCount() >= 8  # 4 data cards + 4 dummy model cards
    assert "evidence_label: E0" in tab.card_text.toPlainText()
    assert tab.seed_table.rowCount() >= 9
    kinds = {
        tab.warning_tree.topLevelItem(i).text(0)
        for i in range(tab.warning_tree.topLevelItemCount())
    }
    assert {"oracle", "dummy", "leakage", "unverified", "run log"} <= kinds
    # config diff against the second run; the missing-B case says what to do
    assert "No second run" in tab.show_diff()
    tab.other_edit.setText(str(second.root))
    tab.diff_stage.setCurrentText("sensors")
    assert "+  value: 6.0" in tab.show_diff()
    # a run without run_log.jsonl: the log view explains why and what remains complete
    tab.path_edit.setText(str(second.root))
    tab.load_from_edit()
    assert tab.log_table.rowCount() == 0 and "has no run_log.jsonl" in tab.log_note.text()
    assert "no run_log.jsonl" in tab.status.text()
    # a wrong folder is reported inline with the next step, never raised
    tab.path_edit.setText(str(first.root / "sensors"))
    assert not tab.load(first.root / "sensors")
    assert tab.status.text().startswith("✗ Cannot read") and "Choose a run_single" in (
        tab.status.text()
    )
    tab.path_edit.setText("")
    tab.load_from_edit()
    assert tab.status.text().startswith("✗ No run folder given")
