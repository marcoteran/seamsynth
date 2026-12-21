"""M10 GUI Batch tab offscreen (pytest-qt): plan, run, cancel, resume, force, aggregate.

The batch runs through the real ``run_batch`` with ``workers=1`` (the executor's in-process
path, here inside the tab's worker thread) and the picklable fake runners of ``batch_fakes``
(a real run takes about 30 s); the spawn pool itself is covered by ``test_batch_executor``.
Base documents are loaded once per module. Everything is synthetic E0.
"""

from __future__ import annotations

import functools
import os
import threading
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from batch_fakes import good_runner  # noqa: E402

from thesisim.batch.executor import INDEX, RunPayload  # noqa: E402
from thesisim.batch.sweep import RunDocuments, SweepDefinition, load_base  # noqa: E402

pytest.importorskip("pytestqt")

TIMEOUT_MS = 60_000


@functools.cache
def _base() -> RunDocuments:
    """Default base documents, loaded once (composing the default world takes seconds)."""
    return load_base(SweepDefinition(name="base"))


GATE = threading.Event()
STARTED = threading.Event()


def gated_runner(payload: RunPayload, directory: Path) -> None:
    """Block the first run until the test releases ``GATE`` (in-process only)."""
    STARTED.set()
    GATE.wait(30)
    good_runner(payload, directory)


@pytest.fixture
def tab(qtbot, tmp_path: Path):  # type: ignore[no-untyped-def]
    from thesisim.gui.batch_tab import BatchTab

    widget = BatchTab(tmp_path / "data" / "batch")
    qtbot.addWidget(widget)
    widget.load_base = lambda sweep: _base()
    widget.runner = good_runner
    widget.workers.setValue(1)
    opened: list[str] = []
    widget.open_url = lambda url: opened.append(url.toLocalFile()) or True
    widget.opened = opened  # type: ignore[attr-defined]
    yield widget
    widget.shutdown()


def _load_example(qtbot, tab, n_runs: int = 1) -> None:  # type: ignore[no-untyped-def]
    from thesisim.gui.batch_tab import example_sweep

    tab.n_runs.setValue(n_runs)
    assert tab.load_sweep_file(example_sweep())
    qtbot.waitUntil(lambda: tab.plan is not None and not tab.busy, timeout=TIMEOUT_MS)


def _run(qtbot, tab) -> None:  # type: ignore[no-untyped-def]
    tab.result = None
    tab.start()
    assert tab.running
    qtbot.waitUntil(lambda: tab.result is not None and not tab.busy, timeout=TIMEOUT_MS)


def _statuses(tab) -> list[str]:  # type: ignore[no-untyped-def]
    return [tab.table.item(r, 4).text() for r in range(tab.table.rowCount())]


def test_headless_helpers() -> None:
    from thesisim.gui.batch_tab import default_workers, format_duration, run_row

    assert format_duration(None) == "—" and format_duration(42.4) == "42 s"
    assert format_duration(185) == "3 min 05 s" and format_duration(7620) == "2 h 07 min"
    assert 1 <= default_workers() <= 8
    row = run_row(
        dict(run_id="dp001_r0002", design_point=1, replicate=2, seed=7, status="done", wall_s=1.26)
    )
    assert row == ("dp001_r0002", "1", "2", "7", "done", "1.3", "")


def test_batch_tab_mounts_at_the_batch_position(qtbot, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "ini"))
    from thesisim.gui.batch_tab import SCOPE_TEXT, BatchTab
    from thesisim.gui.main_window import TABS, MainWindow

    w = MainWindow(tmp_path / "data", onboarding=False)
    qtbot.addWidget(w)
    w.project_tab.confirm_discard = lambda: True  # type: ignore[method-assign]
    names = [t for t, _ in TABS]
    assert names.index("Batch") == names.index("Run & Playback") + 1
    assert dict(TABS)["Batch"] is None
    w.nav.setCurrentRow(names.index("Batch"))
    assert isinstance(w.batch_tab, BatchTab) and w.pages.currentWidget() is w.batch_tab
    assert w.batch_tab.output_root == tmp_path / "data" / "batch"
    assert "superior" in SCOPE_TEXT and "SYNTHETIC" in w.batch_tab.scope_label.text()


def test_example_sweep_shows_the_plan(qtbot, tab) -> None:  # type: ignore[no-untyped-def]
    _load_example(qtbot, tab, n_runs=2)
    assert tab.points.rowCount() == 3 and tab.points.columnCount() == 3
    assert [tab.points.horizontalHeaderItem(c).text() for c in range(3)] == [
        "Point",
        "canyon_sigma",
        "ble",
    ]
    assert (tab.points.item(1, 1).text(), tab.points.item(1, 2).text()) == ("2.0", "4")
    text = tab.plan_label.text()
    assert "one_at_a_time" in text and "3 design point(s)" in text and "6 runs" in text
    assert "common random numbers" in text and str(tab.plan.master_seed) in text
    tab.n_runs.setValue(4)
    assert "12 runs" in tab.plan_label.text()
    assert tab.sweep_status.text().startswith("✓ Valid sweep sweep_example")
    assert tab.output_dir == tab.output_root / "sweep_example"
    assert tab.start_button.isEnabled() and tab.start_button.text() == "Start"
    assert not tab.cancel_button.isEnabled() and not tab.aggregate_button.isEnabled()


def test_invalid_sweeps_are_reported_inline(qtbot, tab, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    bad = tmp_path / "bad.yaml"
    bad.write_text("schema_version: 1\nname: bad\ndesign:\n  kind: latin_hypercube\n", "utf-8")
    assert not tab.load_sweep_file(bad)
    assert tab.sweep_status.text().startswith("✗ Invalid sweep") and "n_points" in (
        tab.sweep_status.text()
    )
    assert tab.plan is None and not tab.start_button.isEnabled()
    assert not tab.load_sweep_file(tmp_path / "missing.yaml")
    assert "✗" in tab.sweep_status.text()
    # Schema-valid, but a level the target document rejects: found by prepare in the worker.
    level = tmp_path / "level.yaml"
    level.write_text(
        "schema_version: 1\nname: level\nfactors:\n"
        "  - name: ble\n    alias: ble_beacons\n    levels: [many]\n",
        "utf-8",
    )
    assert tab.load_sweep_file(level)
    qtbot.waitUntil(lambda: not tab.busy, timeout=TIMEOUT_MS)
    assert tab.plan is None and "✗ Invalid sweep" in tab.sweep_status.text()
    assert "ble=many" in tab.sweep_status.text()
    assert not tab.start_button.isEnabled()


def test_start_runs_to_done_then_resume_skips(qtbot, tab) -> None:  # type: ignore[no-untyped-def]
    _load_example(qtbot, tab, n_runs=1)
    _run(qtbot, tab)
    result = tab.result
    assert (result.total, result.done, result.failed, result.executed) == (3, 3, 0, 3)
    assert tab.progress.value() == 3 and tab.progress.maximum() == 3
    assert _statuses(tab) == ["done"] * 3
    assert tab.table.item(0, 0).text() == "dp000_r0000" and tab.table.item(0, 5).text() != ""
    assert tab.status_of("dp002_r0000") == "done"
    assert "3 / 3 done" in tab.counts_label.text()
    assert "SYNTHETIC batch (E0) finished" in tab.state_label.text()
    assert (tab.output_dir / INDEX).is_file()
    assert tab.start_button.text() == "Resume" and tab.aggregate_button.isEnabled()
    # Resume: the same folder again skips every completed run.
    _run(qtbot, tab)
    assert (tab.result.skipped, tab.result.executed, tab.result.done) == (3, 0, 3)
    assert "3 already done" in tab.counts_label.text()
    assert "3 already done" in tab.state_label.text()


def test_cancel_leaves_pending_runs_and_resume_finishes(qtbot, tab) -> None:  # type: ignore[no-untyped-def]
    GATE.clear()
    STARTED.clear()
    _load_example(qtbot, tab, n_runs=1)
    tab.runner = gated_runner
    tab.start()
    qtbot.waitUntil(STARTED.is_set, timeout=TIMEOUT_MS)
    tab.cancel()
    assert "Cancelling" in tab.state_label.text() and not tab.cancel_button.isEnabled()
    GATE.set()
    qtbot.waitUntil(lambda: tab.result is not None and not tab.busy, timeout=TIMEOUT_MS)
    result = tab.result
    assert result.cancelled and (result.done, result.pending, result.executed) == (1, 2, 1)
    assert sorted(_statuses(tab)) == ["done", "pending", "pending"]
    assert tab.state_label.text().startswith("Cancelled") and "resume" in tab.state_label.text()
    assert tab.start_button.text() == "Resume"
    tab.runner = good_runner
    _run(qtbot, tab)
    assert (tab.result.skipped, tab.result.executed, tab.result.done) == (1, 2, 3)
    assert not tab.result.cancelled and _statuses(tab) == ["done"] * 3
    assert "1 already done" in tab.counts_label.text()


def test_force_needs_the_in_tab_confirmation(qtbot, tab) -> None:  # type: ignore[no-untyped-def]
    _load_example(qtbot, tab, n_runs=1)
    _run(qtbot, tab)
    tab.force.setChecked(True)
    tab.start()
    assert tab.confirm.isVisibleTo(tab) and not tab.running
    assert "3 completed run(s)" in tab.confirm_label.text()
    tab.dismiss_force()
    assert not tab.confirm.isVisibleTo(tab) and not tab.force.isChecked() and not tab.running
    tab.force.setChecked(True)
    tab.start()
    tab.result = None
    tab.confirm_force()
    assert tab.running and not tab.confirm.isVisibleTo(tab)
    qtbot.waitUntil(lambda: tab.result is not None and not tab.busy, timeout=TIMEOUT_MS)
    assert (tab.result.skipped, tab.result.executed, tab.result.done) == (0, 3, 3)


def test_aggregate_then_open_report_and_folder(qtbot, tab) -> None:  # type: ignore[no-untyped-def]
    _load_example(qtbot, tab, n_runs=2)
    _run(qtbot, tab)
    assert tab.report_path is None and not tab.report_button.isEnabled()
    tab.resamples.setValue(200)
    tab.aggregate()
    qtbot.waitUntil(lambda: not tab.busy, timeout=TIMEOUT_MS)
    assert tab.aggregate_label.text().startswith("✓ SYNTHETIC aggregate (E0)")
    report = tab.report_path
    assert report is not None and report.is_file() and report.name == "report.html"
    assert "SYNTHETIC" in report.read_text("utf-8").upper()
    assert tab.report_button.isEnabled()
    tab.open_report()
    tab.open_folder()
    assert [Path(p) for p in tab.opened] == [report, tab.output_dir]


def test_open_existing_batch_folder_and_resume(qtbot, tab, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from thesisim.gui.batch_tab import BatchTab

    _load_example(qtbot, tab, n_runs=1)
    _run(qtbot, tab)
    folder = tab.output_dir
    other = BatchTab(tmp_path / "elsewhere")
    qtbot.addWidget(other)
    other.load_base = lambda sweep: _base()
    other.runner = good_runner
    other.workers.setValue(1)
    assert not other.open_batch(tmp_path)  # not a batch
    assert other.state_label.text().startswith("✗ Not a batch folder")
    assert other.open_batch(folder)
    assert _statuses(other) == ["done"] * 3 and "3 / 3 done" in other.counts_label.text()
    assert "Complete." in other.state_label.text()
    qtbot.waitUntil(lambda: other.plan is not None and not other.busy, timeout=TIMEOUT_MS)
    assert other.plan.sweep_hash == tab.plan.sweep_hash  # the frozen sweep is the same batch
    assert other.output_dir == folder and other.n_runs.value() == 1
    assert other.start_button.text() == "Resume" and other.aggregate_button.isEnabled()
    _run(qtbot, other)
    assert (other.result.skipped, other.result.executed) == (3, 0)
    other.shutdown()
