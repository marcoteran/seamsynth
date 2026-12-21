"""M11 GUI Results & Figures tab offscreen (pytest-qt): tables, figures, preview, export.

Inputs are the session fixtures of ``figure_fixtures`` (one real 20 s run, two fake M10
batches). Figures are generated through the real registry (figure 2) and, for skip, cancel
and LaTeX-export paths, through test-only specs inserted into the registry for one test.
Everything is synthetic E0.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from figure_fixtures import figure_batches, figure_run  # noqa: E402

pytestmark = pytest.mark.slow

pytest.importorskip("pytestqt")

__all__ = ["figure_batches", "figure_run"]  # fixtures imported for pytest

TIMEOUT_MS = 120_000
GATE = threading.Event()
STARTED = threading.Event()


@pytest.fixture
def tab(qtbot, tmp_path: Path):  # type: ignore[no-untyped-def]
    from thesisim.gui.results_tab import ResultsTab

    widget = ResultsTab(tmp_path / "data")
    qtbot.addWidget(widget)
    chosen: list[Path] = []

    def choose(title: str, start: Path) -> Path | None:
        del title, start
        return chosen.pop(0) if chosen else None

    widget.choose_folder = choose
    widget.chosen = chosen  # type: ignore[attr-defined]
    yield widget
    widget.shutdown()


def _load(qtbot, tab, folder: Path) -> None:  # type: ignore[no-untyped-def]
    tab.results = None
    assert tab.load(folder)
    qtbot.waitUntil(lambda: tab.results is not None and not tab.busy, timeout=TIMEOUT_MS)


def _generate(qtbot, tab, keys: list[Any]) -> None:  # type: ignore[no-untyped-def]
    tab.set_checked(keys)
    tab.result = None
    assert tab.generate_selected()
    qtbot.waitUntil(lambda: tab.result is not None and not tab.busy, timeout=TIMEOUT_MS)


def _column(tab, name: str) -> list[Any]:  # type: ignore[no-untyped-def]
    return [row[name] for row in tab.visible_rows()]


def _spec(spec_id: str, number: int, builder: Any, requires: tuple[str, ...] = ()) -> Any:
    from thesisim.figures.registry import FigureSpec

    return FigureSpec(
        id=spec_id,
        number=number,
        title=f"Test figure {number}",
        applies_to="both",
        builder=builder,
        requires=frozenset(requires),
        description="test only",
    )


def _not_applicable(ctx: Any, spec: Any) -> list[Any]:
    from thesisim.figures.registry import FigureNotApplicable

    raise FigureNotApplicable("not applicable: test builder declines")


def _gated(ctx: Any, spec: Any) -> list[Any]:
    from thesisim.figures.registry import FigureNotApplicable

    STARTED.set()
    GATE.wait(30)
    raise FigureNotApplicable("not applicable: gated test builder")


def _table(ctx: Any, spec: Any) -> list[Any]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from thesisim.figures.captions import build_caption, n_statement
    from thesisim.figures.registry import RenderedFigure

    fig = Figure(figsize=(2.0, 1.0))
    FigureCanvasAgg(fig)
    fig.text(0.5, 0.5, "table", ha="center")
    caption = build_caption(
        label=f"Figure {spec.number}",
        title=spec.title,
        content="Test summary table",
        n=n_statement(ctx.sources.n_runs),
        ci_method=None,
        oracle_shown=False,
        oracle_available=ctx.oracle_available,
        dummy_shown=False,
    )
    meta = ctx.meta(spec, ctx.sources.runs, estimators=[])
    return [RenderedFigure(spec.id, fig, [], meta, caption)]


# --------------------------------------------------------------------------- tests
def test_headless_helpers(tmp_path: Path) -> None:
    from thesisim.gui.results_tab import format_cell, latest_run_dir, parse_cell, sort_key

    assert [parse_cell(c) for c in ("", "True", "3", "2.5", "abc")] == [None, True, 3, 2.5, "abc"]
    assert (
        format_cell(None) == "—" and format_cell(True) == "yes" and format_cell(1.23456) == "1.235"
    )
    values = [3.0, None, "b", 1, float("nan"), "A"]
    assert sorted(values, key=sort_key)[:4] == [1, 3.0, "A", "b"]
    assert latest_run_dir(tmp_path / "missing") is None
    for name in ("run_a", "run_b"):
        (tmp_path / name / "evaluation").mkdir(parents=True)
    (tmp_path / "batch").mkdir()
    os.utime(tmp_path / "run_a" / "evaluation", (2_000_000_000, 2_000_000_000))
    assert latest_run_dir(tmp_path) == tmp_path / "run_a"


def test_results_tab_mounts_at_its_position(qtbot, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "ini"))
    from thesisim.figures.captions import SYNTHETIC_STATEMENT
    from thesisim.gui.main_window import TABS, MainWindow
    from thesisim.gui.results_tab import ResultsTab

    w = MainWindow(tmp_path / "data", onboarding=False)
    qtbot.addWidget(w)
    w.project_tab.confirm_discard = lambda: True  # type: ignore[method-assign]
    names = [t for t, _ in TABS]
    assert names.index("Results & Figures") == names.index("Batch") + 1
    assert dict(TABS)["Results & Figures"] is None
    w.nav.setCurrentRow(names.index("Results & Figures"))
    assert isinstance(w.results_tab, ResultsTab) and w.pages.currentWidget() is w.results_tab
    assert SYNTHETIC_STATEMENT in w.results_tab.scope_label.text()
    assert w.results_tab.default_source() is None  # nothing run yet
    assert not w.results_tab.oracle.isChecked()  # REQ-EST-056


def test_loads_a_run_with_sorting_and_filters(qtbot, tab, figure_run, tmp_path) -> None:  # type: ignore[no-untyped-def]
    import shutil

    # an isolated data root: the session basetemp also holds runs of other test modules
    run_copy = tmp_path / "data_root" / figure_run.root.name
    shutil.copytree(figure_run.root, run_copy)
    tab.data_root = run_copy.parent
    assert tab.default_source() == run_copy  # the newest scored run of the data root
    assert tab.load_latest()
    qtbot.waitUntil(lambda: tab.results is not None and not tab.busy, timeout=TIMEOUT_MS)
    assert "run_metrics.parquet" in tab.results.table_source
    assert {"estimator", "scope", "rmse_m", "p75_m"} <= set(tab.model.columns)
    total = tab.model.rowCount()
    assert total > 0 and tab.proxy.rowCount() > 0
    assert not any(_column(tab, "oracle"))  # oracle rows hidden by default
    # numeric sort, missing values last, both directions
    from PySide6.QtCore import Qt

    col = tab.model.column("rmse_m")
    tab.table.sortByColumn(col, Qt.SortOrder.AscendingOrder)
    values = [v for v in _column(tab, "rmse_m") if v is not None]
    assert values == sorted(values) and len(values) > 3
    tab.table.sortByColumn(col, Qt.SortOrder.DescendingOrder)
    values = [v for v in _column(tab, "rmse_m") if v is not None]
    assert values == sorted(values, reverse=True)
    # estimator filter
    name = tab.estimator_combo.itemText(1)
    tab.estimator_combo.setCurrentText(name)
    assert set(_column(tab, "estimator")) == {name}
    tab.estimator_combo.setCurrentIndex(0)
    # scope (segment) filter
    scope = next(
        tab.scope_combo.itemText(i)
        for i in range(1, tab.scope_combo.count())
        if tab.scope_combo.itemText(i) != "all"
    )
    tab.scope_combo.setCurrentText(scope)
    assert {str(v) for v in _column(tab, "scope")} == {scope}
    tab.scope_combo.setCurrentIndex(0)
    # free-text filter
    tab.filter_edit.setText(name)
    assert tab.proxy.rowCount() > 0 and all(name in str(r) for r in tab.visible_rows())
    tab.filter_edit.setText("no-such-estimator-xyz")
    assert tab.proxy.rowCount() == 0 and "Showing 0 of" in tab.rows_label.text()
    tab.filter_edit.setText("")
    # every registered figure is listed with its applicability
    # (another test module may already have written figure 2 into the default folder)
    assert tab.figure_status(2) == "applicable" or tab.figure_status(2).startswith("generated")
    assert tab.output_dir == run_copy.resolve() / "figures" / "paper"


def test_loads_batches_with_oracle_switch(qtbot, tab, figure_batches) -> None:  # type: ignore[no-untyped-def]
    _load(qtbot, tab, figure_batches.full)
    assert "summary_ci.csv" in tab.results.table_source
    assert {"design_point", "estimator", "metric", "scope"} <= set(tab.model.columns)
    shown = set(_column(tab, "estimator"))
    assert "gamma [ORACLE]" not in shown and "alpha" in shown
    assert "[ORACLE] row(s) hidden" in tab.rows_label.text()
    names = [tab.estimators.item(i).text() for i in range(tab.estimators.count())]
    hidden = [tab.estimators.item(i).isHidden() for i in range(tab.estimators.count())]
    assert dict(zip(names, hidden, strict=True))["gamma [ORACLE]"] is True
    assert "source:dummy_ble [DUMMY]" in names
    assert tab.figure_options().include_oracle is False and tab.selected_estimators() is None
    tab.oracle.setChecked(True)
    assert "gamma [ORACLE]" in set(_column(tab, "estimator"))
    assert tab.figure_options().include_oracle is True
    tab.oracle.setChecked(False)
    # a summary batch without aggregate: empty table with the reason
    _load(qtbot, tab, figure_batches.summary)
    assert tab.model.rowCount() == 0 and "no aggregate" in tab.rows_label.text()


def test_generates_figure_2_with_preview_and_caption(qtbot, tab, figure_run, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from thesisim.figures.captions import SYNTHETIC_STATEMENT

    _load(qtbot, tab, figure_run.root)
    assert tab.preset.currentText() == "paper"
    tab.preset.setCurrentText("screen")
    out = tmp_path / "figs"
    tab.out_edit.setText(str(out))
    _generate(qtbot, tab, [2])
    assert tab.figure_status(2) == "generated: fig02_ecdf", tab.state_label.text()
    assert (out / "fig02_ecdf.png").is_file() and (out / "figures_index.json").is_file()
    assert tab.generated_ids() == ["fig02_ecdf"]
    assert tab.select_figure("fig02_ecdf")
    assert not tab.preview.image.isNull() and tab.preview.pixmap() is not None
    assert SYNTHETIC_STATEMENT in tab.caption.toPlainText()
    assert "Evidence label E0" in tab.sidecar.toPlainText()
    assert "oracle arms excluded" in tab.sidecar.toPlainText()
    # a second generation finds the files: nothing is replaced without the in-tab confirmation
    before = (out / "fig02_ecdf.json").read_bytes()
    _generate(qtbot, tab, [2])
    assert tab.result.clashes == ["fig02_ecdf"] and tab.replace_frame.isHidden() is False
    assert tab.figure_status(2).startswith("exists")
    tab.keep_existing()
    assert tab.replace_frame.isHidden()
    _generate(qtbot, tab, [2])
    tab.result = None
    assert tab.confirm_replace()
    qtbot.waitUntil(lambda: tab.result is not None and not tab.busy, timeout=TIMEOUT_MS)
    assert tab.figure_status(2) == "generated: fig02_ecdf"
    assert (out / "fig02_ecdf.json").read_bytes() == before  # deterministic re-render


def test_skipped_figures_show_their_reason(
    qtbot, tab, figure_batches, monkeypatch, tmp_path
) -> None:  # type: ignore[no-untyped-def]
    from thesisim.figures import registry

    monkeypatch.setitem(
        registry._REGISTRY, "fig97_test_logs", _spec("fig97_test_logs", 97, _table, ("full_logs",))
    )
    monkeypatch.setitem(
        registry._REGISTRY, "fig98_test_declines", _spec("fig98_test_declines", 98, _not_applicable)
    )
    _load(qtbot, tab, figure_batches.summary)
    assert "needs log_level full" in tab.figure_status(97)  # known before generating
    assert tab.figure_status(98) == "applicable"
    tab.out_edit.setText(str(tmp_path / "figs"))
    _generate(qtbot, tab, [97, 98])
    assert "needs log_level full" in tab.figure_status(97)
    assert tab.figure_status(98) == "not applicable: test builder declines"
    assert tab.generated_ids() == []


def test_cancel_stops_between_figures(qtbot, tab, figure_batches, monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from thesisim.figures import registry

    monkeypatch.setitem(registry._REGISTRY, "fig95_gated", _spec("fig95_gated", 95, _gated))
    monkeypatch.setitem(registry._REGISTRY, "fig96_after", _spec("fig96_after", 96, _table))
    GATE.clear()
    STARTED.clear()
    _load(qtbot, tab, figure_batches.full)
    tab.out_edit.setText(str(tmp_path / "figs"))
    tab.set_checked([95, 96])
    tab.result = None
    assert tab.generate_selected() and tab.generating
    assert STARTED.wait(30)
    tab.cancel()
    GATE.set()
    qtbot.waitUntil(lambda: tab.result is not None and not tab.busy, timeout=TIMEOUT_MS)
    assert tab.result.cancelled and tab.result.processed == ("fig95_gated",)
    assert tab.figure_status(96) == "not generated (cancelled)"
    assert "Cancelled" in tab.state_label.text()
    assert not (tmp_path / "figs" / "fig96_after.png").exists()


def test_export_refuses_overwrite_without_confirmation(
    qtbot, tab, figure_batches, monkeypatch, tmp_path
) -> None:  # type: ignore[no-untyped-def]
    from thesisim.figures import registry
    from thesisim.gui import results_tab

    spec = _spec("fig19_test_table", 19, _table)
    monkeypatch.setitem(registry._REGISTRY, spec.id, spec)
    _load(qtbot, tab, figure_batches.full)
    tab.preset.setCurrentText("screen")  # before the folder: a preset change resets the default
    out = tmp_path / "figs"
    tab.out_edit.setText(str(out))
    _generate(qtbot, tab, [spec.id])  # by id: the real figure 19 may be registered too
    assert tab.generated_ids() == ["fig19_test_table"]
    dest = tmp_path / "export"
    tab.chosen.append(dest)
    tab.export_selected()
    copied = sorted(p.name for p in dest.iterdir())
    assert copied == [f"fig19_test_table.{x}" for x in ("json", "pdf", "png", "svg", "txt")]
    (dest / "fig19_test_table.png").write_bytes(b"user edit")
    files = results_tab.figure_file_paths(out, "fig19_test_table")
    assert not tab.export_to(dest, files)  # refused: waits for the in-tab confirmation
    assert (
        tab.export_frame.isHidden() is False and "already exist" in tab.export_confirm_label.text()
    )
    assert (dest / "fig19_test_table.png").read_bytes() == b"user edit"
    tab.dismiss_export()
    assert (dest / "fig19_test_table.png").read_bytes() == b"user edit"
    assert not tab.export_to(dest, files)
    assert tab.confirm_export()
    assert (dest / "fig19_test_table.png").read_bytes() == (
        out / "fig19_test_table.png"
    ).read_bytes()
    # protected destinations and the output folder itself are refused
    assert not tab.export_to(tmp_path / "04_codebase" / "results" / "x", files)
    assert "never written under" in tab.export_label.text()
    assert not tab.export_to(out, files)
    # export all includes the index
    tab.chosen.append(tmp_path / "all")
    tab.export_all()
    assert (tmp_path / "all" / "figures_index.json").is_file()
    # LaTeX table export through the figure-19 spec (registered for this test)
    monkeypatch.setattr(results_tab, "latex_spec", lambda: spec)
    tab.chosen.append(tmp_path / "latex")
    assert tab.export_latex()
    assert (tmp_path / "latex" / "fig19_test_table.txt").is_file()
    assert "wrote no .tex file" in tab.export_label.text()


def test_latex_export_without_table_figure(qtbot, tab, figure_batches, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from thesisim.gui import results_tab

    monkeypatch.setattr(results_tab, "latex_spec", lambda: None)
    _load(qtbot, tab, figure_batches.full)
    assert not tab.export_latex()
    assert "not registered" in tab.export_label.text()


def test_latex_export_of_the_registered_table(qtbot, tab, figure_batches, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from thesisim.gui.results_tab import latex_spec

    spec = latex_spec()
    if spec is None:
        pytest.skip("no figure 19 (summary table) registered in this build")
    _load(qtbot, tab, figure_batches.full)
    tab.preset.setCurrentText("screen")
    tab.out_edit.setText(str(tmp_path / "figs"))
    tab.chosen.append(tmp_path / "latex")
    tab.result = None
    assert tab.export_latex()  # generates the table first, then exports it
    qtbot.waitUntil(lambda: tab.result is not None and not tab.busy, timeout=TIMEOUT_MS)
    exported = sorted(p.suffix for p in (tmp_path / "latex").iterdir())
    assert ".tex" in exported and ".csv" in exported and ".json" in exported
    assert "Exported" in tab.export_label.text()


def test_figure_core_stays_qt_free() -> None:
    code = (
        "import sys; import thesisim.figures.registry as r, thesisim.figures.sources, "
        "thesisim.figures.output, thesisim.figures.captions, thesisim.figures.style; "
        "r.figure_specs(); "
        "bad = [m for m in sys.modules if m.startswith(('PySide6', 'thesisim.gui'))]; "
        "print(bad); sys.exit(1 if bad else 0)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr
