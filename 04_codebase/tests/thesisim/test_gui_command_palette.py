"""REQ-GUI-010: the searchable command palette (Ctrl+Shift+P) of the main window.

Headless tests cover the ranking and the mnemonic cleaning; pytest-qt tests (offscreen)
open the palette with its shortcut, filter, navigate with the keys, run a tab switch and
the theme toggle, refuse a disabled action, close with Esc, and check that every menu
action and every tab is listed. Settings go to a temporary INI directory.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from thesisim.gui.command_palette import (  # noqa: E402
    PALETTE_SHORTCUT,
    SEPARATOR,
    TAB_PREFIX,
    clean_text,
    match_score,
)

pytest.importorskip("pytestqt")


# ---------------------------------------------------------------------- headless
def test_match_score_ranks_substrings_before_fuzzy_letters() -> None:
    assert match_score("", "anything") == (0, 0)
    assert match_score("dark", "View › Dark theme") == (0, 7)
    assert match_score("DARK THEME", "View › Dark theme") == (0, 7 + 12)
    fuzzy = match_score("gtlogs", "Go to tab: Logs & Provenance")
    assert fuzzy is not None and fuzzy[0] == 1
    assert match_score("zz", "View › Dark theme") is None
    assert match_score("dark nope", "View › Dark theme") is None  # every word must match
    labels = ["File › Save project", "File › Save project as…", "Go to tab: Sensors"]
    ranked = sorted(labels, key=lambda s: match_score("save", s) or (9, 0))
    assert ranked[:2] == labels[:2]
    assert clean_text("&File") == "File" and clean_text("Results && Figures") == (
        "Results & Figures"
    )


# ---------------------------------------------------------------------- Qt
@pytest.fixture
def window(qtbot, tmp_path: Path):  # type: ignore[no-untyped-def]
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "ini"))
    from thesisim.gui.main_window import MainWindow

    w = MainWindow(tmp_path / "data", onboarding=False)
    qtbot.addWidget(w)
    w.project_tab.confirm_discard = lambda: True  # type: ignore[method-assign]
    w.show()
    qtbot.waitExposed(w)
    return w


def _menu_paths(window) -> list[str]:  # type: ignore[no-untyped-def]
    """Independent walk of the menu bar: every non-separator leaf action and its path."""
    paths: list[str] = []

    def walk(actions, prefix: str) -> None:  # type: ignore[no-untyped-def]
        for action in actions:
            if action.isSeparator() or not action.isVisible():
                continue
            text = action.text().replace("&", "").strip()
            if action.menu() is not None:
                walk(action.menu().actions(), f"{prefix}{text}{SEPARATOR}")
            elif text and action is not window.palette_action:
                paths.append(f"{prefix}{text}")

    walk(window.menuBar().actions(), "")
    return paths


def _open(window, qtbot, *, strict: bool = False):  # type: ignore[no-untyped-def]
    """Press Ctrl+Shift+P on the window; ``strict``: the key itself must open it."""
    from PySide6.QtCore import Qt

    palette = window.command_palette
    window.activateWindow()
    window.setFocus()
    qtbot.keyClick(
        window,
        Qt.Key.Key_P,
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
    )
    if strict:
        assert palette.isVisible(), "Ctrl+Shift+P did not open the palette"
    elif not palette.isVisible():  # focus not yet back on the window after a close
        window.palette_action.trigger()
    qtbot.waitUntil(palette.isVisible, timeout=2000)
    return palette


def test_shortcut_is_bound_once_and_clashes_with_no_existing_key(window) -> None:  # type: ignore[no-untyped-def]
    from PySide6.QtGui import QAction, QKeySequence

    w = window
    assert w.palette_action.shortcut().toString() == QKeySequence(PALETTE_SHORTCUT).toString()
    assert w.palette_action in w.actions()  # window-level: works with the menu bar hidden
    bound: dict[str, list[str]] = {}
    for action in w.findChildren(QAction):
        for sequence in action.shortcuts():
            bound.setdefault(sequence.toString(), []).append(action.text())
    assert bound[QKeySequence(PALETTE_SHORTCUT).toString()] == ["Command palette…"]
    # the §6.13 and View-menu keys keep their own single actions
    for key, text in (
        ("Ctrl+S", "Save project"),
        ("Ctrl+Y", "Redo"),
        ("Ctrl+=", "Larger text"),
        ("Ctrl++", "Larger text"),
        ("Ctrl+-", "Smaller text"),
        ("Ctrl+0", "Reset text size"),
    ):
        assert bound[QKeySequence(key).toString()] == [text], key


def test_palette_lists_every_menu_action_and_every_tab(window, qtbot) -> None:  # type: ignore[no-untyped-def]
    from thesisim.gui.main_window import TABS

    w = window
    palette = _open(w, qtbot, strict=True)
    assert palette.search.hasFocus() or palette.search is palette.focusWidget()
    labels = palette.visible_labels()
    menu = _menu_paths(w)
    assert len(menu) >= 20
    missing = [p for p in menu if p not in labels]
    assert not missing, missing
    assert [f"{TAB_PREFIX}{t}" for t, _ in TABS] == [x for x in labels if x.startswith(TAB_PREFIX)]
    assert len(TABS) == 12
    assert "Help › Command palette…" not in labels  # its own action is not listed
    assert len(labels) == len(set(labels))  # each action once
    # window-level actions that are also menu entries keep their menu path only
    assert "View › Larger text" in labels and "Larger text" not in labels
    assert len(labels) == len(menu) + len(TABS)
    # shortcut hints are shown on the entries that have one
    texts = [palette.list.item(r).text() for r in range(palette.list.count())]
    save = next(t for t in texts if t.startswith("File › Save project") and "as" not in t)
    assert save != "File › Save project" and save.split()[-1]  # e.g. "Ctrl+S"


def test_filter_navigate_and_run_tab_and_theme_then_escape(window, qtbot) -> None:  # type: ignore[no-untyped-def]
    from PySide6.QtCore import Qt

    from thesisim.gui.main_window import TABS
    from thesisim.gui.theme import DARK, LIGHT

    w = window
    names = [t for t, _ in TABS]
    palette = _open(w, qtbot)
    qtbot.keyClicks(palette.search, "go to tab batch")
    assert palette.visible_labels()[0] == f"{TAB_PREFIX}Batch"
    qtbot.keyClick(palette.search, Qt.Key.Key_Return)
    assert not palette.isVisible() and w.nav.currentRow() == names.index("Batch")
    # fuzzy letters in order
    palette = _open(w, qtbot)
    qtbot.keyClicks(palette.search, "gtlogs")
    assert palette.visible_labels()[0] == f"{TAB_PREFIX}Logs & Provenance"
    # Up/Down move the selection; Down then Enter runs the second match
    palette.search.clear()
    qtbot.keyClicks(palette.search, "go to tab")
    assert palette.list.currentRow() == 0
    qtbot.keyClick(palette.search, Qt.Key.Key_Down)
    qtbot.keyClick(palette.search, Qt.Key.Key_Down)
    qtbot.keyClick(palette.search, Qt.Key.Key_Up)
    assert palette.list.currentRow() == 1
    second = palette.visible_labels()[1]
    qtbot.keyClick(palette.search, Qt.Key.Key_Enter)
    assert w.nav.currentRow() == names.index(second.removeprefix(TAB_PREFIX))
    # a checkable action: the theme toggle runs exactly like the menu entry
    try:
        palette = _open(w, qtbot)
        assert palette.search.text() == ""  # reopened empty
        qtbot.keyClicks(palette.search, "dark theme")
        assert palette.visible_labels()[0] == "View › Dark theme"
        qtbot.keyClick(palette.search, Qt.Key.Key_Return)
        assert w.theme is DARK
    finally:
        w.set_theme(LIGHT)
    # nothing matches: an inline note, nothing runs
    palette = _open(w, qtbot)
    qtbot.keyClicks(palette.search, "zzqqxx")
    assert palette.list.count() == 0 and "No command matches" in palette.note.text()
    assert not palette.run_current() and palette.isVisible()
    # Esc closes without running anything
    row = w.nav.currentRow()
    qtbot.keyClick(palette.search, Qt.Key.Key_Escape)
    assert not palette.isVisible() and w.nav.currentRow() == row


def test_a_disabled_action_is_greyed_and_refused(window, qtbot) -> None:  # type: ignore[no-untyped-def]
    from PySide6.QtCore import Qt

    w = window
    from PySide6.QtGui import QAction

    undo = next(a for a in w.findChildren(QAction) if a.text().replace("&", "") == "Undo")
    assert not undo.isEnabled()  # nothing to undo in a fresh window
    fired: list[bool] = []
    undo.triggered.connect(lambda *_: fired.append(True))
    palette = _open(w, qtbot)
    qtbot.keyClicks(palette.search, "edit undo")
    labels = palette.visible_labels()
    assert labels and labels[0].startswith(f"Edit{SEPARATOR}Undo")
    palette.list.setCurrentRow(0)
    item = palette.list.item(0)
    assert not item.flags() & Qt.ItemFlag.ItemIsEnabled
    assert "Not available" in item.toolTip()
    qtbot.keyClick(palette.search, Qt.Key.Key_Return)
    assert palette.isVisible() and not fired
    assert "not available right now" in palette.note.text()
    qtbot.keyClick(palette.search, Qt.Key.Key_Escape)
    assert not palette.isVisible()
