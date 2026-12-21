"""Searchable command palette of the main window (REQ-GUI-010, spec §6.13 "optional").

**Ctrl+Shift+P** opens a small non-modal popup with a search field over every command of
the main window: each ``QAction`` of its menu bar (submenus included, separators and
submenu entries left out), of its own tool bars and of its window-level actions, plus one
``Go to tab: <name>`` entry per navigation tab. Typing filters the list (case-insensitive
substring first, then fuzzy in-order letters); Up/Down/PageUp/PageDown move, Enter runs
the selected command, Esc closes. Every entry shows its menu path and its shortcut. A
disabled action (for example Undo with nothing to undo) is listed greyed out and is not
run; the palette says why instead.

The palette only triggers the same actions as the menus; it computes nothing and changes
no result. The command list is collected each time the palette opens, so actions added or
enabled later (dock toggles, undo text) are always current.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

PALETTE_SHORTCUT = "Ctrl+Shift+P"
"""Opens the palette; clashes with no §6.13 key nor with the View-menu font keys."""
TAB_PREFIX = "Go to tab: "
"""Label prefix of the navigation entries."""
SEPARATOR = " › "
"""Separator between menu levels in an entry's path."""
_COMMAND_ROLE = Qt.ItemDataRole.UserRole


@dataclass(frozen=True)
class Command:
    """One palette entry.

    Attributes:
        label: Search text and display name (menu path, or ``Go to tab: <name>``).
        shortcut: Native shortcut text (empty when the command has none).
        run: Runs the command (``QAction.trigger`` or a tab switch).
        enabled: Returns whether the command can run now.
        tooltip: The action's tooltip or status tip (shown on the entry).
    """

    label: str
    shortcut: str
    run: Callable[[], object]
    enabled: Callable[[], bool]
    tooltip: str = ""


def clean_text(text: str) -> str:
    """Menu text without mnemonics (``&File`` → ``File``; ``&&`` stays a literal ``&``)."""
    return text.replace("&&", "\0").replace("&", "").replace("\0", "&").strip()


def match_score(query: str, text: str) -> tuple[int, int] | None:
    """Rank of ``text`` for ``query``; ``None`` when it does not match. Lower is better.

    An empty query matches everything with rank ``(0, 0)``. Every whitespace-separated
    word of the query must match (case-insensitive): as a substring (rank class 0, by
    the earliest position) or, failing that, as letters in order (rank class 1, by the
    span the letters cover). The rank of the whole query is the worst class and the sum
    of positions or spans.

    Args:
        query: What the user typed.
        text: The entry label.
    """
    words = query.lower().split()
    if not words:
        return (0, 0)
    haystack = text.lower()
    worst, total = 0, 0
    for word in words:
        found = haystack.find(word)
        if found >= 0:
            total += found
            continue
        position, start = 0, -1
        for letter in word:
            position = haystack.find(letter, position)
            if position < 0:
                return None
            if start < 0:
                start = position
            position += 1
        worst = 1
        total += position - start
    return (worst, total)


def _shortcut_text(action: QAction) -> str:
    sequences = [s for s in action.shortcuts() if not s.isEmpty()]
    return ", ".join(s.toString(QKeySequence.SequenceFormat.NativeText) for s in sequences)


def _action_command(action: QAction, path: str) -> Command:
    tip = action.statusTip() or action.toolTip()
    if tip == clean_text(action.text()):
        tip = ""  # Qt's default tooltip is the text itself
    return Command(path, _shortcut_text(action), action.trigger, action.isEnabled, tip)


def _menu_actions(actions: Iterable[QAction], prefix: str) -> Iterable[tuple[QAction, str]]:
    for action in actions:
        if action.isSeparator() or not action.isVisible():
            continue
        text = clean_text(action.text())
        menu = action.menu()
        if isinstance(menu, QMenu):
            yield from _menu_actions(menu.actions(), f"{prefix}{text}{SEPARATOR}")
        elif text:
            yield action, f"{prefix}{text}"


def collect_commands(
    window: QMainWindow,
    tabs: Iterable[str] = (),
    go_to_tab: Callable[[int], object] | None = None,
    *,
    exclude: Iterable[QAction] = (),
) -> list[Command]:
    """Every command of ``window``: menu bar, tool bars, window actions, then the tabs.

    Args:
        window: The main window.
        tabs: Navigation tab names, in order.
        go_to_tab: Shows the tab of that index (required when ``tabs`` is given).
        exclude: Actions not to list (the palette's own action).

    Returns:
        One command per distinct action (the first path wins; menu bar first), then one
        ``Go to tab: <name>`` command per tab.
    """
    seen: set[int] = {id(a) for a in exclude}
    commands: list[Command] = []

    def add(found: Iterable[tuple[QAction, str]]) -> None:
        for action, path in found:
            if id(action) in seen:
                continue
            seen.add(id(action))
            commands.append(_action_command(action, path))

    add(_menu_actions(window.menuBar().actions(), ""))
    for bar in (c for c in window.children() if isinstance(c, QToolBar)):
        title = clean_text(bar.windowTitle()) or "Toolbar"
        add(_menu_actions(bar.actions(), f"{title}{SEPARATOR}"))
    add(_menu_actions(window.actions(), ""))
    names = list(tabs)
    if not names:
        return commands
    if go_to_tab is None:
        raise ValueError("go_to_tab is required when tabs are listed")
    commands.extend(_tab_command(go_to_tab, i, name) for i, name in enumerate(names))
    return commands


def _tab_command(go_to_tab: Callable[[int], object], index: int, name: str) -> Command:
    def run() -> object:
        return go_to_tab(index)

    def enabled() -> bool:
        return True

    return Command(f"{TAB_PREFIX}{name}", "", run, enabled, f"Show the {name} tab.")


class CommandPalette(QDialog):
    """Popup with a search field and the filtered command list.

    Args:
        collect: Returns the current commands (called each time the palette opens).
        parent: The main window (the palette is centred on its top edge).
    """

    def __init__(self, collect: Callable[[], list[Command]], parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Command palette")
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
        self.setModal(False)
        self.collect = collect
        self.commands: list[Command] = []
        self.search = QLineEdit()
        self.search.setPlaceholderText(
            "Type a command or a tab name — ↑/↓ move, Enter runs, Esc closes"
        )
        self.search.setClearButtonEnabled(True)
        self.list = QListWidget()
        self.list.setUniformItemSizes(True)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("font-size: 8pt;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.search)
        layout.addWidget(self.list, 1)
        layout.addWidget(self.note)
        self.resize(560, 380)
        self.search.textChanged.connect(self.refilter)
        self.search.installEventFilter(self)
        self.list.itemActivated.connect(lambda _item: self.run_current())

    # ------------------------------------------------------------------ open/filter
    def open_palette(self) -> None:
        """Collect the commands, clear the search, place, show and focus the palette."""
        self.commands = self.collect()
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        self.note.setText("")
        self.refilter("")
        parent = self.parentWidget()
        if parent is not None:
            top = parent.mapToGlobal(parent.rect().topLeft())
            self.move(top.x() + (parent.width() - self.width()) // 2, top.y() + 60)
        self.show()
        self.raise_()
        self.activateWindow()
        self.search.setFocus()

    def refilter(self, query: str) -> None:
        """Show the commands matching ``query``, best first; select the first enabled."""
        ranked = sorted(
            (
                (score, index)
                for index, command in enumerate(self.commands)
                if (score := match_score(query, command.label)) is not None
            ),
        )
        self.list.clear()
        first_enabled = -1
        for row, (_, index) in enumerate(ranked):
            command = self.commands[index]
            enabled = command.enabled()
            text = command.label + (f"    {command.shortcut}" if command.shortcut else "")
            item = QListWidgetItem(text)
            item.setData(_COMMAND_ROLE, index)
            tip = command.tooltip
            if not enabled:
                tip = (tip + "\n" if tip else "") + "Not available right now."
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            elif first_enabled < 0:
                first_enabled = row
            if tip:
                item.setToolTip(tip)
            self.list.addItem(item)
        self.list.setCurrentRow(first_enabled if first_enabled >= 0 else 0)
        if not ranked:
            self.note.setText(f"No command matches {query!r}.")
        elif self.note.text().startswith("No command"):
            self.note.setText("")

    def visible_labels(self) -> list[str]:
        """Labels of the listed commands, in list order (for tests and scripting)."""
        return [
            self.commands[self._index(self.list.item(r))].label for r in range(self.list.count())
        ]

    def _index(self, item: QListWidgetItem) -> int:
        return int(item.data(_COMMAND_ROLE))

    # ------------------------------------------------------------------ keys/run
    def move_selection(self, step: int) -> None:
        """Move the selection by ``step`` rows (clamped), skipping nothing: a greyed row
        can be selected to read its tooltip but not run."""
        count = self.list.count()
        if count:
            row = min(max(self.list.currentRow() + step, 0), count - 1)
            self.list.setCurrentRow(row)

    def run_current(self) -> bool:
        """Run the selected command and close; refuse (and say why) when it is disabled."""
        item = self.list.currentItem()
        if item is None:
            self.note.setText("Nothing selected: type part of a command name.")
            return False
        command = self.commands[self._index(item)]
        if not command.enabled():
            self.note.setText(
                f"{command.label} is not available right now (greyed out); "
                "nothing was run. Choose another command."
            )
            return False
        self.hide()
        command.run()
        return True

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 (Qt API)
        """Up/Down/PageUp/PageDown move, Enter runs, Esc closes (keys of the search field)."""
        if watched is self.search and event.type() == QEvent.Type.KeyPress:
            key = event.key()  # type: ignore[attr-defined]
            steps = {
                Qt.Key.Key_Up: -1,
                Qt.Key.Key_Down: 1,
                Qt.Key.Key_PageUp: -10,
                Qt.Key.Key_PageDown: 10,
            }
            if key in steps:
                self.move_selection(steps[key])
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.run_current()
                return True
            if key == Qt.Key.Key_Escape:
                self.hide()
                return True
        return super().eventFilter(watched, event)


def install_palette(
    window: QMainWindow, tabs: Iterable[str], go_to_tab: Callable[[int], object]
) -> tuple[CommandPalette, QAction]:
    """Create the palette and its window-level ``Ctrl+Shift+P`` action on ``window``.

    The action is added to the window (it works with the menu bar hidden) and is the one
    command the palette does not list.

    Returns:
        The palette and its action (add the action to a menu to make it discoverable).
    """
    names = list(tabs)
    action = QAction("Command palette…", window)
    action.setShortcut(QKeySequence(PALETTE_SHORTCUT))
    action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
    action.setToolTip("Search and run any menu command or go to a tab (Ctrl+Shift+P).")
    palette = CommandPalette(
        lambda: collect_commands(window, names, go_to_tab, exclude=(action,)), window
    )
    action.triggered.connect(palette.open_palette)
    window.addAction(action)
    return palette, action
