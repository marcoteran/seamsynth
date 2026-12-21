"""Desktop entry point: ``thesisim gui`` (PySide6). The headless core never imports this."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from thesisim.gui.main_window import MainWindow
from thesisim.gui.theme import LIGHT, apply_theme


def create_window(
    data_root: Path | None = None, run: Path | None = None, *, onboarding: bool = True
) -> MainWindow:
    """Create (but do not show) the main window, optionally loading a finished run.

    ``onboarding=False`` suppresses the first-run tour offer (scripts and measurements).
    """
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        app = QApplication(sys.argv[:1])
    app.setApplicationName("thesisim")
    apply_theme(app, LIGHT)
    window = MainWindow(data_root, onboarding=onboarding)
    if run is not None:
        window.open_run(run)
    return window


def main(data_root: Path | None = None, run: Path | None = None) -> int:
    """Show the main window and run the Qt event loop; return its exit code."""
    window = create_window(data_root, run)
    window.show()
    app = QApplication.instance()
    return app.exec() if isinstance(app, QApplication) else 1
