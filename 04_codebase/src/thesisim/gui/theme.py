"""Light/dark themes and the colorblind-safe layer style system (REQ-GUI-001/028/065)."""

from __future__ import annotations

from dataclasses import dataclass

import pyqtgraph as pg  # type: ignore[import-untyped]
from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

OKABE_ITO = {
    "Ground truth": "#000000",
    "Raw sensors": "#7f7f7f",
    "ML models": "#CC79A7",
    "Dead reckoning": "#D55E00",
    "Kalman family": "#0072B2",
    "Particle": "#009E73",
    "Federated & MFKF": "#E69F00",
    "Factor graph": "#56B4E9",
    "Oracle": "#B8A100",
}
"""Category colors: Okabe–Ito hues (Okabe & Ito 2008 palette, as in the figure style system);
layers of one category are told apart by marker symbol and dash pattern (redundant coding)."""

SYMBOLS = ("o", "s", "t", "d", "+", "x", "star", "h", "p", "t1", "t2", "t3")
"""pyqtgraph marker symbols cycled within one category."""

SEGMENT_COLORS = {
    "indoor_A": "#cfe3f3",
    "indoor_B": "#d9ecd2",
    "outdoor": "#f6e3c4",
    "transition": "#ead4ea",
}
"""Timeline band colors per truth segment (fallback grey for unknown labels)."""


@dataclass(frozen=True)
class Theme:
    """One UI theme: Qt window colors plus the canvas background and truth color."""

    name: str
    window: str
    base: str
    text: str
    canvas: str
    truth: str
    grid: str


LIGHT = Theme("light", "#f4f5f7", "#ffffff", "#1d232a", "#ffffff", "#000000", "#d0d4d9")
DARK = Theme("dark", "#20242a", "#2a2f36", "#e7eaee", "#16191d", "#ffffff", "#3a4048")


def apply_theme(app: QApplication, theme: Theme) -> None:
    """Apply a Fusion palette for ``theme`` to the whole application."""
    app.setStyle("Fusion")
    pg.setConfigOptions(background=theme.canvas, foreground=theme.text, antialias=False)
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(theme.window))
    palette.setColor(QPalette.ColorRole.Base, QColor(theme.base))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(theme.window))
    palette.setColor(QPalette.ColorRole.Text, QColor(theme.text))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(theme.text))
    palette.setColor(QPalette.ColorRole.Button, QColor(theme.window))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(theme.text))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(theme.base))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(theme.text))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#0072B2"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    app.setPalette(palette)


def layer_color(category: str, index: int) -> str:
    """Category hue, lightened slightly for later layers of the same category."""
    base = QColor(OKABE_ITO.get(category, "#7f7f7f"))
    factor = 100 + 18 * (index % 4)
    return str(base.lighter(factor).name()) if factor > 100 else str(base.name())


def settings() -> QSettings:
    """Per-user INI settings (recent projects, dock layout); never the Windows registry."""
    return QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, "thesisim", "thesisim")
