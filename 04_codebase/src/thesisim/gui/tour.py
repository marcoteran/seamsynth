"""First-run onboarding and the 60-second guided tour (REQ-GUI-064).

On the first start (no ``onboarding/done`` in the per-user settings) the window loads the
default project (spec §7) as the 60 s preview and offers the tour in a non-modal card. The
tour is six steps of about ten seconds of reading each; every step opens the tab or dock
it describes and outlines it. Nothing is run or changed without a click: the card never
blocks the window, and "Not now" or "Skip" end it. Help → Guided tour restarts it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

ONBOARDING_KEY = "onboarding/done"
TOUR_SECONDS = 60


@dataclass(frozen=True)
class TourStep:
    """One tour step: the target the window shows, a title, the text and its reading time."""

    target: str
    title: str
    text: str
    seconds: int


TOUR: tuple[TourStep, ...] = (
    TourStep(
        "project",
        "1 · Project",
        "The default project (two office buildings, a street crossing, 16 radios, a "
        "smartphone pedestrian) is loaded as a 60 s preview. Press Run to simulate sensors, "
        "models, estimators and scoring in the background.",
        10,
    ),
    TourStep(
        "canvas",
        "2 · Run & Playback canvas",
        "The map shows walls, zones, radios, the ground-truth path and every estimator layer. "
        "Wheel zooms, drag pans, F fits. The Overlay menu adds RSS, coverage, GNSS quality or "
        "|B| heatmaps of the hidden generator fields.",
        10,
    ),
    TourStep(
        "transport",
        "3 · Transport",
        "Space plays or pauses, ←/→ step one output, +/− change the playback rate "
        "(0.1×–16×). The walking-speed box re-runs the walk from the playhead at a new speed.",
        10,
    ),
    TourStep(
        "layers",
        "4 · Layers",
        "Tick layers by family; select one to edit colour, style, trail, covariance ellipse, "
        "error vector, particles or factor-graph nodes. Ctrl+Z undoes a style change.",
        10,
    ),
    TourStep(
        "docks",
        "5 · Synchronized panels",
        "Every dock follows the playhead: error, NEES, availability, γ, RSSI, GNSS, magnetic, "
        "steps, model outputs, preprocessing, detector posterior, IMM modes, factor graph "
        "and compute time. Each chooser selects what it plots.",
        10,
    ),
    TourStep(
        "help",
        "6 · Scientific scope",
        "Everything here is SYNTHETIC (E0): never real data or thesis evidence. Oracle arms "
        "use truth by design; probe layers are illustrations. Help → About the scientific "
        "scope explains the limits.",
        10,
    ),
)
"""The tour; its reading times add up to ``TOUR_SECONDS``."""


class TourCard(QFrame):
    """Non-modal card for the first-run offer and the step-by-step tour."""

    finished = Signal()

    def __init__(self, show_target: Callable[[str], None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.show_target = show_target
        self.index = -1
        self.setObjectName("tour_card")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            "#tour_card { background: #fffbe6; border: 2px solid #E69F00; border-radius: 6px; }"
        )
        self.setFixedWidth(380)
        self.title = QLabel("")
        self.title.setStyleSheet("font-weight: bold;")
        self.text = QLabel("")
        self.text.setWordWrap(True)
        self.progress = QLabel("")
        self.progress.setStyleSheet("color: #666666; font-size: 8pt;")
        self.back = QPushButton("Back")
        self.next = QPushButton("Start tour")
        self.skip = QPushButton("Not now")
        for button, tip in (
            (self.back, "Previous step."),
            (self.next, "Next step (about ten seconds of reading each)."),
            (self.skip, "Close the tour; Help → Guided tour reopens it."),
        ):
            button.setToolTip(tip)
        self.back.clicked.connect(lambda: self.go(self.index - 1))
        self.next.clicked.connect(lambda: self.go(self.index + 1))
        self.skip.clicked.connect(self.close_tour)
        buttons = QHBoxLayout()
        buttons.addWidget(self.progress, 1)
        for button in (self.back, self.skip, self.next):
            buttons.addWidget(button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.title)
        layout.addWidget(self.text)
        layout.addLayout(buttons)
        self.hide()

    def offer(self) -> None:
        """Show the first-run welcome with Start tour / Not now."""
        self.index = -1
        self.title.setText("Welcome to thesisim")
        self.text.setText(
            "The default project is loaded as a 60 s preview. Take the 60-second guided tour "
            "of the main window?"
        )
        self.progress.setText(f"{len(TOUR)} steps · about {TOUR_SECONDS} s")
        self.back.setVisible(False)
        self.next.setText("Start tour")
        self.skip.setText("Not now")
        self._place()
        self.show()
        self.raise_()

    def go(self, index: int) -> None:
        """Show step ``index``; past the last step the tour closes."""
        if index >= len(TOUR):
            self.close_tour()
            return
        self.index = max(index, 0)
        step = TOUR[self.index]
        self.show_target(step.target)
        self.title.setText(step.title)
        self.text.setText(step.text)
        self.progress.setText(f"step {self.index + 1}/{len(TOUR)} · ~{step.seconds} s")
        self.back.setVisible(self.index > 0)
        self.next.setText("Finish" if self.index == len(TOUR) - 1 else "Next")
        self.skip.setText("Skip")
        self._place()
        self.show()
        self.raise_()

    def close_tour(self) -> None:
        """Hide the card, clear the outline and report completion."""
        self.index = -1
        self.show_target("")
        self.hide()
        self.finished.emit()

    def _place(self) -> None:
        parent = self.parentWidget()
        self.adjustSize()
        if parent is not None:
            self.move(parent.width() - self.width() - 24, 64)


def outline(widget: QWidget | None, on: bool) -> None:
    """Draw (or remove) the tour outline around ``widget``."""
    if widget is None:
        return
    name = widget.objectName() or f"tour_target_{id(widget)}"
    widget.setObjectName(name)
    saved = widget.property("tour_saved_style")
    if on:
        if saved is None:
            saved = widget.styleSheet()
            widget.setProperty("tour_saved_style", saved)
        widget.setStyleSheet(f"{saved}\n#{name} {{ border: 3px solid #E69F00; }}")
    elif saved is not None:
        widget.setStyleSheet(str(saved))
        widget.setProperty("tour_saved_style", None)
