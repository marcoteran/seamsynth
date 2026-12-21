"""Transport bar and timeline scrubber (REQ-GUI-038)."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from thesisim.gui.theme import SEGMENT_COLORS
from thesisim.render.playback import RATES


class Timeline(QWidget):
    """Scrubber with segment bands, event ticks, speed-change markers and a playhead."""

    seek = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(34)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setToolTip(
            "Timeline: colored bands = truth segments; red ticks = transitions/dropouts; "
            "purple triangles = walking-speed changes. Click or drag to seek."
        )
        self.start, self.end, self.time = 0.0, 1.0, 0.0
        self.bands: list[tuple[float, float, str]] = []
        self.events: list[float] = []
        self.speeds: list[float] = []

    def configure(
        self,
        start: float,
        end: float,
        bands: list[tuple[float, float, str]],
        events: list[float],
        speeds: list[float],
    ) -> None:
        """Set the time range and the decorations; repaint."""
        self.start, self.end = start, max(end, start + 1e-9)
        self.bands, self.events, self.speeds = bands, events, speeds
        self.update()

    def set_time(self, t: float) -> None:
        """Move the playhead to ``t`` [s]."""
        self.time = t
        self.update()

    def _x(self, t: float) -> float:
        return 4 + (self.width() - 8) * (t - self.start) / (self.end - self.start)

    def _t(self, x: float) -> float:
        return self.start + (x - 4) / max(self.width() - 8, 1) * (self.end - self.start)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt API)
        """Draw bands, ticks, speed markers and the playhead."""
        painter = QPainter(self)
        h = self.height()
        painter.fillRect(self.rect(), QColor("#eceff2"))
        for t0, t1, label in self.bands:
            color = QColor(SEGMENT_COLORS.get(label, "#dddddd"))
            painter.fillRect(
                QRectF(self._x(t0), 6, max(self._x(t1) - self._x(t0), 1), h - 12), color
            )
        painter.setPen(QPen(QColor("#b00020"), 1.5))
        for t in self.events:
            painter.drawLine(QPointF(self._x(t), 2), QPointF(self._x(t), 10))
        painter.setBrush(QColor("#6a3d9a"))
        painter.setPen(Qt.PenStyle.NoPen)
        for t in self.speeds:
            x = self._x(t)
            painter.drawPolygon(
                QPolygonF([QPointF(x - 5, h), QPointF(x + 5, h), QPointF(x, h - 9)])
            )
        painter.setPen(QPen(QColor("#1d232a"), 2))
        x = self._x(self.time)
        painter.drawLine(QPointF(x, 0), QPointF(x, h))
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt API)
        """Seek to the clicked time."""
        self.seek.emit(min(max(self._t(event.position().x()), self.start), self.end))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt API)
        """Seek while dragging."""
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.seek.emit(min(max(self._t(event.position().x()), self.start), self.end))


class TransportBar(QWidget):
    """Play/pause, step, jump, timeline, readout, playback rate and walking speed."""

    play = Signal()
    step = Signal(int)
    jump = Signal(int)
    edge = Signal(int)
    rate = Signal(float)
    speed_requested = Signal(float)
    """Emitted with the new nominal walking speed [m/s] to apply from the playhead."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        style = self.style()

        def button(icon: QStyle.StandardPixmap, tip: str) -> QToolButton:
            b = QToolButton()
            b.setIcon(style.standardIcon(icon))
            b.setToolTip(tip)
            b.setAutoRaise(True)
            return b

        self.to_start = button(QStyle.StandardPixmap.SP_MediaSkipBackward, "Jump to start")
        self.prev_mark = button(
            QStyle.StandardPixmap.SP_MediaSeekBackward, "Previous segment/event"
        )
        self.back = button(QStyle.StandardPixmap.SP_ArrowLeft, "Step back one output step (←)")
        self.play_button = button(QStyle.StandardPixmap.SP_MediaPlay, "Play / pause (Space)")
        self.forward = button(
            QStyle.StandardPixmap.SP_ArrowRight, "Step forward one output step (→)"
        )
        self.next_mark = button(QStyle.StandardPixmap.SP_MediaSeekForward, "Next segment/event")
        self.to_end = button(QStyle.StandardPixmap.SP_MediaSkipForward, "Jump to end")
        self.to_start.clicked.connect(lambda: self.edge.emit(-1))
        self.prev_mark.clicked.connect(lambda: self.jump.emit(-1))
        self.back.clicked.connect(lambda: self.step.emit(-1))
        self.play_button.clicked.connect(self.play.emit)
        self.forward.clicked.connect(lambda: self.step.emit(1))
        self.next_mark.clicked.connect(lambda: self.jump.emit(1))
        self.to_end.clicked.connect(lambda: self.edge.emit(1))
        self.timeline = Timeline()
        self.readout = QLabel("t = — s")
        self.readout.setMinimumWidth(190)
        self.readout.setToolTip("Simulated elapsed time and truth segment at the playhead.")
        self.rates = QComboBox()
        for r in RATES:
            self.rates.addItem(f"{r:g}×", r)
        self.rates.setCurrentIndex(RATES.index(1.0))
        self.rates.setToolTip("Playback rate 0.1×–16× (+ / −); visual only, results unchanged.")
        self.rates.currentIndexChanged.connect(
            lambda i: self.rate.emit(float(self.rates.itemData(i)))
        )
        self.walk = QDoubleSpinBox()
        self.walk.setRange(0.5, 2.0)
        self.walk.setSingleStep(0.05)
        self.walk.setValue(1.3)
        self.walk.setSuffix(" m/s")
        self.walk.setToolTip(
            "Nominal walking speed, 0.5–2.0 m/s (default 1.3 m/s, spec §7). Applied from the "
            "playhead: the run is recomputed in the background and a marker is added."
        )
        self.apply_walk = QPushButton("Apply speed from here")
        self.apply_walk.setToolTip(
            "Append a speed command at the playhead and re-run (decision 4b)."
        )
        self.apply_walk.clicked.connect(lambda: self.speed_requested.emit(self.walk.value()))
        top = QHBoxLayout()
        for b in (
            self.to_start,
            self.prev_mark,
            self.back,
            self.play_button,
            self.forward,
            self.next_mark,
            self.to_end,
        ):
            top.addWidget(b)
        top.addWidget(self.readout)
        top.addStretch(1)
        top.addWidget(QLabel("Rate"))
        top.addWidget(self.rates)
        top.addSpacing(12)
        top.addWidget(QLabel("Walking speed"))
        top.addWidget(self.walk)
        top.addWidget(self.apply_walk)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.addLayout(top)
        layout.addWidget(self.timeline)

    def set_playing(self, playing: bool) -> None:
        """Show the play or pause icon."""
        icon = (
            QStyle.StandardPixmap.SP_MediaPause if playing else QStyle.StandardPixmap.SP_MediaPlay
        )
        self.play_button.setIcon(self.style().standardIcon(icon))

    def set_rate(self, rate: float) -> None:
        """Reflect a rate change made by a shortcut."""
        index = self.rates.findData(rate)
        if index >= 0 and index != self.rates.currentIndex():
            self.rates.blockSignals(True)
            self.rates.setCurrentIndex(index)
            self.rates.blockSignals(False)

    def show_time(self, t: float, end: float, segment: str) -> None:
        """Update the readout and the playhead."""
        self.readout.setText(f"t = {t:7.2f} / {end:.1f} s · {segment}")
        self.timeline.set_time(t)
