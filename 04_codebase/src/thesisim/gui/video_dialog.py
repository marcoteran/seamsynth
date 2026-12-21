"""Video export dialog (REQ-GUI-056): offscreen, deterministic, in a background worker.

The dialog only collects a :class:`~thesisim.render.video.VideoSpec`; frames are rendered
and encoded by the headless ``thesisim.render.video.export_video`` in a ``QThread``
(:class:`VideoWorker`), with progress and cancel. Frame times come from simulation time,
never from the GUI clock, so the file does not depend on how fast this machine renders.
The layer selection and colours start from the canvas; the synthetic badge is on every frame.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from thesisim.core.errors import ThesisimError
from thesisim.gui.layers import TRUTH, LayerStyle
from thesisim.gui.workers import CallWorker, start_worker
from thesisim.render.playback import RATES
from thesisim.render.scene import SYNTHETIC_BADGE, PlaybackScene
from thesisim.render.video import (
    RESOLUTIONS,
    VideoResult,
    VideoSpec,
    export_video,
    frame_count,
)


class VideoWorker(CallWorker):
    """Runs ``export_video`` in its own ``QThread``; ``progress`` carries (done, total)."""

    progress = Signal(int, int)

    def __init__(
        self, scene: PlaybackScene, spec: VideoSpec, path: Path, *, overwrite: bool = False
    ) -> None:
        super().__init__(self._export)
        self.scene, self.spec, self.path, self.overwrite = scene, spec, path, overwrite
        self._cancel = False

    def cancel(self) -> None:
        """Stop before the next frame; nothing is written (no partial file)."""
        self._cancel = True

    def _export(self) -> VideoResult:
        return export_video(
            self.scene,
            self.spec,
            self.path,
            overwrite=self.overwrite,
            progress=lambda done, total: self.progress.emit(done, total),
            cancelled=lambda: self._cancel,
        )


class VideoDialog(QDialog):
    """Non-modal dialog: time range, rate, resolution, fps, layers, panels, overlays, codec."""

    exported = Signal(object)
    """Emitted with the :class:`~thesisim.render.video.VideoResult` of a finished export."""

    def __init__(
        self,
        scene: PlaybackScene,
        styles: dict[str, LayerStyle],
        visible: list[str],
        folder: Path,
        parent: QWidget | None = None,
        *,
        start_s: float | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Export video — {SYNTHETIC_BADGE}")
        self.scene, self.styles = scene, styles
        self.video_result: VideoResult | None = None
        self.error: str | None = None
        self._thread: QThread | None = None
        self._worker: VideoWorker | None = None
        form = QFormLayout()
        self.start = self._time_spin(scene.start if start_s is None else start_s)
        self.start.setToolTip("First frame: simulation time t0 of the run [s].")
        self.end = self._time_spin(scene.end)
        self.end.setToolTip("End of the half-open range [s]; it is not itself a frame.")
        self.rate = QComboBox()
        for rate in RATES:
            self.rate.addItem(f"{rate:g}×", rate)
        self.rate.setCurrentIndex(RATES.index(1.0))
        self.rate.setToolTip("Simulated seconds per video second (0.1×–16×).")
        self.resolution = QComboBox()
        self.resolution.addItems(list(RESOLUTIONS))
        self.fps = QSpinBox()
        self.fps.setRange(1, 60)
        self.fps.setValue(30)
        self.fps.setSuffix(" fps")
        self.codec = QComboBox()
        self.codec.addItem("MP4 (H.264)", "mp4")
        self.codec.addItem("GIF", "gif")
        self.codec.setToolTip("GIF frame delays are multiples of 10 ms; use ≤ 50 fps.")
        form.addRow("Start", self.start)
        form.addRow("End", self.end)
        form.addRow("Playback rate", self.rate)
        form.addRow("Resolution", self.resolution)
        form.addRow("Frame rate", self.fps)
        form.addRow("Codec", self.codec)
        self.truth = QCheckBox("Ground truth path and avatar")
        self.truth.setChecked(TRUTH in visible)
        self.layers = QListWidget()
        self.layers.setToolTip("Layers drawn in the video; the selection starts from the canvas.")
        for name in sorted(scene.tracks):
            item = QListWidgetItem(scene.tracks[name].label)
            item.setData(Qt.ItemDataRole.UserRole, name)
            item.setCheckState(_checked(name in visible))
            self.layers.addItem(item)
        self.error_panel = QCheckBox("Horizontal error panel (playhead cursor)")
        self.error_panel.setChecked(True)
        self.nees_panel = QCheckBox("NEES panel (playhead cursor)")
        self.legend = QCheckBox("Legend")
        self.legend.setChecked(True)
        self.time_overlay = QCheckBox("Time / segment overlay")
        self.time_overlay.setChecked(True)
        self.path = QLineEdit(str(folder / "video.mp4"))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        self.overwrite = QCheckBox("Replace an existing file")
        row = QHBoxLayout()
        row.addWidget(self.path, 1)
        row.addWidget(browse)
        self.summary = QLabel()
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.status = QLabel(
            "Rendered offscreen from simulation time (not the wall clock); the "
            f"{SYNTHETIC_BADGE} badge is on every frame. Synthetic E0 output."
        )
        self.status.setWordWrap(True)
        self.export_button = QPushButton("Export")
        self.export_button.clicked.connect(self.export)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.export_button)
        buttons.addWidget(self.cancel_button)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(QLabel("Layers"))
        layout.addWidget(self.truth)
        layout.addWidget(self.layers, 1)
        for box in (self.error_panel, self.nees_panel, self.legend, self.time_overlay):
            layout.addWidget(box)
        layout.addWidget(QLabel("Output file (a JSON sidecar <name>.json is written next to it)"))
        layout.addLayout(row)
        layout.addWidget(self.overwrite)
        layout.addWidget(self.summary)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addLayout(buttons)
        for spin in (self.start, self.end):
            spin.valueChanged.connect(lambda _: self._update_summary())
        self.fps.valueChanged.connect(lambda _: self._update_summary())
        self.rate.currentIndexChanged.connect(lambda _: self._update_summary())
        self.codec.currentIndexChanged.connect(lambda _: self._codec_changed())
        self._update_summary()
        self.resize(520, 760)

    def _time_spin(self, value: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(2)
        spin.setSuffix(" s")
        spin.setRange(self.scene.start, self.scene.end)
        spin.setValue(value)
        return spin

    # ------------------------------------------------------------------ spec
    def selected_layers(self) -> list[str]:
        """Checked layer names, in list order."""
        out: list[str] = []
        for i in range(self.layers.count()):
            item = self.layers.item(i)
            if item.checkState() == _checked(True):
                out.append(str(item.data(Qt.ItemDataRole.UserRole)))
        return out

    def spec(self) -> VideoSpec:
        """The :class:`VideoSpec` of the current fields (may raise ``ValidationError``)."""
        layers = self.selected_layers()
        boxes = (("error", self.error_panel), ("nees", self.nees_panel))
        chosen = tuple(kind for kind, box in boxes if box.isChecked())
        return VideoSpec(
            start_s=float(self.start.value()),
            end_s=float(self.end.value()),
            rate=float(self.rate.currentData()),
            fps=int(self.fps.value()),
            resolution=self.resolution.currentText(),  # type: ignore[arg-type]
            layers=tuple(layers),
            truth=self.truth.isChecked(),
            panels=chosen,  # type: ignore[arg-type]
            legend=self.legend.isChecked(),
            time_overlay=self.time_overlay.isChecked(),
            colors={n: self.styles[n].color for n in layers if n in self.styles},
            codec=str(self.codec.currentData()),  # type: ignore[arg-type]
        )

    def output_path(self) -> Path:
        """Destination file of the export."""
        return Path(self.path.text())

    def _codec_changed(self) -> None:
        path = self.output_path()
        self.path.setText(str(path.with_suffix("." + str(self.codec.currentData()))))
        self._update_summary()

    def _update_summary(self) -> None:
        start, end = float(self.start.value()), float(self.end.value())
        if end <= start:
            self.summary.setText("End must be after start.")
            return
        rate, fps = float(self.rate.currentData()), int(self.fps.value())
        n = frame_count(start, end, rate, fps)
        self.summary.setText(
            f"{n} frames at t = {start:.2f} + k·{rate:g}/{fps} s; video {n / fps:.2f} s "
            "(end time exclusive)"
        )

    def _browse(self) -> None:
        codec = str(self.codec.currentData())
        name, _ = QFileDialog.getSaveFileName(
            self, "Export video", self.path.text(), f"{codec.upper()} (*.{codec})"
        )
        if name:
            self.path.setText(name)

    # ------------------------------------------------------------------ worker
    @property
    def busy(self) -> bool:
        """Whether an export is running."""
        return self._thread is not None and self._thread.isRunning()

    def export(self) -> None:
        """Start the export in a background worker (refused while one runs)."""
        if self.busy:
            return
        try:
            spec = self.spec()
        except (ValidationError, ThesisimError) as exc:
            self.status.setText(
                f"Invalid settings: {exc} — nothing was rendered; correct the setting named "
                "above and press Export again."
            )
            return
        self.video_result, self.error = None, None
        self._worker = VideoWorker(
            self.scene, spec, self.output_path(), overwrite=self.overwrite.isChecked()
        )
        self._worker.progress.connect(self._progress)
        self._worker.finished.connect(self._finished)
        self._worker.failed.connect(self._failed)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.status.setText("Rendering offscreen…")
        self.export_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self._thread = start_worker(self._worker)

    def cancel(self) -> None:
        """Ask the running export to stop before its next frame."""
        if self._worker is not None:
            self._worker.cancel()
            self.status.setText("Cancelling…")

    def shutdown(self) -> None:
        """Cancel a running export and wait for its thread (window close)."""
        self.cancel()
        if self._thread is not None:
            self._thread.wait()

    def _progress(self, done: int, total: int) -> None:
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        self.status.setText(f"Frame {done} of {total}")

    def _finished(self, result: VideoResult) -> None:
        self.video_result = result
        self._idle()
        self.status.setText(
            f"Written {result.path} ({result.frames} frames, {result.size_bytes / 1e6:.2f} MB) "
            f"and {result.sidecar.name}; synthetic E0."
        )
        self.exported.emit(result)

    def _failed(self, message: str) -> None:
        self.error = message
        self._idle()
        hint = (
            "tick 'Replace an existing file' or choose another file name"
            if "OutputExistsError" in message
            else "no partial file was left; adjust the settings and press Export again"
        )
        self.status.setText(f"Export stopped: {message} — {hint}.")

    def _idle(self) -> None:
        self.export_button.setEnabled(True)
        self.cancel_button.setEnabled(False)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt API)
        """Closing cancels a running export (no partial file is left)."""
        self.shutdown()
        event.accept()


def _checked(on: bool) -> Qt.CheckState:
    return Qt.CheckState.Checked if on else Qt.CheckState.Unchecked
