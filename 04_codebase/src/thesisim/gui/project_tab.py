"""Project tab (REQ-GUI-012): files, presets, validation, autosave/recovery and Run.

**Autosave and crash recovery (M12).** While the project has unsaved changes it is written
every ``autosave_interval_s`` seconds (QSettings key, default 60 s, 0 = off) to
``project.autosave.json`` in the per-user settings folder (next to the QSettings INI file,
never the repository), atomically: a temporary file in the same folder, then
``os.replace``. The file holds the exact project dump (``model_dump(mode="json")``), the
saved file it belongs to and a UTC time. It is removed when the project becomes clean (a
save, a clean load, a new project) and when the window closes normally. If the program
ends without closing the window (a crash), the next start finds the file: when it is
newer than the saved project file (or the project was never saved) the tab shows a
non-modal recovery bar with **Restore** and **Discard**; autosave is suspended until the
user chooses, so the crashed session's file is never overwritten unseen.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from thesisim.batch.single_run import save_inertial_project, speed_commands, with_duration
from thesisim.core.errors import ThesisimError
from thesisim.sensors.project import InertialProject, load_inertial_project
from thesisim.gui.theme import settings
from thesisim.world.composition import compose_world, validate_world

SUFFIX = ".thesisim.yaml"
PRESETS = (
    ("Default project (spec §7), full route", None),
    ("Default project, 60 s preview", 60.0),
    ("Default project, 30 s quick look", 30.0),
)
AUTOSAVE_KEY = "autosave_interval_s"
"""QSettings key of the autosave period [s]; 0 switches autosave off."""
DEFAULT_AUTOSAVE_S = 60
AUTOSAVE_NAME = "project.autosave.json"
AUTOSAVE_SCHEMA = 1


def autosave_path() -> Path:
    """``project.autosave.json`` in the per-user settings folder (beside the INI file)."""
    return Path(settings().fileName()).resolve().parent / "autosave" / AUTOSAVE_NAME


def write_autosave(path: Path, project: InertialProject, saved_path: Path | None) -> Path:
    """Write the autosave record atomically (temporary file, then ``os.replace``).

    Raises:
        OSError: if the folder cannot be created or written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": AUTOSAVE_SCHEMA,
        "kind": "thesisim project autosave (crash recovery)",
        "saved_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "path": None if saved_path is None else str(saved_path),
        "project": project.model_dump(mode="json"),
        "evidence_label": "E0",
    }
    handle, temporary = tempfile.mkstemp(prefix=".autosave-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, sort_keys=True, ensure_ascii=False)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return path


def read_autosave(path: Path) -> tuple[InertialProject, Path | None, str]:
    """Load an autosave record: ``(project, saved file or None, UTC time)``.

    Raises:
        OSError: unreadable file. ValueError: not an autosave record or an invalid project.
    """
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema") != AUTOSAVE_SCHEMA:
        raise ValueError("not a thesisim schema-1 autosave record")
    project = InertialProject.model_validate_json(json.dumps(raw["project"]))
    saved = raw.get("path")
    return project, (Path(saved) if isinstance(saved, str) else None), str(raw.get("saved_utc"))


def default_project() -> InertialProject:
    """The shipped default sensor suite on the default world and route (spec §7)."""
    from thesisim.sensors.suite import default_sensor_suite

    return default_sensor_suite()


def validation_summary(project: InertialProject) -> tuple[bool, str]:
    """Validate the world and summarize the project; never raises on invalid input."""
    try:
        world = compose_world(project.world)
        report = validate_world(world)
    except ThesisimError as exc:
        return False, f"✗ World cannot be composed: {exc}"
    lines = []
    ok = report.valid
    lines.append("✓ World valid" if ok else f"✗ World has {len(report.issues)} issue(s)")
    for issue in report.issues[:10]:
        lines.append(f"   {issue.code} {issue.element_ids}: {issue.message}")
    lines.append(
        f"Buildings: {len(world.buildings)}; street zones: {len(world.outdoor.quality_zones)}"
    )
    sensors = [
        name for name in ("gnss", "radio", "steps", "pdr") if getattr(project, name) is not None
    ]
    lines.append(f"Instruments: {len(project.instruments)} vector + {', '.join(sensors) or 'none'}")
    duration = project.acquisition_duration
    lines.append(
        "Duration: full route" if duration is None else f"Duration: first {duration.value:g} s"
    )
    commands = speed_commands(project)
    lines.append(
        "Speed commands: none"
        if not commands
        else "Speed commands: " + ", ".join(f"{v:g} m/s @ {t:g} s" for t, v in commands)
    )
    lines.append("All outputs are SYNTHETIC (E0); not real data, not thesis evidence.")
    return ok, "\n".join(lines)


class ProjectTab(QWidget):
    """New/open/save project files, presets, validation and Run/Open-run controls."""

    run_requested = Signal(object, object)
    """``(InertialProject, output_root: Path)``."""
    open_run_requested = Signal(object)
    """``run_root: Path`` of a finished ``run_single`` directory."""
    cancel_requested = Signal()
    dirty_changed = Signal(bool)
    project_changed = Signal(object)
    """The shown ``InertialProject`` (after a load, an editor change, an undo or a redo)."""
    loaded = Signal()
    """A different project was opened, created or loaded from a preset (new undo history)."""
    saved = Signal()

    def __init__(self, data_root: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data_root = data_root
        self.settings = settings()
        self.project: InertialProject = default_project()
        self.path: Path | None = None
        self.dirty = False
        self.file_label = QLabel()
        new = QPushButton("New")
        new.setToolTip("Start from the default project (spec §7).")
        new.clicked.connect(self.new_project)
        open_ = QPushButton("Open…")
        open_.setToolTip("Open a *.thesisim.yaml project.")
        open_.clicked.connect(self.open_dialog)
        save = QPushButton("Save")
        save.setToolTip("Save the project (Ctrl+S).")
        save.clicked.connect(self.save)
        save_as = QPushButton("Save as…")
        save_as.clicked.connect(self.save_as)
        files = QHBoxLayout()
        for b in (new, open_, save, save_as):
            files.addWidget(b)
        files.addStretch(1)
        self.recent = QListWidget()
        self.recent.setToolTip("Recent projects; double-click to open.")
        self.recent.itemDoubleClicked.connect(lambda item: self.open_path(Path(item.text())))
        self.presets = QListWidget()
        self.presets.setToolTip("Presets gallery; double-click to load.")
        for name, duration in PRESETS:
            item = QListWidgetItem(name)
            item.setData(256, duration)
            self.presets.addItem(item)
        self.presets.itemDoubleClicked.connect(self._load_preset)
        self.summary = QTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setToolTip(
            "Configuration validation summary (world checks and project content)."
        )
        run_box = QGroupBox("Run")
        form = QFormLayout(run_box)
        self.full = QCheckBox("Full route")
        self.full.setToolTip("Simulate the whole planned trajectory (several minutes).")
        self.duration = QDoubleSpinBox()
        self.duration.setRange(5.0, 3600.0)
        self.duration.setValue(60.0)
        self.duration.setSuffix(" s")
        self.duration.setToolTip("Acquisition prefix in simulated seconds (5–3600 s).")
        self.full.toggled.connect(lambda on: self.duration.setEnabled(not on))
        self.run_button = QPushButton("Run")
        self.run_button.setToolTip("Run sensors → models → estimators → scoring in the background.")
        self.run_button.clicked.connect(self._run)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.setToolTip(
            "Stop after the current stage; finished bundles stay on disk."
        )
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        self.open_run = QPushButton("Open finished run…")
        self.open_run.setToolTip(
            "Open a run directory with sensors/models/estimation/evaluation bundles."
        )
        self.open_run.clicked.connect(self._open_run)
        self.progress = QProgressBar()
        self.progress.setRange(0, 4)
        self.status = QLabel("Idle.")
        buttons = QHBoxLayout()
        for b in (self.run_button, self.cancel_button, self.open_run):
            buttons.addWidget(b)
        form.addRow(self.full)
        form.addRow("Duration", self.duration)
        form.addRow(buttons)
        form.addRow(self.progress)
        form.addRow(self.status)
        # autosave and crash recovery (M12)
        self.autosave_file = autosave_path()
        self.autosave_interval = QSpinBox()
        self.autosave_interval.setRange(0, 3600)
        self.autosave_interval.setSuffix(" s")
        self.autosave_interval.setSpecialValueText("off")
        self.autosave_interval.setToolTip(
            "Autosave period of unsaved changes [s] (0–3600 s; 0: off), for crash recovery. "
            f"File: {self.autosave_file}"
        )
        stored = self.settings.value(AUTOSAVE_KEY, DEFAULT_AUTOSAVE_S)
        try:
            interval = int(stored)  # type: ignore[call-overload]
        except (TypeError, ValueError):
            interval = DEFAULT_AUTOSAVE_S
        self.autosave_interval.setValue(min(max(interval, 0), 3600))
        self.autosave_interval.valueChanged.connect(self._autosave_interval_changed)
        self.autosave_status = QLabel("Autosave: nothing to save yet.")
        self.autosave_status.setStyleSheet("color: #666666;")
        self.autosave_status.setWordWrap(True)
        note = QWidget()
        nl = QHBoxLayout(note)
        nl.setContentsMargins(0, 0, 0, 0)
        nl.addWidget(QLabel("Autosave every"))
        nl.addWidget(self.autosave_interval)
        nl.addWidget(self.autosave_status, 1)
        self.recovery_box = QFrame()
        self.recovery_box.setFrameShape(QFrame.Shape.StyledPanel)
        self.recovery_box.setStyleSheet("QFrame { background: #fff4d6; }")
        self.recovery_text = QLabel()
        self.recovery_text.setWordWrap(True)
        self.restore_button = QPushButton("Restore")
        self.restore_button.setToolTip("Load the autosaved project (marked unsaved).")
        self.restore_button.clicked.connect(self.restore_autosave)
        self.discard_button = QPushButton("Discard")
        self.discard_button.setToolTip("Delete the autosave file and keep the current project.")
        self.discard_button.clicked.connect(self.discard_autosave)
        rl = QHBoxLayout(self.recovery_box)
        rl.addWidget(self.recovery_text, 1)
        rl.addWidget(self.restore_button)
        rl.addWidget(self.discard_button)
        self.recovery_box.setVisible(False)
        self._recovery: tuple[InertialProject, Path | None] | None = None
        self._recovery_pending = False
        """A recovery offer is shown: autosave is suspended and its file is kept."""
        self._autosave_timer = QTimer(self)
        self._autosave_timer.timeout.connect(self.autosave_now)
        left = QVBoxLayout()
        left.addWidget(QLabel("Presets gallery"))
        left.addWidget(self.presets)
        left.addWidget(QLabel("Recent projects"))
        left.addWidget(self.recent)
        right = QVBoxLayout()
        right.addWidget(QLabel("Validation summary"))
        right.addWidget(self.summary, 1)
        right.addWidget(run_box)
        right.addWidget(note)
        body = QHBoxLayout()
        body.addLayout(left, 1)
        body.addLayout(right, 2)
        layout = QVBoxLayout(self)
        layout.addWidget(self.recovery_box)
        layout.addWidget(self.file_label)
        layout.addLayout(files)
        layout.addLayout(body)
        self._refresh_recent()
        self._refresh()
        self._check_recovery()
        self._autosave_interval_changed(self.autosave_interval.value())

    # ------------------------------------------------------------------ autosave
    def _autosave_interval_changed(self, seconds: int) -> None:
        self.settings.setValue(AUTOSAVE_KEY, int(seconds))
        if seconds > 0:
            self._autosave_timer.start(int(seconds) * 1000)
        else:
            self._autosave_timer.stop()
            self.autosave_status.setText("Autosave is off: unsaved changes are lost in a crash.")

    def autosave_now(self) -> Path | None:
        """Write the unsaved project to the autosave file now; ``None`` if nothing to do.

        Skipped while the project is clean or a recovery offer is still open. A failed
        write is reported inline and retried at the next period.
        """
        if not self.dirty or self._recovery_pending:
            return None
        try:
            path = write_autosave(self.autosave_file, self.current_project(), self.path)
        except (OSError, ThesisimError, ValueError) as exc:
            self.autosave_status.setText(
                f"✗ Autosave failed ({exc}); it is retried at the next period. Save the "
                "project (Ctrl+S) to keep the changes."
            )
            return None
        stamp = datetime.now().strftime("%H:%M:%S")
        self.autosave_status.setText(f"Autosaved at {stamp} (crash recovery copy).")
        return path

    def _remove_autosave(self) -> None:
        if self._recovery_pending:
            return  # the crashed session's copy stays until the user chooses
        try:
            self.autosave_file.unlink(missing_ok=True)
        except OSError as exc:
            self.autosave_status.setText(
                f"✗ Cannot remove the autosave file {self.autosave_file}: {exc}. It may be "
                "offered at the next start; choose Discard then."
            )

    def close_clean(self) -> None:
        """The window closes normally (saved or discarded): remove the autosave file."""
        self._autosave_timer.stop()
        self._remove_autosave()

    def _check_recovery(self) -> None:
        """Offer recovery when an autosave newer than its saved project file exists."""
        path = self.autosave_file
        if not path.is_file():
            return
        try:
            project, saved, stamp = read_autosave(path)
        except (OSError, ValueError, KeyError) as exc:
            self._recovery, self._recovery_pending = None, True
            self.recovery_text.setText(
                f"⚠ An autosave file from an earlier session cannot be read ({exc}); it "
                f"cannot be restored. Discard deletes it: {path}"
            )
            self.restore_button.setEnabled(False)
            self.recovery_box.setVisible(True)
            return
        if saved is not None and saved.is_file() and saved.stat().st_mtime >= path.stat().st_mtime:
            path.unlink(missing_ok=True)  # the project was saved after this copy
            return
        self._recovery, self._recovery_pending = (project, saved), True
        name = str(saved) if saved is not None else "an untitled project"
        self.recovery_text.setText(
            f"⚠ thesisim did not close normally: unsaved changes to {name} were autosaved "
            f"at {stamp} (UTC). Restore loads them (marked unsaved); Discard deletes the copy. "
            "Autosave is paused until you choose."
        )
        self.restore_button.setEnabled(True)
        self.recovery_box.setVisible(True)

    def restore_autosave(self) -> bool:
        """Accept the recovery offer: show the autosaved project, marked unsaved."""
        if self._recovery is None:
            return False
        project, saved = self._recovery
        self._recovery, self._recovery_pending = None, False
        self.recovery_box.setVisible(False)
        self.set_project(project, saved if saved is not None and saved.is_file() else None, True)
        self.full.setChecked(project.acquisition_duration is None)
        self.loaded.emit()
        self.autosave_status.setText("Restored from the autosave; save the project to keep it.")
        return True

    def discard_autosave(self) -> None:
        """Decline the recovery offer and delete the autosave file."""
        self._recovery, self._recovery_pending = None, False
        self.recovery_box.setVisible(False)
        self._remove_autosave()
        if self.dirty:
            self.autosave_now()

    # ------------------------------------------------------------------ state
    def set_project(self, project: InertialProject, path: Path | None, dirty: bool) -> None:
        """Replace the current project (from a file, a preset or a speed command)."""
        self.project, self.path = project, path
        self._set_dirty(dirty)
        if project.acquisition_duration is not None:
            self.full.setChecked(False)
            self.duration.setValue(project.acquisition_duration.value)
        self._refresh()
        self.project_changed.emit(project)

    def _set_dirty(self, dirty: bool) -> None:
        self.dirty = dirty
        if not dirty:  # saved, loaded clean or undone to the saved state
            self._remove_autosave()
        self.dirty_changed.emit(dirty)
        name = str(self.path) if self.path is not None else "untitled project"
        self.file_label.setText(f"<b>{name}</b>{' — unsaved changes ●' if dirty else ''}")

    def _refresh(self) -> None:
        ok, text = validation_summary(self.project)
        self.summary.setPlainText(text)
        self.summary.setStyleSheet("" if ok else "color: #b00020;")
        self.run_button.setEnabled(ok)

    def _refresh_recent(self) -> None:
        self.recent.clear()
        value = self.settings.value("recent", [])
        for entry in value if isinstance(value, list) else [value]:
            if entry:
                self.recent.addItem(str(entry))

    def _remember(self, path: Path) -> None:
        value = self.settings.value("recent", [])
        recent = [str(v) for v in (value if isinstance(value, list) else [value]) if v]
        recent = [str(path)] + [p for p in recent if p != str(path)]
        self.settings.setValue("recent", recent[:8])
        self._refresh_recent()

    def confirm_discard(self) -> bool:
        """Ask before discarding unsaved changes (REQ-GUI-061)."""
        if not self.dirty:
            return True
        answer = QMessageBox.question(
            self,
            "Unsaved changes",
            "The project has unsaved changes. Discard them? Choose No to keep them, then "
            "save with Ctrl+S.",
        )
        return answer == QMessageBox.StandardButton.Yes

    # ------------------------------------------------------------------ actions
    def new_project(self) -> None:
        """Start from the default project."""
        if self.confirm_discard():
            self.set_project(default_project(), None, False)
            self.loaded.emit()

    def _load_preset(self, item: QListWidgetItem) -> None:
        if self.confirm_discard():
            duration = item.data(256)
            self.set_project(with_duration(default_project(), duration), None, True)
            self.loaded.emit()

    def open_dialog(self) -> None:
        """Choose a project file to open."""
        if not self.confirm_discard():
            return
        name, _ = QFileDialog.getOpenFileName(
            self, "Open project", str(self.data_root), f"thesisim project (*{SUFFIX})"
        )
        if name:
            self.open_path(Path(name))

    def open_path(self, path: Path) -> None:
        """Open ``path``; invalid files are reported inline, never crash the GUI."""
        try:
            project = load_inertial_project(path)
        except (ThesisimError, OSError, ValueError) as exc:
            self.summary.setPlainText(
                f"✗ Cannot open {path}:\n{exc}\n\nThe current project is unchanged. Choose a "
                f"*{SUFFIX} file saved by thesisim (File → Open project…), or start from a "
                "preset."
            )
            self.summary.setStyleSheet("color: #b00020;")
            return
        self.set_project(project, path, False)
        self.loaded.emit()
        self._remember(path)

    def save(self) -> bool:
        """Save to the current path, or ask for one (Ctrl+S)."""
        if self.path is None:
            return self.save_as()
        if not self._write(self.path):
            return False
        self._set_dirty(False)
        self.saved.emit()
        return True

    def _write(self, path: Path) -> bool:
        """Write the project; a refused write is reported inline (the project stays dirty)."""
        try:
            save_inertial_project(self.current_project(), path, overwrite=True)
        except (OSError, ThesisimError) as exc:
            self.summary.setPlainText(
                f"✗ Not saved to {path}:\n{exc}\n\nThe changes are still in the window (and "
                "in the autosave copy). Choose another folder with Save as…."
            )
            self.summary.setStyleSheet("color: #b00020;")
            return False
        if self.summary.toPlainText().startswith("✗ Not saved"):
            self._refresh()  # a later save succeeded: show the validation summary again
        return True

    def save_as(self) -> bool:
        """Ask for a path and save there."""
        name, _ = QFileDialog.getSaveFileName(
            self,
            "Save project",
            str(self.data_root / f"project{SUFFIX}"),
            f"thesisim project (*{SUFFIX})",
        )
        if not name:
            return False
        path = Path(name if name.endswith(SUFFIX) else name + SUFFIX)
        if not self._write(path):
            return False
        self.path = path
        self._set_dirty(False)
        self.saved.emit()
        self._remember(path)
        return True

    def current_project(self) -> InertialProject:
        return with_duration(self.project, None if self.full.isChecked() else self.duration.value())

    def run_root(self) -> Path:
        """New timestamped output directory under the data root."""
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        return self.data_root / f"run_{stamp}"

    def _run(self) -> None:
        self.run_requested.emit(self.current_project(), self.run_root())

    def _open_run(self) -> None:
        name = QFileDialog.getExistingDirectory(self, "Open finished run", str(self.data_root))
        if name:
            self.open_run_requested.emit(Path(name))

    def set_running(self, running: bool, message: str = "") -> None:
        """Enable/disable controls while a background run is active."""
        self.run_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        if message:
            self.status.setText(message)

    def set_progress(self, stage: str, index: int, total: int) -> None:
        """Show the current stage."""
        self.progress.setMaximum(total)
        self.progress.setValue(index)
        self.status.setText(
            f"Running stage {index + 1 if index < total else total}/{total}: {stage}"
        )
