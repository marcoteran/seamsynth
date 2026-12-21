"""M10 Batch tab (REQ-BAT-001, REQ-GUI-011, REQ-GUI-057): plan, run, resume and aggregate.

The tab is a thin view over the headless batch API (``thesisim.batch.sweep``,
``thesisim.batch.executor``, ``thesisim.batch.aggregate``):

- **Sweep.** A sweep YAML is loaded with ``load_sweep`` (schema errors are shown inline at
  once); ``prepare`` then validates every design point in a worker thread (building the
  base documents takes seconds) and the plan is shown: design kind, design points with their
  factor levels, ``points x N`` runs, the common-random-numbers seed rule and the master seed.
- **Run.** *Start* calls ``run_batch`` in a worker ``QThread``; with more than one worker
  the executor itself runs a ``spawn`` process pool, so the GUI thread only renders. The
  executor's ``progress`` callback is emitted as a Qt signal (queued to the GUI thread); a
  250 ms timer (at most 4 Hz) redraws the counts, elapsed time, ETA and the per-run table,
  which it reads from ``batch_index.json`` only when the index file changed.
- **Cancel / resume.** *Cancel* sets the executor's cancel flag: running runs finish, the
  others stay pending. Starting again on the same folder resumes it (completed runs are
  skipped and reported as "already done"). *Force* discards the folder's runs after an
  in-tab (non-modal) confirmation.
- **Aggregate.** ``aggregate_batch`` runs in a worker; the batch ``report.html`` and the
  folder can then be opened (``QDesktopServices``).

Everything a batch produces is synthetic engineering output (evidence label E0); nothing
here ranks an estimator or calls one superior, novel or validated.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from importlib.resources import files
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QBrush, QColor, QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from thesisim.batch.aggregate import AGGREGATE_DIR, aggregate_batch
from thesisim.batch.executor import (
    INDEX,
    SWEEP_COPY,
    BatchProgress,
    BatchResult,
    BatchStatus,
    RunFunction,
    batch_status,
    read_index,
    run_batch,
)
from thesisim.batch.sweep import (
    SEED_RULE,
    BatchPlan,
    RunDocuments,
    SweepDefinition,
    level_text,
    load_base,
    load_sweep,
    prepare,
    replicate_seed,
)
from thesisim.core.errors import ThesisimError
from thesisim.gui.editors import ERROR_STYLE, OK_STYLE
from thesisim.gui.workers import CallWorker, start_worker
from thesisim.render.scene import SYNTHETIC_BADGE

RUN_COLUMNS = ("Run", "Design point", "Replicate", "Seed", "Status", "Wall [s]", "Error")
"""Columns of the per-run status table."""
REFRESH_MS = 250
"""Redraw period of the progress view while a batch runs [ms] (at most 4 Hz)."""
MAX_TABLE_ROWS = 10_000
"""Rows of the per-run table (larger batches show the first runs; the index has all)."""
MAX_POINT_ROWS = 2_000
"""Rows of the design-point table."""
SEED_PREVIEW = 5
"""Replicate seeds listed in the plan summary."""
WARN_STYLE = "color: #8a5a00;"
STATUS_COLORS = {"done": "#1b7f3b", "failed": "#b00020", "running": "#0072B2"}
"""Text colours of the status cells (pending keeps the theme's colour)."""
SCOPE_TEXT = (
    "SYNTHETIC (E0) engineering batch: every run is a simulation, never real acquisition "
    "data or thesis evidence. Numbers are reported neutrally; no estimator is claimed to be "
    "superior, novel or validated."
)


def example_sweep() -> Path:
    """Path of the shipped example sweep ``thesisim/presets/sweep_example.yaml``."""
    return Path(str(files("thesisim.presets").joinpath("sweep_example.yaml")))


def default_workers() -> int:
    """``min(8, cpu_count - 1)`` worker processes, at least one."""
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def format_duration(seconds: float | None) -> str:
    """``"—"``, ``"42 s"``, ``"3 min 05 s"`` or ``"2 h 07 min"`` for a duration [s]."""
    if seconds is None:
        return "—"
    total = max(0, round(seconds))
    if total < 60:
        return f"{total} s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes} min {secs:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"


def run_row(entry: dict[str, Any]) -> tuple[str, ...]:
    """Cell texts of one index entry, in :data:`RUN_COLUMNS` order."""
    wall = entry.get("wall_s")
    return (
        str(entry.get("run_id", "")),
        str(entry.get("design_point", "")),
        str(entry.get("replicate", "")),
        str(entry.get("seed", "")),
        str(entry.get("status", "")),
        "" if wall is None else f"{float(wall):.1f}",
        str(entry.get("error") or ""),
    )


class BatchWorker(CallWorker):
    """Runs ``run_batch`` in its own ``QThread``; ``progress`` carries ``BatchProgress``.

    The executor polls :meth:`cancel`'s flag before every submission; with ``workers > 1``
    the runs execute in its ``spawn`` process pool, with ``workers == 1`` in this thread.
    """

    progress = Signal(object)

    def __init__(
        self,
        sweep: SweepDefinition,
        output_dir: Path,
        *,
        n_runs: int,
        workers: int,
        force: bool,
        runner: RunFunction | None,
        base: RunDocuments | None,
    ) -> None:
        super().__init__(self._execute)
        self.sweep, self.output_dir = sweep, output_dir
        self.n_runs, self.workers, self.force = n_runs, workers, force
        self.runner, self.base = runner, base
        self._cancel = False

    def cancel(self) -> None:
        """Submit no further run; running runs finish, the rest stays pending."""
        self._cancel = True

    @property
    def cancel_requested(self) -> bool:
        """Whether :meth:`cancel` was called."""
        return self._cancel

    def _execute(self) -> BatchResult:
        return run_batch(
            self.sweep,
            self.output_dir,
            n_runs=self.n_runs,
            workers=self.workers,
            force=self.force,
            progress=self.progress.emit,
            cancelled=lambda: self._cancel,
            runner=self.runner,
            base=self.base,
        )


def _label(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    return label


class BatchTab(QWidget):
    """Batch tab: sweep plan, background batch with progress, cancel/resume, aggregation."""

    batch_finished = Signal(object)
    """``BatchResult`` of a finished (or cancelled) ``run_batch`` call."""
    aggregated = Signal(object)
    """Path of a published ``aggregate`` directory."""

    def __init__(self, output_root: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.output_root = output_root
        """Default parent of batch folders (``<data root>/batch``)."""
        self.runner: RunFunction | None = None
        """Run function handed to ``run_batch`` (``None``: the real ``run_single``)."""
        self.load_base: Callable[[SweepDefinition], RunDocuments] = load_base
        """Loads a sweep's base documents (replaceable, e.g. by a cache in tests)."""
        self.open_url: Callable[[QUrl], bool] = QDesktopServices.openUrl
        """Opens the report or the folder (replaceable in tests)."""
        self.sweep: SweepDefinition | None = None
        self.sweep_path: Path | None = None
        self.plan: BatchPlan | None = None
        self.result: BatchResult | None = None
        self.latest: BatchProgress | None = None
        """Last progress event of the running batch."""
        self._live_dir: Path | None = None
        """Folder of the running (or last run) batch, read by the refresh timer."""
        self._thread: QThread | None = None
        self._worker: BatchWorker | None = None
        self._plan_thread: QThread | None = None
        self._plan_worker: CallWorker | None = None
        self._agg_thread: QThread | None = None
        self._agg_worker: CallWorker | None = None
        self._started = 0.0
        self._event_clock = 0.0
        self._index_mtime: int | None = None
        self._rows: dict[str, int] = {}
        self._cells: list[tuple[str, ...]] = []
        self.timer = QTimer(self)
        self.timer.setInterval(REFRESH_MS)
        self.timer.timeout.connect(self._tick)
        self._build()
        self._update_buttons()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        controls = QWidget()
        cl = QVBoxLayout(controls)

        source = QGroupBox("Sweep definition")
        sl = QVBoxLayout(source)
        row = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("path/to/sweep.yaml")
        self.path_edit.setToolTip("Sweep YAML (schema 1); Enter loads it.")
        self.path_edit.returnPressed.connect(self._load_from_field)
        self.browse_button = QPushButton("Open sweep…")
        self.browse_button.clicked.connect(self.open_dialog)
        row.addWidget(self.path_edit, 1)
        row.addWidget(self.browse_button)
        sl.addLayout(row)
        row = QHBoxLayout()
        self.load_button = QPushButton("Load")
        self.load_button.setToolTip("Load and validate the sweep named in the field.")
        self.load_button.clicked.connect(self._load_from_field)
        self.example_button = QPushButton("Load example sweep")
        self.example_button.setToolTip(
            "thesisim/presets/sweep_example.yaml: one-at-a-time over the canyon GNSS sigma "
            "scale and BLE beacons per building (3 design points)."
        )
        self.example_button.clicked.connect(lambda: self.load_sweep_file(example_sweep()))
        row.addWidget(self.load_button)
        row.addWidget(self.example_button)
        row.addStretch(1)
        sl.addLayout(row)
        self.sweep_status = _label("No sweep loaded.")
        sl.addWidget(self.sweep_status)
        cl.addWidget(source)

        plan = QGroupBox("Plan")
        pl = QVBoxLayout(plan)
        self.plan_label = _label("")
        self.plan_label.setToolTip(SEED_RULE)
        pl.addWidget(self.plan_label)
        self.points = QTableWidget(0, 1)
        self.points.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.points.setMinimumHeight(140)
        self.points.setToolTip("Design points and their factor levels (validated before any run).")
        pl.addWidget(self.points)
        cl.addWidget(plan)

        execution = QGroupBox("Execution")
        el = QFormLayout(execution)
        self.n_runs = QSpinBox()
        self.n_runs.setRange(1, 100_000)
        self.n_runs.setValue(2)
        self.n_runs.setToolTip(
            "Replicates (seeds) per design point; the batch has points × N runs. Increasing "
            "N on resume adds replicates; completed runs keep their seeds."
        )
        self.n_runs.valueChanged.connect(lambda _v: self._show_plan())
        el.addRow("Replicates per point (N)", self.n_runs)
        self.workers = QSpinBox()
        self.workers.setRange(1, max(1, os.cpu_count() or 1))
        self.workers.setValue(default_workers())
        self.workers.setToolTip(
            "Parallel worker processes (spawn). 1 runs the batch in a background thread of "
            "this process. Default min(8, CPUs − 1)."
        )
        el.addRow("Workers", self.workers)
        self.log_level = QComboBox()
        self.log_level.addItems(["summary", "full"])
        self.log_level.setToolTip(
            "summary deletes the heavy per-step Parquet logs after scoring (hashes and the "
            "evaluation bundle stay); full keeps everything. Part of the sweep identity: "
            "resuming with another log level is refused."
        )
        el.addRow("Log level", self.log_level)
        row = QHBoxLayout()
        self.output_edit = QLineEdit()
        self.output_edit.setToolTip(
            "Batch folder. Inside the repository only under data/thesisim (never "
            "04_codebase/results/); an existing batch of the same sweep is resumed."
        )
        self.output_edit.textChanged.connect(lambda _t: self._update_buttons())
        self.output_button = QPushButton("…")
        self.output_button.setToolTip("Choose the batch folder.")
        self.output_button.clicked.connect(self.choose_output_dialog)
        row.addWidget(self.output_edit, 1)
        row.addWidget(self.output_button)
        el.addRow("Output folder", row)
        self.force = QCheckBox("Force: discard the folder's earlier runs")
        self.force.setToolTip("Deletes runs/, base/, aggregate/, the index and frozen sweep first.")
        el.addRow(self.force)
        self.confirm = QFrame()
        self.confirm.setFrameShape(QFrame.Shape.StyledPanel)
        fl = QVBoxLayout(self.confirm)
        self.confirm_label = _label("")
        self.confirm_label.setStyleSheet(ERROR_STYLE)
        fl.addWidget(self.confirm_label)
        row = QHBoxLayout()
        self.confirm_button = QPushButton("Discard and start")
        self.confirm_button.clicked.connect(self.confirm_force)
        self.keep_button = QPushButton("Keep the runs")
        self.keep_button.clicked.connect(self.dismiss_force)
        row.addWidget(self.confirm_button)
        row.addWidget(self.keep_button)
        row.addStretch(1)
        fl.addLayout(row)
        self.confirm.setVisible(False)
        el.addRow(self.confirm)
        row = QHBoxLayout()
        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(self.start)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setToolTip(
            "Submit no further run: running runs finish, the rest stays pending (Start "
            "again on the same folder to resume)."
        )
        self.cancel_button.clicked.connect(self.cancel)
        row.addWidget(self.start_button)
        row.addWidget(self.cancel_button)
        row.addStretch(1)
        el.addRow(row)
        cl.addWidget(execution)

        existing = QGroupBox("Existing batch")
        xl = QVBoxLayout(existing)
        self.open_batch_button = QPushButton("Open existing batch folder…")
        self.open_batch_button.setToolTip(
            "Show the status of a previous batch (from its runs/ and batch_index.json) and "
            "load its frozen sweep, so Start resumes it."
        )
        self.open_batch_button.clicked.connect(self.open_batch_dialog)
        xl.addWidget(self.open_batch_button)
        cl.addWidget(existing)

        aggregate = QGroupBox("Aggregate (Monte Carlo statistics)")
        al = QFormLayout(aggregate)
        self.resamples = QSpinBox()
        self.resamples.setRange(100, 1_000_000)
        self.resamples.setSingleStep(1000)
        self.resamples.setValue(10_000)
        self.resamples.setToolTip("Bootstrap resamples per group and per pair.")
        al.addRow("Bootstrap resamples", self.resamples)
        row = QHBoxLayout()
        self.aggregate_button = QPushButton("Aggregate")
        self.aggregate_button.setToolTip(
            "aggregate_batch: per-run metrics, bootstrap CIs, paired Wilcoxon/Holm and "
            "Friedman/Nemenyi files and report.md/report.html (completed runs only)."
        )
        self.aggregate_button.clicked.connect(self.aggregate)
        self.report_button = QPushButton("Open report")
        self.report_button.clicked.connect(self.open_report)
        self.folder_button = QPushButton("Open folder")
        self.folder_button.clicked.connect(self.open_folder)
        row.addWidget(self.aggregate_button)
        row.addWidget(self.report_button)
        row.addWidget(self.folder_button)
        row.addStretch(1)
        al.addRow(row)
        self.aggregate_label = _label("")
        al.addRow(self.aggregate_label)
        cl.addWidget(aggregate)
        cl.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        scroll.setMinimumWidth(460)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        badge = QLabel(f"  {SYNTHETIC_BADGE}  ")
        badge.setStyleSheet(
            "background: #b00020; color: white; font-weight: bold; border-radius: 3px;"
        )
        badge.setToolTip("Every batch output is synthetic (E0); never real or thesis evidence.")
        top.addWidget(badge)
        top.addWidget(QLabel("<b>Batch</b> — sweeps and Monte Carlo replicates"), 1)
        rl.addLayout(top)
        self.scope_label = _label(SCOPE_TEXT)
        rl.addWidget(self.scope_label)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("%v / %m runs")
        rl.addWidget(self.progress)
        self.counts_label = _label("")
        self.time_label = _label("")
        self.state_label = _label("")
        rl.addWidget(self.counts_label)
        rl.addWidget(self.time_label)
        rl.addWidget(self.state_label)
        self.table = QTableWidget(0, len(RUN_COLUMNS))
        self.table.setHorizontalHeaderLabels(RUN_COLUMNS)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setToolTip(
            "Per-run status from batch_index.json (hover an error for its traceback)."
        )
        rl.addWidget(self.table, 1)

        splitter = QSplitter()
        splitter.addWidget(scroll)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        layout = QVBoxLayout(self)
        layout.addWidget(splitter)

    # ------------------------------------------------------------------ state
    @property
    def running(self) -> bool:
        """Whether a batch worker is running."""
        return self._thread is not None

    @property
    def busy(self) -> bool:
        """Whether any worker of the tab (validation, batch, aggregation) is running."""
        return any(t is not None for t in (self._thread, self._plan_thread, self._agg_thread))

    @property
    def output_dir(self) -> Path | None:
        """The output folder of the field (``None`` when empty)."""
        text = self.output_edit.text().strip()
        return Path(text) if text else None

    @property
    def report_path(self) -> Path | None:
        """``aggregate/report.html`` of the output folder, when it exists."""
        out = self.output_dir
        report = None if out is None else out / AGGREGATE_DIR / "report.html"
        return report if report is not None and report.is_file() else None

    def _holds_batch(self) -> bool:
        out = self.output_dir
        return out is not None and (out / INDEX).is_file()

    def _update_buttons(self) -> None:
        running, busy = self.running, self.busy
        self.start_button.setEnabled(self.plan is not None and not busy)
        self.start_button.setText("Resume" if self._holds_batch() else "Start")
        self.start_button.setToolTip(
            "Continue the batch in the output folder: completed runs are skipped, failed and "
            "interrupted runs are redone."
            if self._holds_batch()
            else "Run the planned batch in the background."
        )
        self.cancel_button.setEnabled(running)
        for widget in (
            self.browse_button,
            self.load_button,
            self.example_button,
            self.path_edit,
            self.n_runs,
            self.workers,
            self.log_level,
            self.output_edit,
            self.output_button,
            self.force,
            self.open_batch_button,
        ):
            widget.setEnabled(not busy)
        folder = self.output_dir
        self.aggregate_button.setEnabled(self._holds_batch() and not busy)
        self.report_button.setEnabled(self.report_path is not None and not busy)
        self.folder_button.setEnabled(folder is not None and folder.is_dir())

    def _message(self, label: QLabel, text: str, style: str = "") -> None:
        label.setText(text)
        label.setStyleSheet(style)

    # ------------------------------------------------------------------ sweep
    def open_dialog(self) -> None:
        """Choose a sweep YAML."""
        start = str(self.sweep_path.parent if self.sweep_path else self.output_root)
        name, _ = QFileDialog.getOpenFileName(self, "Open sweep", start, "Sweep (*.yaml *.yml)")
        if name:
            self.load_sweep_file(Path(name))

    def _load_from_field(self) -> None:
        text = self.path_edit.text().strip()
        if not text:
            self._message(
                self.sweep_status,
                "✗ No sweep given: type the path of a sweep YAML, press Open sweep…, or Load "
                "example sweep.",
                ERROR_STYLE,
            )
            return
        self.load_sweep_file(Path(text))

    def load_sweep_file(self, path: Path, *, output: Path | None = None) -> bool:
        """Load ``path`` and validate its plan in the background; errors are shown inline.

        Args:
            path: Sweep YAML.
            output: Batch folder to use; ``None`` selects ``<output root>/<sweep name>``.

        Returns:
            Whether the file parsed (the plan itself is validated asynchronously).
        """
        if self.busy:
            return False
        self.path_edit.setText(str(path))
        try:
            sweep = load_sweep(path)
        except ThesisimError as exc:
            self._invalid(str(exc))
            return False
        self.sweep, self.sweep_path, self.plan = sweep, path, None
        self.log_level.setCurrentText(sweep.log_level)
        self.output_edit.setText(
            str(output if output is not None else self.output_root / sweep.name)
        )
        self._message(self.sweep_status, f"Validating {sweep.name}: building every design point…")
        self.plan_label.setText("")
        self.points.setRowCount(0)
        self._validate(sweep)
        return True

    def _invalid(self, message: str) -> None:
        self.sweep, self.plan = None, None
        self._message(self.sweep_status, f"✗ Invalid sweep: {message}", ERROR_STYLE)
        self.plan_label.setText("")
        self.points.setRowCount(0)
        self._update_buttons()

    def _validate(self, sweep: SweepDefinition) -> None:
        n_runs, loader = self.n_runs.value(), self.load_base
        worker = CallWorker(lambda: prepare(sweep, n_runs, loader(sweep)))
        worker.finished.connect(self._validated)
        worker.failed.connect(self._invalid)
        self._plan_worker = worker
        self._plan_thread = start_worker(worker)
        self._plan_thread.finished.connect(self._plan_done)
        self._update_buttons()

    def _plan_done(self) -> None:
        self._plan_thread, self._plan_worker = None, None
        self._update_buttons()

    def _validated(self, plan: BatchPlan) -> None:
        self.plan = plan
        sweep = plan.sweep
        text = f"✓ Valid sweep {sweep.name} ({plan.sweep_hash[:12]})"
        if sweep.description:
            text += f": {sweep.description}"
        self._message(self.sweep_status, text, OK_STYLE)
        self._show_points(plan)
        self._show_plan()

    def _show_points(self, plan: BatchPlan) -> None:
        names = [f.name for f in plan.sweep.factors]
        self.points.setColumnCount(1 + len(names))
        self.points.setHorizontalHeaderLabels(["Point", *names])
        for c, factor in enumerate(plan.sweep.factors, start=1):
            header = self.points.horizontalHeaderItem(c)
            if header is not None:
                header.setToolTip(factor.description)
        shown = plan.points[:MAX_POINT_ROWS]
        self.points.setRowCount(len(shown))
        for r, point in enumerate(shown):
            self.points.setItem(r, 0, QTableWidgetItem(f"dp{r:03d}"))
            for c, (_name, level) in enumerate(point, start=1):
                self.points.setItem(r, c, QTableWidgetItem(level_text(level)))

    def _show_plan(self) -> None:
        plan = self.plan
        if plan is None:
            return
        n = self.n_runs.value()
        points = len(plan.points)
        seeds = ", ".join(
            f"r{r} → {replicate_seed(plan.master_seed, r)}" for r in range(min(n, SEED_PREVIEW))
        )
        more = ", …" if n > SEED_PREVIEW else ""
        shown = "" if points <= MAX_POINT_ROWS else f" (first {MAX_POINT_ROWS} listed)"
        self.plan_label.setText(
            f"<b>{plan.sweep.design.kind}</b>: {points} design point(s){shown} × N = {n} "
            f"replicate(s) = <b>{points * n} runs</b><br>"
            f"Seeds: common random numbers per replicate (the same run seed for replicate r "
            f"in every design point); batch master seed {plan.master_seed}<br>"
            f"Run seeds: {seeds}{more}"
        )

    # ------------------------------------------------------------------ output
    def choose_output_dialog(self) -> None:
        """Choose the batch folder."""
        name = QFileDialog.getExistingDirectory(self, "Batch folder", str(self.output_root))
        if name:
            self.output_edit.setText(name)

    def open_batch_dialog(self) -> None:
        """Choose a previous batch folder to inspect (and resume)."""
        name = QFileDialog.getExistingDirectory(self, "Open batch folder", str(self.output_root))
        if name:
            self.open_batch(Path(name))

    def open_batch(self, folder: Path) -> bool:
        """Show the status of the batch in ``folder`` and load its frozen sweep.

        Returns:
            Whether ``folder`` holds a readable batch.
        """
        if self.busy:
            return False
        try:
            status = batch_status(folder)
        except ThesisimError as exc:
            self._message(
                self.state_label,
                f"✗ Not a batch folder: {exc} — choose a folder that holds batch_index.json "
                "(written by Start).",
                ERROR_STYLE,
            )
            return False
        if status.n_runs_per_point:
            self.n_runs.setValue(status.n_runs_per_point)  # before validating its plan
        frozen = status.output_dir / SWEEP_COPY
        if frozen.is_file():
            self.load_sweep_file(frozen, output=status.output_dir)
        else:
            self.output_edit.setText(str(status.output_dir))
        self._live_dir = None
        self._show_status(status)
        counts = status.counts
        self._message(
            self.state_label,
            f"Batch {status.sweep_name} ({status.sweep_hash[:12]}): {counts['done']} done, "
            f"{counts['failed']} failed, {counts['pending'] + counts['running']} pending. "
            + ("Start resumes it." if counts["done"] < status.total else "Complete."),
        )
        self._update_buttons()
        return True

    # ------------------------------------------------------------------ run
    def start(self) -> None:
        """Start (or resume) the planned batch; with Force, confirm in the tab first."""
        if self.plan is None or self.busy:
            return
        out = self.output_dir
        if out is None:
            self._message(
                self.state_label,
                "✗ No output folder: choose where the batch is written (the … button or a "
                "typed path), then press Start.",
                ERROR_STYLE,
            )
            return
        if self.force.isChecked() and out.is_dir() and any(out.iterdir()):
            done = 0
            if (out / INDEX).is_file():
                try:
                    done = batch_status(out).counts["done"]
                except ThesisimError:
                    done = 0
            self.confirm_label.setText(
                f"Force discards everything the batch wrote in {out} ({done} completed "
                "run(s), the frozen sweep, the index and the aggregate). This cannot be undone."
            )
            self.confirm.setVisible(True)
            return
        self._launch(force=self.force.isChecked())

    def confirm_force(self) -> None:
        """Confirmed in the tab: discard the folder's runs and start over."""
        self.confirm.setVisible(False)
        self._launch(force=True)

    def dismiss_force(self) -> None:
        """Keep the folder's runs: hide the confirmation and untick Force."""
        self.confirm.setVisible(False)
        self.force.setChecked(False)

    def _launch(self, *, force: bool) -> None:
        plan, out = self.plan, self.output_dir
        if plan is None or out is None or self.busy:
            return
        sweep = plan.sweep
        if self.log_level.currentText() != sweep.log_level:
            sweep = sweep.model_copy(update=dict(log_level=self.log_level.currentText()))
        worker = BatchWorker(
            sweep,
            out,
            n_runs=self.n_runs.value(),
            workers=self.workers.value(),
            force=force,
            runner=self.runner,
            base=plan.base,
        )
        worker.progress.connect(self._progress)
        worker.finished.connect(self._finished)
        worker.failed.connect(self._failed)
        self._live_dir = out.resolve()
        self.result, self.latest = None, None
        self._index_mtime = None
        self._rows, self._cells = {}, []
        self.table.setRowCount(0)
        self.aggregate_label.setText("")
        total = len(plan.points) * self.n_runs.value()
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(0)
        self._started = time.perf_counter()
        self._event_clock = self._started
        self._worker = worker
        self._thread = start_worker(worker)
        self._thread.finished.connect(self._thread_done)
        self._message(
            self.state_label,
            f"Running {total} run(s) with {self.workers.value()} worker(s) in the background…",
        )
        self.counts_label.setText("")
        self.time_label.setText("")
        self.timer.start()
        self._update_buttons()

    def cancel(self) -> None:
        """Ask the batch to stop submitting runs (running runs finish)."""
        if self._worker is None:
            return
        self._worker.cancel()
        self._message(
            self.state_label,
            "Cancelling: running runs finish, the remaining runs stay pending; Start again on "
            "the same folder to resume.",
            WARN_STYLE,
        )
        self.cancel_button.setEnabled(False)

    def _progress(self, event: BatchProgress) -> None:
        self.latest = event
        self._event_clock = time.perf_counter()

    def _tick(self) -> None:
        """Timer slot (≤ 4 Hz): counts, elapsed, ETA and the per-run table."""
        event = self.latest
        if event is not None:
            self._show_counts(event)
        folder = self._live_dir
        if folder is None:
            return
        try:
            mtime = (folder / INDEX).stat().st_mtime_ns
        except OSError:
            return
        if mtime == self._index_mtime:
            return
        try:
            runs = read_index(folder).get("runs", [])
        except ThesisimError:
            return  # being replaced: the next tick reads it
        self._index_mtime = mtime
        self._fill_table(runs)

    def _show_counts(self, event: BatchProgress) -> None:
        self.progress.setRange(0, max(event.total, 1))
        self.progress.setValue(event.done + event.failed)
        skipped = f" · {event.skipped} already done" if event.skipped else ""
        self.counts_label.setText(
            f"{event.done} / {event.total} done · {event.failed} failed · {event.running} "
            f"running · {event.pending} pending{skipped}"
        )
        now = time.perf_counter()
        elapsed = now - self._started if self.running else event.elapsed_s
        eta = None
        if self.running and event.eta_s is not None:
            eta = max(0.0, event.eta_s - (now - self._event_clock))
        last = (
            "" if event.last_run_id is None else f" · last {event.last_run_id} {event.last_status}"
        )
        self.time_label.setText(
            f"Elapsed {format_duration(elapsed)} · ETA "
            f"{format_duration(eta) if self.running else '—'}{last}"
        )

    def _fill_table(self, runs: Sequence[dict[str, Any]]) -> None:
        """Show ``runs`` (index entries); only changed cells are rewritten."""
        shown = list(runs)[:MAX_TABLE_ROWS]
        if len(shown) != len(self._cells):
            self.table.setRowCount(len(shown))
            self._cells = [()] * len(shown)
            self._rows = {}
        for r, entry in enumerate(shown):
            cells = run_row(entry)
            if cells == self._cells[r]:
                continue
            self._cells[r] = cells
            self._rows[cells[0]] = r
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c == 4 and text in STATUS_COLORS:
                    item.setForeground(QBrush(QColor(STATUS_COLORS[text])))
                if c == 6 and text:
                    item.setToolTip(str(entry.get("traceback") or text)[-1500:])
                self.table.setItem(r, c, item)

    def _show_status(self, status: BatchStatus) -> None:
        counts = status.counts
        self.progress.setRange(0, max(status.total, 1))
        self.progress.setValue(counts["done"] + counts["failed"])
        self.counts_label.setText(
            f"{counts['done']} / {status.total} done · {counts['failed']} failed · "
            f"{counts['pending'] + counts['running']} pending "
            f"({status.n_design_points} design point(s) × {status.n_runs_per_point})"
        )
        sessions = len(status.sessions)
        self.time_label.setText(f"{sessions} session(s) recorded in the index")
        self._index_mtime = None
        self._fill_table(sorted(status.runs, key=lambda e: int(e.get("index", 0))))

    def status_of(self, run_id: str) -> str:
        """Status text of ``run_id`` in the per-run table (``""`` when not shown)."""
        row = self._rows.get(run_id)
        return "" if row is None else self._cells[row][4]

    def _finished(self, result: BatchResult) -> None:
        self.result = result
        skipped = f", {result.skipped} already done" if result.skipped else ""
        summary = (
            f"{result.done}/{result.total} done, {result.failed} failed, {result.pending} "
            f"pending{skipped}; {result.executed} executed in {format_duration(result.wall_s)}"
        )
        if result.cancelled:
            self._message(
                self.state_label,
                f"Cancelled: {summary}. The pending runs stay pending; Start again on the "
                "same folder to resume.",
                WARN_STYLE,
            )
        elif result.failed:
            self._message(
                self.state_label,
                f"⚠ Finished with failures: {summary}. Failed runs are retried on resume.",
                WARN_STYLE,
            )
        else:
            self._message(self.state_label, f"✓ SYNTHETIC batch (E0) finished: {summary}", OK_STYLE)
        self.batch_finished.emit(result)

    def _failed(self, message: str) -> None:
        self._message(
            self.state_label,
            f"✗ Batch not run: {message} — completed runs stay on disk; fix the cause and "
            "press Start to resume.",
            ERROR_STYLE,
        )

    def _thread_done(self) -> None:
        self._thread, self._worker = None, None
        self.timer.stop()
        folder = self._live_dir
        if folder is not None and (folder / INDEX).is_file():
            try:
                status = batch_status(folder)
            except ThesisimError:
                status = None
            if status is not None:
                self._fill_table(sorted(status.runs, key=lambda e: int(e.get("index", 0))))
        if self.latest is not None:
            self._show_counts(self.latest)
        self._update_buttons()

    # ------------------------------------------------------------------ aggregate
    def aggregate(self) -> None:
        """Aggregate the completed runs of the batch folder in a background worker."""
        folder = self.output_dir
        if folder is None or self.busy:
            return
        resamples = self.resamples.value()
        worker = CallWorker(lambda: aggregate_batch(folder, n_resamples=resamples))
        worker.finished.connect(self._aggregated)
        worker.failed.connect(
            lambda m: self._message(
                self.aggregate_label,
                f"✗ Aggregation failed: {m} — the runs are unchanged; finish or resume the "
                "batch, then press Aggregate again.",
                ERROR_STYLE,
            )
        )
        self._agg_worker = worker
        self._agg_thread = start_worker(worker)
        self._agg_thread.finished.connect(self._aggregate_done)
        self._message(self.aggregate_label, "Aggregating the completed runs in the background…")
        self._update_buttons()

    def _aggregate_done(self) -> None:
        self._agg_thread, self._agg_worker = None, None
        self._update_buttons()

    def _aggregated(self, path: Path) -> None:
        self._message(
            self.aggregate_label,
            f"✓ SYNTHETIC aggregate (E0): {path} — open the report or the folder.",
            OK_STYLE,
        )
        self.aggregated.emit(path)

    def open_report(self) -> None:
        """Open the batch ``report.html`` with the system browser."""
        report = self.report_path
        if report is not None:
            self.open_url(QUrl.fromLocalFile(str(report)))

    def open_folder(self) -> None:
        """Open the batch folder with the system file manager."""
        folder = self.output_dir
        if folder is not None and folder.is_dir():
            self.open_url(QUrl.fromLocalFile(str(folder)))

    # ------------------------------------------------------------------ shutdown
    def shutdown(self) -> None:
        """Cancel a running batch and wait for every worker thread (window close).

        Running runs are never interrupted, so this waits until they finish.
        """
        if self._worker is not None:
            self._worker.cancel()
        for thread in (self._thread, self._plan_thread, self._agg_thread):
            if thread is not None:
                thread.wait()
