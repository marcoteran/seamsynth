"""M11 Results & Figures tab (REQ-GUI-021): metrics tables, figure presets, preview, export.

The tab is a thin view over the headless figure API (``thesisim.figures.registry``:
``figure_specs``, ``skip_reason``, ``generate_figures``, ``FigureOptions``;
``thesisim.figures.sources.load_sources``), so every registered figure appears without a
change here:

- **Source.** A single run directory (``run_single`` root or a batch ``runs/<run_id>/``) or a
  batch directory. The default is the run loaded in the window, else the newer of the latest
  run under the data root and the Batch tab's folder. Loading runs in a worker thread.
- **Metrics table.** A run shows its ``run_metrics.parquet``; a batch shows its aggregate
  ``summary_ci.csv`` (verified against the bundle manifests). Columns sort numerically
  (missing values last); a ``QSortFilterProxyModel`` filters by free text, estimator and
  scope/segment. ``[ORACLE]`` rows are hidden unless *Include oracle arms* is ticked
  (REQ-EST-056; the same switch governs the figures, default off).
- **Figures.** Every registered figure with its applicability (``skip_reason``) and, after a
  generation, its outcome (generated, or skipped/failed with the reason). Preset
  ``paper``/``screen``, estimator subset, output folder (default
  ``<source>/figures/<preset>/``). *Generate selected/all* runs ``generate_figures`` one
  figure at a time in a worker thread, so *Cancel* stops between figures and every finished
  figure is already in ``figures_index.json``. Existing figure files are replaced only after
  an in-tab confirmation.
- **Preview.** The PNG of a generated figure (scaled to the view), its caption draft and a
  summary of its provenance sidecar.
- **Export.** Copies a figure's files (or all generated figures with the index) to a chosen
  folder; existing files are overwritten only after an in-tab confirmation, and protected
  locations (``04_codebase/results/``, ``08_evidence/``) are refused. *Export LaTeX table*
  uses the registered figure number 19 (summary table) and says so when it is absent.

Everything shown is synthetic engineering output (evidence label E0); the synthetic-data
statement stays visible in the tab and nothing here ranks an estimator.
"""

from __future__ import annotations

import csv
import io
import json
import math
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QPersistentModelIndex,
    QSortFilterProxyModel,
    Qt,
    QThread,
    Signal,
)
from PySide6.QtGui import QBrush, QColor, QPixmap, QResizeEvent, QShowEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from thesisim.core.errors import OutputExistsError
from thesisim.figures.captions import SYNTHETIC_STATEMENT
from thesisim.figures.output import protected_reason
from thesisim.figures.registry import (
    INDEX_FILE,
    FigureOptions,
    FigureSetReport,
    FigureSpec,
    default_out_dir,
    figure_specs,
    generate_figures,
    skip_reason,
)
from thesisim.figures.sources import FigureSources, load_sources
from thesisim.figures.style import PRESETS
from thesisim.gui.editors import ERROR_STYLE, OK_STYLE
from thesisim.gui.workers import CallWorker, start_worker
from thesisim.render.scene import SYNTHETIC_BADGE

SCOPE_TEXT = (
    f"{SYNTHETIC_STATEMENT} Tables and figures describe synthetic engineering runs (E0); "
    "values are reported neutrally and no estimator is claimed to be superior, novel or "
    "validated."
)
"""Persistent statement shown at the top of the tab."""
WARN_STYLE = "color: #8a5a00;"
LATEX_TABLE_NUMBER = 19
"""§6.12 number of the summary table (LaTeX booktabs + CSV)."""
FIGURE_COLUMNS = ("No.", "Figure", "Applies to", "Status")
"""Columns of the figure list (the first column carries the selection check box)."""
ALL_ESTIMATORS = "All estimators"
ALL_SCOPES = "All scopes"
MAX_COLUMN_PX = 260
"""Widest initial metrics-table column [px] (the user can widen it)."""
STATUS_COLORS = {"generated": "#1b7f3b", "failed": "#b00020", "exists": "#8a5a00"}


# --------------------------------------------------------------------------- headless helpers
def parse_cell(text: str) -> Any:
    """Typed value of one CSV cell: ``""`` -> ``None``, booleans, integers, floats, text."""
    if text == "":
        return None
    if text in ("True", "False"):
        return text == "True"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def format_cell(value: Any) -> str:
    """Display text of a table value (4 significant digits for floats, ``—`` if missing)."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.4g}"
    return str(value)


def sort_key(value: Any) -> tuple[int, float, str]:
    """Order of table values: numbers ascending, then text, then missing/NaN values."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return (2, 0.0, "")
    if isinstance(value, int | float):
        return (0, float(value), "")
    return (1, 0.0, str(value).casefold())


def latest_run_dir(data_root: Path) -> Path | None:
    """Newest directory under ``data_root`` that holds an ``evaluation/`` stage (a scored run)."""
    if not data_root.is_dir():
        return None
    runs = [p for p in data_root.iterdir() if p.is_dir() and (p / "evaluation").is_dir()]
    if not runs:
        return None
    return max(runs, key=lambda p: ((p / "evaluation").stat().st_mtime_ns, p.name))


def latex_spec() -> FigureSpec | None:
    """The registered summary-table figure (number :data:`LATEX_TABLE_NUMBER`), if any."""
    return next((s for s in figure_specs() if s.number == LATEX_TABLE_NUMBER), None)


def read_figure_index(out_dir: Path) -> dict[str, Any]:
    """Parsed ``figures_index.json`` of ``out_dir`` (empty if absent or unreadable)."""
    path = out_dir / INDEX_FILE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def figure_file_paths(out_dir: Path, figure_id: str) -> list[Path]:
    """Every file of one figure id in ``out_dir`` (``<id>.pdf/.svg/.png/.json/.txt``, ...)."""
    if not out_dir.is_dir():
        return []
    return sorted(p for p in out_dir.glob(f"{figure_id}.*") if p.is_file())


def sidecar_summary(document: dict[str, Any]) -> str:
    """Short human-readable summary of a figure's provenance sidecar."""
    seeds = list(document.get("seeds") or [])
    shown = ", ".join(str(s) for s in seeds[:5]) + (", …" if len(seeds) > 5 else "")
    estimators = list(document.get("estimators") or [])
    oracle = list(document.get("oracle_series") or [])
    dummy = list(document.get("dummy_series") or [])
    commit = document.get("git_commit")
    config_hash = document.get("config_hash")
    lines = [
        f"Figure {document.get('number')} · {document.get('figure_id')} · preset "
        f"{document.get('preset')}",
        f"Evidence label {document.get('evidence_label')} · synthetic: {document.get('synthetic')}",
        f"Runs: {document.get('n_runs')} · samples: {document.get('n_samples') or '—'} · "
        f"seeds ({len(seeds)}): {shown or '—'}",
        f"CI method: {document.get('ci_method') or 'none drawn'}",
        f"Series drawn ({len(estimators)}): {', '.join(estimators) or '—'}",
        "Oracle series: "
        + (", ".join(oracle) if oracle else "none (oracle arms excluded unless selected)"),
        f"Dummy series: {', '.join(dummy) or 'none'}",
        f"Design points: {', '.join(str(d) for d in document.get('design_points') or []) or '—'}",
        f"Sources: {len(document.get('sources') or [])} verified file(s) · config hash "
        f"{str(config_hash)[:12] if config_hash else '—'}",
        f"thesisim {document.get('thesisim_version')} · matplotlib "
        f"{document.get('matplotlib_version')} · git {str(commit)[:12] if commit else 'n/a'}",
    ]
    return "\n".join(lines)


@dataclass(frozen=True)
class LoadedResults:
    """A loaded source with its metrics table.

    Attributes:
        sources: Figure sources of the folder.
        columns: Table column names.
        rows: Table rows (typed values, in ``columns`` order).
        table_source: Which file the table shows.
        note: Why the table is empty, if it is.
    """

    sources: FigureSources
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    table_source: str
    note: str = ""


def load_results(path: Path) -> LoadedResults:
    """Load a run or batch folder and its metrics table (no Qt; runs in a worker thread).

    Raises:
        ConfigError: the folder is not a scored run or a batch, or a file fails verification.
    """
    sources = load_sources(path)
    if not sources.is_batch:
        run = sources.runs[0]
        table, source = sources.read_parquet(run, "evaluation", "run_metrics.parquet")
        columns = tuple(str(c) for c in table.column_names)
        rows = tuple(tuple(r[c] for c in columns) for r in table.to_pylist())
        return LoadedResults(sources, columns, rows, f"{source.relative} (run {run.run_id})")
    if not sources.has_aggregate:
        return LoadedResults(
            sources,
            (),
            (),
            "",
            note="This batch has no aggregate yet: aggregate it in the Batch tab (or run "
            "`thesisim batch aggregate <batch>`) to see aggregate/summary_ci.csv.",
        )
    source = sources.aggregate_file("summary_ci.csv")
    reader = csv.reader(io.StringIO(source.path.read_text(encoding="utf-8")))
    lines = list(reader)
    header = tuple(lines[0]) if lines else ()
    body = tuple(tuple(parse_cell(c) for c in line) for line in lines[1:] if line)
    return LoadedResults(sources, header, body, f"{source.relative} (batch aggregate)")


@dataclass
class FigureRunResult:
    """Outcome of one generation request of the tab (one ``generate_figures`` call per figure).

    Attributes:
        out_dir: Output folder.
        requested: Spec ids requested, in order.
        reports: One report per processed figure.
        clashes: Spec ids whose files already existed (nothing of them written).
        cancelled: The request was cancelled before every figure was processed.
    """

    out_dir: Path
    requested: tuple[str, ...]
    reports: list[FigureSetReport] = field(default_factory=list)
    clashes: list[str] = field(default_factory=list)
    cancelled: bool = False

    @property
    def processed(self) -> tuple[str, ...]:
        """Spec ids processed (generated, skipped, failed or clashing)."""
        done = {g.spec_id for r in self.reports for g in r.generated}
        done |= {s.spec_id for r in self.reports for s in r.skipped}
        done |= set(self.clashes)
        return tuple(s for s in self.requested if s in done)


class FigureWorker(CallWorker):
    """Generates figures one at a time in its own ``QThread``; cancellable between figures.

    ``progress(spec id, index, total)`` is emitted before each figure.
    """

    progress = Signal(str, int, int)

    def __init__(
        self,
        source: Path,
        spec_ids: Sequence[str],
        *,
        preset: str,
        out_dir: Path,
        options: FigureOptions,
        force: bool,
    ) -> None:
        super().__init__(self._execute)
        self.source, self.spec_ids = source, tuple(spec_ids)
        self.preset, self.out_dir, self.options, self.force = preset, out_dir, options, force
        self._cancel = False

    def cancel(self) -> None:
        """Process no further figure (the current one finishes)."""
        self._cancel = True

    @property
    def cancel_requested(self) -> bool:
        """Whether :meth:`cancel` was called."""
        return self._cancel

    def _execute(self) -> FigureRunResult:
        result = FigureRunResult(self.out_dir, self.spec_ids)
        for i, spec_id in enumerate(self.spec_ids):
            if self._cancel:
                result.cancelled = True
                break
            self.progress.emit(spec_id, i, len(self.spec_ids))
            try:
                report = generate_figures(
                    self.source,
                    preset=self.preset,
                    out_dir=self.out_dir,
                    only=[spec_id],
                    include_oracle=self.options.include_oracle,
                    force=self.force,
                    options=self.options,
                )
            except OutputExistsError:
                result.clashes.append(spec_id)
                continue
            result.reports.append(report)
        self.progress.emit("done", len(self.spec_ids), len(self.spec_ids))
        return result


# --------------------------------------------------------------------------- Qt models
class MetricsModel(QAbstractTableModel):
    """Read-only table of typed rows; ``Qt.UserRole`` returns the raw value."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.columns: tuple[str, ...] = ()
        self.rows: tuple[tuple[Any, ...], ...] = ()

    def set_table(self, columns: Sequence[str], rows: Sequence[tuple[Any, ...]]) -> None:
        """Replace the table."""
        self.beginResetModel()
        self.columns, self.rows = tuple(columns), tuple(rows)
        self.endResetModel()

    def column(self, name: str) -> int | None:
        """Index of column ``name`` (``None`` if absent)."""
        return self.columns.index(name) if name in self.columns else None

    def raw(self, row: int, column: int) -> Any:
        """Typed value of a cell."""
        return self.rows[row][column] if column < len(self.rows[row]) else None

    def rowCount(  # noqa: N802 (Qt API)
        self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()
    ) -> int:
        """Rows (0 under a valid parent: the model is flat)."""
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(  # noqa: N802 (Qt API)
        self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()
    ) -> int:
        """Columns."""
        return 0 if parent.isValid() else len(self.columns)

    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        """Display text, raw value (``UserRole``) or alignment of a cell."""
        if not index.isValid():
            return None
        value = self.raw(index.row(), index.column())
        if role == Qt.ItemDataRole.DisplayRole:
            return format_cell(value)
        if role == Qt.ItemDataRole.UserRole:
            return value
        if role == Qt.ItemDataRole.ToolTipRole:
            return repr(value) if isinstance(value, float) else format_cell(value)
        if role == Qt.ItemDataRole.TextAlignmentRole and isinstance(value, int | float):
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def headerData(  # noqa: N802 (Qt API)
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        """Column names (horizontal) and row numbers (vertical)."""
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return self.columns[section] if 0 <= section < len(self.columns) else None
        return str(section + 1)


class MetricsFilter(QSortFilterProxyModel):
    """Text / estimator / scope filter, oracle-row switch and typed sorting of a MetricsModel."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.text = ""
        self.estimator: str | None = None
        self.scope: str | None = None
        self.show_oracle = False

    def metrics(self) -> MetricsModel:
        """The source model."""
        model = self.sourceModel()
        assert isinstance(model, MetricsModel)
        return model

    def set_criteria(
        self,
        *,
        text: str | None = None,
        estimator: str | None | bool = False,
        scope: str | None | bool = False,
        show_oracle: bool | None = None,
    ) -> None:
        """Change some criteria (``False``: keep the current estimator/scope) and refilter."""
        if text is not None:
            self.text = text.strip().casefold()
        if not isinstance(estimator, bool):
            self.estimator = estimator
        if not isinstance(scope, bool):
            self.scope = scope
        if show_oracle is not None:
            self.show_oracle = show_oracle
        self.invalidateFilter()

    def filterAcceptsRow(  # noqa: N802 (Qt API)
        self, source_row: int, source_parent: QModelIndex | QPersistentModelIndex
    ) -> bool:
        """Whether a source row passes every criterion."""
        model = self.metrics()
        row = model.rows[source_row]
        oracle = model.column("oracle")
        if not self.show_oracle and oracle is not None and row[oracle] is True:
            return False
        estimator = model.column("estimator")
        if (
            self.estimator is not None
            and estimator is not None
            and row[estimator] != self.estimator
        ):
            return False
        scope = model.column("scope")
        if self.scope is not None and scope is not None and str(row[scope]) != self.scope:
            return False
        if self.text:
            return any(self.text in format_cell(v).casefold() for v in row)
        return True

    def lessThan(  # noqa: N802 (Qt API)
        self,
        source_left: QModelIndex | QPersistentModelIndex,
        source_right: QModelIndex | QPersistentModelIndex,
    ) -> bool:
        """Typed comparison (numbers numerically; missing values last)."""
        model = self.metrics()
        left = model.raw(source_left.row(), source_left.column())
        right = model.raw(source_right.row(), source_right.column())
        return sort_key(left) < sort_key(right)


class PreviewLabel(QLabel):
    """Shows a PNG scaled to the label, keeping the aspect ratio (rescaled on resize)."""

    def __init__(self) -> None:
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(240, 180)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.image = QPixmap()
        self.path: Path | None = None

    def set_image(self, path: Path | None) -> bool:
        """Show ``path`` (``None`` clears); returns whether an image is shown."""
        self.path = path
        self.image = QPixmap(str(path)) if path is not None and path.is_file() else QPixmap()
        self._rescale()
        if self.image.isNull():
            self.setText(
                "No preview: select a generated figure"
                if path is None
                else f"Cannot read {path.name}: generate the figure again"
            )
        return not self.image.isNull()

    def _rescale(self) -> None:
        if self.image.isNull():
            self.setPixmap(QPixmap())
            return
        self.setPixmap(
            self.image.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt API)
        """Rescale the image to the new size."""
        super().resizeEvent(event)
        self._rescale()


def _label(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    return label


def _choose_folder(parent: QWidget, title: str, start: Path) -> Path | None:
    name = QFileDialog.getExistingDirectory(parent, title, str(start))
    return Path(name) if name else None


# --------------------------------------------------------------------------- the tab
class ResultsTab(QWidget):
    """Results & Figures tab: metrics table, figure generation, preview and export."""

    loaded = Signal(object)
    """``LoadedResults`` of a loaded folder."""
    figures_done = Signal(object)
    """``FigureRunResult`` of a finished (or cancelled) generation."""
    exported = Signal(object)
    """List of the files written by an export."""

    def __init__(
        self,
        data_root: Path,
        *,
        batch_folder: Callable[[], Path | None] | None = None,
        loaded_run: Callable[[], Path | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.data_root = data_root
        """The GUI data root (its newest scored run is a default source)."""
        self.batch_folder = batch_folder
        """Returns the Batch tab's folder (a default source when it holds a batch)."""
        self.loaded_run = loaded_run
        """Returns the root of the run loaded in the window (the preferred default)."""
        self.choose_folder: Callable[[str, Path], Path | None] = lambda title, start: (
            _choose_folder(self, title, start)
        )
        """Asks for a folder (replaceable in tests)."""
        self.results: LoadedResults | None = None
        self.result: FigureRunResult | None = None
        """Outcome of the last generation."""
        self.status: dict[str, str] = {}
        """Figure-list status text per spec id."""
        self._specs: tuple[FigureSpec, ...] = ()
        self._auto_out = True
        self._pending_export: tuple[Path, list[Path]] | None = None
        self._pending_replace: list[str] = []
        self._latex_after: FigureSpec | None = None
        self._load_thread: QThread | None = None
        self._load_worker: CallWorker | None = None
        self._thread: QThread | None = None
        self._worker: FigureWorker | None = None
        self._build()
        self._update_buttons()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        top = QHBoxLayout()
        badge = QLabel(f"  {SYNTHETIC_BADGE}  ")
        badge.setStyleSheet(
            "background: #b00020; color: white; font-weight: bold; border-radius: 3px;"
        )
        badge.setToolTip("Every table and figure is synthetic (E0); never real or thesis evidence.")
        top.addWidget(badge)
        top.addWidget(QLabel("<b>Results &amp; Figures</b> — metrics, figures and exports"), 1)
        self.scope_label = _label(SCOPE_TEXT)

        source = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("run folder (run_single root, runs/<id>) or batch folder")
        self.path_edit.setToolTip("Run or batch folder; Enter loads it.")
        self.path_edit.returnPressed.connect(self._load_from_field)
        self.browse_button = QPushButton("Open folder…")
        self.browse_button.clicked.connect(self.open_dialog)
        self.latest_button = QPushButton("Latest")
        self.latest_button.setToolTip(
            "Load the run shown in Run & Playback, else the newer of the latest run under the "
            "data root and the Batch tab's batch folder."
        )
        self.latest_button.clicked.connect(self.load_latest)
        self.load_button = QPushButton("Load")
        self.load_button.clicked.connect(self._load_from_field)
        self.oracle = QCheckBox("Include oracle arms")
        self.oracle.setToolTip(
            "Show [ORACLE] upper-bound comparators in the table and draw them in figures. Off "
            "by default (REQ-EST-056); they receive true segment labels and are not estimators."
        )
        self.oracle.toggled.connect(self._oracle_toggled)
        source.addWidget(self.path_edit, 1)
        for widget in (self.browse_button, self.latest_button, self.load_button, self.oracle):
            source.addWidget(widget)
        self.source_label = _label("No results loaded.")

        self.pages = QTabWidget()
        self.pages.addTab(self._metrics_page(), "Metrics table")
        self.pages.addTab(self._figures_page(), "Figures")

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.scope_label)
        layout.addLayout(source)
        layout.addWidget(self.source_label)
        layout.addWidget(self.pages, 1)

    def _metrics_page(self) -> QWidget:
        page = QWidget()
        pl = QVBoxLayout(page)
        row = QHBoxLayout()
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Filter text (any column)")
        self.filter_edit.textChanged.connect(lambda t: self._refilter(text=t))
        self.estimator_combo = QComboBox()
        self.estimator_combo.setToolTip("Show one estimator only.")
        self.estimator_combo.currentIndexChanged.connect(lambda _i: self._combo_changed())
        self.scope_combo = QComboBox()
        self.scope_combo.setToolTip("Show one scope only (overall, a truth segment, ...).")
        self.scope_combo.currentIndexChanged.connect(lambda _i: self._combo_changed())
        row.addWidget(self.filter_edit, 1)
        row.addWidget(self.estimator_combo)
        row.addWidget(self.scope_combo)
        pl.addLayout(row)
        self.model = MetricsModel(self)
        self.proxy = MetricsFilter(self)
        self.proxy.setSourceModel(self.model)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.setToolTip("Click a header to sort (numbers numerically, missing values last).")
        pl.addWidget(self.table, 1)
        self.rows_label = _label("")
        pl.addWidget(self.rows_label)
        return page

    def _figures_page(self) -> QWidget:
        controls = QWidget()
        cl = QVBoxLayout(controls)

        options = QGroupBox("Options")
        ol = QFormLayout(options)
        self.preset = QComboBox()
        self.preset.addItems(list(PRESETS))
        self.preset.setCurrentText("paper")
        self.preset.setToolTip(
            "paper: IEEE sizes, 8-9 pt, 600 dpi PNG; screen: larger text, 200 dpi PNG (GUI and "
            "slides, not a publication preset)."
        )
        self.preset.currentTextChanged.connect(lambda _t: self._preset_changed())
        ol.addRow("Preset", self.preset)
        row = QHBoxLayout()
        self.out_edit = QLineEdit()
        self.out_edit.setToolTip(
            "Output folder (default <source>/figures/<preset>/); never 04_codebase/results/ or "
            "08_evidence/."
        )
        self.out_edit.textEdited.connect(self._out_edited)
        self.out_edit.editingFinished.connect(self._out_changed)
        self.out_edit.textChanged.connect(lambda _t: self._update_buttons())
        self.out_button = QPushButton("…")
        self.out_button.clicked.connect(self.choose_output_dialog)
        row.addWidget(self.out_edit, 1)
        row.addWidget(self.out_button)
        ol.addRow("Output folder", row)
        self.estimators = QListWidget()
        self.estimators.setMaximumHeight(150)
        self.estimators.setToolTip(
            "Estimators drawn in the figures (all ticked: every non-oracle estimator). Oracle "
            "arms appear here only with 'Include oracle arms'."
        )
        ol.addRow("Estimators", self.estimators)
        row = QHBoxLayout()
        self.all_estimators = QPushButton("All")
        self.all_estimators.clicked.connect(lambda: self._check_estimators(True))
        self.no_estimators = QPushButton("None")
        self.no_estimators.clicked.connect(lambda: self._check_estimators(False))
        row.addWidget(self.all_estimators)
        row.addWidget(self.no_estimators)
        row.addStretch(1)
        ol.addRow(row)
        cl.addWidget(options)

        figures = QGroupBox("Figures")
        fl = QVBoxLayout(figures)
        self.figures = QTableWidget(0, len(FIGURE_COLUMNS))
        self.figures.setHorizontalHeaderLabels(FIGURE_COLUMNS)
        self.figures.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.figures.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.figures.verticalHeader().setVisible(False)
        self.figures.horizontalHeader().setStretchLastSection(True)
        self.figures.setMinimumHeight(220)
        self.figures.setToolTip("Tick figures for 'Generate selected'; hover a status for details.")
        fl.addWidget(self.figures)
        row = QHBoxLayout()
        self.generate_button = QPushButton("Generate selected")
        self.generate_button.clicked.connect(self.generate_selected)
        self.generate_all_button = QPushButton("Generate all")
        self.generate_all_button.setToolTip(
            "Every registered figure; inapplicable ones are recorded as skipped with the reason."
        )
        self.generate_all_button.clicked.connect(self.generate_all)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setToolTip("Stop after the figure being drawn.")
        self.cancel_button.clicked.connect(self.cancel)
        for widget in (self.generate_button, self.generate_all_button, self.cancel_button):
            row.addWidget(widget)
        row.addStretch(1)
        fl.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("%v / %m figures")
        fl.addWidget(self.progress)
        self.state_label = _label("")
        fl.addWidget(self.state_label)
        self.replace_frame, self.replace_label, self.replace_button, self.keep_button = (
            self._confirm_frame("Replace them", self.confirm_replace, "Keep", self.keep_existing)
        )
        fl.addWidget(self.replace_frame)
        cl.addWidget(figures)

        export = QGroupBox("Export")
        el = QVBoxLayout(export)
        row = QHBoxLayout()
        self.export_button = QPushButton("Export figure…")
        self.export_button.setToolTip("Copy the previewed figure's files to a folder.")
        self.export_button.clicked.connect(self.export_selected)
        self.export_all_button = QPushButton("Export all…")
        self.export_all_button.setToolTip(
            "Copy every generated figure of the output folder and figures_index.json."
        )
        self.export_all_button.clicked.connect(self.export_all)
        self.latex_button = QPushButton("Export LaTeX table…")
        self.latex_button.setToolTip(
            f"Summary table (figure {LATEX_TABLE_NUMBER}, booktabs LaTeX + CSV): generated if "
            "needed, then copied to a folder."
        )
        self.latex_button.clicked.connect(self.export_latex)
        for widget in (self.export_button, self.export_all_button, self.latex_button):
            row.addWidget(widget)
        row.addStretch(1)
        el.addLayout(row)
        (
            self.export_frame,
            self.export_confirm_label,
            self.overwrite_button,
            self.keep_export_button,
        ) = self._confirm_frame("Overwrite", self.confirm_export, "Keep", self.dismiss_export)
        el.addWidget(self.export_frame)
        self.export_label = _label("")
        el.addWidget(self.export_label)
        cl.addWidget(export)
        cl.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        scroll.setMinimumWidth(460)

        preview = QWidget()
        pl = QVBoxLayout(preview)
        pl.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("<b>Preview</b>"))
        self.generated_list = QComboBox()
        self.generated_list.setToolTip("Figures listed in the output folder's figures_index.json.")
        self.generated_list.currentIndexChanged.connect(lambda _r: self._show_current())
        row.addWidget(self.generated_list, 1)
        pl.addLayout(row)
        self.preview = PreviewLabel()
        details = QTabWidget()
        self.caption = QPlainTextEdit()
        self.caption.setReadOnly(True)
        self.sidecar = QPlainTextEdit()
        self.sidecar.setReadOnly(True)
        details.addTab(self.caption, "Caption draft")
        details.addTab(self.sidecar, "Provenance sidecar")
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.preview)
        split.addWidget(details)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        pl.addWidget(split, 1)

        splitter = QSplitter()
        splitter.addWidget(scroll)
        splitter.addWidget(preview)
        splitter.setStretchFactor(1, 1)
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)
        return page

    def _confirm_frame(
        self, yes: str, on_yes: Callable[[], object], no: str, on_no: Callable[[], object]
    ) -> tuple[QFrame, QLabel, QPushButton, QPushButton]:
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        fl = QVBoxLayout(frame)
        label = _label("")
        label.setStyleSheet(ERROR_STYLE)
        fl.addWidget(label)
        row = QHBoxLayout()
        yes_button, no_button = QPushButton(yes), QPushButton(no)
        yes_button.clicked.connect(on_yes)
        no_button.clicked.connect(on_no)
        row.addWidget(yes_button)
        row.addWidget(no_button)
        row.addStretch(1)
        fl.addLayout(row)
        frame.setVisible(False)
        return frame, label, yes_button, no_button

    # ------------------------------------------------------------------ state
    @property
    def busy(self) -> bool:
        """Whether a load or a generation worker is running."""
        return self._thread is not None or self._load_thread is not None

    @property
    def generating(self) -> bool:
        """Whether a generation worker is running."""
        return self._thread is not None

    @property
    def sources(self) -> FigureSources | None:
        """Sources of the loaded folder."""
        return self.results.sources if self.results is not None else None

    @property
    def output_dir(self) -> Path | None:
        """Output folder of the field (``None`` when empty)."""
        text = self.out_edit.text().strip()
        return Path(text) if text else None

    def _message(self, label: QLabel, text: str, style: str = "") -> None:
        label.setText(text)
        label.setStyleSheet(style)

    def _update_buttons(self) -> None:
        busy, loaded = self.busy, self.results is not None
        for widget in (
            self.path_edit,
            self.browse_button,
            self.latest_button,
            self.load_button,
            self.preset,
            self.out_edit,
            self.out_button,
            self.oracle,
        ):
            widget.setEnabled(not busy)
        ready = loaded and not busy and self.output_dir is not None
        self.generate_button.setEnabled(ready)
        self.generate_all_button.setEnabled(ready)
        self.latex_button.setEnabled(ready)
        self.cancel_button.setEnabled(self.generating)
        has_figures = self.generated_list.count() > 0 and not busy
        self.export_button.setEnabled(has_figures and self.generated_list.currentIndex() >= 0)
        self.export_all_button.setEnabled(has_figures)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 (Qt API)
        """Propose the default source when the tab is first shown (nothing is loaded)."""
        super().showEvent(event)
        if not self.path_edit.text().strip() and not self.busy:
            default = self.default_source()
            if default is not None:
                self.path_edit.setText(str(default))
                self._message(self.source_label, f"Press Load to show {default}.")

    # ------------------------------------------------------------------ source
    def default_source(self) -> Path | None:
        """The loaded run, else the newer of the data root's latest run and the batch folder."""
        loaded = self.loaded_run() if self.loaded_run is not None else None
        if loaded is not None and loaded.is_dir():
            return loaded
        candidates: list[tuple[int, Path]] = []
        latest = latest_run_dir(self.data_root)
        if latest is not None:
            candidates.append(((latest / "evaluation").stat().st_mtime_ns, latest))
        batch = self.batch_folder() if self.batch_folder is not None else None
        if batch is not None and (batch / "batch_index.json").is_file():
            candidates.append(((batch / "batch_index.json").stat().st_mtime_ns, batch))
        return max(candidates, key=lambda c: c[0])[1] if candidates else None

    def load_latest(self) -> bool:
        """Load :meth:`default_source` (reports when there is none)."""
        default = self.default_source()
        if default is None:
            self._message(
                self.source_label,
                "✗ No run or batch found: run a project, open a run, or choose a folder.",
                ERROR_STYLE,
            )
            return False
        return self.load(default)

    def open_dialog(self) -> None:
        """Choose a run or batch folder."""
        start = self.data_root if self.data_root.is_dir() else Path.cwd()
        folder = self.choose_folder("Open run or batch folder", start)
        if folder is not None:
            self.load(folder)

    def _load_from_field(self) -> None:
        text = self.path_edit.text().strip()
        if not text:
            self._message(
                self.source_label,
                "✗ No folder given: type a run or batch folder, press Open folder…, or press "
                "Latest.",
                ERROR_STYLE,
            )
            return
        self.load(Path(text))

    def load(self, folder: Path) -> bool:
        """Load ``folder`` (run or batch) and its metrics table in a worker thread.

        Returns:
            Whether loading started.
        """
        if self.busy:
            return False
        self.path_edit.setText(str(folder))
        self._message(self.source_label, f"Loading {folder}…")
        worker = CallWorker(lambda: load_results(folder))
        worker.finished.connect(self._loaded)
        worker.failed.connect(self._load_failed)
        self._load_worker = worker
        self._load_thread = start_worker(worker)
        self._load_thread.finished.connect(self._load_done)
        self._update_buttons()
        return True

    def _load_done(self) -> None:
        self._load_thread, self._load_worker = None, None
        self._update_buttons()

    def _load_failed(self, message: str) -> None:
        self._message(
            self.source_label,
            f"✗ Cannot load: {message} — choose a run folder (run_single root or batch "
            "runs/<run_id>) or a batch folder; the previous selection is unchanged.",
            ERROR_STYLE,
        )

    def _loaded(self, results: LoadedResults) -> None:
        self.results = results
        sources = results.sources
        kind = (
            f"batch ({sources.n_runs} completed run(s), {len(sources.design_points)} design "
            f"point(s), log level {sources.log_level})"
            if sources.is_batch
            else "single run"
        )
        self._message(
            self.source_label,
            f"✓ SYNTHETIC {kind}: {sources.root}"
            + (f" · table: {results.table_source}" if results.table_source else ""),
            OK_STYLE,
        )
        self._fill_table(results)
        self._fill_estimators(sources)
        if self._auto_out:
            self.out_edit.setText(str(default_out_dir(sources, self.preset.currentText())))
        self._pending_replace, self._pending_export = [], None
        self.replace_frame.setVisible(False)
        self.export_frame.setVisible(False)
        self.state_label.setText("")
        self.export_label.setText("")
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self._fill_figures()
        self.refresh_generated()
        self.loaded.emit(results)

    # ------------------------------------------------------------------ metrics table
    def _fill_table(self, results: LoadedResults) -> None:
        self.model.set_table(results.columns, results.rows)
        for combo, column, everything in (
            (self.estimator_combo, "estimator", ALL_ESTIMATORS),
            (self.scope_combo, "scope", ALL_SCOPES),
        ):
            index = self.model.column(column)
            values = sorted(
                {str(r[index]) for r in results.rows if index is not None and r[index] is not None}
            )
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(everything)
            combo.addItems(values)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
        self.proxy.set_criteria(estimator=None, scope=None, show_oracle=self.oracle.isChecked())
        self.table.sortByColumn(-1, Qt.SortOrder.AscendingOrder)
        self.table.resizeColumnsToContents()
        for c in range(self.model.columnCount()):  # long names stay readable in the tooltip
            self.table.setColumnWidth(c, min(self.table.columnWidth(c), MAX_COLUMN_PX))
        self._count_rows(results.note)

    def _combo_changed(self) -> None:
        estimator = self.estimator_combo.currentText()
        scope = self.scope_combo.currentText()
        self._refilter(
            estimator=None if estimator in ("", ALL_ESTIMATORS) else estimator,
            scope=None if scope in ("", ALL_SCOPES) else scope,
        )

    def _refilter(self, **criteria: Any) -> None:
        self.proxy.set_criteria(**criteria)
        self._count_rows(self.results.note if self.results is not None else "")

    def _count_rows(self, note: str = "") -> None:
        total, shown = self.model.rowCount(), self.proxy.rowCount()
        oracle = self.model.column("oracle")
        hidden = (
            sum(1 for r in self.model.rows if r[oracle] is True)
            if oracle is not None and not self.oracle.isChecked()
            else 0
        )
        text = f"Showing {shown} of {total} row(s)"
        if hidden:
            text += f"; {hidden} [ORACLE] row(s) hidden (tick 'Include oracle arms')"
        self._message(
            self.rows_label, f"{note} {text}." if note else f"{text}.", WARN_STYLE if note else ""
        )

    def visible_rows(self) -> list[dict[str, Any]]:
        """Rows currently shown, in view order, as ``{column: value}``."""
        out: list[dict[str, Any]] = []
        for r in range(self.proxy.rowCount()):
            source = self.proxy.mapToSource(self.proxy.index(r, 0)).row()
            out.append(dict(zip(self.model.columns, self.model.rows[source], strict=False)))
        return out

    def _oracle_toggled(self, on: bool) -> None:
        self.proxy.set_criteria(show_oracle=on)
        self._count_rows(self.results.note if self.results is not None else "")
        for i in range(self.estimators.count()):
            item = self.estimators.item(i)
            if item.data(Qt.ItemDataRole.UserRole + 1):
                item.setHidden(not on)

    # ------------------------------------------------------------------ figure options
    def _fill_estimators(self, sources: FigureSources) -> None:
        self.estimators.clear()
        for info in sources.estimators:
            tags = " [DUMMY]" if info.dummy else ""
            item = QListWidgetItem(f"{info.name}{tags}")
            item.setData(Qt.ItemDataRole.UserRole, info.name)
            item.setData(Qt.ItemDataRole.UserRole + 1, info.oracle)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.estimators.addItem(item)
            item.setHidden(info.oracle and not self.oracle.isChecked())

    def _check_estimators(self, on: bool) -> None:
        state = Qt.CheckState.Checked if on else Qt.CheckState.Unchecked
        for i in range(self.estimators.count()):
            self.estimators.item(i).setCheckState(state)

    def selected_estimators(self) -> tuple[str, ...] | None:
        """Ticked, visible estimators; ``None`` when every visible one is ticked."""
        visible = [
            self.estimators.item(i)
            for i in range(self.estimators.count())
            if not self.estimators.item(i).isHidden()
        ]
        ticked = [i for i in visible if i.checkState() == Qt.CheckState.Checked]
        if len(ticked) == len(visible):
            return None
        return tuple(str(i.data(Qt.ItemDataRole.UserRole)) for i in ticked)

    def figure_options(self) -> FigureOptions:
        """Options of the next generation (oracle switch, estimator subset)."""
        return FigureOptions(
            include_oracle=self.oracle.isChecked(), estimators=self.selected_estimators()
        )

    def _out_edited(self, _text: str) -> None:
        self._auto_out = False

    def _out_changed(self) -> None:
        if self.sources is not None and not self.busy:
            self._fill_figures()
            self.refresh_generated()

    def _preset_changed(self) -> None:
        sources = self.sources
        if self._auto_out and sources is not None:
            self.out_edit.setText(str(default_out_dir(sources, self.preset.currentText())))
            self._fill_figures()
            self.refresh_generated()

    def choose_output_dialog(self) -> None:
        """Choose the output folder."""
        current = self.output_dir
        start = current if current is not None and current.is_dir() else self.data_root
        folder = self.choose_folder("Figure output folder", start)
        if folder is not None:
            self._auto_out = False
            self.out_edit.setText(str(folder))
            self._fill_figures()
            self.refresh_generated()

    # ------------------------------------------------------------------ figure list
    def _index_by_spec(self) -> dict[str, list[dict[str, Any]]]:
        out = self.output_dir
        index = read_figure_index(out) if out is not None else {}
        by_spec: dict[str, list[dict[str, Any]]] = {}
        for entry in index.get("generated", []):
            if isinstance(entry, dict) and "spec" in entry:
                by_spec.setdefault(str(entry["spec"]), []).append(entry)
        return by_spec

    def _fill_figures(self) -> None:
        """List every registered figure with its applicability and existing output."""
        sources = self.sources
        try:
            self._specs = figure_specs()
        except Exception as exc:  # noqa: BLE001 - a broken figure module never crashes the GUI
            self._specs = ()
            self._message(
                self.state_label, f"✗ Figure registry unavailable: {type(exc).__name__}: {exc}"
            )
            self.state_label.setStyleSheet(ERROR_STYLE)
        existing = self._index_by_spec()
        checked: set[str] = set()
        for r in range(self.figures.rowCount()):
            item = self.figures.item(r, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                checked.add(str(item.data(Qt.ItemDataRole.UserRole)))
        self.status = {}
        self.figures.setRowCount(len(self._specs))
        for r, spec in enumerate(self._specs):
            reason = skip_reason(spec, sources) if sources is not None else None
            if spec.id in existing:
                status = f"generated ({len(existing[spec.id])} figure(s) in the output folder)"
            elif reason is not None:
                status = reason
            else:
                status = "applicable"
            self.status[spec.id] = status
            number = QTableWidgetItem(str(spec.number))
            number.setData(Qt.ItemDataRole.UserRole, spec.id)
            number.setFlags(number.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            number.setCheckState(
                Qt.CheckState.Checked if spec.id in checked else Qt.CheckState.Unchecked
            )
            title = QTableWidgetItem(f"{spec.id}: {spec.title}")
            title.setToolTip(spec.description or spec.title)
            self.figures.setItem(r, 0, number)
            self.figures.setItem(r, 1, title)
            self.figures.setItem(r, 2, QTableWidgetItem(spec.applies_to))
            self._set_status(r, status)
        self.figures.resizeColumnsToContents()

    def _set_status(self, row: int, text: str) -> None:
        item = QTableWidgetItem(text)
        item.setToolTip(text)
        key = text.split(" ", 1)[0].rstrip(":")
        if key in STATUS_COLORS:
            item.setForeground(QBrush(QColor(STATUS_COLORS[key])))
        self.figures.setItem(row, 3, item)

    def _row_of(self, spec_id: str) -> int | None:
        for r, spec in enumerate(self._specs):
            if spec.id == spec_id:
                return r
        return None

    def figure_status(self, key: int | str) -> str:
        """Status text of a figure (by number or spec id; ``""`` if unknown)."""
        for spec in self._specs:
            if spec.id == key or (isinstance(key, int) and spec.number == key):
                return self.status.get(spec.id, "")
        return ""

    def set_checked(self, keys: Sequence[int | str]) -> None:
        """Tick exactly the figures given by number or spec id."""
        wanted = {str(k) for k in keys}
        for r, spec in enumerate(self._specs):
            item = self.figures.item(r, 0)
            on = spec.id in wanted or str(spec.number) in wanted
            if item is not None:
                item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    def checked_specs(self) -> list[str]:
        """Spec ids of the ticked figures, in list order."""
        out: list[str] = []
        for r, spec in enumerate(self._specs):
            item = self.figures.item(r, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                out.append(spec.id)
        return out

    # ------------------------------------------------------------------ generation
    def generate_selected(self) -> bool:
        """Generate the ticked figures (or the highlighted row when none is ticked)."""
        specs = self.checked_specs()
        if not specs:
            row = self.figures.currentRow()
            if 0 <= row < len(self._specs):
                specs = [self._specs[row].id]
        if not specs:
            self._message(
                self.state_label,
                "✗ No figure selected: tick at least one figure (or press Generate all).",
                ERROR_STYLE,
            )
            return False
        return self.generate(specs)

    def generate_all(self) -> bool:
        """Generate every registered figure (inapplicable ones are recorded as skipped)."""
        return self.generate([s.id for s in self._specs])

    def generate(self, spec_ids: Sequence[str], *, force: bool = False) -> bool:
        """Generate ``spec_ids`` into the output folder in a worker thread.

        Args:
            spec_ids: Registered figure ids.
            force: Replace existing files (only after the in-tab confirmation).

        Returns:
            Whether generation started.
        """
        sources, out = self.sources, self.output_dir
        if sources is None or out is None or self.busy or not spec_ids:
            return False
        reason = protected_reason(out)
        if reason is not None:
            self._message(self.state_label, f"✗ {reason}", ERROR_STYLE)
            return False
        options = self.figure_options()
        if options.estimators is not None and not options.estimators:
            self._message(
                self.state_label,
                "✗ No estimator selected: tick at least one estimator (or press All).",
                ERROR_STYLE,
            )
            return False
        worker = FigureWorker(
            sources.root,
            spec_ids,
            preset=self.preset.currentText(),
            out_dir=out,
            options=options,
            force=force,
        )
        worker.progress.connect(self._progress)
        worker.finished.connect(self._generated)
        worker.failed.connect(self._failed)
        self.result = None
        self.replace_frame.setVisible(False)
        self.progress.setRange(0, len(spec_ids))
        self.progress.setValue(0)
        self._worker = worker
        self._thread = start_worker(worker)
        self._thread.finished.connect(self._thread_done)
        self._message(
            self.state_label, f"Generating {len(spec_ids)} figure(s) into {out} in the background…"
        )
        self._update_buttons()
        return True

    def cancel(self) -> None:
        """Stop after the figure being drawn (finished figures stay in the index)."""
        if self._worker is None:
            return
        self._worker.cancel()
        self.cancel_button.setEnabled(False)
        self._message(self.state_label, "Cancelling after the current figure…", WARN_STYLE)

    def _progress(self, spec_id: str, index: int, total: int) -> None:
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(index)
        if spec_id != "done":
            self._message(self.state_label, f"Figure {index + 1} / {total}: {spec_id}…")

    def _generated(self, result: FigureRunResult) -> None:
        self.result = result
        for report in result.reports:
            figures: dict[str, list[str]] = {}
            for g in report.generated:
                figures.setdefault(g.spec_id, []).append(g.figure_id)
            for spec_id, ids in figures.items():
                self._update_status(spec_id, f"generated: {', '.join(ids)}")
            for s in report.skipped:
                failed = s.status == "failed" and not s.reason.startswith("failed")
                self._update_status(s.spec_id, f"failed: {s.reason}" if failed else s.reason)
        for spec_id in result.clashes:
            self._update_status(spec_id, "exists: files already in the output folder")
        processed = set(result.processed)
        for spec_id in result.requested:
            if spec_id not in processed:
                self._update_status(spec_id, "not generated (cancelled)")
        n_gen = sum(len(r.generated) for r in result.reports)
        n_skip = sum(1 for r in result.reports for s in r.skipped if s.status == "skipped")
        n_fail = sum(1 for r in result.reports for s in r.skipped if s.status == "failed")
        summary = f"{n_gen} figure file set(s) written, {n_skip} skipped, {n_fail} failed" + (
            f", {len(result.clashes)} kept (files exist)" if result.clashes else ""
        )
        if result.cancelled:
            self._message(
                self.state_label,
                f"Cancelled: {summary}; {len(result.requested) - len(processed)} figure(s) not "
                "processed.",
                WARN_STYLE,
            )
        elif n_fail:
            self._message(self.state_label, f"⚠ {summary} (see the status column).", WARN_STYLE)
        else:
            self._message(self.state_label, f"✓ SYNTHETIC figures (E0): {summary}.", OK_STYLE)
        if result.clashes:
            self._pending_replace = list(result.clashes)
            self.replace_label.setText(
                f"{len(result.clashes)} figure(s) already have files in {result.out_dir} "
                f"({', '.join(result.clashes)}). Replace them? Nothing of them was written."
            )
            self.replace_frame.setVisible(True)
        self.refresh_generated()
        self.figures_done.emit(result)
        latex = self._latex_after
        self._latex_after = None
        if latex is not None and not result.cancelled:
            self._export_latex_files(latex)

    def _update_status(self, spec_id: str, text: str) -> None:
        self.status[spec_id] = text
        row = self._row_of(spec_id)
        if row is not None:
            self._set_status(row, text)

    def _failed(self, message: str) -> None:
        self._latex_after = None
        self._fill_figures()  # figures written before the error stay listed
        self.refresh_generated()
        self._message(
            self.state_label,
            f"✗ Figures not generated: {message} — figures written before the error stay "
            "listed; fix the cause and generate the rest again.",
            ERROR_STYLE,
        )

    def _thread_done(self) -> None:
        self._thread, self._worker = None, None
        self._update_buttons()

    def confirm_replace(self) -> bool:
        """Confirmed in the tab: regenerate the clashing figures, replacing their files."""
        specs, self._pending_replace = self._pending_replace, []
        self.replace_frame.setVisible(False)
        return self.generate(specs, force=True) if specs else False

    def keep_existing(self) -> None:
        """Keep the existing figure files (they stay previewable)."""
        self._pending_replace = []
        self.replace_frame.setVisible(False)
        self._message(self.state_label, "Existing figure files kept.", "")

    # ------------------------------------------------------------------ preview
    def generated_ids(self) -> list[str]:
        """Figure ids listed as generated in the output folder's index."""
        return [str(self.generated_list.itemData(i)) for i in range(self.generated_list.count())]

    def current_figure(self) -> str | None:
        """Figure id shown in the preview (``None`` if none)."""
        index = self.generated_list.currentIndex()
        return str(self.generated_list.itemData(index)) if index >= 0 else None

    def refresh_generated(self) -> None:
        """Re-read ``figures_index.json`` of the output folder into the preview list."""
        keep = self.current_figure()
        entries = sorted(
            (e for group in self._index_by_spec().values() for e in group),
            key=lambda e: (int(e.get("number") or 0), str(e.get("figure_id", ""))),
        )
        self.generated_list.blockSignals(True)
        self.generated_list.clear()
        for i, entry in enumerate(entries):
            figure_id = str(entry.get("figure_id", ""))
            self.generated_list.addItem(f"{entry.get('number')} · {figure_id}", figure_id)
            self.generated_list.setItemData(
                i, str(entry.get("title", "")), Qt.ItemDataRole.ToolTipRole
            )
        ids = self.generated_ids()
        self.generated_list.setCurrentIndex(ids.index(keep) if keep in ids else (0 if ids else -1))
        self.generated_list.blockSignals(False)
        self._show_current()
        self._update_buttons()

    def select_figure(self, figure_id: str) -> bool:
        """Preview ``figure_id`` (returns whether it is listed)."""
        ids = self.generated_ids()
        if figure_id not in ids:
            return False
        self.generated_list.setCurrentIndex(ids.index(figure_id))
        self._show_current()
        return True

    def _show_current(self) -> None:
        figure_id, out = self.current_figure(), self.output_dir
        if figure_id is None or out is None:
            self.preview.set_image(None)
            self.caption.setPlainText("")
            self.sidecar.setPlainText("")
            self._update_buttons()
            return
        self.preview.set_image(out / f"{figure_id}.png")
        caption = out / f"{figure_id}.txt"
        self.caption.setPlainText(
            caption.read_text(encoding="utf-8") if caption.is_file() else "(no caption file)"
        )
        sidecar = out / f"{figure_id}.json"
        try:
            document = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.sidecar.setPlainText("(no readable sidecar)")
        else:
            self.sidecar.setPlainText(
                sidecar_summary(document) if isinstance(document, dict) else "(invalid sidecar)"
            )
        self._update_buttons()

    # ------------------------------------------------------------------ export
    def _export_start(self) -> Path:
        out = self.output_dir
        return out.parent if out is not None and out.parent.is_dir() else self.data_root

    def export_selected(self) -> None:
        """Copy the previewed figure's files to a chosen folder."""
        figure_id, out = self.current_figure(), self.output_dir
        if figure_id is None or out is None:
            return
        files = figure_file_paths(out, figure_id)
        folder = self.choose_folder("Export figure to folder", self._export_start())
        if folder is not None:
            self.export_to(folder, files)

    def export_all(self) -> None:
        """Copy every generated figure and ``figures_index.json`` to a chosen folder."""
        out = self.output_dir
        if out is None:
            return
        files = [p for f in self.generated_ids() for p in figure_file_paths(out, f)]
        if (out / INDEX_FILE).is_file():
            files.append(out / INDEX_FILE)
        folder = self.choose_folder("Export all figures to folder", self._export_start())
        if folder is not None:
            self.export_to(folder, files)

    def export_to(self, folder: Path, files: Sequence[Path], *, confirmed: bool = False) -> bool:
        """Copy ``files`` into ``folder``; existing files only after the in-tab confirmation.

        Args:
            folder: Destination (created; protected locations and the output folder refused).
            files: Files to copy (flat: the destination keeps the file names).
            confirmed: The overwrite was confirmed in the tab.

        Returns:
            Whether the files were copied (``False``: refused, or waiting for confirmation).
        """
        if not files:
            self._message(
                self.export_label,
                "✗ Nothing to export: no figure file has been generated yet; generate "
                "figures first.",
                ERROR_STYLE,
            )
            return False
        reason = protected_reason(folder)
        if reason is not None:
            self._message(self.export_label, f"✗ {reason}", ERROR_STYLE)
            return False
        target = folder.resolve()
        if any(f.resolve().parent == target for f in files):
            self._message(
                self.export_label,
                "✗ The export folder is the figures' own folder; choose another folder.",
                ERROR_STYLE,
            )
            return False
        existing = [f.name for f in files if (target / f.name).exists()]
        if existing and not confirmed:
            self._pending_export = (folder, list(files))
            self.export_confirm_label.setText(
                f"{len(existing)} file(s) already exist in {target} "
                f"({', '.join(existing[:6])}{', …' if len(existing) > 6 else ''}). Overwrite "
                "them? Nothing was copied."
            )
            self.export_frame.setVisible(True)
            return False
        try:
            target.mkdir(parents=True, exist_ok=True)
            written = []
            for f in files:
                shutil.copyfile(f, target / f.name)
                written.append(target / f.name)
        except OSError as exc:
            self._message(
                self.export_label,
                f"✗ Export failed: {exc} — files copied before the error stay; choose a "
                "writable folder and export again.",
                ERROR_STYLE,
            )
            return False
        self._pending_export = None
        self.export_frame.setVisible(False)
        self._message(
            self.export_label,
            f"✓ Exported {len(written)} SYNTHETIC (E0) file(s) to {target}.",
            OK_STYLE,
        )
        self.exported.emit(written)
        return True

    def confirm_export(self) -> bool:
        """Confirmed in the tab: overwrite the existing files of the pending export."""
        pending, self._pending_export = self._pending_export, None
        self.export_frame.setVisible(False)
        if pending is None:
            return False
        return self.export_to(pending[0], pending[1], confirmed=True)

    def dismiss_export(self) -> None:
        """Keep the existing files: nothing is copied."""
        self._pending_export = None
        self.export_frame.setVisible(False)
        self._message(self.export_label, "Export cancelled; existing files kept.", "")

    def export_latex(self) -> bool:
        """Export the summary table (figure 19): generate it if needed, then copy its files.

        Returns:
            Whether an export or the generation it needs started.
        """
        try:
            spec = latex_spec()
        except Exception as exc:  # noqa: BLE001 - a broken figure module never crashes the GUI
            self._message(self.export_label, f"✗ Figure registry unavailable: {exc}", ERROR_STYLE)
            return False
        if spec is None:
            self._message(
                self.export_label,
                f"✗ The summary table (figure {LATEX_TABLE_NUMBER}, LaTeX + CSV) is not "
                "registered in this thesisim build; nothing to export.",
                ERROR_STYLE,
            )
            return False
        if spec.id in self._index_by_spec():
            return self._export_latex_files(spec)
        self._latex_after = spec
        if not self.generate([spec.id]):
            self._latex_after = None
            return False
        self._message(self.export_label, f"Generating {spec.id} before the export…")
        return True

    def _export_latex_files(self, spec: FigureSpec) -> bool:
        out = self.output_dir
        entries = self._index_by_spec().get(spec.id, [])
        if out is None or not entries:
            self._message(
                self.export_label,
                f"✗ {spec.id} was not generated: {self.status.get(spec.id, 'see the status')}",
                ERROR_STYLE,
            )
            return False
        names = {str(e.get("figure_id")) for e in entries}
        files = sorted(
            {p for name in names for p in figure_file_paths(out, name)}
            | {p for p in out.glob(f"{spec.id}*") if p.is_file()}
        )
        folder = self.choose_folder("Export LaTeX table to folder", self._export_start())
        if folder is None:
            return False
        done = self.export_to(folder, files)
        if done and not any(p.suffix == ".tex" for p in files):
            self._message(
                self.export_label,
                f"{self.export_label.text()} Note: {spec.id} wrote no .tex file in {out}.",
                WARN_STYLE,
            )
        return done

    # ------------------------------------------------------------------ shutdown
    def shutdown(self) -> None:
        """Cancel a generation and wait for the worker threads (window close)."""
        if self._worker is not None:
            self._worker.cancel()
        for thread in (self._thread, self._load_thread):
            if thread is not None:
                thread.wait()
