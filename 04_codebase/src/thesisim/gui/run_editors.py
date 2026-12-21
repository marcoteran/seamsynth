"""M9 editor tabs, block 4a: Models and Estimators (REQ-GUI-017, REQ-GUI-018; ADR-065).

Each tab edits its own S4 run document, not the inertial project: the Models tab a
model-run document (``ModelRunProject``), the Estimators tab an estimation document
(``EstimationProject``). Every change calls a headless function of
``thesisim.batch.run_edits`` and emits ``edited(label, new_document)``; the main window pushes
it onto the tab's own undo stack (active while the tab is shown) and hands the document back
through ``set_document``. **Run** (Project tab) runs the inertial project with both edited
documents. The previews (achieved error statistics, RSS-encoding curve, leakage-guard status,
roster check) read configuration only; nothing here trains a model or runs an estimator.
Everything is synthetic E0; dummy models and ``[ORACLE]`` arms are labelled wherever shown.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyqtgraph as pg  # type: ignore[import-untyped]
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from thesisim.batch import project_edits as edits
from thesisim.batch import run_edits as runs
from thesisim.core.errors import ConfigError, OutputExistsError, ThesisimError
from thesisim.estimation.runner import EstimationProject, default_estimation_project
from thesisim.gui.parameter_help import mark_unverified, number_tooltip, parameter_tooltip
from thesisim.models.dummy import STATISTICS, DummyConfig
from thesisim.models.preprocessing import RssEncoding
from thesisim.models.runner import ModelRunProject
from thesisim.sensors.project import InertialProject

ERROR_STYLE = "color: #b00020;"
WARN_STYLE = "color: #8a5a00;"
OK_STYLE = "color: #1b7f3b;"
REFUSED_HINT = (
    "the edit was not applied and the document is unchanged; enter a value in the valid "
    "range (see the field's tooltip)"
)
"""What to do after a refused edit (M12 error-message review)."""
ORACLE_COLOR = QColor("#b00020")
SEVERITY_COLOR = {"error": "#b00020", "warning": "#8a5a00", "ok": "#1b7f3b"}
TIMING_UNITS = {"window_s": " s", "rate_hz": " Hz", "latency_s": " s"}
TIMING_RANGES = {"window_s": (0.01, 600.0), "rate_hz": (0.01, 100.0), "latency_s": (0.0, 60.0)}
TIMING_MEANINGS = {
    "window_s": "causal input window (t − window_s, t] in report (receipt) time",
    "rate_hz": "output rate: outputs at k / rate_hz for k ≥ 1",
    "latency_s": "each output is reported latency_s after its window ends",
}
ENCODING_MEANINGS = {
    "sensitivity_floor_dbm": "sensitivity floor; a missing reading becomes floor − margin",
    "below_floor_margin_db": "margin below the floor written for a missing reading",
    "c_dbm": "normalization level c: (RSS − c)/(−c) for powed, exp((RSS − c)/α) scale",
    "alpha": "scale α of the exponential encoding exp((RSS − c)/α)",
    "beta": "exponent β of the powed encoding ((RSS − c)/(−c))^β",
}


def _spin(low: float, high: float, suffix: str = "", decimals: int = 3) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setDecimals(decimals)
    box.setRange(low, high)
    box.setKeyboardTracking(False)
    if suffix:
        box.setSuffix(suffix)
    return box


class _DocumentTab(QWidget):
    """Common part of the two tabs: the document, inline status and the ``edited`` signal."""

    edited = Signal(str, object)
    """``(label, document)`` of one accepted edit."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.document: Any = None
        self.path: Path | None = None
        self.stale = True
        self._loading = False
        self.status = QLabel("")
        self.status.setWordWrap(True)

    def request(self, label: str, edit: Callable[[Any], Any]) -> bool:
        """Apply ``edit`` headlessly; emit it, or show why it was rejected."""
        if self.document is None or self._loading:
            return False
        try:
            new = edit(self.document)
        except ConfigError as exc:
            self.show_error(f"{exc} — {REFUSED_HINT}")
            self.refresh()
            return False
        if new is self.document or new == self.document:
            return False
        self.edited.emit(label, new)
        return True

    def show_error(self, message: str) -> None:
        """Inline error message (REQ-GUI-060)."""
        self.status.setText(f"✗ {message}")
        self.status.setStyleSheet(ERROR_STYLE)

    def show_ok(self, message: str) -> None:
        """Inline confirmation."""
        self.status.setText(f"✓ {message}")
        self.status.setStyleSheet(OK_STYLE)

    def set_document(self, document: Any) -> None:
        """Show ``document`` (after an edit, an undo, a redo, an open or a reset)."""
        self.document = document
        self.stale = False
        self.refresh()

    def refresh(self) -> None:  # pragma: no cover - overridden
        """Redraw every widget from ``self.document`` without emitting edits."""

    def replace(self, label: str, document: Any) -> None:
        """Replace the whole document as one undoable edit (open, reset, preset)."""
        if self.document is None or document != self.document:
            self.edited.emit(label, document)

    def save_document(self, path: Path, *, overwrite: bool = False) -> bool:
        """Write the document as YAML; ``False`` (with an inline message) on refusal."""
        if self.document is None:
            return False
        try:
            runs.save_document(self.document, path, overwrite=overwrite)
        except (OutputExistsError, OSError) as exc:
            self.show_error(
                f"Not saved: {exc}. Choose another file name or folder (Save…); the "
                "document in the tab is unchanged."
            )
            return False
        self.path = path
        self.show_ok(f"Saved {path.name}")
        return True

    def _save_dialog(self, title: str, pattern: str) -> None:
        name, _ = QFileDialog.getSaveFileName(self, title, str(self.path or ""), pattern)
        if name:
            self.save_document(Path(name), overwrite=True)  # the dialog asked to confirm


# ---------------------------------------------------------------------- models
class ModelsTab(_DocumentTab):
    """Models tab: pretrained packages, dummy editor, preprocessing preview, leakage status."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.run_project: InertialProject | None = None
        self._build()

    def _build(self) -> None:
        left = QWidget()
        ll = QVBoxLayout(left)
        files = QHBoxLayout()
        for text, slot, tip in (
            ("Open…", self.open_dialog, "Open a model-run YAML (thesisim models run file)."),
            ("Save…", lambda: self._save_dialog("Save model run", "*.models.yaml"), "Save."),
            ("Default", self.reset, "Back to the section 7 default dummies (undoable)."),
        ):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            files.addWidget(button)
        ll.addLayout(files)
        self.list = QListWidget()
        self.list.setToolTip(
            "Models of the run, in run order. DUMMY models read truth through "
            "the labelled oracle-error-model channel by design."
        )
        self.list.currentRowChanged.connect(lambda _row: self._show_details())
        ll.addWidget(self.list, 1)
        add = QGroupBox("Add")
        al = QFormLayout(add)
        self.dummy_type = QComboBox()
        self.dummy_type.addItems(list(runs.DUMMY_TYPES))
        self.dummy_type.setToolTip("Default dummy of this type (presets/models.yaml).")
        add_dummy = QPushButton("Add dummy")
        add_dummy.clicked.connect(
            lambda: self.request(
                f"Add {self.dummy_type.currentText()}",
                lambda d: runs.add_dummy(d, self.dummy_type.currentText()),
            )
        )
        row = QHBoxLayout()
        row.addWidget(self.dummy_type, 1)
        row.addWidget(add_dummy)
        al.addRow(row)
        for text, slot, tip in (
            (
                "Add model package…",
                self.add_package_dialog,
                "A pretrained model folder with model_card.yaml (validated before it is added).",
            ),
            (
                "Add kNN matcher…",
                lambda: self.add_matcher_dialog("knn"),
                "Training-free kNN over a radio-map bundle (Radio Map Studio output).",
            ),
            (
                "Add multilateration…",
                lambda: self.add_matcher_dialog("multilateration"),
                "RSS multilateration with the transmitter positions of a radio-map bundle.",
            ),
        ):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            al.addRow(button)
        self.remove_button = QPushButton("Remove selected")
        self.remove_button.clicked.connect(self._remove)
        al.addRow(self.remove_button)
        ll.addWidget(add)
        ll.addWidget(self.status)

        right = QWidget()
        rl = QVBoxLayout(right)
        self.kind_label = QLabel("Select a model.")
        self.kind_label.setWordWrap(True)
        rl.addWidget(self.kind_label)
        # dummy editor
        self.dummy_box = QGroupBox("Dummy error model (oracle-error-model channel)")
        dl = QFormLayout(self.dummy_box)
        self.target_boxes: dict[str, QDoubleSpinBox] = {}
        for statistic in STATISTICS:
            box = _spin(0.0, 1000.0, " m", 3)
            box.setSpecialValueText("— (not targeted)")
            box.setToolTip(
                f"Target horizontal-error {statistic} [m]; 0 clears it. The dummy is "
                "fitted to every given target; the table shows what it achieves."
            )
            box.valueChanged.connect(lambda v, s=statistic: self._target(s, v))
            dl.addRow(statistic, box)
            self.target_boxes[statistic] = box
        self.family = QComboBox()
        self.family.addItems(list(runs.FAMILIES))
        self.family.setToolTip(
            "Family of the error radius; its extra numbers are fixed, not fitted."
        )
        self.family.activated.connect(lambda _i: self._family())
        self.dof = _spin(2.01, 1000.0, "", 2)
        self.dof.setToolTip("Student-t degrees of freedom (> 2).")
        self.outlier_p = _spin(0.0, 0.499, "", 3)
        self.outlier_p.setToolTip("Outlier probability of the gaussian_outlier mixture (0–0.5).")
        self.outlier_scale = _spin(1.0, 100.0, "×", 2)
        self.outlier_scale.setToolTip("Outlier scale of the mixture (> 1).")
        for box in (self.dof, self.outlier_p, self.outlier_scale):
            box.valueChanged.connect(lambda _v: self._family())
        dl.addRow("family", self.family)
        dl.addRow("Student-t dof", self.dof)
        dl.addRow("outlier probability", self.outlier_p)
        dl.addRow("outlier scale", self.outlier_scale)
        self.validation = QTableWidget(0, 5)
        self.validation.setHorizontalHeaderLabels(
            ["statistic", "target m", "analytic m", "Monte Carlo m", "rel. error"]
        )
        self.validation.setToolTip(
            "Target versus achieved statistics (fixed-seed Monte Carlo); "
            "nothing is trained (REQ-MDL-043)."
        )
        dl.addRow(self.validation)
        rl.addWidget(self.dummy_box)
        # timing
        self.timing_box = QGroupBox("Timing")
        tl = QFormLayout(self.timing_box)
        self.timing: dict[str, QDoubleSpinBox] = {}
        for field in runs.TIMING_FIELDS:
            low, high = TIMING_RANGES[field]
            box = _spin(low, high, TIMING_UNITS[field], 3)
            box.setToolTip(
                number_tooltip(
                    TIMING_MEANINGS[field], TIMING_UNITS[field].strip(), DummyConfig, field
                )
            )
            box.valueChanged.connect(lambda v, f=field: self._timing(f, v))
            tl.addRow(field.replace("_", " "), box)
            self.timing[field] = box
        rl.addWidget(self.timing_box)
        # encoding editor and live preview
        self.encoding_box = QGroupBox("Preprocessing: RSS encoding (live preview)")
        el = QFormLayout(self.encoding_box)
        self.encoding_kind = QComboBox()
        self.encoding_kind.addItems(list(runs.ENCODINGS))
        self.encoding_kind.activated.connect(
            lambda _i: self._encoding("encoding", self.encoding_kind.currentText())
        )
        el.addRow("encoding", self.encoding_kind)
        self.encoding_numbers: dict[str, QDoubleSpinBox] = {}
        for field, (low, high, suffix) in {
            "sensitivity_floor_dbm": (-200.0, 0.0, " dBm"),
            "below_floor_margin_db": (0.0, 100.0, " dB"),
            "c_dbm": (-300.0, -0.001, " dBm"),
            "alpha": (0.001, 1000.0, ""),
            "beta": (0.001, 1000.0, ""),
        }.items():
            box = _spin(low, high, suffix, 3)
            box.setToolTip(
                number_tooltip(
                    ENCODING_MEANINGS[field],
                    suffix.strip(),
                    RssEncoding,
                    field,
                    "Keys of thesisloc encode_rssi (reused unchanged); disabled when the "
                    "chosen encoding does not use it.",
                )
            )
            box.valueChanged.connect(lambda v, f=field: self._encoding(f, v))
            el.addRow(field.replace("_", " "), box)
            self.encoding_numbers[field] = box
        self.preview = pg.PlotWidget()
        self.preview.setMinimumHeight(170)
        self.preview.setLabel("bottom", "RSS (dBm)")
        self.preview.setLabel("left", "encoded value")
        self.preview_curve = self.preview.plot([], [], pen=pg.mkPen("#1f77b4", width=2))
        self.preview_missing = pg.InfiniteLine(
            angle=0, pen=pg.mkPen("#b00020", style=Qt.PenStyle.DashLine)
        )
        self.preview_floor = pg.InfiniteLine(
            angle=90, pen=pg.mkPen("#888888", style=Qt.PenStyle.DotLine)
        )
        self.preview.addItem(self.preview_missing)
        self.preview.addItem(self.preview_floor)
        self.preview.setToolTip(
            "encode_rssi of thesisloc, the call the M5 pipeline makes: solid "
            "= detected RSS, dashed = an undetected transmitter, dotted = floor."
        )
        el.addRow(self.preview)
        rl.addWidget(self.encoding_box)
        self.card_text = QPlainTextEdit()
        self.card_text.setReadOnly(True)
        self.card_text.setToolTip("model_card.yaml of the package (validated when added).")
        rl.addWidget(self.card_text)
        leak = QGroupBox("Leakage guard (against the run project's seeds and world)")
        kl = QVBoxLayout(leak)
        self.leakage = QTableWidget(0, 3)
        self.leakage.setHorizontalHeaderLabels(["model", "status", "message"])
        self.leakage.horizontalHeader().setStretchLastSection(True)
        kl.addWidget(self.leakage)
        rl.addWidget(leak)
        rl.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(right)
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(scroll)
        split.setStretchFactor(1, 2)
        layout = QVBoxLayout(self)
        layout.addWidget(split)

    # ------------------------------------------------------------------ state
    def set_run_project(self, project: InertialProject) -> None:
        """Remember the run project (seeds and world of the leakage guard)."""
        self.run_project = project
        self.stale = True

    def ensure_document(self) -> ModelRunProject:
        """The section 7 default model run, the first time the tab is shown."""
        if self.document is None:
            self.document = runs.model_document_from_default()
        document: ModelRunProject = self.document
        return document

    def selected(self) -> str | None:
        """Name of the selected model."""
        item = self.list.currentItem()
        return None if item is None else str(item.data(Qt.ItemDataRole.UserRole))

    def reset(self) -> None:
        """Back to the default model run (undoable)."""
        self.replace("Default model run", runs.model_document_from_default())

    def open_dialog(self) -> None:
        """Open a model-run YAML (undoable)."""
        name, _ = QFileDialog.getOpenFileName(self, "Open model run", "", "YAML (*.yaml *.yml)")
        if name:
            self.open_document(Path(name))

    def open_document(self, path: Path) -> bool:
        """Load ``path`` as the document (one undoable replacement)."""
        try:
            document = runs.load_models(path)
        except ThesisimError as exc:
            self.show_error(
                f"Cannot open {path.name}: {exc}. Choose a model-run YAML written by Save… "
                "(or press Default); the current document is unchanged."
            )
            return False
        self.path = path
        self.replace(f"Open {path.name}", document)
        return True

    def add_package_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Model package (folder with model_card.yaml)"
        )
        if folder:
            self.request("Add model package", lambda d: runs.add_package(d, Path(folder)))

    def add_matcher_dialog(self, kind: str) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Radio-map bundle")
        if folder:
            self.request(f"Add {kind}", lambda d: runs.add_matcher(d, kind, Path(folder)))

    def _remove(self) -> None:
        name = self.selected()
        if name is not None:
            self.request(f"Remove {name}", lambda d: runs.remove_model(d, name))

    def _target(self, statistic: str, value: float) -> None:
        name = self.selected()
        if name is not None and not self._loading:
            self.request(
                f"{name}: target {statistic}",
                lambda d: runs.set_dummy_target(d, name, statistic, value if value > 0 else None),
            )

    def _family(self) -> None:
        name = self.selected()
        if name is None or self._loading:
            return
        family = self.family.currentText()
        self.request(
            f"{name}: error family",
            lambda d: runs.set_dummy_family(
                d,
                name,
                family,
                dof=self.dof.value() if family == "student_t" else None,
                outlier_probability=self.outlier_p.value(),
                outlier_scale=self.outlier_scale.value(),
            ),
        )

    def _timing(self, field: str, value: float) -> None:
        name = self.selected()
        if name is not None and not self._loading:
            self.request(f"{name}: {field}", lambda d: runs.set_model_timing(d, name, field, value))

    def _encoding(self, field: str, value: float | str) -> None:
        name = self.selected()
        if name is not None and not self._loading:
            self.request(f"{name}: {field}", lambda d: runs.set_encoding(d, name, field, value))

    # ------------------------------------------------------------------ drawing
    def refresh(self) -> None:
        """Redraw the list, the selected model's editor and the leakage table."""
        document = self.ensure_document()
        self._loading = True
        try:
            current = self.selected()
            self.list.clear()
            for row in runs.model_rows(document):
                self.list.addItem(f"{row.name} — {row.label}")
                item = self.list.item(self.list.count() - 1)
                item.setData(Qt.ItemDataRole.UserRole, row.name)
                item.setToolTip(row.detail)
                if row.kind == "dummy":
                    item.setForeground(QBrush(QColor(SEVERITY_COLOR["warning"])))
            names = runs.model_names(document)
            self.list.setCurrentRow(names.index(current) if current in names else 0)
        finally:
            self._loading = False
        self._show_details()
        self._refresh_leakage()

    def _show_details(self) -> None:
        document = self.document
        name = self.selected()
        rows = {r.name: r for r in runs.model_rows(document)} if document is not None else {}
        row = rows.get(name or "")
        self._loading = True
        try:
            self.dummy_box.setVisible(row is not None and row.kind == "dummy")
            self.timing_box.setVisible(row is not None and row.kind != "package")
            self.encoding_box.setVisible(row is not None and row.kind == "knn")
            self.card_text.setVisible(row is not None and row.kind == "package")
            self.remove_button.setEnabled(row is not None and len(rows) > 1)
            if row is None or name is None:
                self.kind_label.setText("Select a model.")
                return
            self.kind_label.setText(f"<b>{row.name}</b> — {row.label}<br>{row.detail}")
            if row.kind != "package":
                for field, value in runs.model_timing(document, name).items():
                    self.timing[field].setValue(value)
            if row.kind == "dummy":
                self._show_dummy(document, name)
            elif row.kind == "knn":
                self._show_encoding(document, name)
            elif row.kind == "package":
                self.card_text.setPlainText(row.detail)
        finally:
            self._loading = False

    def _show_dummy(self, document: ModelRunProject, name: str) -> None:
        config = runs.dummy_config(document, name)
        targets = config.target.values() if config.target is not None else {}
        for statistic, box in self.target_boxes.items():
            box.setValue(targets.get(statistic, 0.0))
            box.setEnabled(config.target is not None)
            target = config.target
            parameter = getattr(target, statistic) if target is not None else None
            if target is None or parameter is None:
                box.setPrefix("")
                box.setToolTip(
                    f"{statistic} [m]\nMeaning: target horizontal-error {statistic} of the "
                    "dummy (not targeted now)\nValid range: value > 0 m; 0 clears it\n"
                    "Provenance: none until a target is set (declared dummy target)"
                )
            else:
                box.setToolTip(
                    parameter_tooltip(target, (statistic,), f"target {statistic}")
                    + "\nThe dummy is fitted to every given target; the table shows what it "
                    "achieves. 0 clears the target."
                )
                mark_unverified(box, parameter)
        self.family.setCurrentText(config.distribution.family)
        self.dof.setValue(config.distribution.dof or 4.0)
        self.outlier_p.setValue(config.distribution.outlier_probability)
        self.outlier_scale.setValue(config.distribution.outlier_scale)
        try:
            table = runs.validation_table(document, name)
        except ThesisimError as exc:
            self.validation.setRowCount(0)
            self.show_error(str(exc))
            return
        self.validation.setRowCount(len(table.rows))
        for r, item in enumerate(table.rows):
            cells = (
                item.statistic,
                "—" if item.target_m is None else f"{item.target_m:.3f}",
                "—" if item.analytic_m is None else f"{item.analytic_m:.3f}",
                f"{item.monte_carlo_m:.3f}",
                "—" if item.relative_error is None else f"{item.relative_error:.2%}",
            )
            for c, text in enumerate(cells):
                self.validation.setItem(r, c, QTableWidgetItem(text))

    def _show_encoding(self, document: ModelRunProject, name: str) -> None:
        encoding = runs.encoding_of(document, name)
        self.encoding_kind.setCurrentText(encoding.encoding)
        for field, box in self.encoding_numbers.items():
            value = getattr(encoding, field)
            box.setEnabled(value is not None)
            if value is not None:
                box.setValue(float(value))
        dbm, encoded, missing = runs.encoding_preview(encoding)
        detected = dbm >= encoding.sensitivity_floor_dbm
        self.preview_curve.setData(dbm[detected], encoded[detected])
        self.preview_missing.setValue(missing)
        self.preview_floor.setValue(encoding.sensitivity_floor_dbm)

    def _refresh_leakage(self) -> None:
        document, project = self.document, self.run_project
        if document is None or project is None:
            self.leakage.setRowCount(0)
            return
        try:
            rows = runs.leakage_status(document, project)
        except ThesisimError as exc:
            self.show_error(
                f"Leakage guard not available: {exc}. The guard needs a valid project and "
                "model run; fix the project (Project tab summary) and the guard runs again."
            )
            return
        self.leakage.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, text in enumerate((row.model, row.severity.upper(), row.message)):
                item = QTableWidgetItem(text)
                item.setForeground(QBrush(QColor(SEVERITY_COLOR[row.severity])))
                self.leakage.setItem(r, c, item)


# ---------------------------------------------------------------------- estimators
class EstimatorsTab(_DocumentTab):
    """Estimators tab: catalog with enable boxes, policies, noise forms, presets, checks."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.models: ModelRunProject | None = None
        self.entries: list[runs.CatalogEntry] = runs.catalog()
        self.noise_boxes: dict[edits.Path, QDoubleSpinBox] = {}
        self._build()

    def _build(self) -> None:
        left = QWidget()
        ll = QVBoxLayout(left)
        files = QHBoxLayout()
        for text, slot, tip in (
            ("Open…", self.open_dialog, "Open an estimation YAML (thesisim estimate run file)."),
            ("Save…", lambda: self._save_dialog("Save estimation", "*.estimation.yaml"), "Save."),
        ):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            files.addWidget(button)
        self.preset = QComboBox()
        self.preset.addItems(list(runs.ESTIMATION_PRESETS))
        self.preset.setToolTip("Roster presets derived from the section 7 default (undoable).")
        apply = QPushButton("Apply preset")
        apply.clicked.connect(
            lambda: self.replace(
                f"Preset: {self.preset.currentText()}",
                runs.ESTIMATION_PRESETS[self.preset.currentText()](),
            )
        )
        files.addWidget(self.preset, 1)
        files.addWidget(apply)
        ll.addLayout(files)
        switches = QHBoxLayout()
        self.layer_boxes: dict[str, QCheckBox] = {}
        for switch, text in (("gnss_layer", "GNSS layer"), ("model_layers", "model layers")):
            box = QCheckBox(text)
            box.setToolTip("Standalone layers drawn from the raw source (no filtering).")
            box.toggled.connect(lambda on, s=switch: self._layer(s, on))
            switches.addWidget(box)
            self.layer_boxes[switch] = box
        switches.addStretch(1)
        ll.addLayout(switches)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(4)
        self.tree.setHeaderLabels(["estimator", "kind", "policy", "detector"])
        self.tree.setToolTip(
            "Tick to compute an estimator in the next run. [ORACLE] arms use true "
            "labels by design: upper bounds, never methods."
        )
        self.tree.itemChanged.connect(self._item_changed)
        self.tree.currentItemChanged.connect(lambda *_: self._show_details())
        ll.addWidget(self.tree, 1)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        ll.addWidget(self.summary)
        self.check = QLabel("")
        self.check.setWordWrap(True)
        ll.addWidget(self.check)
        ll.addWidget(self.status)

        right = QWidget()
        rl = QVBoxLayout(right)
        self.name_label = QLabel("Select an enabled estimator.")
        self.name_label.setWordWrap(True)
        rl.addWidget(self.name_label)
        policy = QGroupBox("Seamless policy")
        pl = QFormLayout(policy)
        self.policy = QComboBox()
        self.policy.setToolTip("Which absolute channels are admitted, and how weighted (ADR-054).")
        self.policy.activated.connect(lambda _i: self._policy())
        self.detector = QComboBox()
        self.detector.setToolTip("Context detector read by detector-driven policies.")
        self.detector.activated.connect(lambda _i: self._policy())
        pl.addRow("policy", self.policy)
        pl.addRow("detector", self.detector)
        rl.addWidget(policy)
        self.noise_group = QGroupBox("Declared noise (user assumptions when edited)")
        self.noise_form = QFormLayout(self.noise_group)
        rl.addWidget(self.noise_group)
        rl.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(right)
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(scroll)
        split.setStretchFactor(0, 2)
        layout = QVBoxLayout(self)
        layout.addWidget(split)

    # ------------------------------------------------------------------ state
    def ensure_document(self) -> EstimationProject:
        """The section 7 default roster, the first time the tab is shown."""
        if self.document is None:
            self.document = default_estimation_project()
        document: EstimationProject = self.document
        return document

    def set_document(self, document: Any) -> None:
        """Show ``document``; its own estimators join the session catalog."""
        self.entries = runs.extend_catalog(self.entries, document)
        super().set_document(document)

    def set_models(self, models: ModelRunProject | None) -> None:
        """The model run whose outputs the estimators read (source check)."""
        self.models = models
        self.stale = True

    def open_dialog(self) -> None:
        """Open an estimation YAML (undoable)."""
        name, _ = QFileDialog.getOpenFileName(self, "Open estimation", "", "YAML (*.yaml *.yml)")
        if name:
            self.open_document(Path(name))

    def open_document(self, path: Path) -> bool:
        """Load ``path`` as the document (one undoable replacement)."""
        try:
            document = runs.load_estimation(path)
        except ThesisimError as exc:
            self.show_error(
                f"Cannot open {path.name}: {exc}. Choose an estimation YAML written by Save… "
                "(or apply a preset); the current roster is unchanged."
            )
            return False
        self.path = path
        self.replace(f"Open {path.name}", document)
        return True

    def selected(self) -> str | None:
        """Name of the selected estimator or detector."""
        item = self.tree.currentItem()
        data = None if item is None else item.data(0, Qt.ItemDataRole.UserRole)
        return None if data is None else str(data)

    def set_enabled(self, name: str, on: bool) -> bool:
        """Enable or disable one catalog entry (undoable); ``False`` when refused."""
        return self.request(
            f"{'Enable' if on else 'Disable'} {name}",
            lambda d: runs.set_estimator_enabled(d, name, on, self.entries),
        )

    def _item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._loading or column != 0:
            return
        name = item.data(0, Qt.ItemDataRole.UserRole)
        if name is not None:
            on = item.checkState(0) == Qt.CheckState.Checked
            # Deferred: the edit rebuilds the tree, which must not delete ``item`` while its
            # own itemChanged signal is still being delivered (access violation, S-029).
            QTimer.singleShot(0, lambda: self.set_enabled(str(name), on))

    def _layer(self, switch: str, on: bool) -> None:
        if not self._loading:
            self.request(
                f"{switch}: {'on' if on else 'off'}", lambda d: runs.set_layer_switch(d, switch, on)
            )

    def _policy(self) -> None:
        name = self.selected()
        if name is None or self._loading:
            return
        kind = self.policy.currentText()
        detector = self.detector.currentText() or None
        self.request(f"{name}: policy {kind}", lambda d: runs.set_policy(d, name, kind, detector))

    def _noise(self, path: edits.Path, value: float) -> None:
        if not self._loading:
            label = f"{path[-1]} of {self.selected()}"
            # Deferred for the same reason: the edit rebuilds the noise form, which deletes
            # the spin box whose valueChanged signal is being delivered.
            QTimer.singleShot(
                0, lambda: self.request(label, lambda d: edits.set_parameter(d, path, value))
            )

    # ------------------------------------------------------------------ drawing
    def refresh(self) -> None:
        """Redraw the catalog, switches, checks and the selected entry's forms."""
        document = self.ensure_document()
        self._loading = True
        try:
            current = self.selected()
            for switch, box in self.layer_boxes.items():
                box.setChecked(bool(getattr(document.layers, switch)))
            self.tree.clear()
            groups: dict[str, QTreeWidgetItem] = {}
            for family in runs.FAMILY_ORDER:
                group = QTreeWidgetItem([runs.FAMILY_TITLES[family]])
                self.tree.addTopLevelItem(group)
                groups[family] = group
            select: QTreeWidgetItem | None = None
            for row in runs.roster_rows(document, self.entries):
                label = row.name + (f"  (+{row.probes} probe)" if row.probes else "")
                item = QTreeWidgetItem([label, row.kind, row.policy or "", row.detector or ""])
                item.setData(0, Qt.ItemDataRole.UserRole, row.name)
                flags = item.flags() | Qt.ItemFlag.ItemIsUserCheckable
                if row.pinned:
                    flags &= ~Qt.ItemFlag.ItemIsEnabled
                item.setFlags(flags)
                item.setCheckState(
                    0, Qt.CheckState.Checked if row.enabled else Qt.CheckState.Unchecked
                )
                if row.oracle:
                    for column in range(4):
                        item.setForeground(column, QBrush(ORACLE_COLOR))
                    item.setToolTip(0, "[ORACLE]: true segment labels by design; an upper bound.")
                groups[row.family].addChild(item)
                if row.name == current:
                    select = item
            self.tree.expandAll()
            self.tree.resizeColumnToContents(0)
            if select is not None:
                self.tree.setCurrentItem(select)
            self.summary.setText(runs.roster_summary(document))
            errors, warnings = runs.estimation_check(document, self.models)
            if errors:
                self.check.setText("✗ " + "; ".join(errors))
                self.check.setStyleSheet(ERROR_STYLE)
            elif warnings:
                self.check.setText("⚠ " + "; ".join(warnings))
                self.check.setStyleSheet(WARN_STYLE)
            else:
                self.check.setText("✓ Roster consistent with the model run")
                self.check.setStyleSheet(OK_STYLE)
        finally:
            self._loading = False
        self._show_details()

    def _show_details(self) -> None:
        document, name = self.document, self.selected()
        self._loading = True
        try:
            while self.noise_form.rowCount():
                self.noise_form.removeRow(0)
            self.noise_boxes = {}
            enabled = (
                document is not None
                and name is not None
                and name in set(runs.enabled_names(document))
            )
            self.policy.clear()
            self.detector.clear()
            self.policy.setEnabled(False)
            self.detector.setEnabled(False)
            if not enabled or name is None:
                self.name_label.setText(
                    "Select an enabled estimator." if name is None else f"{name} is disabled."
                )
                return
            self.name_label.setText(f"<b>{name}</b>")
            choices = runs.policy_choices(document, name)
            if choices:
                config = runs.entry_config(document, name)
                policy = config.get("policy") or {}
                self.policy.addItems(list(choices))
                self.policy.setCurrentText(str(policy.get("kind", choices[0])))
                self.policy.setEnabled(len(choices) > 1)
                detectors = runs.detector_names(document)
                self.detector.addItems(detectors)
                if policy.get("detector") in detectors:
                    self.detector.setCurrentText(str(policy["detector"]))
                self.detector.setEnabled(
                    policy.get("kind") in runs.DETECTOR_POLICIES and bool(detectors)
                )
            section = runs.noise_section(document, name)
            if section is not None:
                for field, path in edits.parameter_fields(document, section):
                    parameter = edits.get_parameter(document, path)
                    box = _spin(-1e6, 1e6, f" {parameter.unit}", 5)
                    box.setValue(parameter.value)
                    box.setToolTip(parameter_tooltip(document, path, field))
                    mark_unverified(box, parameter)
                    box.valueChanged.connect(lambda v, p=path: self._noise(p, v))
                    self.noise_form.addRow(field.replace("_", " "), box)
                    self.noise_boxes[path] = box
            self.noise_group.setVisible(section is not None)
        finally:
            self._loading = False
