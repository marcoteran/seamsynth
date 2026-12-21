"""Logs & Provenance tab (REQ-GUI-011/022): run log, manifests, cards, seeds, diffs, warnings.

The tab reads one run folder — a ``run_single`` output root or a batch ``runs/<run_id>/`` —
and shows, read-only:

- **Run log**: ``run_log.jsonl`` (``thesisim.io.runlog``) with level and session filters;
  wall-clock times, so not deterministic (a run made before M12 has none).
- **Manifests**: every bundle's ``run_manifest.json`` (and a batch run's ``run.json`` and
  the batch's ``batch_index.json``) as a key/value tree.
- **Data cards**: each bundle's ``data_card.yaml``, the model cards of the models bundle,
  and radio-map data cards (the maps the model run references, and the Radio Map Studio's
  bundles under ``<data root>/radiomap``).
- **Seeds**: run, survey and batch master seeds as the manifests and saved projects
  publish them, and the batch replicate seed with its derivation rule.
- **Config diff**: unified diff of one stage's saved project between this run and another.
- **Warnings**: [ORACLE] arms, dummy models, leakage-guard findings, unverified parameters
  (provenance ``verified: false`` in the saved projects) and run-log warnings.

Everything shown is what the bundles already published; nothing is recomputed and
nothing is written. All of it is synthetic engineering output (E0).
"""

from __future__ import annotations

import difflib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from thesisim.batch.single_run import STAGES
from thesisim.io.runlog import LEVELS, RUN_LOG, RunLogContent, read_run_log

ERROR_STYLE = "color: #b00020;"
OK_STYLE = "color: #1b7f3b;"
LEVEL_FILTERS = (
    ("All levels", "DEBUG"),
    ("INFO and above", "INFO"),
    ("Warnings and errors", "WARNING"),
    ("Errors only", "ERROR"),
)
"""Run-log level filter: label and least severe level shown."""
LOG_COLUMNS = ("time (UTC)", "level", "stage", "event", "message", "fields")
NON_DETERMINISTIC = (
    "run_log.jsonl records wall-clock times: it differs between two executions of the same "
    "project and is never hashed. The deterministic record is the bundle manifests."
)
SEED_NOTE = (
    "Per-stream seeds are derived on demand as RandomStreams(seed).seed(name) "
    "(thesisloc derive_child_seed) and are not published in the bundles."
)


# ---------------------------------------------------------------------- headless part
@dataclass(frozen=True)
class RunSource:
    """One run folder and what it holds (newest bundle per stage, as in ``latest_run``)."""

    root: Path
    bundles: dict[str, Path]
    """Stage name → newest published bundle; missing stages are absent (cancelled run)."""
    run_log: Path | None
    batch_run: Path | None = None
    """``run.json`` of a batch run."""
    batch_index: Path | None = None
    """``batch_index.json`` of the batch this run belongs to."""
    notes: tuple[str, ...] = field(default_factory=tuple)


def resolve_run(root: Path) -> RunSource:
    """Find the bundles, run log and batch records of a run folder.

    Raises:
        FileNotFoundError: if ``root`` is not a directory or holds no bundle and no run log.
    """
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder")
    bundles: dict[str, Path] = {}
    for stage in STAGES:
        folder = root / stage
        found = (
            sorted(p for p in folder.iterdir() if (p / "run_manifest.json").is_file())
            if folder.is_dir()
            else []
        )
        if found:
            bundles[stage] = found[-1]
    log = root / RUN_LOG
    run_log = log if log.is_file() else None
    if not bundles and run_log is None:
        raise FileNotFoundError(
            f"{root} holds no stage bundle (sensors/, models/, estimation/, evaluation/) and "
            "no run_log.jsonl"
        )
    record = root / "run.json"
    index = root.parent.parent / "batch_index.json" if root.parent.name == "runs" else None
    notes = tuple(
        f"No {stage} bundle (the run stopped before that stage)."
        for stage in STAGES
        if stage not in bundles
    )
    return RunSource(
        root,
        bundles,
        run_log,
        record if record.is_file() else None,
        index if index is not None and index.is_file() else None,
        notes,
    )


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def manifests(source: RunSource) -> list[tuple[str, Path, Any]]:
    """``(label, path, parsed JSON)`` of every manifest-like record of the run."""
    out: list[tuple[str, Path, Any]] = []
    for stage, bundle in source.bundles.items():
        path = bundle / "run_manifest.json"
        out.append((f"{stage}: {bundle.name}", path, _json(path)))
    if source.batch_run is not None:
        out.append(("batch run: run.json", source.batch_run, _json(source.batch_run)))
    if source.batch_index is not None:
        out.append(("batch: batch_index.json", source.batch_index, _json(source.batch_index)))
    return out


def _radio_map_refs(source: RunSource) -> list[Path]:
    models = source.bundles.get("models")
    if models is None:
        return []
    project = _yaml(models / "project.thesisim.yaml") or {}
    found = []
    for spec in project.get("models", []) or []:
        reference = spec.get("radio_map") if isinstance(spec, dict) else None
        if isinstance(reference, str):
            path = Path(reference)
            found.append(path if path.is_absolute() else source.root / path)
    return found


def data_cards(source: RunSource, radiomap_root: Path | None = None) -> list[tuple[str, Path]]:
    """``(label, path)`` of the data cards and model cards to show, in display order.

    Args:
        source: The run.
        radiomap_root: Folder of Radio Map Studio bundles (``<data root>/radiomap``).
    """
    cards: list[tuple[str, Path]] = []
    for stage, bundle in source.bundles.items():
        card = bundle / "data_card.yaml"
        if card.is_file():
            cards.append((f"{stage} data card: {bundle.name}", card))
        if stage == "models":
            for model_card in sorted(bundle.glob("models/*/model_card.yaml")):
                cards.append((f"model card: {model_card.parent.name}", model_card))
    seen = {path.resolve() for _, path in cards}
    maps = [(p, "radio map used by the run") for p in _radio_map_refs(source)]
    if radiomap_root is not None and radiomap_root.is_dir():
        for card in sorted(radiomap_root.glob("*/data_card.yaml")) + sorted(
            radiomap_root.glob("*/*/data_card.yaml")
        ):
            maps.append((card.parent, "Radio Map Studio bundle"))
    for bundle, why in maps:
        card = bundle / "data_card.yaml"
        if card.is_file() and card.resolve() not in seen:
            seen.add(card.resolve())
            cards.append((f"radio-map data card ({why}): {bundle.name}", card))
    return cards


def seeds(source: RunSource, log: RunLogContent | None = None) -> list[tuple[str, str, str, str]]:
    """``(source, seed, value, note)`` rows of every published seed of the run."""
    rows: list[tuple[str, str, str, str]] = []
    for stage, bundle in source.bundles.items():
        manifest = _json(bundle / "run_manifest.json")
        rows.append((f"{stage} manifest", "run_seed", str(manifest.get("seed")), "manifest 'seed'"))
        rows.append((f"{stage} manifest", "survey_seed", str(manifest.get("survey_seed")), ""))
    sensors = source.bundles.get("sensors")
    if sensors is not None:
        project = _yaml(sensors / "project.thesisim.yaml") or {}
        for key in ("run_seed", "survey_seed", "batch_master_seed"):
            if key in project:
                rows.append(("sensors project", key, str(project[key]), "saved project"))
    for path in _radio_map_refs(source):
        card = path / "data_card.yaml"
        if card.is_file():
            data = _yaml(card) or {}
            for key in ("survey_seed", "run_seed"):
                if key in data:
                    rows.append((f"radio map {path.name}", key, str(data[key]), "data card"))
    if source.batch_index is not None:
        index = _json(source.batch_index)
        rows.append(("batch index", "batch_master_seed", str(index.get("batch_master_seed")), ""))
        rule = str(index.get("seed_rule", ""))
    else:
        rule = ""
    if source.batch_run is not None:
        record = _json(source.batch_run)
        replicate = record.get("replicate")
        rows.append(
            (
                "batch run",
                f"run seed of replicate {replicate}",
                str(record.get("seed")),
                f"derived stream batch/replicate/{replicate}" + (f"; {rule}" if rule else ""),
            )
        )
    if log is not None:
        for record in log.records:
            if record.get("event") == "start" and record.get("stage") == "run":
                for key in ("run_seed", "survey_seed", "batch_master_seed"):
                    if key in record:
                        rows.append((f"run log {record['session']}", key, str(record[key]), ""))
    rows.append(("derived streams", "—", "—", SEED_NOTE))
    return rows


def unverified_parameters(document: Any, prefix: str = "") -> list[tuple[str, str]]:
    """``(path, provenance kind)`` of every parameter with ``verified: false`` in a dump."""
    found: list[tuple[str, str]] = []
    if isinstance(document, dict):
        provenance = document.get("provenance")
        if (
            set(document) == {"value", "unit", "provenance"}
            and isinstance(provenance, dict)
            and not provenance.get("verified", False)
        ):
            return [(prefix or "(root)", str(provenance.get("kind", "?")))]
        for key, value in document.items():
            found += unverified_parameters(value, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(document, list):
        for index, value in enumerate(document):
            found += unverified_parameters(value, f"{prefix}[{index}]")
    return found


@dataclass(frozen=True)
class RunWarning:
    """One warnings-list entry."""

    kind: str
    """``oracle`` | ``dummy`` | ``leakage`` | ``unverified`` | ``run log`` | ``scope``."""
    source: str
    message: str
    details: tuple[str, ...] = ()


def warnings_list(source: RunSource, log: RunLogContent | None = None) -> list[RunWarning]:
    """Every warning the run already published (manifests, model cards, projects, log)."""
    out: list[RunWarning] = []
    for stage, bundle in source.bundles.items():
        manifest = _json(bundle / "run_manifest.json")
        label = f"{stage} {bundle.name}"
        arms = manifest.get("oracle_arms") or []
        if arms:
            out.append(
                RunWarning(
                    "oracle",
                    label,
                    f"{len(arms)} [ORACLE] arm(s) use truth by design: upper bounds, not methods",
                    tuple(map(str, arms)),
                )
            )
        dummies = manifest.get("dummy_models") or []
        if dummies:
            out.append(
                RunWarning(
                    "dummy",
                    label,
                    f"{len(dummies)} dummy model(s) draw their error from truth through the "
                    "labelled oracle-error-model channel; not validated models",
                    tuple(map(str, dummies)),
                )
            )
        if "leakage_guard" in manifest:
            findings = (manifest.get("leakage_guard") or {}).get("findings") or []
            out.append(
                RunWarning(
                    "leakage",
                    label,
                    f"leakage guard: {len(findings)} finding(s)",
                    tuple(
                        f"{f.get('severity')}: {f.get('model')}: {f.get('message')}"
                        for f in findings
                    ),
                )
            )
        project = bundle / "project.thesisim.yaml"
        if project.is_file():
            unverified = unverified_parameters(_yaml(project))
            if unverified:
                out.append(
                    RunWarning(
                        "unverified",
                        label,
                        f"{len(unverified)} parameter(s) carry verified: false (declared "
                        "assumptions or unverified sources)",
                        tuple(f"{path} ({kind})" for path, kind in unverified),
                    )
                )
        if stage == "models":
            for card in sorted(bundle.glob("models/*/model_card.yaml")):
                data = _yaml(card) or {}
                if str(data.get("framework")) == "dummy":
                    source_text = (data.get("expected_error") or {}).get("source")
                    out.append(
                        RunWarning(
                            "dummy",
                            f"model card {card.parent.name}",
                            str(data.get("description", "dummy model")),
                            (str(source_text),) if source_text else (),
                        )
                    )
    if log is not None:
        flagged = [r for r in log.records if r.get("level") in ("WARNING", "ERROR")]
        if flagged:
            out.append(
                RunWarning(
                    "run log",
                    RUN_LOG,
                    f"{len(flagged)} warning/error record(s) in the run log",
                    tuple(f"{r['level']} {r['stage']}: {r['message']}" for r in flagged),
                )
            )
        if log.bad_lines:
            out.append(
                RunWarning(
                    "run log",
                    RUN_LOG,
                    f"{len(log.bad_lines)} unreadable line(s) (for example a crash mid-write)",
                    tuple(f"line {n}" for n in log.bad_lines),
                )
            )
    if source.bundles:
        out.append(
            RunWarning(
                "scope",
                "every bundle",
                "Synthetic engineering output (E0, verified: false); never real data or thesis "
                "evidence",
            )
        )
    return out


def config_diff(first: RunSource, second: RunSource, stage: str) -> str:
    """Unified diff of the saved ``project.thesisim.yaml`` of ``stage`` in two runs.

    Returns:
        The diff text, or a sentence saying the two projects are identical or missing.
    """
    a, b = first.bundles.get(stage), second.bundles.get(stage)
    if a is None or b is None:
        missing = first.root if a is None else second.root
        return f"No {stage} bundle in {missing}; choose runs that reached the {stage} stage."
    left = (a / "project.thesisim.yaml").read_text(encoding="utf-8").splitlines(keepends=True)
    right = (b / "project.thesisim.yaml").read_text(encoding="utf-8").splitlines(keepends=True)
    diff = "".join(
        difflib.unified_diff(
            left,
            right,
            f"A/{stage}/{a.name}/project.thesisim.yaml",
            f"B/{stage}/{b.name}/project.thesisim.yaml",
        )
    )
    return diff or f"No difference: the two {stage} projects are identical."


# ---------------------------------------------------------------------- widget
def _tree_items(parent: QTreeWidgetItem, value: Any) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            child = QTreeWidgetItem([str(key), "" if isinstance(item, (dict, list)) else str(item)])
            parent.addChild(child)
            _tree_items(child, item)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            child = QTreeWidgetItem(
                [f"[{index}]", "" if isinstance(item, (dict, list)) else str(item)]
            )
            parent.addChild(child)
            _tree_items(child, item)


class LogsTab(QWidget):
    """Read-only run log, manifests, data cards, seeds, config diff and warnings."""

    def __init__(
        self,
        data_root: Path,
        loaded_run: Callable[[], Path | None] = lambda: None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.data_root = data_root
        self.loaded_run = loaded_run
        self.source: RunSource | None = None
        self.log: RunLogContent | None = None
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("run folder (run_single root or batch runs/<run_id>)")
        self.path_edit.setToolTip("Run folder to inspect; nothing in it is changed.")
        self.path_edit.returnPressed.connect(self.load_from_edit)
        browse = QPushButton("Browse…")
        browse.setToolTip("Choose a run folder.")
        browse.clicked.connect(self._browse)
        loaded = QPushButton("Loaded run")
        loaded.setToolTip("Inspect the run shown in Run & Playback.")
        loaded.clicked.connect(self.load_loaded_run)
        load = QPushButton("Load")
        load.setToolTip("Read the folder typed on the left.")
        load.clicked.connect(self.load_from_edit)
        top = QHBoxLayout()
        top.addWidget(QLabel("Run"))
        top.addWidget(self.path_edit, 1)
        for button in (browse, loaded, load):
            top.addWidget(button)
        self.status = QLabel(
            "No run selected: press Loaded run, or type a run folder and press Load."
        )
        self.status.setWordWrap(True)
        self.views = QTabWidget()
        # run log
        log_page = QWidget()
        ll = QVBoxLayout(log_page)
        filters = QHBoxLayout()
        self.level = QComboBox()
        for label, level in LEVEL_FILTERS:
            self.level.addItem(label, level)
        self.level.setToolTip("Least severe level shown.")
        self.level.currentIndexChanged.connect(lambda _i: self._show_log())
        self.session = QComboBox()
        self.session.setToolTip("One session per run_single call into this folder.")
        self.session.currentIndexChanged.connect(lambda _i: self._show_log())
        filters.addWidget(QLabel("Level"))
        filters.addWidget(self.level)
        filters.addWidget(QLabel("Session"))
        filters.addWidget(self.session, 1)
        self.log_table = QTableWidget(0, len(LOG_COLUMNS))
        self.log_table.setHorizontalHeaderLabels(list(LOG_COLUMNS))
        self.log_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.log_table.setToolTip("Records of run_log.jsonl (JSON lines).")
        self.log_note = QLabel(NON_DETERMINISTIC)
        self.log_note.setWordWrap(True)
        ll.addLayout(filters)
        ll.addWidget(self.log_table, 1)
        ll.addWidget(self.log_note)
        self.views.addTab(log_page, "Run log")
        # manifests
        self.manifest_tree = QTreeWidget()
        self.manifest_tree.setHeaderLabels(["key", "value"])
        self.manifest_tree.setToolTip("run_manifest.json of every bundle (and batch records).")
        self.views.addTab(self.manifest_tree, "Manifests")
        # data cards
        cards = QSplitter(Qt.Orientation.Horizontal)
        self.card_list = QTreeWidget()
        self.card_list.setHeaderLabels(["card"])
        self.card_list.setToolTip("Bundle data cards, model cards and radio-map data cards.")
        self.card_list.currentItemChanged.connect(lambda item, _old: self._show_card(item))
        self.card_text = QPlainTextEdit()
        self.card_text.setReadOnly(True)
        self.card_text.setFont(mono)
        cards.addWidget(self.card_list)
        cards.addWidget(self.card_text)
        cards.setSizes([300, 700])
        self.views.addTab(cards, "Data cards")
        # seeds
        self.seed_table = QTableWidget(0, 4)
        self.seed_table.setHorizontalHeaderLabels(["source", "seed", "value", "note"])
        self.seed_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.seed_table.setToolTip(
            "Seeds as the manifests, projects and batch records publish them."
        )
        self.views.addTab(self.seed_table, "Seeds")
        # config diff
        diff_page = QWidget()
        dl = QVBoxLayout(diff_page)
        row = QHBoxLayout()
        self.diff_stage = QComboBox()
        self.diff_stage.addItems(list(STAGES))
        self.diff_stage.setToolTip("Stage whose saved project.thesisim.yaml is compared.")
        self.other_edit = QLineEdit()
        self.other_edit.setPlaceholderText("second run folder (B)")
        self.other_edit.setToolTip("The run to compare with the selected run (A).")
        other_browse = QPushButton("Browse…")
        other_browse.clicked.connect(self._browse_other)
        self.diff_button = QPushButton("Diff")
        self.diff_button.setToolTip("Unified diff A → B of the chosen stage's saved project.")
        self.diff_button.clicked.connect(self.show_diff)
        row.addWidget(self.diff_stage)
        row.addWidget(self.other_edit, 1)
        row.addWidget(other_browse)
        row.addWidget(self.diff_button)
        self.diff_text = QPlainTextEdit()
        self.diff_text.setReadOnly(True)
        self.diff_text.setFont(mono)
        dl.addLayout(row)
        dl.addWidget(self.diff_text, 1)
        self.views.addTab(diff_page, "Config diff")
        # warnings
        self.warning_tree = QTreeWidget()
        self.warning_tree.setHeaderLabels(["kind", "source", "message"])
        self.warning_tree.setToolTip(
            "Oracle, dummy, leakage-guard, unverified-parameter and run-log warnings, as the "
            "run published them; expand an entry for its details."
        )
        self.views.addTab(self.warning_tree, "Warnings")
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.status)
        layout.addWidget(self.views, 1)

    # ------------------------------------------------------------------ loading
    def _browse(self) -> None:
        name = QFileDialog.getExistingDirectory(self, "Run folder", str(self.data_root))
        if name:
            self.path_edit.setText(name)
            self.load(Path(name))

    def _browse_other(self) -> None:
        name = QFileDialog.getExistingDirectory(self, "Second run folder", str(self.data_root))
        if name:
            self.other_edit.setText(name)
            self.show_diff()

    def load_from_edit(self) -> None:
        """Load the folder typed in the path field."""
        text = self.path_edit.text().strip()
        if not text:
            self._error(
                "No run folder given: type one, press Browse…, or press Loaded run to inspect "
                "the run shown in Run & Playback."
            )
            return
        self.load(Path(text))

    def load_loaded_run(self) -> None:
        """Inspect the run loaded in Run & Playback."""
        root = self.loaded_run()
        if root is None:
            self._error(
                "No run is loaded in Run & Playback yet: run the project (Project tab → Run) "
                "or open a finished run (File → Open run…), then press Loaded run again."
            )
            return
        self.path_edit.setText(str(root))
        self.load(root)

    def show_if_empty(self) -> None:
        """Called when the tab is shown: load the loaded run if nothing is selected yet."""
        if self.source is None and self.loaded_run() is not None:
            self.load_loaded_run()

    def _error(self, message: str) -> None:
        self.status.setText(f"✗ {message}")
        self.status.setStyleSheet(ERROR_STYLE)

    def load(self, root: Path) -> bool:
        """Read ``root`` and fill every view; problems are reported inline, never raised."""
        try:
            source = resolve_run(root)
            log = read_run_log(source.run_log) if source.run_log is not None else None
            manifest_rows = manifests(source)
            card_rows = data_cards(source, self.data_root / "radiomap")
            seed_rows = seeds(source, log)
            warning_rows = warnings_list(source, log)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            self._error(
                f"Cannot read {root}: {exc}. Choose a run_single output folder or a batch "
                "runs/<run_id> folder (it holds sensors/, models/, estimation/, evaluation/)."
            )
            return False
        self.source, self.log = source, log
        parts = [f"{len(source.bundles)} of {len(STAGES)} stage bundles"]
        parts.append(
            f"run log: {len(log.records)} records" if log is not None else "no run_log.jsonl"
        )
        if source.batch_run is not None:
            parts.append("batch run")
        notes = (" " + " ".join(source.notes)) if source.notes else ""
        self.status.setText(f"✓ {root} — " + "; ".join(parts) + ". Synthetic E0." + notes)
        self.status.setStyleSheet(OK_STYLE)
        self._fill_sessions()
        self._show_log()
        self._fill_manifests(manifest_rows)
        self._fill_cards(card_rows)
        self._fill_seeds(seed_rows)
        self._fill_warnings(warning_rows)
        self.diff_text.setPlainText(
            "Choose a second run folder (B) and press Diff to compare a stage's saved project."
        )
        return True

    # ------------------------------------------------------------------ views
    def _fill_sessions(self) -> None:
        self.session.blockSignals(True)
        self.session.clear()
        self.session.addItem("All sessions", None)
        if self.log is not None:
            for session in self.log.sessions():
                self.session.addItem(session, session)
        self.session.blockSignals(False)

    def visible_records(self) -> list[dict[str, Any]]:
        """Run-log records that pass the level and session filters."""
        if self.log is None:
            return []
        least = LEVELS.index(str(self.level.currentData()))
        session = self.session.currentData()
        return [
            r
            for r in self.log.records
            if (LEVELS.index(r["level"]) if r["level"] in LEVELS else len(LEVELS)) >= least
            and (session is None or r["session"] == session)
        ]

    def _show_log(self) -> None:
        if self.log is None:
            self.log_table.setRowCount(0)
            self.log_note.setText(
                "This run has no run_log.jsonl: it was written before the run log existed "
                "(M12) or with log=False. The manifests, data cards and warnings tabs are "
                "complete without it. " + NON_DETERMINISTIC
            )
            return
        records = self.visible_records()
        self.log_table.setRowCount(len(records))
        known = {"time_utc", "level", "stage", "event", "message", "session", "elapsed_s"}
        for row, record in enumerate(records):
            extra = {k: v for k, v in record.items() if k not in known}
            cells = (
                str(record["time_utc"]),
                str(record["level"]),
                str(record["stage"]),
                str(record["event"]),
                str(record["message"]),
                json.dumps(extra, ensure_ascii=False) if extra else "",
            )
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if record["level"] in ("WARNING", "ERROR"):
                    item.setForeground(
                        Qt.GlobalColor.darkRed
                        if record["level"] == "ERROR"
                        else Qt.GlobalColor.darkYellow
                    )
                self.log_table.setItem(row, column, item)
        self.log_table.resizeColumnsToContents()
        bad = (
            f" {len(self.log.bad_lines)} unreadable line(s) skipped." if self.log.bad_lines else ""
        )
        self.log_note.setText(NON_DETERMINISTIC + bad)

    def _fill_manifests(self, rows: list[tuple[str, Path, Any]]) -> None:
        self.manifest_tree.clear()
        for label, path, value in rows:
            top = QTreeWidgetItem([label, str(path)])
            self.manifest_tree.addTopLevelItem(top)
            _tree_items(top, value)
        self.manifest_tree.resizeColumnToContents(0)

    def _fill_cards(self, rows: list[tuple[str, Path]]) -> None:
        self.card_list.clear()
        self.card_text.setPlainText("" if rows else "No data card found in this run.")
        for label, path in rows:
            item = QTreeWidgetItem([label])
            item.setData(0, Qt.ItemDataRole.UserRole, str(path))
            item.setToolTip(0, str(path))
            self.card_list.addTopLevelItem(item)
        if rows:
            self.card_list.setCurrentItem(self.card_list.topLevelItem(0))

    def _show_card(self, item: QTreeWidgetItem | None) -> None:
        if item is None:
            return
        path = Path(str(item.data(0, Qt.ItemDataRole.UserRole)))
        try:
            self.card_text.setPlainText(path.read_text(encoding="utf-8"))
        except OSError as exc:
            self.card_text.setPlainText(
                f"Cannot read {path}: {exc}. The file may have been moved or deleted since "
                "the run was loaded; press Load to read the folder again."
            )

    def _fill_seeds(self, rows: list[tuple[str, str, str, str]]) -> None:
        self.seed_table.setRowCount(len(rows))
        for r, cells in enumerate(rows):
            for c, text in enumerate(cells):
                self.seed_table.setItem(r, c, QTableWidgetItem(text))
        self.seed_table.resizeColumnsToContents()

    def _fill_warnings(self, rows: list[RunWarning]) -> None:
        self.warning_tree.clear()
        for warning in rows:
            top = QTreeWidgetItem([warning.kind, warning.source, warning.message])
            for detail in warning.details:
                top.addChild(QTreeWidgetItem(["", "", detail]))
            self.warning_tree.addTopLevelItem(top)
        for column in range(2):
            self.warning_tree.resizeColumnToContents(column)

    def show_diff(self) -> str:
        """Diff the chosen stage's saved project between the selected run (A) and B."""
        if self.source is None:
            text = "Load a run first (A), then choose the second run (B) and press Diff."
        elif not self.other_edit.text().strip():
            text = "No second run given: type or browse to run B, then press Diff."
        else:
            other = Path(self.other_edit.text().strip())
            try:
                text = config_diff(self.source, resolve_run(other), self.diff_stage.currentText())
            except (OSError, ValueError) as exc:
                text = (
                    f"Cannot compare with {other}: {exc}. Choose a run_single output folder "
                    "or a batch runs/<run_id> folder."
                )
        self.diff_text.setPlainText(text)
        return text
