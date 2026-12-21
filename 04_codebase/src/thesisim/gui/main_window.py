"""Main window: navigation tabs, Run & Playback view, docks, shortcuts and onboarding.

REQ-GUI-001..011, 019, 025, 039..055, 064.

The GUI thread only renders; runs execute in a worker thread. Playback reads an immutable
``PlaybackScene``; nothing the user does here changes a computed result.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from PySide6.QtCore import QByteArray, Qt, QThread, QTimer, QUrl
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QDesktopServices,
    QKeySequence,
    QShortcut,
    QUndoCommand,
    QUndoGroup,
    QUndoStack,
)
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from thesisim.batch import run_edits
from thesisim.batch.single_run import RunBundles, latest_run, with_duration, with_speed_command
from thesisim.core.errors import ThesisimError
from thesisim.gui.batch_tab import BatchTab
from thesisim.gui.canvas import SceneCanvas
from thesisim.gui.command_palette import install_palette
from thesisim.gui.editors import EditorTab, RouteTab, WorldTab
from thesisim.gui.help_links import BUILD_COMMAND, docs_location
from thesisim.gui.logs_tab import LogsTab
from thesisim.gui.radiomap_studio import RadioMapStudio
from thesisim.gui.results_tab import ResultsTab
from thesisim.gui.run_editors import EstimatorsTab, ModelsTab
from thesisim.gui.sensor_editor import SensorsTab
from thesisim.gui.docks import (
    AvailabilityPanel,
    ErrorPanel,
    GammaPanel,
    MetricsTable,
    NeesPanel,
    PlotPanel,
)
from thesisim.gui.layers import LayerPanel, LayerStyle, default_styles, track_style
from thesisim.gui.overlays import OverlayBar
from thesisim.gui.panels import BLOCK2_PANELS
from thesisim.gui.project_tab import ProjectTab, default_project
from thesisim.gui.snapshot import snapshot_plot
from thesisim.gui.theme import DARK, LIGHT, Theme, apply_theme, settings
from thesisim.gui.tour import ONBOARDING_KEY, TourCard, outline
from thesisim.gui.transport import TransportBar
from thesisim.gui.workers import CallWorker, CatchUpWorker, PipelineWorker, start_worker
from thesisim.render.overlay import OverlayKind, OverlayRaster, overlay_raster
from thesisim.render.playback import PlaybackClock
from thesisim.render.scene import SYNTHETIC_BADGE, PlaybackScene, load_scene, track_from_rows

TABS = (
    ("Project", None),
    ("World", None),
    ("Route & Pedestrian", None),
    ("Sensors", None),
    ("Radio Map Studio", None),
    ("Models", None),
    ("Estimators", None),
    ("Run & Playback", None),
    ("Batch", None),
    ("Results & Figures", None),
    ("Logs & Provenance", None),
    ("Help", None),
)

SCOPE = (
    "<h3>About the scientific scope</h3>"
    "<p><b>thesisim is an engineering tool, not evidence.</b> Every output is SYNTHETIC "
    "(evidence label E0). Synthetic data are never real acquisition data (no E4) and do not "
    "close the accepted limitation S3-R1 (no verified continuous smartphone indoor/outdoor "
    "crossing dataset exists).</p>"
    "<p>EQ-008/EQ-009 is adopted from the Neusypin-school lineage, never owned; in the tested "
    "implementation it is not representation-invariant end to end; the frozen result is a "
    "bounded counterexample, not an impossibility theorem. Probe layers are illustration "
    "only. [ORACLE] arms use truth by design and are upper bounds, not methods.</p>"
    "<p>No estimator shown here is claimed to be superior, novel or validated.</p>"
    "<h3>Quick start</h3><ol><li>Project tab: pick a preset (60 s preview) and press "
    "<b>Run</b>.</li><li>When the run finishes, Run &amp; Playback opens: Space plays, "
    "←/→ step, +/− change the rate, F fits the view, S takes a snapshot.</li>"
    "<li>Tick layers in the Layers dock; select one to edit its style.</li>"
    "<li>Overlay (above the canvas): heatmaps of hidden generator fields.</li>"
    "<li>Help → Guided tour: the 60-second tour of the window.</li></ol>"
    "<p>Documentation: <code>04_codebase/docs/thesisim/reference/gui.md</code>.</p>"
)

FRAME_BUDGET_S = 1 / 30
"""Target frame time; above it the canvas decimates trails and skips particle clouds."""
MAX_WALL_STEP_S = 0.1
"""Largest wall-clock step one playback tick may apply (stalls never skip ahead)."""
DOCK_PERIOD_S = 0.1
"""Docks follow the playhead at most every 0.1 s of wall clock (10 Hz) while playing;
the canvas keeps the full frame rate. Seeks and pauses update them at once."""
CATCH_UP_NOTE = (
    "; computed in the GUI from t = 0 (REQ-GUI-018): not in the published bundle and not "
    "scored; the next Run computes and scores it"
)
FONT_SCALE_KEY = "font_scale"
"""QSettings key of the persisted UI font scale (REQ-GUI-065)."""
FONT_SCALE_RANGE = (0.7, 2.5)
"""Smallest and largest UI font scale; one step of Ctrl+= / Ctrl+- is 0.1."""
FONT_SCALE_STEP = 0.1
_BASE_FONT_PROPERTY = "thesisim_base_point_size"
"""Application property holding the unscaled font size [pt], recorded once."""


@dataclass
class _CatchUp:
    """One estimator the loaded run did not compute, caught up in the background."""

    family: str
    config: dict[str, Any]
    rows: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    time_s: float = float("-inf")
    done: bool = False
    error: str | None = None
    """Why the catch-up was refused; a refused name is not retried until another run loads."""
    worker: CatchUpWorker | None = None
    thread: QThread | None = None


class _StyleEdit(QUndoCommand):
    def __init__(self, panel: LayerPanel, name: str, old: LayerStyle, new: LayerStyle) -> None:
        super().__init__(f"Style of {name}")
        self.panel, self.name, self.old, self.new = panel, name, old, new
        self.first = True

    def redo(self) -> None:
        if self.first:
            self.first = False
            return
        self.panel.set_style(self.name, self.new)

    def undo(self) -> None:
        self.panel.set_style(self.name, self.old)


class _ProjectEdit(QUndoCommand):
    """One accepted editor change: a before/after pair of immutable projects."""

    def __init__(self, window: MainWindow, label: str, old: Any, new: Any) -> None:
        super().__init__(label)
        self.window, self.old, self.new = window, old, new

    def redo(self) -> None:
        self.window.show_project(self.new)

    def undo(self) -> None:
        self.window.show_project(self.old)


class _SurveyEdit(QUndoCommand):
    """One accepted Radio Map Studio change: a before/after pair of immutable surveys."""

    def __init__(self, studio: RadioMapStudio, label: str, old: Any, new: Any) -> None:
        super().__init__(label)
        self.studio, self.old, self.new = studio, old, new

    def redo(self) -> None:
        self.studio.set_survey(self.new)

    def undo(self) -> None:
        self.studio.set_survey(self.old)


class _DocumentEdit(QUndoCommand):
    """One accepted Models or Estimators change: a before/after pair of run documents."""

    def __init__(
        self, window: MainWindow, tab: ModelsTab | EstimatorsTab, label: str, old: Any, new: Any
    ) -> None:
        super().__init__(label)
        self.window, self.tab, self.old, self.new = window, tab, old, new

    def redo(self) -> None:
        self.window.show_document(self.tab, self.new)

    def undo(self) -> None:
        self.window.show_document(self.tab, self.old)


class MainWindow(QMainWindow):
    """thesisim desktop shell."""

    def __init__(self, data_root: Path | None = None, *, onboarding: bool = True) -> None:
        super().__init__()
        self.setWindowTitle(f"thesisim — {SYNTHETIC_BADGE}")
        self.resize(1500, 950)
        self.settings = settings()
        self.data_root = data_root or Path.cwd() / "data" / "thesisim" / "gui"
        self.scene: PlaybackScene | None = None
        self.bundles: RunBundles | None = None
        self.clock = PlaybackClock(0.0, 1.0)
        self.styles: dict[str, LayerStyle] = {}
        self.theme: Theme = LIGHT
        self.frame_times: deque[float] = deque(maxlen=120)
        self._last_tick = time.perf_counter()
        self._last_table = 0.0
        self._last_docks = 0.0
        self._thread: QThread | None = None
        self._worker: PipelineWorker | None = None
        self._overlay_thread: QThread | None = None
        self._overlay_worker: CallWorker | None = None
        self._overlay_cache: dict[tuple[str, str | None], OverlayRaster] = {}
        self._overlay_wanted: tuple[OverlayKind | None, str | None] = (None, None)
        self._overlay_errors: dict[tuple[str, str | None], str] = {}
        self._tour_target: QWidget | None = None
        self._run_layers: set[str] = set()
        """Layers the loaded run's estimation bundle published (not caught-up layers)."""
        self._catch: dict[str, _CatchUp] = {}
        """Catch-ups of the loaded run, by roster name (REQ-GUI-018, M9 block 4b)."""
        self._catch_queue: list[str] = []
        self._catch_running: str | None = None
        self._catch_generation = 0
        self._catch_orphans: list[tuple[QThread, CatchUpWorker]] = []
        """Cancelled catch-up threads still in their uninterruptible front; kept referenced
        until they end, so Qt never destroys a running thread."""
        self._video: Any = None
        """The open ``gui.video_dialog.VideoDialog`` (REQ-GUI-056, M11), if any."""
        self.undo = QUndoStack(self)
        """Layer-style edits of the loaded run (cleared when another run is loaded)."""
        self.project_undo = QUndoStack(self)
        """Project edits from the editor tabs; clean = the saved or loaded project."""
        self.undo_group = QUndoGroup(self)
        self.undo_group.addStack(self.undo)
        self.undo_group.addStack(self.project_undo)
        self.survey_undo = QUndoStack(self)
        """Radio Map Studio survey edits (active while the studio tab is shown)."""
        self.undo_group.addStack(self.survey_undo)
        self.models_undo = QUndoStack(self)
        """Models-tab edits of the model-run document (active while the tab is shown)."""
        self.estimation_undo = QUndoStack(self)
        """Estimators-tab edits of the estimation document (active while the tab is shown)."""
        self.undo_group.addStack(self.models_undo)
        self.undo_group.addStack(self.estimation_undo)
        self.undo_group.setActiveStack(self.project_undo)
        self._dirty_at_clean = False
        self._build()
        self._project_changed(self.project_tab.project)
        self._actions()
        self._shortcuts()
        self.font_scale = 1.0
        stored = self.settings.value(FONT_SCALE_KEY, 1.0)
        try:
            self.set_font_scale(float(stored))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            self.set_font_scale(1.0)
        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._tick)
        self.timer.start()
        state = self.settings.value("window_state")
        if isinstance(state, QByteArray):
            self.restoreState(state)
        self.tour = TourCard(self._show_tour_target, self)
        self.tour.finished.connect(lambda: self.settings.setValue(ONBOARDING_KEY, True))
        if onboarding and not self.settings.value(ONBOARDING_KEY, False, type=bool):
            # First run (REQ-GUI-064): load the default project as the 60 s preview and
            # offer the guided tour in a non-modal card.
            self.project_tab.set_project(with_duration(default_project(), 60.0), None, False)
            QTimer.singleShot(0, self.tour.offer)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.nav = QListWidget()
        self.nav.setFixedWidth(170)
        self.nav.setToolTip("Stages and tools (one tab each).")
        self.pages = QStackedWidget()
        self.project_tab = ProjectTab(self.data_root)
        self.world_tab = WorldTab()
        self.route_tab = RouteTab()
        self.sensors_tab = SensorsTab()
        self.radiomap_tab = RadioMapStudio(self.data_root / "radiomap")
        self.radiomap_tab.edited.connect(self.apply_survey_edit)
        self.models_tab = ModelsTab()
        self.estimators_tab = EstimatorsTab()
        self.batch_tab = BatchTab(self.data_root / "batch")
        self.results_tab = ResultsTab(
            self.data_root,
            batch_folder=lambda: self.batch_tab.output_dir,
            loaded_run=lambda: self.bundles.root if self.bundles is not None else None,
        )
        self.logs_tab = LogsTab(
            self.data_root,
            loaded_run=lambda: self.bundles.root if self.bundles is not None else None,
        )
        self.models_tab.edited.connect(
            lambda label, doc: self.apply_document_edit(self.models_tab, label, doc)
        )
        self.estimators_tab.edited.connect(
            lambda label, doc: self.apply_document_edit(self.estimators_tab, label, doc)
        )
        self.editors: list[EditorTab] = [self.world_tab, self.route_tab, self.sensors_tab]
        for editor in self.editors:
            editor.edited.connect(self.apply_project_edit)
        self.canvas = SceneCanvas()
        self.overlay_bar = OverlayBar()
        self.transport = TransportBar()
        playback = QWidget()
        pl = QVBoxLayout(playback)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(self.overlay_bar)
        pl.addWidget(self.canvas, 1)
        pl.addWidget(self.transport)
        for name, planned in TABS:
            self.nav.addItem(name)
            if name == "Project":
                self.pages.addWidget(self.project_tab)
            elif name == "World":
                self.pages.addWidget(self.world_tab)
            elif name == "Route & Pedestrian":
                self.pages.addWidget(self.route_tab)
            elif name == "Sensors":
                self.pages.addWidget(self.sensors_tab)
            elif name == "Radio Map Studio":
                self.pages.addWidget(self.radiomap_tab)
            elif name == "Models":
                self.pages.addWidget(self.models_tab)
            elif name == "Estimators":
                self.pages.addWidget(self.estimators_tab)
            elif name == "Run & Playback":
                self.pages.addWidget(playback)
            elif name == "Batch":
                self.pages.addWidget(self.batch_tab)
            elif name == "Results & Figures":
                self.pages.addWidget(self.results_tab)
            elif name == "Logs & Provenance":
                self.pages.addWidget(self.logs_tab)
            elif name == "Help":
                self.pages.addWidget(self._help_page())
            else:
                empty = QLabel(
                    f"<h3>{name}</h3><p>Planned for {planned}</p><p>Meanwhile, configure through the project YAML and the CLI (<code>thesisim --help</code>).</p>"
                )
                empty.setWordWrap(True)
                empty.setAlignment(Qt.AlignmentFlag.AlignTop)
                self.pages.addWidget(empty)
        self.nav.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.nav.currentRowChanged.connect(self._tab_changed)
        central = QWidget()
        cl = QHBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(self.nav)
        cl.addWidget(self.pages, 1)
        self.setCentralWidget(central)
        self.layers = LayerPanel()
        self.layers.changed.connect(self._styles_changed)
        self.layers.edited.connect(lambda n, o, s: self.undo.push(_StyleEdit(self.layers, n, o, s)))
        self.error_panel, self.nees_panel = ErrorPanel(), NeesPanel()
        self.availability_panel, self.gamma_panel = AvailabilityPanel(), GammaPanel()
        self.metrics = MetricsTable()
        self.block2: dict[str, PlotPanel] = {title: cls() for title, cls in BLOCK2_PANELS}
        self.panels: list[PlotPanel] = [
            self.error_panel,
            self.nees_panel,
            self.availability_panel,
            self.gamma_panel,
            *self.block2.values(),
        ]
        self.docks: dict[str, QDockWidget] = {}
        bottom = Qt.DockWidgetArea.BottomDockWidgetArea
        for title, widget, area in (
            ("Layers", self.layers, Qt.DockWidgetArea.RightDockWidgetArea),
            ("Live metrics", self.metrics, Qt.DockWidgetArea.RightDockWidgetArea),
            ("Horizontal error", self.error_panel, bottom),
            ("NEES", self.nees_panel, bottom),
            ("Availability", self.availability_panel, bottom),
            ("EQ-008/EQ-009 γ", self.gamma_panel, bottom),
            *((title, panel, bottom) for title, panel in self.block2.items()),
        ):
            dock = QDockWidget(title, self)
            dock.setObjectName(f"dock_{title}")
            dock.setWidget(widget)
            self.addDockWidget(area, dock)
            self.docks[title] = dock
        # Two bottom tab groups: estimator diagnostics, then sensor and model inputs.
        for first, second in (
            ("NEES", "Availability"),
            ("Availability", "EQ-008/EQ-009 γ"),
            ("EQ-008/EQ-009 γ", "Detector"),
            ("Detector", "IMM modes"),
            ("IMM modes", "Factor graph"),
            ("Factor graph", "Compute time"),
            ("RSSI", "GNSS"),
            ("GNSS", "Magnetic"),
            ("Magnetic", "Steps & PDR"),
            ("Steps & PDR", "ML models"),
            ("ML models", "Preprocessing"),
        ):
            self.tabifyDockWidget(self.docks[first], self.docks[second])
        self.docks["NEES"].raise_()
        self.docks["RSSI"].raise_()
        badge = QLabel(f"  {SYNTHETIC_BADGE}  ")
        badge.setStyleSheet(
            "background: #b00020; color: white; font-weight: bold; border-radius: 3px;"
        )
        badge.setToolTip(
            "All data in this application are synthetic (E0); never real or thesis evidence."
        )
        self.fps = QLabel("")
        self.statusBar().addPermanentWidget(self.fps)
        self.statusBar().addPermanentWidget(badge)
        self.statusBar().showMessage("No run loaded: Project tab → Run, or File → Open run…")
        self.transport.play.connect(self.toggle_play)
        self.transport.step.connect(lambda d: self._seek(self.clock.step(d)))
        self.transport.jump.connect(lambda d: self._seek(self.clock.jump_mark(d)))
        self.transport.edge.connect(
            lambda d: self._seek(self.clock.end if d > 0 else self.clock.start)
        )
        self.transport.rate.connect(self.clock.set_rate)
        self.transport.timeline.seek.connect(self._seek)
        self.transport.speed_requested.connect(self.apply_walking_speed)
        self.project_tab.project_changed.connect(self._project_changed)
        self.project_tab.loaded.connect(self._project_loaded)
        self.project_tab.saved.connect(self._project_saved)
        self.project_undo.cleanChanged.connect(self._undo_clean)
        self.project_tab.run_requested.connect(self.run_project)
        self.project_tab.open_run_requested.connect(self.open_run)
        self.project_tab.cancel_requested.connect(self.cancel_run)
        self.overlay_bar.requested.connect(self.request_overlay)
        self.overlay_bar.opacity_changed.connect(
            lambda value: self.canvas.set_overlay(self.canvas.overlay, value)
        )
        self.nav.setCurrentRow(0)

    def _actions(self) -> None:
        menu = self.menuBar()
        file_menu = menu.addMenu("&File")
        for text, slot, key in (
            ("New project", self.project_tab.new_project, QKeySequence.StandardKey.New),
            ("Open project…", self.project_tab.open_dialog, QKeySequence.StandardKey.Open),
            ("Save project", self.project_tab.save, QKeySequence.StandardKey.Save),
            ("Save project as…", self.project_tab.save_as, None),
            ("Open run…", self._open_run_dialog, None),
            ("Snapshot canvas…", self.snapshot_dialog, None),
            ("Export video…", self.video_dialog, None),
            ("Quit", self.close, QKeySequence.StandardKey.Quit),
        ):
            action = QAction(text, self)
            action.triggered.connect(slot)
            if key is not None:
                action.setShortcut(key)
            file_menu.addAction(action)
        edit = menu.addMenu("&Edit")
        undo = self.undo_group.createUndoAction(self, "Undo")
        undo.setShortcut(QKeySequence.StandardKey.Undo)
        redo = self.undo_group.createRedoAction(self, "Redo")
        redo.setShortcut(QKeySequence("Ctrl+Y"))
        edit.addAction(undo)
        edit.addAction(redo)
        view = menu.addMenu("&View")
        dark = QAction("Dark theme", self)
        dark.setCheckable(True)
        dark.toggled.connect(lambda on: self.set_theme(DARK if on else LIGHT))
        view.addAction(dark)
        fit = QAction("Fit view (F)", self)
        fit.triggered.connect(self.canvas.fit)
        view.addAction(fit)
        grid = QAction("Grid in panels", self)
        grid.setCheckable(True)
        grid.setToolTip("Grid lines in the dock panels (off by default to keep playback fast).")
        grid.toggled.connect(self.set_panel_grid)
        view.addAction(grid)
        view.addSeparator()
        for text, step, keys in (
            ("Larger text", 1, ("Ctrl+=", "Ctrl++")),
            ("Smaller text", -1, ("Ctrl+-",)),
            ("Reset text size", 0, ("Ctrl+0",)),
        ):
            action = QAction(text, self)
            action.setShortcuts([QKeySequence(k) for k in keys])
            action.setToolTip("UI font scale, applied to the whole application and remembered.")
            action.triggered.connect(lambda _c=False, s=step: self.step_font_scale(s))
            view.addAction(action)
            self.addAction(action)  # the shortcut works with the menu bar hidden too
        view.addSeparator()
        for dock in self.docks.values():
            view.addAction(dock.toggleViewAction())
        help_menu = menu.addMenu("&Help")
        about = QAction("About the scientific scope", self)
        about.triggered.connect(lambda: self.nav.setCurrentRow(len(TABS) - 1))
        help_menu.addAction(about)
        docs = QAction("Documentation (local)", self)
        docs.triggered.connect(lambda: self.open_docs("site"))
        help_menu.addAction(docs)
        tour = QAction("Guided tour (60 s)", self)
        tour.triggered.connect(lambda: self.tour.go(0))
        help_menu.addAction(tour)
        # REQ-GUI-010: Ctrl+Shift+P searches every menu command and the tabs.
        self.command_palette, self.palette_action = install_palette(
            self, [t for t, _ in TABS], self.nav.setCurrentRow
        )
        help_menu.addSeparator()
        help_menu.addAction(self.palette_action)

    def _shortcuts(self) -> None:
        for key, slot in (
            ("Space", self.toggle_play),
            ("Left", lambda: self._seek(self.clock.step(-1))),
            ("Right", lambda: self._seek(self.clock.step(1))),
            ("+", self.faster),
            ("=", self.faster),
            ("-", self.slower),
            ("F", self.canvas.fit),
            ("S", self.snapshot_dialog),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(slot)

    # ------------------------------------------------------------------ help and font
    def _help_page(self) -> QWidget:
        """Help tab: scope page and quick start, plus links to the local docs (REQ-GUI-023)."""
        page = QWidget()
        layout = QVBoxLayout(page)
        self.help_label = QLabel(SCOPE)
        self.help_label.setWordWrap(True)
        self.help_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        location = docs_location()
        row = QHBoxLayout()
        self.docs_buttons: dict[str, QPushButton] = {}
        for kind, text, target in (
            ("site", "Open the documentation site", location.site),
            ("sources", "Open the documentation sources", location.sources),
            ("scope", "About the scientific scope (docs page)", location.scope),
        ):
            button = QPushButton(text)
            button.setEnabled(target is not None)
            button.setToolTip(str(target) if target is not None else "Not found on this machine.")
            button.clicked.connect(lambda _c=False, k=kind: self.open_docs(k))
            row.addWidget(button)
            self.docs_buttons[kind] = button
        row.addStretch(1)
        if location.sources is None:
            hint = (
                "The documentation sources are not next to this installation "
                "(04_codebase/docs/thesisim in the repository)."
            )
        elif location.site is None:
            hint = (
                f"The documentation site is not built yet: run <code>{BUILD_COMMAND}</code> "
                "from the repository root, or open the Markdown sources."
            )
        else:
            hint = f"Local documentation site: <code>{location.site}</code>"
        self.docs_hint = QLabel(hint)
        self.docs_hint.setWordWrap(True)
        layout.addWidget(self.help_label, 1)
        layout.addLayout(row)
        layout.addWidget(self.docs_hint)
        return page

    def open_docs(self, kind: str) -> Path | None:
        """Open the built docs site, the docs sources or the scope page; return the target.

        ``site`` falls back to the Markdown sources when the site is not built.
        """
        location = docs_location()
        target = {
            "site": location.site or location.sources,
            "sources": location.sources,
            "scope": location.scope,
        }.get(kind)
        if target is None:
            self.statusBar().showMessage(
                "Documentation not found: the docs sources (04_codebase/docs/thesisim) are not "
                f"next to this installation; read them in the repository or build them with "
                f"{BUILD_COMMAND}."
            )
            return None
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(target))):
            self.statusBar().showMessage(
                f"Could not open {target}: no application is registered for it; open the "
                "file from a file browser instead."
            )
            return None
        self.statusBar().showMessage(f"Opened {target}")
        return target

    def set_font_scale(self, scale: float) -> float:
        """Scale the application font (REQ-GUI-065); clamped, persisted, returned.

        Widgets with their own fixed style-sheet sizes (small notes) keep them.
        """
        low, high = FONT_SCALE_RANGE
        scale = round(min(max(scale, low), high), 2)
        app = QApplication.instance()
        if isinstance(app, QApplication):
            base = app.property(_BASE_FONT_PROPERTY)
            if not isinstance(base, float) or base <= 0:
                base = app.font().pointSizeF() if app.font().pointSizeF() > 0 else 9.0
                app.setProperty(_BASE_FONT_PROPERTY, float(base))
            font = app.font()
            font.setPointSizeF(float(base) * scale)
            app.setFont(font)
        self.font_scale = scale
        self.settings.setValue(FONT_SCALE_KEY, scale)
        return scale

    def step_font_scale(self, step: int) -> float:
        """Ctrl+= larger, Ctrl+- smaller (one 0.1 step), Ctrl+0 back to 1.0."""
        scale = 1.0 if step == 0 else self.font_scale + step * FONT_SCALE_STEP
        scale = self.set_font_scale(scale)
        self.statusBar().showMessage(f"Text size {scale:.0%} (Ctrl+= / Ctrl+- / Ctrl+0)")
        return scale

    # ------------------------------------------------------------------ scene
    def set_theme(self, theme: Theme) -> None:
        """Switch light/dark theme."""
        self.theme = theme
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(app, theme)
        self.canvas.set_theme(theme)
        for panel in self.panels:
            panel.widget.setBackground(theme.canvas)
        self._render()

    def set_scene(self, scene: PlaybackScene, bundles: RunBundles | None = None) -> None:
        """Show a loaded scene in the canvas, layer panel and docks."""
        self._stop_catch_ups()
        self.scene, self.bundles = scene, bundles
        self._run_layers = set(scene.tracks)
        self.styles = default_styles(scene)
        self.clock = PlaybackClock(scene.start, scene.end, scene.output_times(), scene.marks())
        self.transport.timeline.configure(
            scene.start,
            scene.end,
            scene.segment_bands(),
            [t for t, _ in scene.events],
            [t for t, _ in scene.speed_commands],
        )
        self.canvas.set_scene(scene)
        self._overlay_cache.clear()
        self._overlay_wanted = (None, None)
        self.overlay_bar.set_scene(scene)
        self.layers.set_scene(scene, self.styles)
        for panel in self.panels:
            panel.set_scene(scene, self.styles)
        self.undo.clear()
        self.nav.setCurrentRow([t for t, _ in TABS].index("Run & Playback"))
        self.statusBar().showMessage(
            f"Loaded run: {len(scene.tracks)} layers, {scene.end - scene.start:.1f} s (synthetic E0)"
        )
        self._seek(scene.start)

    def open_run(self, root: Path) -> None:
        """Load the newest bundles under a ``run_single`` directory; report errors inline."""
        try:
            bundles = latest_run(root)
            scene = load_scene(
                bundles.sensors, bundles.estimation, bundles.evaluation, bundles.models
            )
        except ThesisimError as exc:
            self.statusBar().showMessage(
                f"Cannot open run {root}: {exc} — choose a folder written by Run (File → Open "
                "run…); the loaded run is unchanged."
            )
            return
        self.set_scene(scene, bundles)

    def _open_run_dialog(self) -> None:
        name = QFileDialog.getExistingDirectory(self, "Open finished run", str(self.data_root))
        if name:
            self.open_run(Path(name))

    # ------------------------------------------------------------------ runs
    def run_project(self, project: Any, output_root: Path) -> None:
        """Start a background run of ``project``; the GUI keeps rendering."""
        if self._thread is not None and self._thread.isRunning():
            self.statusBar().showMessage(
                "A run is already in progress: wait for it to finish, or press Cancel in the "
                "Project tab, before starting another."
            )
            return
        self._worker = PipelineWorker(
            project,
            output_root,
            models=self.models_tab.ensure_document(),
            estimation=self.estimators_tab.ensure_document(),
        )
        self._worker.progress.connect(self.project_tab.set_progress)
        self._worker.finished.connect(self._run_finished)
        self._worker.failed.connect(self._run_failed)
        self.project_tab.set_running(True, f"Writing to {output_root}")
        self._thread = start_worker(self._worker)

    def cancel_run(self) -> None:
        """Request cancellation of the background run."""
        if self._worker is not None:
            self._worker.cancel()
            self.project_tab.set_running(True, "Cancelling after the current stage…")

    def _run_finished(self, bundles: RunBundles) -> None:
        self.project_tab.set_running(False, f"Finished: {bundles.root}")
        try:
            scene = load_scene(
                bundles.sensors, bundles.estimation, bundles.evaluation, bundles.models
            )
        except ThesisimError as exc:
            self.statusBar().showMessage(
                f"Run finished but cannot be loaded for playback: {exc} — the bundles are on "
                f"disk in {bundles.root}; inspect them in Logs & Provenance or Results & Figures."
            )
            return
        self.set_scene(scene, bundles)

    def _run_failed(self, message: str) -> None:
        if message.startswith("Cancelled"):
            text = f"{message}; finished bundles stay on disk. Press Run to start again."
        else:
            text = (
                f"Run stopped: {message}. Finished stages stay on disk; the failing stage is "
                "named in run_log.jsonl (Logs & Provenance). Fix the project and press Run."
            )
        self.project_tab.set_running(False, text)
        self.statusBar().showMessage(text)

    # ------------------------------------------------------------------ project edits
    def apply_project_edit(self, label: str, project: Any) -> None:
        """Push one editor change onto the project undo stack (it applies it at once)."""
        self.project_undo.push(_ProjectEdit(self, label, self.project_tab.project, project))
        self.statusBar().showMessage(f"Edited: {label} (Ctrl+Z undoes)")

    def apply_survey_edit(self, label: str, survey: Any) -> None:
        """Push one Radio Map Studio change onto the survey undo stack (applied at once)."""
        self.survey_undo.push(
            _SurveyEdit(self.radiomap_tab, label, self.radiomap_tab.survey, survey)
        )
        self.statusBar().showMessage(f"Survey edited: {label} (Ctrl+Z undoes)")

    def apply_document_edit(
        self, tab: ModelsTab | EstimatorsTab, label: str, document: Any
    ) -> None:
        """Push one Models or Estimators change onto that tab's undo stack (applied at once)."""
        stack = self.models_undo if tab is self.models_tab else self.estimation_undo
        stack.push(_DocumentEdit(self, tab, label, tab.document, document))
        self.statusBar().showMessage(f"Edited: {label} (Ctrl+Z undoes)")

    def show_document(self, tab: ModelsTab | EstimatorsTab, document: Any) -> None:
        """Show a run document (undo/redo target) and keep the dependent views in step."""
        tab.set_document(document)
        if tab is self.models_tab:
            self.estimators_tab.set_models(document)
        else:
            self.sync_layers_with_roster()

    def sync_layers_with_roster(self) -> list[str]:
        """Live enable/disable on the loaded run (REQ-GUI-018): show, hide or catch up layers.

        An estimator of the loaded run follows its box at once. One that the run did not
        compute is caught up in the background (M9 block 4b, ADR-066): computed from t = 0
        over the run's own inputs, drawn up to the playhead as its rows arrive, then followed
        live; it is neither written into the bundle nor scored (the next **Run** does both).
        Unticking hides it; the computation keeps its rows for the session. Without a loaded
        run's bundles it is listed for the next **Run**. Returns the enabled names missing
        from the loaded run's bundle.
        """
        document = self.estimators_tab.document
        if document is None or not self.layers.styles:
            return []
        enabled = set(run_edits.enabled_names(document))
        missing: list[str] = []
        for row in run_edits.roster_rows(document, self.estimators_tab.entries):
            if row.family in ("detectors", "reference"):
                continue
            on = row.name in enabled
            if row.name not in self._run_layers and on:
                missing.append(row.name)
                self._want_catch_up(row.name, row.family, document)
            style = self.layers.styles.get(row.name)
            if style is not None and style.visible != on:
                self.layers.set_style(row.name, replace(style, visible=on))
        waiting = [n for n in missing if n not in self._catch]
        if waiting:
            self.statusBar().showMessage(
                f"Not in the loaded run, computed by the next Run: {', '.join(waiting)}"
            )
        elif missing:
            self._catch_up_status()
        return missing

    # ------------------------------------------------------------------ catch-up
    def _want_catch_up(self, name: str, family: str, document: Any) -> None:
        if name in self._catch or self.bundles is None or self.scene is None:
            return
        self._catch[name] = _CatchUp(family, run_edits.entry_config(document, name))
        self._catch_queue.append(name)
        self._next_catch_up()

    def _next_catch_up(self) -> None:
        if self._catch_running is not None or not self._catch_queue or self.bundles is None:
            return
        name = self._catch_queue.pop(0)
        job = self._catch[name]
        b = self.bundles
        worker = CatchUpWorker(
            self._catch_generation, name, b.estimation, b.sensors, b.models, job.family, job.config
        )
        worker.progress.connect(self._catch_up_progress)
        worker.finished.connect(self._catch_up_finished)
        worker.failed.connect(self._catch_up_failed)
        job.worker, self._catch_running = worker, name
        job.thread = start_worker(worker)

    def _stop_catch_ups(self) -> None:
        """Another run is loaded (or the window closes): drop every catch-up of this run."""
        self._catch_generation += 1
        self._catch_orphans = [(t, w) for t, w in self._catch_orphans if t.isRunning()]
        for job in self._catch.values():
            if job.worker is not None:
                job.worker.cancel()
            if job.thread is not None:
                job.thread.quit()
                if not job.thread.wait(5000) and job.worker is not None:
                    self._catch_orphans.append((job.thread, job.worker))
        self._catch.clear()
        self._catch_queue.clear()
        self._catch_running = None

    def _show_catch_up(self, name: str) -> None:
        job, scene = self._catch[name], self.scene
        if scene is None:
            return
        tracks = {k: track_from_rows(k, v) for k, v in job.rows.items() if v}
        self.scene = scene.with_tracks(tracks)
        self.canvas.update_tracks(self.scene)
        document = self.estimators_tab.document
        on = document is not None and name in run_edits.enabled_names(document)
        for layer, track in sorted(tracks.items()):
            if layer not in self.layers.styles:
                style = track_style(track, self.layers.group_size(track.category))
                if layer == name:
                    style = replace(style, visible=on)
                self.layers.add_layer(track, style, CATCH_UP_NOTE)
        self._render()

    def _catch_up_status(self) -> None:
        parts = []
        for name, job in self._catch.items():
            if job.error is not None:
                parts.append(f"{name}: refused ({job.error}); the next Run computes it")
            elif job.done:
                parts.append(f"{name}: caught up, following live")
            elif job.time_s < self.clock.time:
                reached = "starting" if job.time_s == float("-inf") else f"t = {job.time_s:.1f} s"
                parts.append(f"{name}: catching up, {reached} of playhead {self.clock.time:.1f} s")
            else:
                parts.append(f"{name}: caught up at t = {job.time_s:.1f} s, following live")
        self.statusBar().showMessage("Catch-up (E0, not scored): " + "; ".join(parts))

    def _catch_up_progress(self, generation: int, name: str, rows: Any, time_s: float) -> None:
        if generation != self._catch_generation or name not in self._catch:
            return
        job = self._catch[name]
        job.rows, job.time_s = rows, time_s
        self._show_catch_up(name)
        self._catch_up_status()

    def _catch_up_finished(self, generation: int, name: str, rows: Any) -> None:
        if generation != self._catch_generation or name not in self._catch:
            return
        job = self._catch[name]
        job.rows, job.done, job.worker = rows, True, None
        self._catch_running = None
        self._show_catch_up(name)
        self._catch_up_status()
        self._next_catch_up()

    def _catch_up_failed(self, generation: int, name: str, message: str) -> None:
        if generation != self._catch_generation or name not in self._catch:
            return
        job = self._catch[name]
        job.error, job.worker = message, None
        self._catch_running = None
        self._catch_up_status()
        self._next_catch_up()

    def show_project(self, project: Any) -> None:
        """Show ``project`` everywhere (undo/redo target); marks it unsaved."""
        self.project_tab.set_project(project, self.project_tab.path, True)

    def _project_changed(self, project: Any) -> None:
        current = self.pages.currentWidget()
        for editor in self.editors:
            editor.project = project
            editor.stale = True
            if editor is current:
                self._refresh_editor(editor)
        self.radiomap_tab.set_run_project(project)
        if current is self.radiomap_tab:
            self._refresh_studio()
        self.models_tab.set_run_project(project)
        if current is self.models_tab:
            self._refresh_document_tab(self.models_tab)

    def _refresh_document_tab(self, tab: ModelsTab | EstimatorsTab) -> None:
        if tab.document is None:
            tab.ensure_document()
            tab.stale = True
        if tab is self.estimators_tab and self.estimators_tab.models is None:
            self.estimators_tab.models = self.models_tab.ensure_document()
        if tab.stale:
            tab.stale = False
            tab.status.setText("")
            tab.refresh()

    def _refresh_studio(self) -> None:
        studio = self.radiomap_tab
        if studio.survey is None:
            studio.ensure_survey()
            studio.stale = True
        if studio.stale:
            studio.stale = False
            studio.status.setText("")
            studio.refresh()

    def _refresh_editor(self, editor: EditorTab) -> None:
        if editor.stale and editor.project is not None:
            editor.stale = False
            editor.status.setText("")
            editor.refresh()

    def _project_loaded(self) -> None:
        self._dirty_at_clean = self.project_tab.dirty
        self.project_undo.clear()
        self.project_undo.setClean()

    def _project_saved(self) -> None:
        self._dirty_at_clean = False
        self.project_undo.setClean()

    def _undo_clean(self, clean: bool) -> None:
        if clean:  # undone or redone back to the loaded or saved project
            self.project_tab._set_dirty(self._dirty_at_clean)

    def _tab_changed(self, row: int) -> None:
        name = TABS[row][0] if 0 <= row < len(TABS) else ""
        stacks = {
            "Run & Playback": self.undo,
            "Radio Map Studio": self.survey_undo,
            "Models": self.models_undo,
            "Estimators": self.estimation_undo,
        }
        self.undo_group.setActiveStack(stacks.get(name, self.project_undo))
        current = self.pages.widget(row)
        if isinstance(current, EditorTab):
            self._refresh_editor(current)
        elif current is self.radiomap_tab:
            self._refresh_studio()
        elif current is self.models_tab or current is self.estimators_tab:
            self._refresh_document_tab(current)
        elif current is self.logs_tab:
            self.logs_tab.show_if_empty()

    def apply_walking_speed(self, speed_mps: float) -> None:
        """Append a speed command at the playhead (decision 4b) and re-run in the background."""
        try:
            project = with_speed_command(
                self.project_tab.current_project(), self.clock.time, speed_mps
            )
        except ThesisimError as exc:
            self.statusBar().showMessage(
                f"Speed change refused: {exc} — the project is unchanged; move the playhead "
                "after the last speed command and choose 0.5–2.0 m/s."
            )
            return
        self.apply_project_edit(f"Walking speed {speed_mps:g} m/s", project)
        self.statusBar().showMessage(
            f"Speed {speed_mps:g} m/s from t = {self.clock.time:.2f} s: re-running in the background…"
        )
        self.run_project(project, self.project_tab.run_root())

    def set_panel_grid(self, on: bool) -> None:
        """View menu: grid lines in every dock panel."""
        for panel in self.panels:
            panel.set_grid(on)

    # ------------------------------------------------------------------ overlay
    def request_overlay(self, kind: OverlayKind | None, transmitter_id: str | None) -> None:
        """Show a heatmap overlay; uncached rasters are computed in a worker thread.

        The latest request wins: while one raster is computed, newer requests only update
        the wanted overlay, which is served when the worker thread has finished.
        """
        self._overlay_wanted = (kind, transmitter_id)
        scene = self.scene
        if kind is None or scene is None or scene.project is None:
            self.canvas.set_overlay(None)
            self.overlay_bar.show_legend(None)
            return
        key = (kind, transmitter_id)
        cached = self._overlay_cache.get(key)
        if cached is not None:
            self.canvas.set_overlay(cached)
            self.overlay_bar.show_legend(cached)
            return
        if self._overlay_thread is not None:
            self.overlay_bar.show_legend(None, "Computing the previous overlay…")
            return
        project, world = scene.project, scene.world
        transmitters, height = scene.transmitters, scene.receiver_height_m
        self.overlay_bar.show_legend(None, "Computing overlay in the background…")
        worker = CallWorker(
            lambda: overlay_raster(
                project,
                world,
                transmitters,
                kind,
                transmitter_id=transmitter_id,
                height_m=height,
            )
        )
        worker.finished.connect(lambda raster, k=key: self._overlay_cache.__setitem__(k, raster))
        worker.failed.connect(lambda message, k=key: self._overlay_errors.__setitem__(k, message))
        self._overlay_worker = worker
        self._overlay_thread = start_worker(worker)
        self._overlay_thread.finished.connect(self._overlay_done)

    def _overlay_done(self) -> None:
        """Worker thread ended: serve the wanted overlay (cached, failed or new)."""
        self._overlay_thread = None
        self._overlay_worker = None
        kind, transmitter_id = self._overlay_wanted
        message = self._overlay_errors.pop((str(kind), transmitter_id), None)
        if message is not None:
            self.canvas.set_overlay(None)
            self.overlay_bar.show_legend(
                None, f"Overlay unavailable: {message} — choose another overlay or transmitter"
            )
            return
        self.request_overlay(kind, transmitter_id)

    # ------------------------------------------------------------------ tour
    def _show_tour_target(self, target: str) -> None:
        outline(self._tour_target, False)
        tabs = [t for t, _ in TABS]
        widgets: dict[str, tuple[str, QWidget]] = {
            "project": ("Project", self.project_tab),
            "canvas": ("Run & Playback", self.canvas),
            "transport": ("Run & Playback", self.transport),
            "layers": ("Run & Playback", self.layers),
            "docks": ("Run & Playback", self.error_panel),
            "help": ("Help", self.help_label),
        }
        entry = widgets.get(target)
        if entry is None:
            self._tour_target = None
            return
        tab, widget = entry
        self.nav.setCurrentRow(tabs.index(tab))
        if target in ("layers", "docks"):
            dock = self.docks["Layers" if target == "layers" else "Horizontal error"]
            dock.show()
            dock.raise_()
        self._tour_target = widget
        outline(widget, True)

    # ------------------------------------------------------------------ playback
    def toggle_play(self) -> None:
        """Space: play/pause."""
        if self.scene is not None:
            self.transport.set_playing(self.clock.toggle())

    def faster(self) -> None:
        """+: next playback rate."""
        self.transport.set_rate(self.clock.faster())

    def slower(self) -> None:
        """−: previous playback rate."""
        self.transport.set_rate(self.clock.slower())

    def _seek(self, t: float) -> None:
        self.clock.seek(t)
        self.transport.set_playing(self.clock.playing)
        self._render(force_table=True)

    def _styles_changed(self, styles: dict[str, LayerStyle]) -> None:
        self.styles = styles
        for panel in (self.error_panel, self.nees_panel, self.availability_panel):
            panel.styles = styles
        self._render()

    def _tick(self) -> None:
        now = time.perf_counter()
        # Clamp the wall step so a stalled event loop never jumps the playhead forward.
        dt, self._last_tick = min(now - self._last_tick, MAX_WALL_STEP_S), now
        if self.scene is None or not self.clock.playing:
            return
        self.clock.advance(dt)
        start = time.perf_counter()
        self._render()
        self.frame_times.append(time.perf_counter() - start)
        if not self.clock.playing:
            self.transport.set_playing(False)

    def _render(self, force_table: bool = False) -> None:
        if self.scene is None:
            return
        t = self.clock.time
        mean = sum(self.frame_times) / len(self.frame_times) if self.frame_times else 0.0
        self.canvas.decimate = 1 if mean < FRAME_BUDGET_S else 2 if mean < 2 * FRAME_BUDGET_S else 4
        self.canvas.skip_particles = mean >= FRAME_BUDGET_S
        self.canvas.render_at(t, self.styles, self.layers.visible_names())
        self.transport.show_time(t, self.clock.end, self.scene.segment_at(t))
        now = time.perf_counter()
        if force_table or not self.clock.playing or now - self._last_docks >= DOCK_PERIOD_S:
            self._last_docks = now
            for panel in self.panels:
                panel.set_time(t)
        if force_table or now - self._last_table > 0.25:
            self._last_table = now
            self.metrics.update_rows(self.scene.running_metrics(t))
        if mean > 0:
            self.fps.setText(f"render {1000 * mean:.1f} ms/frame · decimate {self.canvas.decimate}")

    # ------------------------------------------------------------------ snapshot
    def snapshot_dialog(self) -> None:
        """S: export the canvas as PNG/SVG/PDF with legend and time overlay."""
        if self.scene is None:
            self.statusBar().showMessage(
                "Nothing to snapshot: no run is loaded. Run the project (Project tab → Run) or "
                "open a finished run (File → Open run…)."
            )
            return
        name, _ = QFileDialog.getSaveFileName(
            self,
            "Snapshot",
            str(self.data_root / "snapshot.png"),
            "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)",
        )
        if name:
            path = self.snapshot(Path(name), dpi=300, overwrite=True)
            self.statusBar().showMessage(f"Snapshot written: {path}")

    def snapshot(
        self, path: Path, *, dpi: int = 300, overwrite: bool = False, target: Any = None
    ) -> Path:
        """Export ``target`` (default: the canvas) with a legend and the time stamp.

        The canvas gets the visible-layer legend; a dock panel keeps its own plot legend.
        """
        widget = self.canvas.widget if target is None else target
        legend = (
            [(n, self.styles[n].color) for n in self.layers.visible_names()]
            if widget is self.canvas.widget
            else None
        )
        return snapshot_plot(
            widget,
            path,
            dpi=dpi,
            legend=legend,
            stamp=f"t = {self.clock.time:.2f} s",
            overwrite=overwrite,
        )

    def video_dialog(self) -> None:
        """Open the non-modal video export dialog for the loaded run (REQ-GUI-056)."""
        from thesisim.gui.video_dialog import VideoDialog

        if self.scene is None:
            self.statusBar().showMessage(
                "Nothing to export: no run is loaded. Run the project (Project tab → Run) or "
                "open a finished run (File → Open run…)."
            )
            return
        if self._video is not None and self._video.busy:
            self._video.raise_()
            return
        self._video = VideoDialog(
            self.scene,
            self.styles,
            self.layers.visible_names(),
            self.data_root,
            self,
            start_s=self.clock.time,
        )
        self._video.show()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt API)
        """Save the dock layout; confirm discarding unsaved project changes."""
        if not self.project_tab.confirm_discard():
            event.ignore()
            return
        self.project_tab.close_clean()  # saved or discarded: no crash-recovery file is left
        self.settings.setValue("window_state", self.saveState())
        if self._worker is not None:
            self._worker.cancel()
        self._stop_catch_ups()
        if self._catch_orphans:
            self.statusBar().showMessage("Waiting for a cancelled catch-up to stop…")
        for orphan, _ in self._catch_orphans:
            orphan.wait()  # the run's front cannot be interrupted; a running QThread must not die
        for thread in (self._thread, self._overlay_thread):
            if thread is not None:
                thread.quit()
                thread.wait(2000)
        studio = self.radiomap_tab._thread
        if studio is not None:  # write_radiomap cannot be interrupted half-written
            self.statusBar().showMessage("Waiting for the radio-map generation to finish…")
            studio.wait()
        if self.batch_tab.busy:  # running batch runs finish; the rest stays pending
            self.statusBar().showMessage("Cancelling the batch: waiting for running runs…")
            self.batch_tab.shutdown()
        if self.results_tab.busy:  # a figure being drawn finishes; the rest are not drawn
            self.statusBar().showMessage("Cancelling figure generation…")
            self.results_tab.shutdown()
        if self._video is not None:  # a cancelled export leaves no partial file
            self._video.shutdown()
        event.accept()
