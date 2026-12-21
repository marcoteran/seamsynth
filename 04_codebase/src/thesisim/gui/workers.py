"""Background workers (REQ-GUI-057/062): the GUI thread only renders.

Garbage collection while a worker runs. CPython's cyclic collector runs in whichever thread
allocates when a threshold is crossed. If that is a worker thread and the garbage holds Qt
objects (for example a closed window kept alive by signal-lambda cycles), their C++
destructors run outside the GUI thread, which Qt does not allow and which was observed to
deadlock (S-025: a worker parked in pure-Python YAML parsing, idle CPU, GUI thread waiting
for the GIL). While any worker runs, automatic collection is therefore disabled and a GUI
thread timer collects instead (the pattern of ``pyqtgraph.util.garbage_collector``).
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QCoreApplication, QObject, QThread, QTimer, Signal

from thesisim.batch.single_run import RunCancelled, run_single
from thesisim.sensors.project import InertialProject


class PipelineWorker(QObject):
    """Runs ``thesisim.batch.single_run.run_single`` in its own ``QThread``."""

    progress = Signal(str, int, int)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        project: InertialProject | None,
        output_root: Path,
        models: Any = None,
        estimation: Any = None,
    ) -> None:
        super().__init__()
        self.project, self.output_root = project, output_root
        self.models, self.estimation = models, estimation
        """Edited model-run and estimation documents (``None``: section 7 defaults)."""
        self._cancel = False

    def cancel(self) -> None:
        """Ask the run to stop before its next stage (stages are never cut half-written)."""
        self._cancel = True

    def run(self) -> None:
        """Thread entry point; emits ``finished(RunBundles)`` or ``failed(message)``."""
        try:
            bundles = run_single(
                self.project,
                self.output_root,
                progress=lambda stage, i, n: self.progress.emit(stage, i, n),
                cancelled=lambda: self._cancel,
                models=self.models,
                estimation=self.estimation,
            )
        except RunCancelled as exc:
            self.failed.emit(f"Cancelled: {exc}")
        except Exception as exc:  # noqa: BLE001 - surfaced non-modally, never crashes the GUI
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.finished.emit(bundles)


class CallWorker(QObject):
    """Runs one headless callable (for example an overlay raster) in its own ``QThread``."""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, call: Callable[[], Any]) -> None:
        super().__init__()
        self.call = call

    def run(self) -> None:
        """Thread entry point; emits ``finished(result)`` or ``failed(message)``."""
        try:
            result = self.call()
        except Exception as exc:  # noqa: BLE001 - surfaced non-modally, never crashes the GUI
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.finished.emit(result)


CATCH_UP_CHUNK = 400
"""Events one catch-up step consumes before checking for cancellation."""
CATCH_UP_EMIT_S = 0.25
"""Least wall-clock time between two partial-track emissions of a catch-up [s]."""


class CatchUpWorker(QObject):
    """Computes one estimator over the loaded run in its own ``QThread`` (REQ-GUI-018).

    Wraps ``thesisim.estimation.catch_up.CatchUp``: the expensive front (inputs, reference,
    detectors) runs first, then events in chunks of ``CATCH_UP_CHUNK``. ``progress`` carries
    a copy of the rows so far and the receipt time reached, at most every
    ``CATCH_UP_EMIT_S`` of wall clock; ``finished`` carries the complete rows. Every signal
    starts with the worker's ``generation`` and the estimator name.
    """

    progress = Signal(int, str, object, float)
    finished = Signal(int, str, object)
    failed = Signal(int, str, str)

    def __init__(
        self,
        generation: int,
        name: str,
        estimation_bundle: Path,
        sensor_bundle: Path,
        model_bundle: Path | None,
        family: str,
        config: dict[str, Any],
    ) -> None:
        super().__init__()
        self.generation, self.name = generation, name
        """``generation`` identifies the loaded run; the window ignores older generations."""
        self.args = (estimation_bundle, sensor_bundle, model_bundle, family, config)
        self._cancel = False

    def cancel(self) -> None:
        """Stop after the current chunk; nothing is published, the rows are dropped."""
        self._cancel = True

    def run(self) -> None:
        """Thread entry point; emits ``finished(name, rows)`` or ``failed(name, message)``."""
        import time

        from thesisim.estimation.catch_up import CatchUp

        try:
            job = CatchUp(*self.args)
            last = time.perf_counter()
            while not self._cancel and not job.advance(CATCH_UP_CHUNK):
                now = time.perf_counter()
                if now - last >= CATCH_UP_EMIT_S:
                    last = now
                    rows = {k: list(v) for k, v in job.rows.items()}
                    self.progress.emit(self.generation, self.name, rows, job.time_s)
        except Exception as exc:  # noqa: BLE001 - surfaced non-modally, never crashes the GUI
            self.failed.emit(self.generation, self.name, f"{type(exc).__name__}: {exc}")
            return
        if self._cancel:
            self.failed.emit(self.generation, self.name, "Cancelled")
        else:
            rows = {k: list(v) for k, v in job.rows.items()}
            self.finished.emit(self.generation, self.name, rows)


GC_INTERVAL_MS = 1000
"""GUI-thread collection period while automatic collection is suspended [ms]."""


class GuiThreadGc(QObject):
    """Suspends automatic garbage collection while workers run; collects in the GUI thread.

    One instance lives in the GUI thread (``instance()``). ``acquire`` before a worker
    starts, ``release`` (queued to the GUI thread) when its thread has finished; the previous
    automatic-collection state is restored when the last worker ends.
    """

    _instance: GuiThreadGc | None = None

    def __init__(self) -> None:
        super().__init__()
        self.active = 0
        self.was_enabled = True
        self.timer = QTimer(self)
        self.timer.setInterval(GC_INTERVAL_MS)
        self.timer.timeout.connect(self.collect)

    @classmethod
    def instance(cls) -> GuiThreadGc:
        """The GUI-thread singleton (created on first use, in the calling GUI thread)."""
        if cls._instance is None:
            cls._instance = cls()
            app = QCoreApplication.instance()
            if app is not None:
                cls._instance.moveToThread(app.thread())
        return cls._instance

    def collect(self) -> None:
        """Collect in the GUI thread (timer slot)."""
        gc.collect()

    def acquire(self) -> None:
        """A worker is about to start: collect now, then suspend automatic collection."""
        if self.active == 0:
            self.was_enabled = gc.isenabled()
            gc.collect()
            gc.disable()
            self.timer.start()
        self.active += 1

    def release(self) -> None:
        """A worker thread has finished; restore collection after the last one."""
        self.active = max(self.active - 1, 0)
        if self.active == 0:
            self.timer.stop()
            gc.collect()
            if self.was_enabled:
                gc.enable()


def start_worker(worker: PipelineWorker | CallWorker | CatchUpWorker) -> QThread:
    """Move ``worker`` to a new thread, wire clean-up and start it; return the thread.

    Automatic garbage collection is suspended while the thread runs (see the module
    docstring); the GUI-thread ``GuiThreadGc`` collects meanwhile.
    """
    guard = GuiThreadGc.instance()
    thread = QThread()
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(thread.quit)
    worker.failed.connect(thread.quit)
    thread.finished.connect(guard.release)  # queued: guard lives in the GUI thread
    guard.acquire()
    thread.start()
    return thread
