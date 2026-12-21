"""Per-run JSON-lines run log (spec §5.1 item 8, REQ-ARC-006); no Qt.

``thesisim.batch.single_run.run_single`` writes ``run_log.jsonl`` into its output root,
*next to* the stage directories (``sensors/``, ``models/``, ``estimation/``,
``evaluation/``) and therefore outside every bundle: no bundle file, data card, manifest or
artifact hash depends on it. One line is one JSON object (UTF-8, ``\\n`` line ends)::

    {"time_utc": "2026-11-20T15:34:43.123456+00:00", "elapsed_s": 0.0012,
     "session": "20261120T153443123456Z-4242", "level": "INFO", "stage": "sensors",
     "event": "end", "message": "...", "bundle": "...", ...}

Keys always present: ``time_utc`` (wall clock, ISO 8601 UTC), ``elapsed_s`` (monotonic
seconds since the log was opened), ``session`` (one ``run_single`` call), ``level``
(``DEBUG`` | ``INFO`` | ``WARNING`` | ``ERROR``), ``stage`` (a stage name, ``run`` for the
whole call), ``event`` and ``message``. Further keys are the event's key fields (bundle
ID, config hash, seeds, warning codes...).

**The log is not deterministic**: wall-clock times, elapsed seconds and the session ID
change from one execution to the next. That is why it lives outside the bundles and is
never hashed; the deterministic record of a run stays its bundle manifests.

The file is opened in append mode, so a second run into the same output root adds a new
session instead of replacing the first (no silent overwrite). Records of the
``thesisim`` Python logger hierarchy emitted by the stage runners *in the calling thread*
(level WARNING and above, the library default) are copied into the log as ``event: "log"``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RUN_LOG = "run_log.jsonl"
"""File name of the run log inside a ``run_single`` output root."""
LOGGER = "thesisim"
"""Python logger hierarchy whose records are copied into the open run log."""
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
"""Levels a record may carry, from least to most severe."""
REQUIRED_KEYS = ("time_utc", "elapsed_s", "session", "level", "stage", "event", "message")
"""Keys every record carries."""


def _plain(value: Any) -> Any:
    """JSON-safe copy: paths become strings, non-finite floats ``None``, tuples lists."""
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class RunLog:
    """An open JSON-lines run log; every method is safe to call from several threads.

    Args:
        path: The ``run_log.jsonl`` file; created when missing, appended to otherwise.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.session = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + f"-{os.getpid()}"
        self.stage = "run"
        """The stage that copied Python-logger records are attributed to."""
        self._clock = time.perf_counter()
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("a", encoding="utf-8", newline="\n")

    def event(
        self,
        stage: str,
        event: str,
        message: str,
        *,
        level: str = "INFO",
        **fields: Any,
    ) -> None:
        """Append one record and flush it to disk (a crash keeps every earlier line).

        Args:
            stage: Stage name (``sensors``, ``models``, ``estimation``, ``evaluation``) or
                ``run`` for the whole call.
            event: Short event kind (``start``, ``end``, ``warning``, ``error``, ...).
            message: Human-readable sentence.
            level: One of :data:`LEVELS`.
            **fields: Key fields of the event; must not reuse a required key.
        """
        if level not in LEVELS:
            raise ValueError(f"Run-log level must be one of {LEVELS}, not {level!r}")
        clash = sorted(set(fields) & set(REQUIRED_KEYS))
        if clash:
            raise ValueError(f"Run-log fields cannot replace the required keys {clash}")
        record = {
            "time_utc": datetime.now(UTC).isoformat(timespec="microseconds"),
            "elapsed_s": round(time.perf_counter() - self._clock, 6),
            "session": self.session,
            "level": level,
            "stage": stage,
            "event": event,
            "message": message,
            **{k: _plain(v) for k, v in fields.items()},
        }
        line = json.dumps(record, ensure_ascii=False, allow_nan=False, sort_keys=False)
        with self._lock:
            if self._handle.closed:
                return
            self._handle.write(line + "\n")
            self._handle.flush()

    @contextmanager
    def stage_scope(self, stage: str, **fields: Any) -> Iterator[None]:
        """Log ``start`` and ``end`` (with ``duration_s``) of one stage, or ``error``.

        The exception is logged with its type and message and then re-raised unchanged.
        """
        previous, self.stage = self.stage, stage
        started = time.perf_counter()
        self.event(stage, "start", f"Stage {stage} started", **fields)
        try:
            yield
        except BaseException as exc:
            self.event(
                stage,
                "error",
                f"Stage {stage} failed: {type(exc).__name__}: {exc}",
                level="ERROR",
                error_type=type(exc).__name__,
                duration_s=round(time.perf_counter() - started, 6),
            )
            raise
        else:
            self.event(
                stage,
                "end",
                f"Stage {stage} finished",
                duration_s=round(time.perf_counter() - started, 6),
            )
        finally:
            self.stage = previous

    def close(self) -> None:
        """Close the file; later ``event`` calls are ignored."""
        with self._lock:
            self._handle.close()


class _ThreadHandler(logging.Handler):
    """Copies ``thesisim.*`` logger records of one thread into a :class:`RunLog`."""

    def __init__(self, log: RunLog) -> None:
        super().__init__(logging.DEBUG)
        self.log = log
        self.thread = threading.get_ident()

    def filter(self, record: logging.LogRecord) -> bool:
        return record.thread == self.thread

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = record.levelname if record.levelname in LEVELS else "ERROR"
            self.log.event(
                self.log.stage, "log", record.getMessage(), level=level, logger=record.name
            )
        except Exception:  # noqa: BLE001 - logging must never break a run
            self.handleError(record)


@contextmanager
def open_run_log(path: Path) -> Iterator[RunLog]:
    """Open ``path`` as the run log of the calling thread; close it on exit.

    While open, records of the ``thesisim`` logger hierarchy emitted in this thread are
    copied into it (other threads' runs keep their own logs).
    """
    log = RunLog(path)
    handler = _ThreadHandler(log)
    logger = logging.getLogger(LOGGER)
    logger.addHandler(handler)
    try:
        yield log
    finally:
        logger.removeHandler(handler)
        log.close()


@dataclass(frozen=True)
class RunLogContent:
    """Parsed run log: the valid records and the line numbers that were not JSON objects."""

    records: tuple[dict[str, Any], ...]
    bad_lines: tuple[int, ...]
    """1-based numbers of lines that are not a JSON object with the required keys (for
    example the half-written last line of a crashed process)."""

    def sessions(self) -> list[str]:
        """Session IDs in order of first appearance."""
        return list(dict.fromkeys(str(r["session"]) for r in self.records))


def read_run_log(path: Path) -> RunLogContent:
    """Read ``path``; malformed lines are reported, never raised.

    Raises:
        OSError: if the file cannot be read.
    """
    records: list[dict[str, Any]] = []
    bad: list[int] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            bad.append(number)
            continue
        if not isinstance(value, dict) or not all(k in value for k in REQUIRED_KEYS):
            bad.append(number)
            continue
        records.append(value)
    return RunLogContent(tuple(records), tuple(bad))
