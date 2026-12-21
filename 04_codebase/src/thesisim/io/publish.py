"""Publish a finished working directory under its final name, tolerating brief Windows locks.

Every producer of ``thesisim`` writes into a hidden working directory and renames it to its
final name only when all files are complete. On Windows an endpoint-protection or indexing
service may hold a handle on a file it has just seen being written, and the rename of the
directory is then refused with ``PermissionError`` for a fraction of a second. Found on
2026-11-12 on a computer with Fortinet endpoint protection (STEP P5 session 16): different
export tests failed in each full run and every one passed when repeated.

:func:`publish_directory` repeats only that refusal, a bounded number of times with short
pauses. It never replaces an existing destination: if the destination appears between attempts,
the last refusal is raised and the caller reports it as before. Any other error is raised at
once. The files and their contents are untouched, so no hash or replay changes.
"""

from __future__ import annotations

import time
from pathlib import Path

PUBLISH_ATTEMPTS = 8
PUBLISH_FIRST_PAUSE_SECONDS = 0.05
PUBLISH_MAX_PAUSE_SECONDS = 2.0


def publish_directory(source: Path, destination: Path) -> None:
    """Rename ``source`` to ``destination``, repeating a ``PermissionError`` a few times.

    The caller has already checked that ``destination`` does not exist. Raises the last
    ``PermissionError`` after ``PUBLISH_ATTEMPTS`` refusals, or at once when ``destination``
    has appeared in the meantime.
    """
    pause = PUBLISH_FIRST_PAUSE_SECONDS
    for attempt in range(1, PUBLISH_ATTEMPTS + 1):
        try:
            source.rename(destination)
            return
        except PermissionError:
            if attempt == PUBLISH_ATTEMPTS or destination.exists():
                raise
        time.sleep(pause)
        pause = min(pause * 2, PUBLISH_MAX_PAUSE_SECONDS)
