"""Headless playback clock (REQ-GUI-038 transport semantics); no Qt, no computation.

Simulation time advances by ``wall_dt × rate`` while playing. Stepping moves to the next
or previous *output step* (the union of all layer output times). Jumps go to the next or
previous mark (segment start, scripted event or speed command). The clock only selects a
time; it never changes a computed result.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

RATES = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
"""Playback-rate menu (×), REQ-GUI-038 range 0.1×–16×."""

MIN_RATE, MAX_RATE = RATES[0], RATES[-1]


class PlaybackClock:
    """Current playback time, rate and play state over ``[start, end]`` seconds."""

    def __init__(
        self,
        start: float,
        end: float,
        steps: npt.ArrayLike | None = None,
        marks: npt.ArrayLike | None = None,
    ) -> None:
        """Create a paused clock at ``start``.

        Args:
            start: First playable time [s].
            end: Last playable time [s]; must not precede ``start``.
            steps: Output-step grid [s] used by :meth:`step`; defaults to ``[start, end]``.
            marks: Jump targets [s] used by :meth:`jump_mark`.
        """
        if end < start:
            raise ValueError("Playback end precedes start")
        self.start, self.end = float(start), float(end)
        grid = np.asarray([start, end] if steps is None else steps, dtype=float)
        self.steps = np.unique(np.clip(grid, self.start, self.end))
        self.marks = np.unique(np.asarray([] if marks is None else marks, dtype=float))
        self.time = self.start
        self.rate = 1.0
        self.playing = False

    def seek(self, t: float) -> float:
        """Move to ``t`` clamped to the playable range; return the new time."""
        self.time = float(min(max(t, self.start), self.end))
        return self.time

    def advance(self, wall_dt: float) -> float:
        """Advance by ``wall_dt × rate`` seconds when playing; pause at the end."""
        if self.playing and wall_dt > 0:
            self.seek(self.time + wall_dt * self.rate)
            if self.time >= self.end:
                self.playing = False
        return self.time

    def toggle(self) -> bool:
        """Play/pause; playing at the end restarts from the beginning."""
        if not self.playing and self.time >= self.end:
            self.time = self.start
        self.playing = not self.playing
        return self.playing

    def step(self, direction: int) -> float:
        """Pause and move one output step forward (``+1``) or back (``-1``)."""
        self.playing = False
        if direction > 0:
            k = int(np.searchsorted(self.steps, self.time, side="right"))
            return self.seek(float(self.steps[k]) if k < len(self.steps) else self.end)
        k = int(np.searchsorted(self.steps, self.time, side="left")) - 1
        return self.seek(float(self.steps[k]) if k >= 0 else self.start)

    def jump_mark(self, direction: int) -> float:
        """Move to the next (``+1``) or previous (``-1``) mark, or to the range end."""
        if direction > 0:
            later = self.marks[self.marks > self.time + 1e-9]
            return self.seek(float(later[0]) if len(later) else self.end)
        earlier = self.marks[self.marks < self.time - 1e-9]
        return self.seek(float(earlier[-1]) if len(earlier) else self.start)

    def set_rate(self, rate: float) -> float:
        """Set the playback rate, clamped to 0.1×–16×."""
        self.rate = float(min(max(rate, MIN_RATE), MAX_RATE))
        return self.rate

    def faster(self) -> float:
        """Next menu rate above the current one."""
        higher = [r for r in RATES if r > self.rate + 1e-12]
        return self.set_rate(higher[0] if higher else MAX_RATE)

    def slower(self) -> float:
        """Next menu rate below the current one."""
        lower = [r for r in RATES if r < self.rate - 1e-12]
        return self.set_rate(lower[-1] if lower else MIN_RATE)
