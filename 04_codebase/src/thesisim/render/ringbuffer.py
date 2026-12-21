"""Look-ahead ring buffer of per-frame layer geometry (REQ-GUI-057, spec §6.13); no Qt.

The playback canvas draws, for every visible layer and frame, the window of valid outputs
of the last ``trail_s`` seconds, the current output (head) and the shape of its covariance
ellipse. This module computes those *layer windows* from the immutable
:class:`~thesisim.render.scene.Track` data and keeps them in a bounded ring per layer:

* a producer thread fills the ring ahead of the playhead (the windows of the frame times
  ``t + m · rate · frame_s``, ``m = 0 … frames_ahead``), so the GUI thread only renders;
* the GUI thread reads with :meth:`LookAheadBuffer.window`, which never waits for the
  producer: on a miss it computes the window inline (the pre-buffer cost) and stores it.

A window depends only on the track, the trail length and the decimation step, never on
wall clock or on what was buffered, so the drawn geometry is identical with and without the
buffer (tested). The buffer only reads computed results; it can never change one
(§5.1 principle 3). Units: ENU meters, elapsed seconds.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from thesisim.render.scene import FloatArray, Track

IntArray = npt.NDArray[np.int64]

WindowKey = tuple[int, int, int]
"""``(start, k, decimate)``: first trail index, current index and decimation step."""

ELLIPSE_POINTS = 48
"""Vertices of a drawn covariance ellipse (closed: the first equals the last)."""
_ANGLES = np.linspace(0.0, 2.0 * np.pi, ELLIPSE_POINTS)
_CIRCLE = np.stack([np.cos(_ANGLES), np.sin(_ANGLES)])


def unit_ellipse(cov: FloatArray) -> FloatArray | None:
    """``(2, n)`` 1-scale ellipse of the 2×2 covariance ``cov`` [m²] about the origin [m].

    The drawn ring at multiplier ``s`` and center ``c`` is ``(unit * s).T + c`` — the same
    operations in the same order as the canvas always used, so the values are identical.
    Returns ``None`` for a non-finite covariance (nothing is drawn).
    """
    if not np.all(np.isfinite(cov)):
        return None
    values, vectors = np.linalg.eigh(0.5 * (cov + cov.T))
    values = np.clip(values, 0.0, None)
    return np.asarray(vectors @ (np.sqrt(values)[:, None] * _CIRCLE), dtype=float)


@dataclass(frozen=True)
class LayerWindow:
    """What one layer shows at a playhead time: trail, head and covariance shape."""

    key: WindowKey
    trail: FloatArray
    """``(n, 2)`` valid finite positions [m] of outputs ``start … k`` every ``decimate``-th
    (read-only; a view of the track data when ``decimate == 1``)."""
    head: FloatArray | None
    """Current position [m] when output ``k`` is valid and finite, else ``None``."""
    unit_ellipse: FloatArray | None
    """``(2, n)`` covariance shape of output ``k`` (see :func:`unit_ellipse`), or ``None``
    when there is no current output or its covariance is not finite."""


class TrackIndex:
    """Per-track index arrays computed once, so a window is two searches and a slice."""

    def __init__(self, track: Track) -> None:
        """Index ``track``: validity mask and the contiguous array of valid positions."""
        self.track = track
        self.ok = np.asarray(track.valid & np.all(np.isfinite(track.xy), axis=1), dtype=bool)
        self.ok_index: IntArray = np.flatnonzero(self.ok).astype(np.int64)
        self.ok_xy: FloatArray = np.ascontiguousarray(track.xy[self.ok], dtype=float)
        self.ok_xy.setflags(write=False)
        self._ellipses: dict[int, FloatArray | None] = {}

    def keys(self, times: npt.ArrayLike, trail_s: float | None, decimate: int) -> list[WindowKey]:
        """Window keys of the playhead times ``times`` [s] (``k = -1``: no output yet)."""
        t = np.asarray(times, dtype=float)
        k = np.searchsorted(self.track.time, t, side="right") - 1
        if trail_s is None:
            start = np.zeros_like(k)
        else:
            start = np.searchsorted(self.track.time, t - trail_s, side="left")
        return [(int(a), int(b), int(decimate)) for a, b in zip(start, k, strict=True)]

    def key(self, t: float, trail_s: float | None, decimate: int) -> WindowKey:
        """Window key of one playhead time ``t`` [s]."""
        time = self.track.time
        k = int(np.searchsorted(time, t, side="right")) - 1
        start = 0 if trail_s is None else int(np.searchsorted(time, t - trail_s, side="left"))
        return (start, k, int(decimate))

    def compute(self, key: WindowKey) -> LayerWindow:
        """The window of ``key``; pure function of the track data and the key."""
        start, k, decimate = key
        if k < 0:
            empty = np.zeros((0, 2))
            return LayerWindow(key, empty, None, None)
        if decimate == 1:
            a, b = np.searchsorted(self.ok_index, (start, k + 1), side="left")
            trail = self.ok_xy[int(a) : int(b)]
        else:
            segment = slice(start, k + 1, decimate)
            trail = self.track.xy[segment][self.ok[segment]]
            trail.setflags(write=False)
        current = bool(self.ok[k])
        head = self.track.xy[k] if current else None
        shape = self._ellipse(k) if current else None
        return LayerWindow(key, trail, head, shape)

    def _ellipse(self, k: int) -> FloatArray | None:
        if k not in self._ellipses:
            shape = unit_ellipse(self.track.cov[k])
            if shape is not None:
                shape.setflags(write=False)
            self._ellipses[k] = shape
        return self._ellipses[k]


@dataclass(frozen=True)
class _Request:
    t: float
    rate: float
    layers: tuple[tuple[str, float | None], ...]
    decimate: int


class LookAheadBuffer:
    """Bounded per-layer ring of :class:`LayerWindow` filled ahead of the playhead.

    Thread safety: the ring is guarded by one lock held only for dictionary operations;
    windows are computed outside it. :meth:`window` and :meth:`request` never block on
    the producer.
    """

    def __init__(
        self,
        tracks: Mapping[str, Track],
        *,
        capacity: int = 192,
        frames_ahead: int = 90,
        frame_s: float = 1 / 30,
        threaded: bool = True,
    ) -> None:
        """Create the buffer over ``tracks``.

        Args:
            tracks: Layers by name (the scene's tracks; read only).
            capacity: Windows kept per layer (oldest evicted first).
            frames_ahead: Future frames buffered per request.
            frame_s: Wall-clock frame period [s] used to space the look-ahead times.
            threaded: Start the producer thread; ``False`` fills only through :meth:`fill`.
        """
        if capacity < 1 or frames_ahead < 0 or frame_s <= 0:
            raise ValueError("capacity >= 1, frames_ahead >= 0 and frame_s > 0 are required")
        self.capacity = capacity
        self.frames_ahead = frames_ahead
        self.frame_s = frame_s
        self.hits = 0
        self.misses = 0
        self._index = {name: TrackIndex(track) for name, track in tracks.items()}
        self._rings: dict[tuple[str, float | None], OrderedDict[WindowKey, LayerWindow]] = {}
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._pending: _Request | None = None
        self._closed = False
        self._thread: threading.Thread | None = None
        if threaded:
            self._thread = threading.Thread(target=self._produce, name="lookahead", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------------ GUI side
    def update_tracks(self, tracks: Mapping[str, Track]) -> None:
        """Index new or replaced layers (e.g. an estimator caught up during playback).

        A replaced track (another :class:`Track` object under a known name) drops every
        buffered window of that name, so no window of the old track is ever returned.
        """
        changed = {
            n: TrackIndex(t)
            for n, t in tracks.items()
            if n not in self._index or self._index[n].track is not t
        }
        if changed:
            with self._lock:
                self._index = {**self._index, **changed}
                for ring_id in [r for r in self._rings if r[0] in changed]:
                    del self._rings[ring_id]

    def window(self, name: str, t: float, trail_s: float | None, decimate: int) -> LayerWindow:
        """Layer window at playhead ``t`` [s]: buffered when ready, else computed inline."""
        index = self._index[name]
        key = index.key(t, trail_s, decimate)
        ring_id = (name, trail_s)
        with self._lock:
            ring = self._rings.get(ring_id)
            found = ring.get(key) if ring is not None else None
        if found is not None:
            self.hits += 1
            return found
        self.misses += 1
        result = index.compute(key)
        self._store(ring_id, index, [result])
        return result

    def request(
        self, t: float, rate: float, layers: Iterable[tuple[str, float | None]], decimate: int
    ) -> None:
        """Ask the producer to buffer the frames after ``t`` [s] at ``rate`` (non-blocking).

        Only the latest request matters: an older pending one is replaced.
        """
        pending = _Request(float(t), float(rate), tuple(layers), int(decimate))
        with self._lock:
            self._pending = pending
        self._wake.set()

    def close(self) -> None:
        """Stop the producer thread (idempotent)."""
        self._closed = True
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def buffered(self, name: str, trail_s: float | None) -> list[WindowKey]:
        """Keys currently held for ``(name, trail_s)``, oldest first (diagnostics, tests)."""
        with self._lock:
            ring = self._rings.get((name, trail_s))
            return list(ring) if ring is not None else []

    # ------------------------------------------------------------------ producer side
    def fill(
        self, t: float, rate: float, layers: Iterable[tuple[str, float | None]], decimate: int
    ) -> int:
        """Buffer the windows of the frames ``t + m · rate · frame_s``; return how many new."""
        times = t + np.arange(self.frames_ahead + 1) * max(rate, 0.0) * self.frame_s
        added = 0
        for name, trail_s in layers:
            index = self._index.get(name)
            if index is None:
                continue
            ring_id = (name, trail_s)
            with self._lock:
                held = set(self._rings.get(ring_id, ()))
            wanted = dict.fromkeys(index.keys(times, trail_s, decimate))
            fresh = [index.compute(k) for k in wanted if k not in held]
            self._store(ring_id, index, fresh)
            added += len(fresh)
        return added

    def _store(
        self, ring_id: tuple[str, float | None], index: TrackIndex, windows: list[LayerWindow]
    ) -> None:
        if not windows:
            return
        with self._lock:
            if self._index.get(ring_id[0]) is not index:
                return  # the track was replaced while these windows were computed
            ring = self._rings.setdefault(ring_id, OrderedDict())
            for window in windows:
                ring[window.key] = window
                ring.move_to_end(window.key)
            while len(ring) > self.capacity:
                ring.popitem(last=False)

    def _produce(self) -> None:
        while not self._closed:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                pending, self._pending = self._pending, None
            if self._closed:
                return
            if pending is not None:
                self.fill(pending.t, pending.rate, pending.layers, pending.decimate)
