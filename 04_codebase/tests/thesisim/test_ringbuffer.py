"""Look-ahead ring buffer of layer windows (REQ-GUI-057, Â§6.13): equality, bounds, threads.

The reference below is the canvas computation used before M12 (``gui/canvas.py`` at M11),
kept verbatim so the buffered geometry is proven identical, bit for bit, to what the canvas
drew before.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from thesisim.render.ringbuffer import LookAheadBuffer, TrackIndex, unit_ellipse
from thesisim.render.scene import FloatArray, Track


def _track(name: str = "layer", n: int = 600, rate_hz: float = 10.0, seed: int = 4) -> Track:
    rng = np.random.default_rng(seed)
    time_s = 1.0 + np.arange(n) / rate_hz
    xy = np.cumsum(rng.normal(size=(n, 2)), axis=0)
    xy[rng.choice(n, 25, replace=False)] = np.nan
    valid = rng.random(n) > 0.1
    a = rng.normal(size=(n, 2, 2))
    cov = a @ np.transpose(a, (0, 2, 1)) + 0.1 * np.eye(2)
    cov[7] = np.nan
    return Track(name, name, "estimator", False, "Kalman family", time_s, xy, cov, valid)


def _reference_trail(track: Track, t: float, trail_s: float | None, decimate: int) -> FloatArray:
    k = track.index_at(t)
    if k < 0:
        return np.zeros((0, 2))
    start = 0 if trail_s is None else int(np.searchsorted(track.time, t - trail_s, side="left"))
    segment = slice(start, k + 1, decimate)
    xy = track.xy[segment]
    ok = track.valid[segment] & np.all(np.isfinite(xy), axis=1)
    return np.asarray(xy[ok])


def _reference_ellipse(
    center: FloatArray, cov: FloatArray, scale: float, n: int = 48
) -> FloatArray:
    if not np.all(np.isfinite(cov)) or not np.all(np.isfinite(center)):
        return np.zeros((0, 2))
    values, vectors = np.linalg.eigh(0.5 * (cov + cov.T))
    values = np.clip(values, 0.0, None)
    angles = np.linspace(0.0, 2.0 * math.pi, n)
    circle = np.stack([np.cos(angles), np.sin(angles)])
    points = vectors @ (np.sqrt(values)[:, None] * circle) * scale
    return np.asarray(points.T + center, dtype=float)


TRACK = _track()
INDEX = TrackIndex(TRACK)


@settings(max_examples=300, deadline=None)
@given(
    t=st.floats(min_value=-5.0, max_value=80.0, allow_nan=False),
    trail_s=st.sampled_from([None, 0.5, 5.0, 30.0]),
    decimate=st.sampled_from([1, 2, 4]),
)
def test_window_equals_the_pre_buffer_canvas_geometry(
    t: float, trail_s: float | None, decimate: int
) -> None:
    window = INDEX.compute(INDEX.key(t, trail_s, decimate))
    np.testing.assert_array_equal(window.trail, _reference_trail(TRACK, t, trail_s, decimate))
    k = TRACK.index_at(t)
    current = k >= 0 and bool(TRACK.valid[k]) and bool(np.all(np.isfinite(TRACK.xy[k])))
    assert (window.head is not None) == current
    if window.head is not None:
        np.testing.assert_array_equal(window.head, TRACK.xy[k])
        scale = math.sqrt(5.991464547107979)
        reference = _reference_ellipse(window.head, TRACK.cov[k], scale)
        if window.unit_ellipse is None:
            assert reference.shape == (0, 2)
        else:  # same operations in the same order: bit-identical
            np.testing.assert_array_equal((window.unit_ellipse * scale).T + window.head, reference)


def test_vectorized_keys_equal_scalar_keys() -> None:
    times = np.linspace(-1.0, 70.0, 997)
    for trail_s in (None, 3.0, 30.0):
        assert INDEX.keys(times, trail_s, 2) == [INDEX.key(float(t), trail_s, 2) for t in times]


def test_unit_ellipse_of_a_non_finite_covariance_is_none() -> None:
    assert unit_ellipse(np.full((2, 2), np.nan)) is None
    shape = unit_ellipse(np.diag([4.0, 1.0]))
    assert shape is not None and shape.shape == (2, 48)
    # diag(4, 1) m²: semi-axes 2 m (east) and 1 m (north)
    np.testing.assert_allclose(np.max(np.abs(shape), axis=1), [2.0, 1.0], rtol=1e-3)


def test_windows_are_read_only_and_tracks_unchanged() -> None:
    track = _track(seed=9)
    copies = [np.copy(a) for a in (track.time, track.xy, track.cov, track.valid)]
    buffer = LookAheadBuffer({"a": track}, threaded=False)
    buffer.fill(1.0, 4.0, [("a", 30.0), ("a", None)], 1)
    buffer.fill(1.0, 4.0, [("a", 30.0)], 2)
    for trail_s, decimate in ((30.0, 1), (None, 1), (30.0, 2)):
        window = buffer.window("a", 20.0, trail_s, decimate)
        with pytest.raises(ValueError):
            window.trail[0, 0] = 0.0
    for before, after in zip(copies, (track.time, track.xy, track.cov, track.valid), strict=True):
        np.testing.assert_array_equal(before, after)


def test_fill_buffers_the_frames_ahead_and_respects_capacity() -> None:
    buffer = LookAheadBuffer({"a": TRACK}, capacity=40, frames_ahead=30, threaded=False)
    added = buffer.fill(10.0, 1.0, [("a", 30.0)], 1)
    assert 0 < added <= 31
    keys = buffer.buffered("a", 30.0)
    assert len(keys) == added
    hits = buffer.hits
    for m in range(31):  # every frame of the next second is already buffered
        buffer.window("a", 10.0 + m / 30, 30.0, 1)
    assert buffer.hits == hits + 31 and buffer.misses == 0
    buffer.fill(20.0, 16.0, [("a", 30.0)], 1)  # 16x: many more keys than the capacity
    assert len(buffer.buffered("a", 30.0)) == 40
    buffer.window("a", 70.0, 30.0, 1)  # a miss is computed inline and kept
    assert buffer.misses == 1 and buffer.buffered("a", 30.0)[-1] == INDEX.key(70.0, 30.0, 1)
    assert buffer.fill(0.0, 1.0, [("unknown", 30.0)], 1) == 0


def test_buffered_and_inline_windows_are_identical() -> None:
    warm = LookAheadBuffer({"a": TRACK}, threaded=False)
    cold = LookAheadBuffer({"a": TRACK}, threaded=False)
    warm.fill(5.0, 2.0, [("a", 30.0)], 1)
    for t in np.linspace(5.0, 11.0, 50):
        a = warm.window("a", float(t), 30.0, 1)
        b = cold.window("a", float(t), 30.0, 1)
        assert a.key == b.key
        np.testing.assert_array_equal(a.trail, b.trail)
    assert warm.hits > 0 and cold.hits < warm.hits


def test_producer_thread_fills_ahead_without_blocking_and_closes() -> None:
    buffer = LookAheadBuffer({"a": TRACK, "b": _track("b", seed=5)}, frames_ahead=60)
    try:
        buffer.request(12.0, 1.0, [("a", 30.0), ("b", None)], 1)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not (
            buffer.buffered("a", 30.0) and buffer.buffered("b", None)
        ):
            time.sleep(0.01)
        assert INDEX.key(13.0, 30.0, 1) in buffer.buffered("a", 30.0)
        before = buffer.misses
        buffer.window("a", 13.0, 30.0, 1)
        assert buffer.misses == before
    finally:
        buffer.close()
    buffer.close()  # idempotent
    buffer.request(1.0, 1.0, [("a", 30.0)], 1)  # no producer: harmless


def test_add_tracks_and_argument_checks() -> None:
    buffer = LookAheadBuffer({"a": TRACK}, threaded=False)
    buffer.fill(20.0, 1.0, [("a", 30.0)], 1)
    buffer.update_tracks({"a": TRACK})  # same track object: buffered windows kept
    assert buffer.buffered("a", 30.0)
    longer = _track(n=900, seed=1)  # a caught-up layer arrives as a new, longer track
    buffer.update_tracks({"a": longer, "c": _track("c", seed=2)})
    assert buffer.buffered("a", 30.0) == []  # no window of the old track survives
    window = buffer.window("a", 80.0, 30.0, 1)
    np.testing.assert_array_equal(window.trail, _reference_trail(longer, 80.0, 30.0, 1))
    assert buffer.window("c", 0.5, 30.0, 1).key[1] == -1  # before the first output
    with pytest.raises(ValueError):
        LookAheadBuffer({}, capacity=0, threaded=False)
