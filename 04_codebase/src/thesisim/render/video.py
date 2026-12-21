"""Deterministic offscreen video export of one run (REQ-GUI-056, M11); no Qt.

A video is a sequence of frames of a :class:`~thesisim.render.scene.PlaybackScene` drawn with
matplotlib's Agg rasterizer. Frame ``k`` shows the scene at **simulation time**

    t_k = t0 + k · rate / fps,   k = 0, 1, …, N − 1,   N = ⌈(t1 − t0) · fps / rate⌉,

so the range is half-open ``[t0, t1)``: the end time is *not* a frame and the video lasts
exactly ``(t1 − t0) / rate`` seconds (a 2 s range at 1× and 10 fps has 20 frames). No wall
clock, timer or progress speed enters a frame; the frame at ``t`` shows the state that
:func:`frame_state` returns for ``t`` (sample-and-hold: the last truth sample and the last
output of each layer at or before ``t``, exactly as the GUI canvas), never an interpolation.

Encoders: MP4 H.264 (``libx264``, ``yuv420p``) through the ``imageio-ffmpeg`` binary with one
encoder thread and bit-exact flags, and GIF through Pillow with one global palette computed
from the rendered frames (median cut, no dithering). Outputs are written into a hidden
temporary folder next to the destination and renamed only when complete; a cancelled or
failed export leaves nothing. Every video has a JSON sidecar with the spec, the source
bundle manifests' hashes, the SHA-256 of every frame, the encoder versions and the synthetic
E0 statement.

Determinism scope (what is verified, nothing more): the same scene and spec give identical
frame pixels in two renders and in a fresh process on the same machine, and identical MP4
and GIF bytes for two encodes on the same machine. Frame pixels depend only on the scene, the
spec, matplotlib/FreeType (the bundled DejaVu fonts) and NumPy, so they are expected to be
identical across machines with the same pinned packages; the encoded file is expected to be
byte-identical only with the same ffmpeg build (its version and executable hash are in the
sidecar). Cross-machine identity was not tested.

Everything here is display only and synthetic (evidence label E0): exporting reads the
published bundles and never changes a computed result (§5.1 principle 3).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import matplotlib as mpl
import numpy as np
import numpy.typing as npt
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from pydantic import Field, field_validator, model_validator
from shapely.geometry import polygon as shapely_polygon
from shapely.geometry.base import BaseGeometry

from thesisim import __version__
from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError, OutputExistsError, ThesisimError
from thesisim.io.preview import SYNTHETIC
from thesisim.io.publish import publish_directory
from thesisim.render.playback import MAX_RATE, MIN_RATE
from thesisim.render.scene import SYNTHETIC_BADGE, FloatArray, PlaybackScene, Track
from thesisim.world.composition import World
from thesisim.world.geometry import aperture_line, polygon_components

UInt8Array = npt.NDArray[np.uint8]

Resolution = Literal["720p", "1080p", "4K"]
RESOLUTIONS: dict[str, tuple[int, int]] = {
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "4K": (3840, 2160),
}
"""Resolution presets: ``(width, height)`` in pixels, 16:9."""
Codec = Literal["mp4", "gif"]
PanelKind = Literal["error", "nees"]
PANELS: dict[str, str] = {
    "error": "Horizontal error [m]",
    "nees": "Position NEES [-]",
}
"""Dock panels a video can include (scored series of the S5 evaluation bundle)."""
EllipseKind = Literal["off", "1σ", "2σ", "95%"]
ELLIPSE_SCALE: dict[str, float] = {
    "off": 0.0,
    "1σ": 1.0,
    "2σ": 2.0,
    "95%": math.sqrt(5.991464547107979),
}
"""Covariance-ellipse semi-axis multipliers, as the canvas (95 %: √χ²₂(0.95) = 2.4477)."""

STATEMENT = (
    "Synthetic data (thesisim, evidence label E0); not real acquisition data; "
    "not a validation of any thesis hypothesis."
)
"""Synthetic-data statement drawn on every frame and stored in every sidecar."""
DETERMINISM_SCOPE = (
    "Frames come from simulation time only (t_k = t0 + k*rate/fps, end exclusive). Verified: "
    "identical frame SHA-256 for two renders and a fresh process, and identical MP4/GIF bytes "
    "for two encodes, on the same machine. Frame pixels are expected to be identical across "
    "machines with the same pinned matplotlib/NumPy/Pillow; the encoded file only with the "
    "same ffmpeg build (version and executable SHA-256 recorded here). Cross-machine identity "
    "was not tested."
)
TIME_TOLERANCE_S = 1e-9
"""Tolerance of the half-open frame grid and of range checks [s]."""

# ---------------------------------------------------------------- canvas look (headless copy)
# The GUI defines these in ``thesisim.gui.theme`` / ``gui.layers`` / ``gui.canvas`` (Qt
# modules the headless layer may not import); they are copied here so the video looks like
# the canvas, and ``tests/thesisim/test_gui_video.py`` checks that both stay equal.
CATEGORY_COLORS: dict[str, str] = {
    "Ground truth": "#000000",
    "Raw sensors": "#7f7f7f",
    "ML models": "#CC79A7",
    "Dead reckoning": "#D55E00",
    "Kalman family": "#0072B2",
    "Particle": "#009E73",
    "Federated & MFKF": "#E69F00",
    "Factor graph": "#56B4E9",
    "Oracle": "#B8A100",
}
"""Okabe–Ito category hues of the GUI layer style system (REQ-GUI-028)."""
SEGMENT_COLORS: dict[str, str] = {
    "indoor_A": "#cfe3f3",
    "indoor_B": "#d9ecd2",
    "outdoor": "#f6e3c4",
    "transition": "#ead4ea",
}
"""Timeline band colours per truth segment (grey for unknown labels)."""
SYMBOLS = ("o", "s", "v", "d", "P", "X", "*", "h", "p", "^", ">", "<")
"""Matplotlib equivalents of the GUI's pyqtgraph symbols (o s t d + x star h p t1 t2 t3)."""
BADGE_COLOR = "#b00020"
TRUTH_COLOR = "#000000"
CANVAS_COLOR = "#ffffff"
FIGURE_HEIGHT_IN = 7.2
"""Layout height [in]; the dpi scales with the frame height, so the layout never changes."""
PT_PER_PX = 72.0 / 100.0
"""Points per GUI pixel: GUI pixel sizes refer to a 720-pixel-high frame (100 dpi)."""

_DRAW_RC: Any = {
    key: mpl.rcParamsDefault[key]
    for key in (
        "path.simplify",
        "path.simplify_threshold",
        "path.snap",
        "agg.path.chunksize",
        "text.hinting",
        "text.hinting_factor",
        "text.kerning_factor",
        "text.antialiased",
    )
}
"""Draw-time rcParams pinned to matplotlib's defaults for every frame."""
_UNSTYLED = ("timezone", "figure.max_open_warning", "figure.raise_window", "docstring.hardcopy")
_STYLE_RC: Any = {
    key: value
    for key, value in mpl.rcParamsDefault.items()
    if not key.startswith(("backend", "interactive", "toolbar", "webagg", "tk.", "savefig."))
    and key not in _UNSTYLED
    and key != "date.epoch"
}
"""Matplotlib's built-in defaults (no user matplotlibrc) applied while a figure is built."""


def qt_lighter(color: str, factor: int) -> str:
    """``QColor(color).lighter(factor).name()`` without Qt (Qt 6 single-precision HSV).

    Args:
        color: ``#rrggbb``.
        factor: Lightness factor in percent (> 100 lightens; ≤ 100 returns ``color``).

    Returns:
        The colour as lower-case ``#rrggbb``.
    """
    if factor <= 100:
        return color.lower()
    f32 = np.float32
    full = 65535
    red, green, blue = (int(color[i : i + 2], 16) * 257 for i in (1, 3, 5))
    r, g, b = f32(red) / f32(full), f32(green) / f32(full), f32(blue) / f32(full)
    high, low = max(r, g, b), min(r, g, b)
    value = int(high * f32(full) + f32(0.5))
    delta = high - low
    if abs(float(delta)) <= 1e-12:
        hue, saturation = full, 0
    else:
        saturation = int(delta / high * f32(full) + f32(0.5))
        if r == high:
            h = (g - b) / delta
        elif g == high:
            h = f32(2.0) + (b - r) / delta
        else:
            h = f32(4.0) + (r - g) / delta
        h = h * f32(60.0)
        if h < 0:
            h = h + f32(360.0)
        hue = int(h * f32(100.0) + f32(0.5))
    value = factor * value // 100
    if value > full:
        saturation = max(saturation - (value - full), 0)
        value = full
    channels: tuple[int, int, int]
    if hue == full:
        channels = (value, value, value)
    else:
        hh = f32(0.0) if hue == 36000 else f32(hue) / f32(6000.0)
        s, v = f32(saturation) / f32(full), f32(value) / f32(full)
        i = int(hh)
        frac = hh - f32(i)
        p = v * (f32(1.0) - s)
        q = v * (f32(1.0) - s * frac)
        t = v * (f32(1.0) - s * (f32(1.0) - frac))
        sextant = {0: (v, t, p), 1: (q, v, p), 2: (p, v, t), 3: (p, q, v), 4: (t, p, v)}
        rf, gf, bf = sextant.get(i, (v, p, q))
        channels = (
            int(rf * f32(full) + f32(0.5)),
            int(gf * f32(full) + f32(0.5)),
            int(bf * f32(full) + f32(0.5)),
        )
    return "#" + "".join(f"{(c - (c >> 8) + 0x80) >> 8:02x}" for c in channels)


def layer_color(category: str, index: int) -> str:
    """Default colour of the ``index``-th layer of ``category`` (the GUI ``layer_color``)."""
    return qt_lighter(CATEGORY_COLORS.get(category, "#7f7f7f"), 100 + 18 * (index % 4))


@dataclass(frozen=True)
class LayerLook:
    """Display style of one layer in the video (the GUI ``track_style`` defaults)."""

    color: str
    symbol: str
    display: Literal["points", "line"]
    marker_px: float
    line_px: float
    dashed: bool
    """``[ORACLE]`` arms are dashed (REQ-EST-056)."""


def default_looks(scene: PlaybackScene) -> dict[str, LayerLook]:
    """Default looks of every layer, numbered within its category in name order (as the GUI)."""
    looks: dict[str, LayerLook] = {}
    counts: dict[str, int] = {}
    for name, track in sorted(scene.tracks.items()):
        k = counts.get(track.category, 0)
        counts[track.category] = k + 1
        source = track.layer == "source"
        looks[name] = LayerLook(
            color=layer_color(track.category, k),
            symbol=SYMBOLS[k % len(SYMBOLS)],
            display="points" if source else "line",
            marker_px=5.0 if source else 6.0,
            line_px=1.5,
            dashed=track.oracle,
        )
    return looks


def default_layers(scene: PlaybackScene) -> tuple[str, ...]:
    """Layers shown by default: all but probes and ``[ORACLE]`` arms (as the canvas)."""
    return tuple(n for n, t in sorted(scene.tracks.items()) if not (t.probe or t.oracle))


# ---------------------------------------------------------------- spec
class VideoSpec(ConfigModel):
    """Video export settings (display only; never part of any computation).

    Times are simulation seconds of the run; ``None`` means the run's first/last truth time.
    """

    start_s: float | None = None
    """First frame time t0 [s]; default: the run start."""
    end_s: float | None = None
    """End of the half-open range [s] (not itself a frame); default: the run end."""
    rate: float = Field(default=1.0, ge=MIN_RATE, le=MAX_RATE)
    """Playback rate [×]: simulated seconds per video second (0.1×–16×)."""
    fps: int = Field(default=30, ge=1, le=60)
    """Video frames per second [1/s]."""
    resolution: Resolution = "720p"
    size_px: tuple[int, int] | None = None
    """Explicit ``(width, height)`` [px] overriding ``resolution`` (previews and tests)."""
    layers: tuple[str, ...] | None = None
    """Estimator/source layers to draw; default: :func:`default_layers`."""
    truth: bool = True
    """Draw the ground-truth path and avatar."""
    panels: tuple[PanelKind, ...] = ("error",)
    """Dock panels under the map, each with a playhead cursor."""
    legend: bool = True
    time_overlay: bool = True
    """Show time, segment, carrying mode and rate (the synthetic badge is always drawn)."""
    trail_s: float | None = Field(default=30.0, gt=0.0)
    """Trail length [s of simulated time]; ``None``: the full trail."""
    ellipse: EllipseKind = "off"
    colors: dict[str, str] | None = None
    """Per-layer colour overrides ``#rrggbb`` (the GUI passes the canvas colours)."""
    codec: Codec = "mp4"
    crf: int = Field(default=18, ge=0, le=51)
    """H.264 constant rate factor (MP4 only; lower is higher quality)."""

    @field_validator("size_px")
    @classmethod
    def _even_size(cls, value: tuple[int, int] | None) -> tuple[int, int] | None:
        if value is None:
            return value
        width, height = value
        if not (64 <= width <= 7680 and 64 <= height <= 4320):
            raise ValueError("size_px must lie within 64 x 64 and 7680 x 4320 pixels")
        if width % 2 or height % 2:
            raise ValueError("size_px must be even in both directions (yuv420p)")
        return value

    @field_validator("colors")
    @classmethod
    def _hex_colors(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        digits = set("0123456789abcdefABCDEF")
        for name, color in (value or {}).items():
            if len(color) != 7 or color[0] != "#" or not set(color[1:]) <= digits:
                raise ValueError(f"colour of {name!r} must be #rrggbb, not {color!r}")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> VideoSpec:
        if self.start_s is not None and self.end_s is not None and self.end_s <= self.start_s:
            raise ValueError("end_s must be after start_s")
        if self.codec == "gif" and self.fps > 50:
            raise ValueError("GIF frame delays are multiples of 10 ms: use fps <= 50")
        if len(set(self.panels)) != len(self.panels):
            raise ValueError("panels must not repeat")
        return self

    @property
    def size(self) -> tuple[int, int]:
        """Frame ``(width, height)`` [px]."""
        return self.size_px if self.size_px is not None else RESOLUTIONS[self.resolution]

    @property
    def suffix(self) -> str:
        """File suffix of the codec (``.mp4`` or ``.gif``)."""
        return "." + self.codec


def frame_count(start_s: float, end_s: float, rate: float, fps: int) -> int:
    """Number of frames of the half-open range ``[start_s, end_s)``: ⌈Δt·fps/rate⌉ (≥ 1).

    Raises:
        ConfigError: if ``end_s <= start_s``.
    """
    if not end_s > start_s:
        raise ConfigError("The video range must have end > start")
    return max(int(math.ceil((end_s - start_s) * fps / rate - TIME_TOLERANCE_S)), 1)


def frame_times(start_s: float, end_s: float, rate: float, fps: int) -> FloatArray:
    """Simulation times ``t_k = start_s + k·rate/fps`` [s] of every frame (end exclusive)."""
    n = frame_count(start_s, end_s, rate, fps)
    return np.asarray(start_s + np.arange(n, dtype=float) * rate / fps, dtype=float)


def resolve_range(scene: PlaybackScene, spec: VideoSpec) -> tuple[float, float]:
    """``(t0, t1)`` of ``spec`` on ``scene``, checked against the run's time range [s].

    Raises:
        ConfigError: if the range leaves ``[scene.start, scene.end]`` or is empty.
    """
    t0 = scene.start if spec.start_s is None else float(spec.start_s)
    t1 = scene.end if spec.end_s is None else float(spec.end_s)
    tol = TIME_TOLERANCE_S
    if t0 < scene.start - tol or t1 > scene.end + tol:
        raise ConfigError(
            f"Video range [{t0:g}, {t1:g}) s leaves the run range "
            f"[{scene.start:g}, {scene.end:g}] s"
        )
    if not t1 > t0:
        raise ConfigError("The video range must have end > start")
    return t0, t1


def select_layers(scene: PlaybackScene, spec: VideoSpec) -> tuple[str, ...]:
    """Layers of ``spec`` (default: :func:`default_layers`), checked against the scene.

    Raises:
        ConfigError: on a layer the run does not have.
    """
    if spec.layers is None:
        return default_layers(scene)
    unknown = [n for n in spec.layers if n not in scene.tracks]
    if unknown:
        raise ConfigError(f"Unknown layers {unknown}; the run has {sorted(scene.tracks)}")
    return tuple(dict.fromkeys(spec.layers))


# ---------------------------------------------------------------- state at t
@dataclass(frozen=True)
class LayerState:
    """One layer at time ``t``: current output (if any) and its trail of valid outputs."""

    index: int
    """Index of the last output at or before ``t`` (``-1``: none yet)."""
    head: FloatArray | None
    """Current position [m] when the last output is valid and finite, else ``None``."""
    trail: FloatArray
    """``(n, 2)`` valid finite positions [m] of the outputs within the trail window."""
    cov: FloatArray | None
    """2×2 horizontal covariance [m²] of the current output when it is shown."""


@dataclass(frozen=True)
class FrameState:
    """Scene state drawn at simulation time ``t`` [s] (sample-and-hold, nothing interpolated)."""

    t: float
    truth_index: int
    truth_xy: FloatArray
    """Truth body position [m, ENU] of sample ``truth_index``."""
    heading_rad: float
    segment: str
    carrying_mode: str
    layers: dict[str, LayerState]


def _layer_state(track: Track, t: float, trail_s: float | None) -> LayerState:
    k = track.index_at(t)
    if k < 0:
        return LayerState(-1, None, np.zeros((0, 2)), None)
    start = 0 if trail_s is None else int(np.searchsorted(track.time, t - trail_s, side="left"))
    xy = track.xy[start : k + 1]
    ok = track.valid[start : k + 1] & np.all(np.isfinite(xy), axis=1)
    head = track.xy[k]
    current = bool(track.valid[k]) and bool(np.all(np.isfinite(head)))
    return LayerState(
        index=k,
        head=head.copy() if current else None,
        trail=xy[ok].copy(),
        cov=track.cov[k].copy() if current else None,
    )


def frame_state(
    scene: PlaybackScene, t: float, layers: tuple[str, ...], trail_s: float | None = 30.0
) -> FrameState:
    """State of ``scene`` at simulation time ``t`` [s]: what the frame at ``t`` shows.

    The truth is the last truth sample at or before ``t`` (``TruthTrack.index_at``) and each
    layer's head is its last output at or before ``t`` (``Track.index_at``), exactly as the
    GUI canvas at playhead ``t``. Pure: depends only on its arguments.
    """
    k = scene.truth.index_at(t)
    return FrameState(
        t=float(t),
        truth_index=k,
        truth_xy=scene.truth.xy[k].copy(),
        heading_rad=float(scene.truth.heading[k]),
        segment=scene.truth.segment[k],
        carrying_mode=scene.truth.carrying_mode[k],
        layers={n: _layer_state(scene.tracks[n], t, trail_s) for n in layers},
    )


# ---------------------------------------------------------------- renderer
def _path(geometries: list[BaseGeometry]) -> MplPath | None:
    """One compound path of polygons; rings oriented so nonzero filling keeps the holes."""
    vertices: list[tuple[float, float]] = []
    codes: list[int] = []
    for geometry in geometries:
        for part in polygon_components(geometry):
            oriented = shapely_polygon.orient(part, sign=1.0)
            for ring in (oriented.exterior, *oriented.interiors):
                coords = [(float(c[0]), float(c[1])) for c in ring.coords]
                if len(coords) < 3:
                    continue
                vertices.extend(coords)
                codes += [int(MplPath.MOVETO)] + [int(MplPath.LINETO)] * (len(coords) - 2)
                codes.append(int(MplPath.CLOSEPOLY))
    if not vertices:
        return None
    return MplPath(np.asarray(vertices, dtype=float), np.asarray(codes, dtype=np.uint8))


def _draw_world(ax: Axes, world: World) -> None:
    """The canvas world (``gui.canvas.add_world``): floors, solids, walls, openings, zones."""
    groups: list[tuple[str, float, float, list[BaseGeometry]]] = [
        ("#c5c9cd", 1.0, 0.0, [world.outdoor.road.shape()]),
        ("#e5e9ed", 1.0, 0.1, [s.shape() for s in world.outdoor.walkable]),
        ("#87929b", 1.0, 0.2, [n.footprint.shape() for n in world.outdoor.neighbors]),
        ("#faf9f4", 1.0, 0.3, [b.footprint.shape() for b in world.buildings]),
        ("#bea87e", 1.0, 0.4, [s.footprint.shape() for b in world.buildings for s in b.solids]),
    ]
    walls: list[BaseGeometry] = []
    openings: dict[str, list[BaseGeometry]] = {"#007f73": [], "#60b7d4": [], "#a84b36": []}
    for building in world.buildings:
        by_id = {wall.id: wall for wall in building.walls}
        walls += [w.line().buffer(w.thickness.value / 2, cap_style="flat") for w in building.walls]
        for opening in building.apertures:
            wall = by_id[opening.wall_id]
            color = (
                "#007f73"
                if opening.walkable
                else "#60b7d4"
                if opening.kind == "window"
                else "#a84b36"
            )
            line = aperture_line(opening, wall)
            openings[color].append(line.buffer(wall.thickness.value / 2 + 0.01, cap_style="flat"))
    groups.append(("#333d48", 1.0, 0.5, walls))
    groups += [(color, 1.0, 0.6, shapes) for color, shapes in openings.items()]
    zones: list[BaseGeometry] = [z.zone.footprint.shape() for z in world.outdoor.quality_zones]
    groups.append(("#e69f00", 0.30, 0.7, zones))
    transitions: list[BaseGeometry] = [z.footprint.shape() for z in world.transition_zones]
    groups.append(("#56b4e9", 0.16, 0.7, transitions))
    for color, alpha, z, geometries in groups:
        path = _path(geometries)
        if path is not None:
            ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none", alpha=alpha, zorder=z))


def ellipse_points(center: FloatArray, cov: FloatArray, scale: float, n: int = 48) -> FloatArray:
    """``(n, 2)`` points [m] of the ``scale``-σ ellipse of the 2×2 covariance ``cov`` [m²]."""
    if not np.all(np.isfinite(cov)) or not np.all(np.isfinite(center)):
        return np.zeros((0, 2))
    values, vectors = np.linalg.eigh(0.5 * (cov + cov.T))
    values = np.clip(values, 0.0, None)
    angles = np.linspace(0.0, 2.0 * math.pi, n)
    circle = np.stack([np.cos(angles), np.sin(angles)])
    points = vectors @ (np.sqrt(values)[:, None] * circle) * scale
    return np.asarray(points.T + center, dtype=float)


def pt(px: float) -> float:
    """Points of a GUI pixel size (the layout scales with the frame height)."""
    return px * PT_PER_PX


@dataclass
class _LayerArtists:
    trail: Line2D
    head: Line2D
    ring: Line2D


class FrameRenderer:
    """Offscreen matplotlib (Agg) renderer of one scene and spec; one figure, reused artists.

    Every frame sets *all* dynamic artists from :func:`frame_state`, so the frame at ``t``
    does not depend on the frames drawn before it.
    """

    def __init__(self, scene: PlaybackScene, spec: VideoSpec) -> None:
        """Build the figure: static world, truth path, panels, legend and overlays.

        Raises:
            ConfigError: on an invalid range or an unknown layer.
        """
        self.scene, self.spec = scene, spec
        self.t0, self.t1 = resolve_range(scene, spec)
        self.times = frame_times(self.t0, self.t1, spec.rate, spec.fps)
        self.layers = select_layers(scene, spec)
        looks = default_looks(scene)
        for name, color in (spec.colors or {}).items():
            if name in looks:
                looks[name] = replace(looks[name], color=color)
        self.looks = looks
        self.width, self.height = spec.size
        self.artists: dict[str, _LayerArtists] = {}
        self.playheads: list[Line2D] = []
        with mpl.rc_context(rc=_STYLE_RC):
            self._build()

    def _build(self) -> None:
        dpi = self.height / FIGURE_HEIGHT_IN
        # +0.25 px: the canvas size is exact whether matplotlib truncates or rounds.
        size_in = ((self.width + 0.25) / dpi, (self.height + 0.25) / dpi)
        self.figure = Figure(figsize=size_in, dpi=dpi, facecolor=CANVAS_COLOR)
        self.canvas: Any = FigureCanvasAgg(self.figure)  # Agg methods are untyped
        panels = self.spec.panels
        right = 0.70 if self.spec.legend or self.spec.time_overlay else 0.97
        bottom = 0.42 if panels else 0.09
        self.map = self.figure.add_axes((0.055, bottom, right - 0.055, 0.925 - bottom))
        self._draw_map()
        if panels:
            gap, top, low = 0.045, 0.335, 0.085
            height = (top - low - gap * (len(panels) - 1)) / len(panels)
            for i, kind in enumerate(panels):
                y = top - (i + 1) * height - i * gap
                ax = self.figure.add_axes((0.055, y, right - 0.055, height))
                self._draw_panel(ax, kind, last=i == len(panels) - 1)
        self._draw_texts(right)
        dynamic: list[Artist] = [self.heading, self.avatar, self.mode, self.clock]
        for artists in self.artists.values():
            dynamic += [artists.trail, artists.head, artists.ring]
        dynamic += self.playheads
        for artist in dynamic:
            artist.set_animated(True)  # excluded from the static background
        self._dynamic = sorted(dynamic, key=lambda a: a.get_zorder())
        self._background: Any = None

    def _draw_map(self) -> None:
        ax, scene, spec = self.map, self.scene, self.spec
        ax.set_facecolor(CANVAS_COLOR)
        _draw_world(ax, scene.world)
        if scene.transmitters:
            xs = [t.position_enu_m[0] for t in scene.transmitters]
            ys = [t.position_enu_m[1] for t in scene.transmitters]
            colors = [
                "#0072B2" if t.technology == "wifi" else "#CC79A7" for t in scene.transmitters
            ]
            ax.scatter(
                xs,
                ys,
                s=pt(11) ** 2,
                marker="^",
                c=colors,
                edgecolors="white",
                linewidths=pt(1),
                zorder=3,
            )
            for t, x, y in zip(scene.transmitters, xs, ys, strict=True):
                ax.text(x, y, t.id, fontsize=5, color="#444444", zorder=3, clip_on=True)
        xy = scene.truth.xy
        finite = xy[np.all(np.isfinite(xy), axis=1)]
        if len(finite):  # the canvas "fit": truth path ± 5 m, fixed for the whole video
            pad = 5.0
            x0, x1 = float(finite[:, 0].min()) - pad, float(finite[:, 0].max()) + pad
            y0, y1 = float(finite[:, 1].min()) - pad, float(finite[:, 1].max()) + pad
            # Equal metres per pixel in x and y: widen the short side about its centre.
            box = ax.get_position()
            ratio = (box.width * self.width) / (box.height * self.height)
            if (x1 - x0) / (y1 - y0) < ratio:
                half, mid = (y1 - y0) * ratio / 2, (x0 + x1) / 2
                x0, x1 = mid - half, mid + half
            else:
                half, mid = (x1 - x0) / ratio / 2, (y0 + y1) / 2
                y0, y1 = mid - half, mid + half
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
        ax.set_xlabel("East [m]", fontsize=7)
        ax.set_ylabel("North [m]", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(True, alpha=0.15, linewidth=pt(1))
        ax.plot(
            xy[:, 0],
            xy[:, 1],
            color=TRUTH_COLOR,
            linewidth=pt(2.5),
            zorder=4,
            visible=spec.truth,
        )
        for z, name in enumerate(self.layers):
            look = self.looks[name]
            style = "--" if look.dashed else "-"
            line = look.display == "line"
            trail = ax.plot(
                [],
                [],
                color=look.color,
                linestyle=style if line else "none",
                linewidth=pt(look.line_px),
                marker="None" if line else look.symbol,
                markersize=pt(look.marker_px * 0.7),
                markeredgewidth=0.0,
                zorder=5 + z * 1e-3,
            )[0]
            head = ax.plot(
                [],
                [],
                linestyle="none",
                marker=look.symbol,
                markersize=pt(look.marker_px * 1.6),
                color=look.color,
                markeredgecolor="#000000",
                markeredgewidth=pt(1),
                zorder=6 + z * 1e-3,
            )[0]
            ring = ax.plot([], [], color=look.color, linestyle="--", linewidth=pt(1), zorder=5.5)
            self.artists[name] = _LayerArtists(trail, head, ring[0])
        self.heading = ax.plot(
            [],
            [],
            color=TRUTH_COLOR,
            linewidth=pt(3),
            zorder=7,
            visible=spec.truth,
            solid_capstyle="round",
        )[0]
        self.avatar = ax.plot(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=pt(13),
            markerfacecolor="#ffffff",
            markeredgecolor=TRUTH_COLOR,
            markeredgewidth=pt(2),
            zorder=7.5,
            visible=spec.truth,
        )[0]
        self.mode = ax.text(
            0,
            0,
            "",
            fontsize=6.5,
            color="#1d232a",
            ha="left",
            va="bottom",
            zorder=8,
            visible=spec.truth and spec.time_overlay,
            clip_on=True,
        )

    def _draw_panel(self, ax: Axes, kind: str, *, last: bool) -> None:
        scene = self.scene
        for t0, t1, segment in scene.segment_bands():
            color = SEGMENT_COLORS.get(segment, "#e5e5e5")
            ax.axvspan(t0, t1, color=color, alpha=0.6, linewidth=0, zorder=0)
        shown: list[FloatArray] = []
        for name in self.layers:
            series = scene.errors.get(name)
            if series is None:
                continue
            y = series.error if kind == "error" else series.nees
            look = self.looks[name]
            style = "--" if look.dashed else "-"
            ax.plot(series.time, y, color=look.color, linewidth=pt(1.5), linestyle=style, zorder=2)
            inside = (series.time >= self.t0) & (series.time <= self.t1) & np.isfinite(y)
            if kind == "nees":
                inside &= y > 0
            shown.append(y[inside])
        values = np.concatenate(shown) if shown else np.zeros(0)
        ax.set_xlim(self.t0, self.t1)
        if kind == "nees":
            ax.set_yscale("log")
            if values.size:
                ax.set_ylim(float(values.min()) / 1.5, float(values.max()) * 1.5)
        else:
            top = float(values.max()) * 1.08 if values.size and values.max() > 0 else 1.0
            ax.set_ylim(0.0, top)
        ax.set_ylabel(PANELS[kind], fontsize=6.5)
        ax.tick_params(labelsize=6)
        if last:
            ax.set_xlabel("Simulation time [s]", fontsize=7)
        else:
            ax.tick_params(labelbottom=False)
        self.playheads.append(ax.axvline(self.t0, color="#1d232a", linewidth=pt(1.5), zorder=4))

    def _draw_texts(self, right: float) -> None:
        figure, spec = self.figure, self.spec
        run_name = self.scene.bundles["sensors"].name if "sensors" in self.scene.bundles else ""
        figure.text(
            0.055,
            0.965,
            f"thesisim run playback {run_name}".strip(),
            fontsize=8.5,
            va="center",
            color="#1d232a",
        )
        # The synthetic badge is drawn on every frame; no option removes it.
        figure.text(
            0.985,
            0.965,
            SYNTHETIC_BADGE,
            fontsize=9,
            fontweight="bold",
            color="#ffffff",
            ha="right",
            va="center",
            zorder=20,
            bbox=dict(boxstyle="square,pad=0.35", facecolor=BADGE_COLOR, edgecolor="none"),
        )
        figure.text(0.055, 0.015, STATEMENT, fontsize=5.5, va="bottom", color="#555555")
        x = right + 0.03
        self.clock = figure.text(
            x,
            0.905,
            "",
            fontsize=7.5,
            va="top",
            color="#1d232a",
            family="DejaVu Sans Mono",
            visible=spec.time_overlay,
        )
        if not spec.legend:
            return
        handles: list[Line2D] = []
        if spec.truth:
            handles.append(
                Line2D([], [], color=TRUTH_COLOR, linewidth=pt(2.5), label="Ground truth")
            )
        for name in self.layers:
            look, track = self.looks[name], self.scene.tracks[name]
            label = track.label + (" (probe, illustration only)" if track.probe else "")
            handles.append(
                Line2D(
                    [],
                    [],
                    color=look.color,
                    linewidth=pt(look.line_px),
                    linestyle="--" if look.dashed else "-",
                    marker=look.symbol,
                    markersize=pt(5),
                    label=label,
                )
            )
        if handles:
            figure.legend(
                handles=handles,
                loc="upper left",
                bbox_to_anchor=(x, 0.79 if spec.time_overlay else 0.905),
                fontsize=5.5,
                frameon=False,
                ncol=1 if len(handles) <= 34 else 2,
                handlelength=2.2,
                borderaxespad=0.0,
                labelspacing=0.35,
            )

    # frames ---------------------------------------------------------------
    def state(self, t: float) -> FrameState:
        """:func:`frame_state` of this renderer's scene, layers and trail at ``t``."""
        return frame_state(self.scene, t, self.layers, self.spec.trail_s)

    def _apply(self, state: FrameState) -> None:
        x, y = float(state.truth_xy[0]), float(state.truth_xy[1])
        h = state.heading_rad
        self.avatar.set_data([x], [y])
        self.heading.set_data([x, x + 1.5 * math.cos(h)], [y, y + 1.5 * math.sin(h)])
        self.mode.set_position((x, y))
        self.mode.set_text(f"  {state.carrying_mode} · {state.segment}")
        scale = ELLIPSE_SCALE[self.spec.ellipse]
        for name, artists in self.artists.items():
            layer = state.layers[name]
            artists.trail.set_data(layer.trail[:, 0], layer.trail[:, 1])
            if layer.head is None:
                artists.head.set_data([], [])
                artists.ring.set_data([], [])
                continue
            artists.head.set_data([layer.head[0]], [layer.head[1]])
            ring = (
                ellipse_points(layer.head, layer.cov, scale)
                if scale > 0 and layer.cov is not None
                else np.zeros((0, 2))
            )
            artists.ring.set_data(ring[:, 0], ring[:, 1])
        for line in self.playheads:
            line.set_xdata([state.t, state.t])
        self.clock.set_text(
            f"t = {state.t:.2f} s\nsegment: {state.segment}\nmode: {state.carrying_mode}\n"
            f"playback {self.spec.rate:g}x, {self.spec.fps} fps"
        )

    def render(self, t: float) -> UInt8Array:
        """Frame at simulation time ``t`` [s] as a C-contiguous ``(height, width, 3)`` uint8.

        The static layers (world, truth path, panel curves, legend, badge) are rasterized
        once; every frame restores that background and draws the dynamic artists on it in
        z-order, so a frame depends only on ``t``.
        """
        self._apply(self.state(t))
        with mpl.rc_context(rc=_DRAW_RC):
            if self._background is None:
                self.canvas.draw()
                self._background = self.canvas.copy_from_bbox(self.figure.bbox)
            self.canvas.restore_region(self._background)
            for artist in self._dynamic:
                self.figure.draw_artist(artist)
        rgba = np.asarray(self.canvas.buffer_rgba())
        if rgba.shape[:2] != (self.height, self.width):
            raise ThesisimError(
                f"Rendered {rgba.shape[1]}x{rgba.shape[0]} px, not {self.width}x{self.height}"
            )
        return np.ascontiguousarray(rgba[:, :, :3])

    def render_index(self, k: int) -> UInt8Array:
        """Frame ``k``, at simulation time ``self.times[k]``."""
        return self.render(float(self.times[k]))

    def close(self) -> None:
        """Release the figure."""
        self.figure.clear()


def frame_sha256(frame: UInt8Array) -> str:
    """SHA-256 of a frame's raw RGB bytes (row-major ``(height, width, 3)`` uint8)."""
    return hashlib.sha256(np.ascontiguousarray(frame, dtype=np.uint8).tobytes()).hexdigest()


def frames_digest(hashes: list[str]) -> str:
    """SHA-256 of the newline-joined per-frame hashes (one digest for the whole video)."""
    return hashlib.sha256("\n".join(hashes).encode("ascii")).hexdigest()


# ---------------------------------------------------------------- encoders
class VideoCancelled(ThesisimError):
    """The export was cancelled; no output file was written."""


H264_ENCODER = "libx264"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def ffmpeg_build() -> dict[str, str]:
    """Version, executable name and executable SHA-256 of the bundled ffmpeg."""
    import imageio_ffmpeg  # type: ignore[import-untyped]

    exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
    return dict(
        executable=exe.name,
        executable_sha256=_sha256_file(exe),
        version=str(imageio_ffmpeg.get_ffmpeg_version()),
        imageio_ffmpeg=str(imageio_ffmpeg.__version__),
    )


@lru_cache(maxsize=1)
def h264_available() -> bool:
    """Whether the bundled ffmpeg lists the ``libx264`` H.264 encoder."""
    import imageio_ffmpeg

    listing = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return any(line.split()[1:2] == [H264_ENCODER] for line in listing.splitlines())


def mp4_output_params(crf: int) -> list[str]:
    """ffmpeg output options of the deterministic H.264 encode (recorded in the sidecar)."""
    return [
        "-preset", "medium",
        "-crf", str(crf),
        "-threads", "1",
        "-x264-params", "threads=1:lookahead-threads=1:sliced-threads=0",
        "-flags", "+bitexact",
        "-fflags", "+bitexact",
        "-map_metadata", "-1",
        "-movflags", "+faststart",
        "-f", "mp4",
    ]  # fmt: skip


class _Mp4Encoder:
    """Pipes raw RGB frames into ``imageio_ffmpeg.write_frames`` (libx264, yuv420p)."""

    def __init__(self, path: Path, size: tuple[int, int], fps: int, crf: int) -> None:
        import imageio_ffmpeg

        if not h264_available():
            raise ConfigError(
                "The bundled ffmpeg has no libx264 H.264 encoder; choose codec 'gif' "
                "explicitly (the codec is never switched silently)"
            )
        self.writer = imageio_ffmpeg.write_frames(
            str(path),
            size,
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            fps=fps,
            quality=None,
            codec=H264_ENCODER,
            macro_block_size=2,
            ffmpeg_log_level="error",
            output_params=mp4_output_params(crf),
        )
        self.writer.send(None)

    def write(self, frame: UInt8Array) -> None:
        self.writer.send(frame.tobytes())

    def close(self) -> None:
        self.writer.close()

    def abort(self) -> None:
        self.writer.close()  # ffmpeg ends; the partial file goes with the work folder


GIF_PALETTE_STRIDE = 4
"""Pixel stride of the palette sample taken from every frame."""


def gif_delay_ms(fps: int) -> int:
    """GIF frame delay [ms]: 1000/fps rounded to the format's 10 ms resolution."""
    return int(round(100.0 / fps)) * 10


class _GifEncoder:
    """Spools raw frames to disk, then writes one global-palette GIF with Pillow."""

    def __init__(self, path: Path, size: tuple[int, int], fps: int) -> None:
        self.path, self.size, self.fps = path, size, fps
        self.raw = path.with_name(path.name + ".rgb")
        self.handle = self.raw.open("xb")
        self.samples: list[UInt8Array] = []
        self.count = 0

    def write(self, frame: UInt8Array) -> None:
        self.handle.write(frame.tobytes())
        self.samples.append(frame[::GIF_PALETTE_STRIDE, ::GIF_PALETTE_STRIDE].copy())
        self.count += 1

    def close(self) -> None:
        from PIL import Image

        self.handle.close()
        try:
            palette = Image.fromarray(np.concatenate(self.samples, axis=0)).quantize(
                colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
            )
            width, height = self.size
            shape = (self.count, height, width, 3)
            data = np.memmap(self.raw, dtype=np.uint8, mode="r", shape=shape)
            frames = [
                Image.fromarray(np.array(data[i])).quantize(
                    palette=palette, dither=Image.Dither.NONE
                )
                for i in range(self.count)
            ]
            del data
            with self.path.open("xb") as out:
                frames[0].save(
                    out,
                    format="GIF",
                    save_all=True,
                    append_images=frames[1:],
                    duration=gif_delay_ms(self.fps),
                    loop=0,
                    optimize=False,
                )
        finally:
            self.raw.unlink(missing_ok=True)

    def abort(self) -> None:
        self.handle.close()
        self.raw.unlink(missing_ok=True)


# ---------------------------------------------------------------- export
@dataclass(frozen=True)
class VideoResult:
    """A written video and its sidecar."""

    path: Path
    sidecar: Path
    frames: int
    frames_digest: str
    sha256: str
    size_bytes: int
    render_seconds: float
    """Wall-clock export time on this machine [s] (informative; not in the sidecar)."""


def source_hashes(scene: PlaybackScene) -> dict[str, Any]:
    """Manifest SHA-256 and artifact hashes of every source bundle of ``scene``."""
    out: dict[str, Any] = {}
    for role, bundle in sorted(scene.bundles.items()):
        manifest = bundle / "run_manifest.json"
        entry: dict[str, Any] = dict(path=str(bundle), bundle=bundle.name)
        if manifest.is_file():
            entry["run_manifest_sha256"] = _sha256_file(manifest)
            entry["artifact_hashes"] = json.loads(manifest.read_text(encoding="utf-8")).get(
                "artifact_hashes", {}
            )
        out[role] = entry
    return out


def sidecar_path(path: Path) -> Path:
    """JSON sidecar of a video file: ``<name>.json`` next to it."""
    return path.with_name(path.name + ".json")


def _versions() -> dict[str, str]:
    import PIL

    return dict(
        thesisim=__version__,
        matplotlib=str(mpl.__version__),
        numpy=str(np.__version__),
        pillow=str(PIL.__version__),
    )


def _encoding(spec: VideoSpec) -> dict[str, Any]:
    if spec.codec == "mp4":
        return dict(
            codec="h264",
            encoder=H264_ENCODER,
            pix_fmt="yuv420p",
            output_params=mp4_output_params(spec.crf),
            ffmpeg=ffmpeg_build(),
        )
    return dict(
        codec="gif",
        encoder="Pillow GifImagePlugin",
        palette=(
            "one global 256-colour median-cut palette from every frame "
            f"(stride {GIF_PALETTE_STRIDE} px), no dithering"
        ),
        frame_delay_ms=gif_delay_ms(spec.fps),
    )


def _record(
    scene: PlaybackScene,
    spec: VideoSpec,
    renderer: FrameRenderer,
    hashes: list[str],
    video: Path,
    name: str,
) -> dict[str, Any]:
    n = len(hashes)
    return dict(
        kind="thesisim video export",
        evidence_label="E0",
        statement=STATEMENT,
        synthetic=SYNTHETIC,
        spec=spec.model_dump(mode="json"),
        frames=dict(
            count=n,
            start_s=renderer.t0,
            end_s=renderer.t1,
            end_inclusive=False,
            step_s=spec.rate / spec.fps,
            first_time_s=float(renderer.times[0]),
            last_time_s=float(renderer.times[-1]),
            video_duration_s=n / spec.fps,
            time_rule="t_k = start_s + k * rate / fps, k = 0..count-1 (simulation time)",
            width_px=spec.size[0],
            height_px=spec.size[1],
            layers=list(renderer.layers),
            sha256=hashes,
            digest=frames_digest(hashes),
        ),
        sources=source_hashes(scene),
        encoding=_encoding(spec),
        output=dict(name=name, sha256=_sha256_file(video), size_bytes=video.stat().st_size),
        versions=_versions(),
        determinism=DETERMINISM_SCOPE,
    )


def export_video(
    scene: PlaybackScene,
    spec: VideoSpec,
    path: Path,
    *,
    overwrite: bool = False,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> VideoResult:
    """Render ``scene`` offscreen with ``spec`` and encode it to ``path`` plus its sidecar.

    Args:
        scene: Loaded run (``thesisim.render.scene.load_scene``); only read.
        spec: Display settings; ``path`` must carry the codec's suffix.
        path: Destination ``.mp4`` or ``.gif``; its sidecar is ``<name>.json``.
        overwrite: Explicit permission to replace an existing video and sidecar.
        progress: Called with ``(frames_done, frames_total)`` after every frame.
        cancelled: Polled before every frame; ``True`` stops the export.

    Returns:
        The written files, frame count and hashes.

    Raises:
        OutputExistsError: if the video or sidecar exists and ``overwrite`` is false.
        VideoCancelled: when ``cancelled()`` returned true (nothing is written).
        ConfigError: on an invalid range, layer or suffix, or a missing H.264 encoder.
    """
    began = time.perf_counter()
    path = Path(path)
    if path.suffix.lower() != spec.suffix:
        raise ConfigError(f"A {spec.codec} video needs the suffix {spec.suffix}, not {path.name!r}")
    sidecar = sidecar_path(path)
    for target in (path, sidecar):
        if target.exists() and not overwrite:
            raise OutputExistsError(f"{target} exists; choose another name or confirm overwrite")
    renderer = FrameRenderer(scene, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{path.name}.partial-", dir=path.parent))
    temp_video, temp_sidecar = work / ("video" + spec.suffix), work / "sidecar.json"
    hashes: list[str] = []
    n = len(renderer.times)
    encoder: _Mp4Encoder | _GifEncoder | None = None
    try:
        encoder = (
            _Mp4Encoder(temp_video, spec.size, spec.fps, spec.crf)
            if spec.codec == "mp4"
            else _GifEncoder(temp_video, spec.size, spec.fps)
        )
        for k in range(n):
            if cancelled is not None and cancelled():
                raise VideoCancelled(f"Video export cancelled after {k} of {n} frames")
            frame = renderer.render_index(k)
            hashes.append(frame_sha256(frame))
            encoder.write(frame)
            if progress is not None:
                progress(k + 1, n)
        if cancelled is not None and cancelled():
            raise VideoCancelled(f"Video export cancelled after {n} of {n} frames")
        done, encoder = encoder, None
        done.close()
        record = _record(scene, spec, renderer, hashes, temp_video, path.name)
        text = json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        with temp_sidecar.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text + "\n")
        if overwrite:
            os.replace(temp_video, path)
            os.replace(temp_sidecar, sidecar)
        else:
            for source, target in ((temp_video, path), (temp_sidecar, sidecar)):
                if target.exists():
                    raise OutputExistsError(f"{target} appeared during the export")
                publish_directory(source, target)  # a plain rename that never replaces
    finally:
        if encoder is not None:
            try:
                encoder.abort()
            except Exception:  # noqa: BLE001, S110 - the export already failed; clean up
                pass
        renderer.close()
        for leftover in work.iterdir():
            leftover.unlink(missing_ok=True)
        work.rmdir()
    output = record["output"]
    return VideoResult(
        path=path,
        sidecar=sidecar,
        frames=n,
        frames_digest=frames_digest(hashes),
        sha256=str(output["sha256"]),
        size_bytes=int(output["size_bytes"]),
        render_seconds=time.perf_counter() - began,
    )
