"""Run & Playback canvas (REQ-GUI-025, 027–035): world, overlay, radios, truth, avatar, layers.

Per-frame work (REQ-GUI-057, §6.13): layer windows come from the look-ahead ring buffer
(:mod:`thesisim.render.ringbuffer`, filled by a producer thread ahead of the playhead), and
an item's data are set only when what it shows changes — at 30 frames/s most layers output
at 10 Hz or less, so most frames leave most items untouched and Qt repaints only the
regions that changed. The drawn geometry is identical to drawing every item every frame.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pyqtgraph as pg  # type: ignore[import-untyped]
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsPathItem, QVBoxLayout, QWidget
from shapely.geometry.base import BaseGeometry

from thesisim.gui.layers import ELLIPSE_SCALE, TRUTH, LayerStyle
from thesisim.gui.overlays import overlay_rgba
from thesisim.gui.theme import LIGHT, Theme
from thesisim.render.overlay import OverlayRaster
from thesisim.render.ringbuffer import LayerWindow, LookAheadBuffer
from thesisim.render.scene import SYNTHETIC_BADGE, PlaybackScene, Track
from thesisim.world.composition import World
from thesisim.world.geometry import aperture_line, polygon_components

FGO_WINDOW = 20
"""Poses drawn as factor-graph nodes (the default fixed-lag window length)."""
LOOKAHEAD_FRAMES = 90
"""Frames buffered ahead of the playhead (3 s of wall clock at 30 frames/s)."""
_FRAME_S = 1 / 30


def _path(geometry: BaseGeometry) -> QPainterPath:
    path = QPainterPath()
    for part in polygon_components(geometry):
        for ring in (part.exterior, *part.interiors):
            coords = list(ring.coords)
            path.moveTo(coords[0][0], coords[0][1])
            for x, y in coords[1:]:
                path.lineTo(x, y)
            path.closeSubpath()
    return path


_PENS: dict[tuple[str, float, int], Any] = {}


def _pen(color: str, width: float, dash: bool = False) -> Any:
    """Cached pyqtgraph pen (creating pens every frame dominated the frame time)."""
    key = (color, width, int(dash))
    pen = _PENS.get(key)
    if pen is None:
        style = Qt.PenStyle.DashLine if dash else Qt.PenStyle.SolidLine
        pen = _PENS[key] = pg.mkPen(color, width=width, style=style)
    return pen


def add_world(plot: Any, world: World) -> list[Any]:
    """Draw the static world (floors, walls, openings, zones) into ``plot``; return the items.

    Shared by the Run & Playback canvas and the M9 editor maps, so both show one geometry.
    """
    items: list[Any] = []

    def poly(geometry: BaseGeometry, color: str, alpha: float = 1.0, z: float = -10) -> None:
        item = QGraphicsPathItem(_path(geometry))
        fill = QColor(color)
        fill.setAlphaF(alpha)
        item.setBrush(QBrush(fill))
        item.setPen(QPen(Qt.PenStyle.NoPen))
        item.setZValue(z)
        plot.addItem(item)
        items.append(item)

    poly(world.outdoor.road.shape(), "#c5c9cd")
    for shape in world.outdoor.walkable:
        poly(shape.shape(), "#e5e9ed")
    for neighbor in world.outdoor.neighbors:
        poly(neighbor.footprint.shape(), "#87929b")
    for building in world.buildings:
        poly(building.footprint.shape(), "#faf9f4")
        for solid in building.solids:
            poly(solid.footprint.shape(), "#bea87e", z=-9)
        walls = {wall.id: wall for wall in building.walls}
        for wall in building.walls:
            poly(wall.line().buffer(wall.thickness.value / 2, cap_style="flat"), "#333d48", z=-8)
        for opening in building.apertures:
            line = aperture_line(opening, walls[opening.wall_id])
            color = (
                "#007f73"
                if opening.walkable
                else "#60b7d4"
                if opening.kind == "window"
                else "#a84b36"
            )
            poly(
                line.buffer(walls[opening.wall_id].thickness.value / 2 + 0.01, cap_style="flat"),
                color,
                z=-7,
            )
    for zone in world.outdoor.quality_zones:
        poly(zone.zone.footprint.shape(), "#e69f00", 0.30, z=-6)
    for transition in world.transition_zones:
        poly(transition.footprint.shape(), "#56b4e9", 0.16, z=-6)
    return items


class _LayerItems:
    """Graphics items of one layer; items are reused and their data set only on change.

    ``trail_key`` and ``head_key`` record what the trail and the head-bound items (head,
    ellipse, error vector, factor-graph nodes) show; a frame with the same keys leaves the
    items untouched. ``empty`` holds the items currently cleared, so clearing is done once.
    """

    def __init__(self, plot: Any) -> None:
        self.trail = pg.PlotDataItem()
        self.head = pg.ScatterPlotItem()
        self.ellipse = pg.PlotDataItem()
        self.vector = pg.PlotDataItem()
        self.cloud = pg.ScatterPlotItem()
        self.nodes = pg.PlotDataItem()
        for item in (self.cloud, self.nodes, self.trail, self.ellipse, self.vector, self.head):
            plot.addItem(item)
        self.hidden = False
        self.cloud_key: tuple[int, str] | None = None
        self.trail_key: tuple[object, ...] | None = None
        self.head_key: tuple[object, ...] | None = None
        self.empty: set[int] = {
            id(i)
            for i in (self.trail, self.head, self.ellipse, self.vector, self.cloud, self.nodes)
        }

    def clear(self, item: Any) -> None:
        """Empty ``item`` unless it already is."""
        if id(item) not in self.empty:
            item.setData([], [])
            self.empty.add(id(item))

    def filled(self, item: Any) -> Any:
        """Mark ``item`` as holding data; return it (for ``filled(item).setData(...)``)."""
        self.empty.discard(id(item))
        return item

    def hide(self) -> None:
        """Clear every item once; repeated calls on a hidden layer cost nothing."""
        if self.hidden:
            return
        for item in (self.trail, self.head, self.ellipse, self.vector, self.cloud, self.nodes):
            self.clear(item)
        self.cloud_key = None
        self.trail_key = self.head_key = None
        self.hidden = True


class SceneCanvas(QWidget):
    """pyqtgraph map of one scene at the playhead; ENU meters, equal aspect."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.widget = pg.PlotWidget()
        self.plot = self.widget.getPlotItem()
        self.plot.setAspectLocked(True)
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        for name in ("left", "bottom"):  # grid lines at major and minor ticks only
            self.plot.getAxis(name).setStyle(maxTickLevel=1)
        self.plot.setLabel("bottom", "East [m]")
        self.plot.setLabel("left", "North [m]")
        self.widget.setToolTip("Mouse wheel: zoom; drag: pan; F: fit view; S: snapshot.")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.widget)
        self.scene: PlaybackScene | None = None
        self.theme = LIGHT
        self.widget.setBackground(LIGHT.canvas)
        self.decimate = 1
        self.skip_particles = False
        self._static: list[Any] = []
        self._layers: dict[str, _LayerItems] = {}
        self._overlay = pg.ImageItem()
        self._overlay.setZValue(-9.5)  # above floors, below furniture, walls and zones
        self.overlay: OverlayRaster | None = None
        self.overlay_opacity = 0.7
        self._truth = pg.PlotDataItem()
        self._avatar = pg.ScatterPlotItem()
        self._heading = pg.PlotDataItem()
        self._mode = pg.TextItem(anchor=(0, 1))
        self._badge = pg.TextItem(SYNTHETIC_BADGE, color="#b00020", anchor=(0, 0))
        self._empty = pg.TextItem(
            "No run loaded.\nProject tab → Run, or File → Open run…",
            color="#666666",
            anchor=(0.5, 0.5),
        )
        self.plot.addItem(self._empty)
        self.buffer: LookAheadBuffer | None = None
        self.playback_rate: float | None = None
        """Playback rate (×) for the look-ahead; ``None``: estimated from the playhead."""
        self._truth_look: tuple[object, ...] | None = None
        self._avatar_key: tuple[object, ...] | None = None
        self._mode_text: str | None = None
        self._badge_at: tuple[float, float] | None = None
        self._last_frame: tuple[float, float] | None = None
        self._rate_estimate = 1.0
        self._requested: tuple[tuple[object, ...], float, float] | None = None
        """Last look-ahead request: (layers and decimation, playhead [s], horizon [s])."""
        held: list[LookAheadBuffer] = []
        self._held = held  # the slot below must not need the (destroyed) widget

        def stop_producer(*_: object) -> None:
            for buffer in held:
                buffer.close()

        self.destroyed.connect(stop_producer)

    def _new_buffer(self, scene: PlaybackScene) -> None:
        """Replace the look-ahead buffer (and stop the old producer thread)."""
        for old in self._held:
            old.close()
        self.buffer = LookAheadBuffer(scene.tracks, frames_ahead=LOOKAHEAD_FRAMES)
        self._held[:] = [self.buffer]
        self._requested = None

    # ------------------------------------------------------------------ scene setup
    def set_theme(self, theme: Theme) -> None:
        """Switch canvas background and truth color; redraw at the current time."""
        self.theme = theme
        self.widget.setBackground(theme.canvas)

    def set_scene(self, scene: PlaybackScene) -> None:
        """Draw the static world and create one item set per layer."""
        self.plot.clear()
        self._layers.clear()
        self._static.clear()
        self.scene = scene
        self.overlay = None
        self._overlay.clear()
        self._draw_world(scene)
        for item in (
            self._overlay,
            self._truth,
            self._heading,
            self._avatar,
            self._mode,
            self._badge,
        ):
            self.plot.addItem(item)
        for name in sorted(scene.tracks):
            self._layers[name] = _LayerItems(self.plot)
        self._truth_look = self._avatar_key = self._badge_at = None
        self._mode_text = None
        self._new_buffer(scene)
        self.fit()

    def update_tracks(self, scene: PlaybackScene) -> None:
        """Adopt ``scene`` (same run, more or longer layers) without redrawing the world.

        Used by the estimator catch-up (REQ-GUI-018): a new layer gets its item set, the
        view, overlay and existing items are kept. A layer whose track changed (a longer
        catch-up track) gets a fresh buffer, so no window of the old track is drawn.
        """
        old = self.scene
        self.scene = scene
        for name in sorted(scene.tracks):
            if name not in self._layers:
                self._layers[name] = _LayerItems(self.plot)
            elif old is not None and old.tracks.get(name) is not scene.tracks[name]:
                items = self._layers[name]
                items.trail_key = items.head_key = None
        if self.buffer is None:
            self._new_buffer(scene)
        else:
            self.buffer.update_tracks(scene.tracks)

    def _draw_world(self, scene: PlaybackScene) -> None:
        self._static.extend(add_world(self.plot, scene.world))
        if scene.transmitters:
            xs = [t.position_enu_m[0] for t in scene.transmitters]
            ys = [t.position_enu_m[1] for t in scene.transmitters]
            brushes = [
                "#0072B2" if t.technology == "wifi" else "#CC79A7" for t in scene.transmitters
            ]
            radios = pg.ScatterPlotItem(xs, ys, symbol="t1", size=11, brush=brushes, pen="w")
            radios.setToolTip("Synthetic transmitters: blue Wi-Fi, pink BLE (IDs shown).")
            self.plot.addItem(radios)
            self._static.append(radios)
            for t, x, y in zip(scene.transmitters, xs, ys, strict=True):
                label = pg.TextItem(t.id, color="#444444", anchor=(0, 1))
                label.setPos(x, y)
                label.setScale(0.8)
                self.plot.addItem(label)
                self._static.append(label)
        self._truth.setData(scene.truth.xy[:, 0], scene.truth.xy[:, 1])

    def set_overlay(self, raster: OverlayRaster | None, opacity: float | None = None) -> None:
        """Show ``raster`` under the walls (``None`` removes it); display only."""
        if opacity is not None:
            self.overlay_opacity = min(max(opacity, 0.0), 1.0)
        self.overlay = raster
        if raster is None or not raster.values.size:
            self._overlay.clear()
            return
        self._overlay.setImage(overlay_rgba(raster, self.overlay_opacity), autoLevels=False)
        step = raster.spacing_m
        self._overlay.setRect(
            float(raster.east_m[0]) - step / 2,
            float(raster.north_m[0]) - step / 2,
            step * len(raster.east_m),
            step * len(raster.north_m),
        )

    def fit(self) -> None:
        """Fit the view to the truth path and buildings."""
        if self.scene is None:
            return
        xy = self.scene.truth.xy
        finite = xy[np.all(np.isfinite(xy), axis=1)]
        if len(finite):
            pad = 5.0
            self.plot.setRange(
                xRange=(finite[:, 0].min() - pad, finite[:, 0].max() + pad),
                yRange=(finite[:, 1].min() - pad, finite[:, 1].max() + pad),
            )
        view = self.plot.getViewBox().viewRange()
        self._badge.setPos(view[0][0], view[1][1])

    # ------------------------------------------------------------------ per frame
    def render_at(self, t: float, styles: dict[str, LayerStyle], visible: list[str]) -> None:
        """Draw every visible layer at playback time ``t`` [s].

        Items whose content is unchanged since the previous frame are not touched, so Qt
        repaints only what changed; the result equals redrawing every item.
        """
        scene = self.scene
        if scene is None:
            return
        shown = set(visible)
        truth_style = styles.get(TRUTH)
        k = scene.truth.index_at(t)
        look = (self.theme.truth, truth_style.line_width if truth_style else 2.5, TRUTH in shown)
        if look != self._truth_look:  # setPen re-sets the whole truth path: only on change
            self._truth.setPen(_pen(self.theme.truth, look[1]))
            self._truth.setVisible(look[2])
            self._truth_look = look
        avatar = (k, self.theme.truth)
        if avatar != self._avatar_key:
            x, y = scene.truth.xy[k]
            heading = scene.truth.heading[k]
            self._avatar.setData([x], [y], size=13, brush="#ffffff", pen=_pen(self.theme.truth, 2))
            self._heading.setData(
                [x, x + 1.5 * math.cos(heading)],
                [y, y + 1.5 * math.sin(heading)],
                pen=_pen(self.theme.truth, 3),
            )
            self._mode.setPos(x, y)
            self._avatar_key = avatar
        text = f"{scene.truth.carrying_mode[k]} · {scene.truth.segment[k]}"
        if text != self._mode_text:
            self._mode.setText(text)
            self._mode_text = text
        view = self.plot.getViewBox().viewRange()
        corner = (float(view[0][0]), float(view[1][1]))
        if corner != self._badge_at:
            self._badge.setPos(*corner)
            self._badge_at = corner
        drawn: list[tuple[str, float | None]] = []
        for name, items in self._layers.items():
            if name not in shown:
                items.hide()
                continue
            style = styles[name]
            self._draw_layer(scene, scene.tracks[name], style, items, t)
            drawn.append((name, style.trail_s))
        self._look_ahead(t, drawn)

    def _look_ahead(self, t: float, layers: list[tuple[str, float | None]]) -> None:
        """Ask the producer thread to buffer the next frames (non-blocking)."""
        now = time.perf_counter()
        if self._last_frame is not None:
            t0, w0 = self._last_frame
            if t > t0 and 0.0 < now - w0 < 0.5:
                rate = min(max((t - t0) / (now - w0), 0.1), 16.0)
                self._rate_estimate = 0.8 * self._rate_estimate + 0.2 * rate
        self._last_frame = (t, now)
        if self.buffer is None or not layers:
            return
        rate = self.playback_rate if self.playback_rate is not None else self._rate_estimate
        config = (tuple(layers), self.decimate)
        horizon = LOOKAHEAD_FRAMES * rate * _FRAME_S
        last = self._requested
        if last is None or last[0] != config or not (last[1] <= t <= last[1] + 0.5 * last[2]):
            self.buffer.request(t, rate, layers, self.decimate)
            self._requested = (config, t, horizon)

    def _draw_layer(
        self, scene: PlaybackScene, track: Track, style: LayerStyle, items: _LayerItems, t: float
    ) -> None:
        if self.buffer is None:  # set_scene always creates one
            self._new_buffer(scene)
        assert self.buffer is not None
        window = self.buffer.window(track.name, t, style.trail_s, self.decimate)
        k = window.key[1]
        if k < 0:
            items.hide()
            return
        items.hidden = False
        trail_key = (window.key, style)
        if trail_key != items.trail_key:
            xy = window.trail
            pen = _pen(style.color, style.line_width) if style.display != "points" else None
            symbol = style.symbol if style.display != "line" else None
            if self.decimate > 1 and pen is not None:
                symbol = None  # degrade gracefully: over budget, trails keep the line only
            items.filled(items.trail).setData(
                xy[:, 0],
                xy[:, 1],
                pen=pen,
                symbol=symbol,
                symbolSize=style.marker_size * 0.7,
                symbolBrush=style.color,
                symbolPen=None,
            )
            items.trail_key = trail_key
        head_key = (k, style)
        if head_key != items.head_key:
            self._draw_head(scene, track, style, items, window)
            items.head_key = head_key
        cloud = scene.clouds.get(track.name)
        if style.particles and cloud is not None and not self.skip_particles:
            j = int(np.searchsorted(cloud[0], t, side="right")) - 1
            key = (j, style.color)
            if key != items.cloud_key:  # clouds change only at their snapshot epochs
                pts = cloud[1][j] if j >= 0 else np.zeros((0, 2))
                items.filled(items.cloud).setData(
                    pts[:, 0], pts[:, 1], size=2, brush=QColor(style.color), pen=None
                )
                items.cloud_key = key
        elif items.cloud_key is not None:
            items.clear(items.cloud)
            items.cloud_key = None

    def _draw_head(
        self,
        scene: PlaybackScene,
        track: Track,
        style: LayerStyle,
        items: _LayerItems,
        window: LayerWindow,
    ) -> None:
        """Head, covariance ellipse, error vector and factor-graph nodes of output ``k``."""
        k = window.key[1]
        head = window.head
        if head is not None:
            items.filled(items.head).setData(
                [head[0]],
                [head[1]],
                symbol=style.symbol,
                size=style.marker_size * 1.6,
                brush=style.color,
                pen=_pen("#000000", 1),
            )
        else:
            items.clear(items.head)
        scale = ELLIPSE_SCALE[style.ellipse]
        if head is not None and scale > 0 and window.unit_ellipse is not None:
            ring = (window.unit_ellipse * scale).T + head
            items.filled(items.ellipse).setData(
                ring[:, 0], ring[:, 1], pen=_pen(style.color, 1, True)
            )
        else:
            items.clear(items.ellipse)
        if head is not None and style.error_vector:
            truth = scene.truth.xy[scene.truth.index_at(float(track.time[k]))]
            items.filled(items.vector).setData(
                [head[0], truth[0]], [head[1], truth[1]], pen=_pen("#b00020", 1)
            )
        else:
            items.clear(items.vector)
        if style.fgo_nodes and track.category == "Factor graph":
            nodes = track.xy[max(k - FGO_WINDOW + 1, 0) : k + 1]
            nodes = nodes[np.all(np.isfinite(nodes), axis=1)]
            items.filled(items.nodes).setData(
                nodes[:, 0],
                nodes[:, 1],
                pen=_pen("#56B4E9", 1),
                symbol="o",
                symbolSize=7,
                symbolBrush=None,
                symbolPen=_pen("#0b4f6c", 1.5),
            )
        else:
            items.clear(items.nodes)
