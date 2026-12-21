"""Block-2 synchronized live panels (REQ-GUI-043..049, 051..053).

Each panel plots one ``thesisim.render.signals`` series of the loaded run, with the shared
playhead cursor and a chooser (transmitters, models, detectors, estimators, stages or
series). Panels only read the immutable scene; nothing here changes a computed result.
Every panel title carries the synthetic E0 status where the series could be mistaken for
a measured quantity.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pyqtgraph as pg  # type: ignore[import-untyped]
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QWidget

from thesisim.estimation.transition import STATES
from thesisim.gui.docks import PlotPanel
from thesisim.render.scene import PlaybackScene
from thesisim.render.signals import PREVIEW_NOTE, PREVIEW_WINDOW_S, TIMING_NOTE, RunSignals

PALETTE = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#D55E00",
    "#56B4E9",
    "#F0E442",
    "#000000",
)
"""Okabe–Ito colorblind-safe palette (REQ-GUI-063)."""
STATE_COLORS = {"indoor": "#0072B2", "transition": "#E69F00", "outdoor": "#009E73"}
DASHES = (Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine, Qt.PenStyle.DotLine)


def _color(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def _signals(scene: PlaybackScene) -> RunSignals | None:
    return scene.signals


def _latest(time: np.ndarray[Any, Any], t: float) -> int:
    """Index of the last sample at or before ``t``; -1 when none."""
    return int(np.searchsorted(time, t, side="right")) - 1


class _SignalPanel(PlotPanel):
    empty_text = "Load a run (with its panel series) to see this panel."

    def default_selection(self, names: list[str]) -> list[str]:
        return names[:4]

    def legend_add(self, item: Any, name: str) -> None:
        if self.plot.legend is not None:
            self.plot.legend.addItem(item, name)


class RssiPanel(_SignalPanel):
    """Reported RSSI per transmitter (REQ-GUI-043)."""

    title = "Reported RSSI per transmitter (synthetic E0 sensor log)"
    y_label = "RSSI [dBm]"

    def candidates(self, scene: PlaybackScene) -> list[str]:
        signals = _signals(scene)
        return sorted(signals.radio) if signals is not None else []

    def draw(self, scene: PlaybackScene) -> None:
        signals = _signals(scene)
        if signals is None:
            return
        for i, name in enumerate(self.selected):
            series = signals.radio.get(name)
            if series is not None:
                self.plot.plot(
                    series.time,
                    series.rssi_dbm,
                    pen=None,
                    symbol="o",
                    symbolSize=4,
                    symbolBrush=_color(i),
                    symbolPen=None,
                    name=f"{name} ({series.technology})",
                )

    def readout_at(self, scene: PlaybackScene, t: float) -> str | None:
        signals = _signals(scene)
        if signals is None:
            return None
        parts = []
        for name in self.selected:
            series = signals.radio.get(name)
            if series is None:
                continue
            k = _latest(series.time, t)
            parts.append(
                f"{name}: {series.rssi_dbm[k]:.0f} dBm ({t - series.time[k]:.1f} s ago)"
                if k >= 0
                else f"{name}: no report yet"
            )
        return " · ".join(parts) if parts else None


class GnssPanel(_SignalPanel):
    """GNSS reported accuracy and satellite counts (REQ-GUI-044)."""

    title = "GNSS reported 1σ (left) and satellites (right); gaps = no fix"
    y_label = "Reported horizontal 1σ [m]"
    right_label = "Satellites [count]"
    SERIES = ("reported 1σ", "satellites in view", "satellites in use")

    def candidates(self, scene: PlaybackScene) -> list[str]:
        signals = _signals(scene)
        return list(self.SERIES) if signals is not None and signals.gnss.time.size else []

    def default_selection(self, names: list[str]) -> list[str]:
        return names

    def draw(self, scene: PlaybackScene) -> None:
        signals = _signals(scene)
        if signals is None:
            return
        g = signals.gnss
        if "reported 1σ" in self.selected:
            self.plot.plot(
                g.time,
                g.sigma_m,
                pen=pg.mkPen(PALETTE[0], width=1.5),
                symbol="o",
                symbolSize=4,
                symbolBrush=PALETTE[0],
                connect="finite",
                name="reported 1σ [m]",
            )
        view = self.right_view()
        for i, (label, values) in enumerate(
            (
                ("satellites in view", g.satellites_in_view),
                ("satellites in use", g.satellites_in_use),
            )
        ):
            if label in self.selected:
                item = pg.PlotDataItem(
                    g.time, values, pen=pg.mkPen(_color(i + 1), width=1.2), stepMode=None
                )
                view.addItem(item)
                self.legend_add(item, label)
        view.setYRange(0, max(float(np.nanmax(g.satellites_in_view, initial=0)), 1.0) + 1)

    def readout_at(self, scene: PlaybackScene, t: float) -> str | None:
        signals = _signals(scene)
        if signals is None or not signals.gnss.time.size:
            return None
        g = signals.gnss
        k = _latest(g.time, t)
        if k < 0:
            return "No GNSS report yet."
        fix = f"fix, 1σ {g.sigma_m[k]:.1f} m" if g.valid[k] else "no fix"
        return (
            f"t = {g.time[k]:.1f} s: {fix}; satellites {g.satellites_in_use[k]:.0f} in use / "
            f"{g.satellites_in_view[k]:.0f} in view"
        )


class MagneticPanel(_SignalPanel):
    """Magnetic magnitude and magnetometer heading (REQ-GUI-045)."""

    title = (
        "Magnetometer |B| (left) and walking heading (right): the estimators' heading epochs "
        "(Android getOrientation azimuth, IGRF declination; ADR-059)"
    )
    y_label = "|B| [µT]"
    right_label = "Heading [deg]"
    SERIES = ("|B| window mean", "reference |B| (IGRF)", "heading", "disturbed epochs")

    def candidates(self, scene: PlaybackScene) -> list[str]:
        signals = _signals(scene)
        return list(self.SERIES) if signals is not None and signals.heading.time.size else []

    def default_selection(self, names: list[str]) -> list[str]:
        return names

    def draw(self, scene: PlaybackScene) -> None:
        signals = _signals(scene)
        if signals is None:
            return
        h = signals.heading
        if "|B| window mean" in self.selected:
            self.plot.plot(h.time, h.field_ut, pen=pg.mkPen(PALETTE[0], width=1.3), name="|B|")
        if "reference |B| (IGRF)" in self.selected:
            self.plot.addItem(
                pg.InfiniteLine(
                    h.reference_ut,
                    angle=0,
                    pen=pg.mkPen("#7f7f7f", style=Qt.PenStyle.DashLine),
                    label="IGRF |B|",
                    labelOpts={"position": 0.05, "color": "#7f7f7f"},
                )
            )
        if "disturbed epochs" in self.selected and h.disturbed.any():
            self.plot.plot(
                h.time[h.disturbed],
                h.field_ut[h.disturbed],
                pen=None,
                symbol="x",
                symbolSize=7,
                symbolPen=pg.mkPen("#D55E00"),
                name="disturbed (gated)",
            )
        if "heading" in self.selected:
            view = self.right_view()
            item = pg.PlotDataItem(
                h.time,
                np.degrees(h.heading_rad),
                pen=None,
                symbol="o",
                symbolSize=3,
                symbolBrush=PALETTE[2],
                symbolPen=None,
            )
            view.addItem(item)
            view.setYRange(-180, 180)
            self.legend_add(item, "heading [deg]")

    def readout_at(self, scene: PlaybackScene, t: float) -> str | None:
        signals = _signals(scene)
        if signals is None or not signals.heading.time.size:
            return None
        h = signals.heading
        k = _latest(h.time, t)
        if k < 0:
            return "No heading epoch yet."
        heading = (
            "unavailable"
            if not math.isfinite(h.heading_rad[k])
            else f"{math.degrees(h.heading_rad[k]):.0f}°"
        )
        return (
            f"t = {h.time[k]:.1f} s: |B| {h.field_ut[k]:.1f} µT (IGRF {h.reference_ut:.1f}); "
            f"heading {heading}; {'disturbed (gated)' if h.disturbed[k] else 'undisturbed'}"
        )


class StepPanel(_SignalPanel):
    """Step events and PDR (REQ-GUI-046)."""

    title = "Detected steps: PDR step length (left) and cumulative count (right)"
    y_label = "Step length [m]"
    right_label = "Cumulative steps [count]"
    SERIES = ("step length", "cumulative count")

    def candidates(self, scene: PlaybackScene) -> list[str]:
        signals = _signals(scene)
        return list(self.SERIES) if signals is not None else []

    def default_selection(self, names: list[str]) -> list[str]:
        return names

    def draw(self, scene: PlaybackScene) -> None:
        signals = _signals(scene)
        if signals is None or not signals.steps.time.size:
            return
        s = signals.steps
        if "step length" in self.selected:
            self.plot.plot(
                s.time,
                s.length_m,
                pen=None,
                symbol="t",
                symbolSize=6,
                symbolBrush=PALETTE[0],
                symbolPen=None,
                name="step length [m]",
            )
        if "cumulative count" in self.selected:
            view = self.right_view()
            item = pg.PlotDataItem(s.time, s.count, pen=pg.mkPen(PALETTE[1], width=1.5))
            view.addItem(item)
            view.setYRange(0, max(float(s.count.max()), 1.0))
            self.legend_add(item, "cumulative steps")

    def readout_at(self, scene: PlaybackScene, t: float) -> str | None:
        signals = _signals(scene)
        if signals is None:
            return None
        s = signals.steps
        k = _latest(s.time, t)
        if k < 0:
            return "No step detected yet."
        return (
            f"{s.count[k]:.0f} steps by t = {t:.1f} s; last at {s.time[k]:.2f} s: length "
            f"{s.length_m[k]:.2f} m, heading {math.degrees(s.heading_rad[k]):.0f}°"
        )


class ModelPanel(_SignalPanel):
    """ML model outputs and confidences (REQ-GUI-047)."""

    title = "S4 model outputs: reported 1σ (left; × = invalid) and confidence (right)"
    y_label = "Reported horizontal 1σ [m]"
    right_label = "Confidence [0–1]"
    empty_text = (
        "No model outputs: open the run with its models bundle (Project tab → Open finished run)."
    )

    def candidates(self, scene: PlaybackScene) -> list[str]:
        signals = _signals(scene)
        return sorted(signals.models) if signals is not None else []

    def default_selection(self, names: list[str]) -> list[str]:
        return names

    def draw(self, scene: PlaybackScene) -> None:
        signals = _signals(scene)
        if signals is None:
            return
        confident = False
        for i, name in enumerate(self.selected):
            m = signals.models.get(name)
            if m is None:
                continue
            self.plot.plot(
                m.time,
                m.sigma_m,
                pen=pg.mkPen(_color(i), width=1.3),
                connect="finite",
                name=f"{name} · {m.label}",
            )
            invalid = ~m.valid
            if invalid.any():
                self.plot.plot(
                    m.time[invalid],
                    np.zeros(int(invalid.sum())),
                    pen=None,
                    symbol="x",
                    symbolSize=7,
                    symbolPen=pg.mkPen(_color(i)),
                )
            if np.isfinite(m.confidence).any():
                confident = True
                item = pg.PlotDataItem(
                    m.time,
                    m.confidence,
                    pen=pg.mkPen(_color(i), width=1, style=Qt.PenStyle.DashLine),
                    connect="finite",
                )
                self.right_view().addItem(item)
                self.legend_add(item, f"{name} confidence")
        if confident:
            self.right_view().setYRange(0, 1)

    def readout_at(self, scene: PlaybackScene, t: float) -> str | None:
        signals = _signals(scene)
        if signals is None:
            return None
        parts = []
        for name in self.selected:
            m = signals.models.get(name)
            if m is None:
                continue
            k = _latest(m.time, t)
            if k < 0:
                parts.append(f"{name}: no output yet")
            elif m.valid[k]:
                conf = (
                    f", confidence {m.confidence[k]:.2f}" if math.isfinite(m.confidence[k]) else ""
                )
                parts.append(f"{name}: 1σ {m.sigma_m[k]:.1f} m{conf}")
            else:
                parts.append(f"{name}: invalid ({m.reasons[k] or 'no reason'})")
        return " · ".join(parts) if parts else None


class PreprocessingPanel(_SignalPanel):
    """Live preprocessing preview at the playhead (REQ-GUI-048)."""

    title = "Preprocessing preview at the playhead (display pipeline; see note)"
    y_label = "Stage value"
    time_axis = False
    readout_period_s = 0.5

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.note = QLabel(PREVIEW_NOTE)
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: #666666; font-size: 8pt;")
        layout = self.layout()
        if layout is not None:
            layout.addWidget(self.note)
        self.bars = pg.BarGraphItem(x=[], height=[], width=0.8, brush=PALETTE[0])
        self.stage_shown = ""

    def candidates(self, scene: PlaybackScene) -> list[str]:
        signals = _signals(scene)
        if signals is None:
            return []
        return [stage.name for stage in signals.preview(max(scene.end, 1.0))]

    def default_selection(self, names: list[str]) -> list[str]:
        return [n for n in names if n.endswith("encoded")][:1] or names[:1]

    def draw(self, scene: PlaybackScene) -> None:
        self.bars = pg.BarGraphItem(x=[], height=[], width=0.8, brush=PALETTE[0])
        self.plot.addItem(self.bars)
        self.plot.setLabel("bottom", "Feature")
        self.plot.getAxis("left").enableAutoSIPrefix(False)

    def update_at(self, scene: PlaybackScene, t: float) -> None:
        signals = _signals(scene)
        if signals is None or not self.selected:
            return
        wanted = self.selected[-1]
        stage = next((s for s in signals.preview(t) if s.name == wanted), None)
        if stage is None:
            self.bars.setOpts(x=[], height=[])
            self.readout.setVisible(True)
            self.readout.setText(f"t = {t:.1f} s: no {wanted} stage (no report in the window).")
            return
        values = np.asarray(stage.values, dtype=float)
        x = np.arange(len(values), dtype=float)
        finite = np.where(np.isfinite(values), values, 0.0)
        self.bars.setOpts(x=x, height=finite, width=0.8)
        axis = self.plot.getAxis("bottom")
        step = max(1, len(stage.labels) // 8)
        axis.setTicks([[(i, stage.labels[i][-10:]) for i in range(0, len(stage.labels), step)]])
        self.plot.enableAutoRange()
        self.readout.setVisible(True)
        self.readout.setText(
            f"t = {t:.1f} s · stage {stage.name} · {len(values)} values · "
            f"window {t - PREVIEW_WINDOW_S:.1f}–{t:.1f} s"
        )


class DetectorPanel(_SignalPanel):
    """Context-detector posterior over indoor / transition / outdoor (REQ-GUI-049)."""

    title = "Detector posterior P(indoor/transition/outdoor); a degenerate vote is one-hot"
    y_label = "Probability [-]"

    def candidates(self, scene: PlaybackScene) -> list[str]:
        signals = _signals(scene)
        return sorted(signals.detectors) if signals is not None else []

    def default_selection(self, names: list[str]) -> list[str]:
        return names[:1]

    def draw(self, scene: PlaybackScene) -> None:
        signals = _signals(scene)
        if signals is None:
            return
        for d_index, name in enumerate(self.selected):
            d = signals.detectors.get(name)
            if d is None:
                continue
            for j, state in enumerate(STATES):
                self.plot.plot(
                    d.time,
                    d.posterior[:, j],
                    pen=pg.mkPen(STATE_COLORS[state], width=1.4, style=DASHES[d_index % 3]),
                    connect="finite",
                    name=f"{name}: {state}"
                    + (" (vote)" if d.posterior_kind != "posterior" else ""),
                )
        self.plot.setYRange(0, 1.02)

    def readout_at(self, scene: PlaybackScene, t: float) -> str | None:
        signals = _signals(scene)
        if signals is None:
            return None
        parts = []
        for name in self.selected:
            d = signals.detectors.get(name)
            if d is None:
                continue
            k = _latest(d.time, t)
            if k < 0:
                parts.append(f"{name}: no decision yet")
                continue
            probs = ", ".join(f"{s} {p:.2f}" for s, p in zip(STATES, d.posterior[k], strict=True))
            parts.append(f"{name}: {d.label[k]} ({probs})")
        return " · ".join(parts) if parts else None


class ImmPanel(_SignalPanel):
    """IMM mode probabilities (REQ-GUI-051)."""

    title = "IMM mode probabilities (from the estimators' diagnostics)"
    y_label = "Mode probability [-]"

    def candidates(self, scene: PlaybackScene) -> list[str]:
        signals = _signals(scene)
        return sorted(signals.modes) if signals is not None else []

    def default_selection(self, names: list[str]) -> list[str]:
        return names[:1]

    def draw(self, scene: PlaybackScene) -> None:
        signals = _signals(scene)
        if signals is None:
            return
        for e_index, name in enumerate(self.selected):
            m = signals.modes.get(name)
            if m is None:
                continue
            for j, mode in enumerate(m.modes):
                self.plot.plot(
                    m.time,
                    m.probability[:, j],
                    pen=pg.mkPen(_color(j), width=1.4, style=DASHES[e_index % 3]),
                    name=f"{name}: {mode}",
                )
        self.plot.setYRange(0, 1.02)

    def readout_at(self, scene: PlaybackScene, t: float) -> str | None:
        signals = _signals(scene)
        if signals is None:
            return None
        parts = []
        for name in self.selected:
            m = signals.modes.get(name)
            if m is None:
                continue
            k = _latest(m.time, t)
            if k >= 0:
                probs = ", ".join(
                    f"{mode} {p:.2f}" for mode, p in zip(m.modes, m.probability[k], strict=True)
                )
                parts.append(f"{name}: {probs}")
        return " · ".join(parts) if parts else None


class GraphPanel(_SignalPanel):
    """Fixed-lag factor-graph window view (REQ-GUI-052)."""

    title = "Factor-graph window: nodes and factors by type (left), solver cost (right)"
    y_label = "Count in window"
    right_label = "Cost (whitened)"

    def candidates(self, scene: PlaybackScene) -> list[str]:
        signals = _signals(scene)
        return sorted(signals.graphs) if signals is not None else []

    def default_selection(self, names: list[str]) -> list[str]:
        return names[:1]

    def draw(self, scene: PlaybackScene) -> None:
        signals = _signals(scene)
        if signals is None:
            return
        for name in self.selected[:1]:
            g = signals.graphs.get(name)
            if g is None:
                continue
            self.plot.plot(g.time, g.nodes, pen=pg.mkPen("#000000", width=2), name="nodes")
            for j, (kind, counts) in enumerate(sorted(g.factors.items())):
                self.plot.plot(g.time, counts, pen=pg.mkPen(_color(j), width=1.2), name=kind)
            item = pg.PlotDataItem(
                g.time, g.cost, pen=pg.mkPen("#7f7f7f", width=1, style=Qt.PenStyle.DotLine)
            )
            self.right_view().addItem(item)
            self.legend_add(item, "cost")

    def readout_at(self, scene: PlaybackScene, t: float) -> str | None:
        signals = _signals(scene)
        if signals is None or not self.selected:
            return None
        g = signals.graphs.get(self.selected[0])
        if g is None:
            return None
        k = _latest(g.time, t)
        if k < 0:
            return "No graph output yet."
        factors = ", ".join(f"{kind} {int(v[k])}" for kind, v in sorted(g.factors.items()) if v[k])
        return (
            f"t = {g.time[k]:.2f} s: window {g.nodes[k]:.0f} nodes; factors {factors}; "
            f"{g.iterations[k]:.0f} iterations; cost {g.cost[k]:.3g}; "
            f"{residual_text(g.residual_cost, k)}; "
            f"{g.marginalised[k]:.0f} marginalised so far"
        )


def residual_text(residual_cost: dict[str, np.ndarray[Any, Any]], k: int) -> str:
    """Readout of the robust-weighted residual cost by factor type at output ``k``.

    The kinds add up to the window cost (``GraphSeries.residual_cost``, REQ-FIG-024); kinds
    absent from the window (0) are left out; NaN means the output predates the diagnostic.
    """
    values = {kind: float(v[k]) for kind, v in sorted(residual_cost.items()) if 0 <= k < v.size}
    if not values or not all(math.isfinite(v) for v in values.values()):
        return "residuals by factor type not logged in this output"
    shown = ", ".join(f"{kind} {v:.3g}" for kind, v in values.items() if v)
    return f"residual cost by type {shown or 'none'}"


class ComputePanel(_SignalPanel):
    """Compute time per estimator and model call (REQ-GUI-053)."""

    title = "Compute time per call: mean and p95 [ms] — " + TIMING_NOTE
    y_label = "Wall-clock per call [ms]"
    time_axis = False

    def candidates(self, scene: PlaybackScene) -> list[str]:
        signals = _signals(scene)
        return [f"{r.stage}: {r.name}" for r in signals.timing] if signals is not None else []

    def default_selection(self, names: list[str]) -> list[str]:
        return names

    def draw(self, scene: PlaybackScene) -> None:
        signals = _signals(scene)
        if signals is None:
            return
        rows = [r for r in signals.timing if f"{r.stage}: {r.name}" in self.selected]
        if not rows:
            return
        x = np.arange(len(rows), dtype=float)
        self.plot.addItem(
            pg.BarGraphItem(
                x=x - 0.2,
                height=[r.mean_ms for r in rows],
                width=0.4,
                brush=PALETTE[0],
                name="mean",
            )
        )
        self.plot.addItem(
            pg.BarGraphItem(
                x=x + 0.2, height=[r.p95_ms for r in rows], width=0.4, brush=PALETTE[1], name="p95"
            )
        )
        self.plot.getAxis("bottom").setTicks([[(i, rows[i].name[:16]) for i in range(len(rows))]])
        self.plot.setLabel("bottom", "Estimator / model (blue mean, orange p95)")

    def readout_at(self, scene: PlaybackScene, t: float) -> str | None:
        signals = _signals(scene)
        if signals is None or not signals.timing:
            return None
        slowest = max(signals.timing, key=lambda r: r.mean_ms)
        return (
            f"{len(signals.timing)} timed components; slowest mean {slowest.name} "
            f"{slowest.mean_ms:.2f} ms over {slowest.calls} calls ({slowest.stage})."
        )


BLOCK2_PANELS: tuple[tuple[str, type[PlotPanel]], ...] = (
    ("RSSI", RssiPanel),
    ("GNSS", GnssPanel),
    ("Magnetic", MagneticPanel),
    ("Steps & PDR", StepPanel),
    ("ML models", ModelPanel),
    ("Preprocessing", PreprocessingPanel),
    ("Detector", DetectorPanel),
    ("IMM modes", ImmPanel),
    ("Factor graph", GraphPanel),
    ("Compute time", ComputePanel),
)
"""Dock title and class of each block-2 panel, in specification order."""
