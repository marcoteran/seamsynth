"""Figure style system: colour-blind-safe series styles, segment bands and rcParams presets.

One :class:`StyleMap` is built per figure set from the canonical (sorted) list of every
estimator name in the sources, so an estimator keeps the same colour, marker and line
style in every figure of the set, whatever subset a figure draws (REQ-FIG-002..009).

- Up to 8 series: the Okabe–Ito palette (Wong, Nature Methods 8:441, 2011), ordered so the
  five colours with at least 3:1 WCAG contrast on white come first and yellow last.
- More than 8 series: Paul Tol's "muted" qualitative scheme (9 colours, SRON/EPS/TN/09-002
  issue 3.2), cycled; markers and line styles are a redundant encoding, so the
  ``(colour, marker, line style)`` triple is unique for the first 36 series.
- Colours below 3:1 contrast on white get a black marker edge.
- ``[ORACLE]`` series are dashed and keep the ``[ORACLE]`` tag in their label; dummy-model
  series get the ``X`` marker, a ``///`` hatch and a ``[DUMMY]`` label tag.

Palette values were taken from the ``scientific-visualization`` skill's palette asset
(sources checked there 2026-10-01). A palette never makes a figure accessible by itself.
No Qt import here (import-linter contract); segment colours repeat the GUI timeline values
of ``thesisim.gui.theme.SEGMENT_COLORS`` and a test keeps them equal.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import matplotlib as mpl
from cycler import cycler

from thesisim.core.errors import ConfigError

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# --------------------------------------------------------------------------- palettes
OKABE_ITO: Mapping[str, str] = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "bluish_green": "#009E73",
    "reddish_purple": "#CC79A7",
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "yellow": "#F0E442",
}
"""Okabe–Ito colours (Wong 2011) in thesisim series order (on-white subset first)."""

OKABE_ITO_ORDER: tuple[str, ...] = tuple(OKABE_ITO.values())
TOL_MUTED: tuple[str, ...] = (
    "#CC6677",
    "#332288",
    "#DDCC77",
    "#117733",
    "#88CCEE",
    "#882255",
    "#44AA99",
    "#999933",
    "#AA4499",
)
"""Paul Tol "muted" qualitative scheme, recommended order (issue 3.2, 2021)."""

TOL_BAD = "#DDDDDD"
"""Paul Tol's colour for missing/bad data."""
TRUTH_COLOR = "#000000"
"""Ground truth colour (GUI convention ``"Ground truth": "#000000"``)."""
TRUTH_KWARGS: Mapping[str, Any] = {
    "color": TRUTH_COLOR,
    "linestyle": "-",
    "linewidth": 2.2,
    "alpha": 0.35,
    "marker": "",
    "label": "ground truth",
    "zorder": 1,
}
"""``Axes.plot`` style of ground truth: a thick, translucent, marker-free underlay, distinct
from the (thin, marked) black estimator series of an 8-series Okabe–Ito set."""
OKABE_ITO_MAX = 8
"""Largest number of series drawn with Okabe–Ito; more switch to :data:`TOL_MUTED`."""

MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "*", "h", "<", ">", "p", "d")
"""Series markers (``X`` is reserved for dummy-model series)."""
LINESTYLES: tuple[Any, ...] = ("-", "-.", ":", (0, (3, 1, 1, 1, 1, 1)))
"""Non-oracle line styles; plain dashes are reserved for ``[ORACLE]`` series."""
ORACLE_LINESTYLE = "--"
DUMMY_MARKER = "X"
DUMMY_HATCH = "///"
ORACLE_TAG = "[ORACLE]"
DUMMY_TAG = "[DUMMY]"

# --------------------------------------------------------------------------- segments
SEGMENT_ORDER: tuple[str, ...] = ("indoor_A", "transition_A", "outdoor", "transition_B", "indoor_B")
"""Nominal order of the default route's truth segments (fallback when no times are known)."""
SEGMENT_COLORS: Mapping[str, str] = {
    "indoor_A": "#cfe3f3",
    "indoor_B": "#d9ecd2",
    "outdoor": "#f6e3c4",
    "transition": "#ead4ea",
}
"""Band colours per truth segment, equal to the GUI timeline (``gui.theme.SEGMENT_COLORS``).
Every ``transition*`` label uses the ``transition`` colour."""
SEGMENT_FALLBACK = TOL_BAD


def segment_color(label: str) -> str:
    """Band colour of a truth segment label (``indoor_A``, ``transition_B``, ``outdoor``...)."""
    if label in SEGMENT_COLORS:
        return SEGMENT_COLORS[label]
    if label.startswith("transition"):
        return SEGMENT_COLORS["transition"]
    return SEGMENT_FALLBACK


def segment_label(label: str) -> str:
    """Display text of a segment label (``indoor_A`` -> ``indoor A``)."""
    return label.replace("_", " ")


def ordered_segments(labels: Iterable[str]) -> tuple[str, ...]:
    """Unique segment labels in order of first appearance (pass them in time order)."""
    return tuple(dict.fromkeys(labels))


@dataclass(frozen=True)
class SegmentInterval:
    """One contiguous truth segment on a time axis.

    Attributes:
        start_s: First time of the segment [s, elapsed].
        end_s: Last time of the segment [s, elapsed]; ``end_s >= start_s``.
        label: Truth segment label.
    """

    start_s: float
    end_s: float
    label: str


def segment_intervals(times_s: Sequence[float], labels: Sequence[str]) -> list[SegmentInterval]:
    """Contiguous segment runs of a labelled, time-sorted series.

    Each interval ends where the next one starts (the last ends at the last time), so the
    bands tile the axis without gaps.

    Args:
        times_s: Strictly increasing times [s].
        labels: Segment label per time; same length.

    Raises:
        ConfigError: on mismatched lengths.
    """
    if len(times_s) != len(labels):
        raise ConfigError("segment_intervals needs one label per time")
    out: list[SegmentInterval] = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            end = float(times_s[i]) if i < len(labels) else float(times_s[i - 1])
            out.append(SegmentInterval(float(times_s[start]), end, labels[start]))
            start = i
    return out


def add_segment_bands(
    ax: Axes,
    intervals: Sequence[SegmentInterval],
    *,
    annotate: bool = True,
    alpha: float = 1.0,
) -> None:
    """Shade truth-segment bands behind the data of a time axis (x in s).

    Colour is redundant with an optional text label at the top of each band (``annotate``),
    so the bands remain readable without colour.

    Args:
        ax: Axes whose x axis is elapsed time [s].
        intervals: Bands, e.g. from :func:`segment_intervals`.
        annotate: Write the segment name at the top of each band.
        alpha: Band opacity (the colours are already pale).
    """
    transform = ax.get_xaxis_transform()
    for band in intervals:
        ax.axvspan(
            band.start_s,
            band.end_s,
            facecolor=segment_color(band.label),
            edgecolor="none",
            alpha=alpha,
            zorder=0,
        )
        if annotate and band.end_s > band.start_s:
            ax.text(
                (band.start_s + band.end_s) / 2.0,
                0.99,
                segment_label(band.label),
                transform=transform,
                ha="center",
                va="top",
                fontsize="small",
                color="#444444",
                clip_on=True,
                zorder=1,
            )


# --------------------------------------------------------------------------- contrast
def _channel(value: float) -> float:
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def relative_luminance(color: str) -> float:
    """WCAG 2.x relative luminance of an sRGB hex colour (0 black .. 1 white)."""
    text = color.lstrip("#")
    if len(text) != 6:
        raise ConfigError(f"Expected #RRGGBB, got {color!r}")
    r, g, b = (_channel(int(text[i : i + 2], 16) / 255.0) for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(foreground: str, background: str = "#FFFFFF") -> float:
    """WCAG 2.x contrast ratio ``(L1 + 0.05) / (L2 + 0.05)`` of two hex colours (1..21)."""
    a, b = relative_luminance(foreground), relative_luminance(background)
    high, low = max(a, b), min(a, b)
    return (high + 0.05) / (low + 0.05)


# --------------------------------------------------------------------------- series styles
def is_oracle_name(name: str) -> bool:
    """Whether an estimator name carries the ``[ORACLE]`` tag."""
    return ORACLE_TAG in name


@dataclass(frozen=True)
class SeriesStyle:
    """Visual encoding of one estimator series (shared by every figure of a set).

    Attributes:
        name: Estimator name as stored in the evaluation bundles.
        label: Legend text (``[ORACLE]`` kept, ``[DUMMY]`` appended for dummy series).
        color: Line/face colour (hex sRGB).
        edgecolor: Marker/patch edge colour (black for colours below 3:1 on white).
        marker: Matplotlib marker.
        linestyle: Matplotlib line style (dashed only for oracle series).
        hatch: Patch hatch for bars/boxes (``///`` for dummy series, else ``""``).
        linewidth: Line width [pt].
        oracle: Oracle upper-bound arm (REQ-EST-056).
        dummy: Dummy-model series (fixes generated from truth through the labelled channel).
    """

    name: str
    label: str
    color: str
    edgecolor: str
    marker: str
    linestyle: Any
    hatch: str
    linewidth: float
    oracle: bool
    dummy: bool

    def line_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``Axes.plot`` (colour, style, marker, label)."""
        return dict(
            color=self.color,
            linestyle=self.linestyle,
            linewidth=self.linewidth,
            marker=self.marker,
            markeredgecolor=self.edgecolor,
            markerfacecolor=self.color,
            label=self.label,
        )

    def patch_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for bars, boxes and violins (face, edge, hatch, label)."""
        return dict(
            facecolor=self.color,
            edgecolor=self.edgecolor if self.edgecolor != self.color else "#000000",
            hatch=self.hatch or None,
            label=self.label,
        )

    def band_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for a shaded CI band (``Axes.fill_between``) of this series."""
        return dict(color=self.color, alpha=0.18, linewidth=0.0)


def palette_for(n_series: int) -> tuple[str, tuple[str, ...]]:
    """``(palette name, colours)`` for ``n_series`` categories (Okabe–Ito up to 8)."""
    if n_series <= OKABE_ITO_MAX:
        return "okabe_ito", OKABE_ITO_ORDER
    return "tol_muted", TOL_MUTED


def series_style(
    name: str,
    *,
    index: int,
    n_series: int,
    oracle: bool = False,
    dummy: bool = False,
    label: str | None = None,
) -> SeriesStyle:
    """Style of the series at canonical position ``index`` among ``n_series`` series.

    Prefer :meth:`StyleMap.style`, which fixes ``index`` and ``n_series`` for a figure set.

    Args:
        name: Estimator name.
        index: Position in the canonical (sorted) name list, ``0 <= index < n_series``.
        n_series: Number of series in the figure set (selects the palette).
        oracle: Oracle arm: dashed line; ``[ORACLE]`` is added to the label if absent.
        dummy: Dummy-model series: ``X`` marker, ``///`` hatch and a ``[DUMMY]`` tag.
        label: Legend text before tags (default: ``name``).

    Raises:
        ConfigError: if ``index`` is outside ``[0, n_series)``.
    """
    if not 0 <= index < n_series:
        raise ConfigError(f"Series index {index} outside 0..{n_series - 1}")
    _, colours = palette_for(n_series)
    color = colours[index % len(colours)]
    text = label if label is not None else name
    if oracle and ORACLE_TAG not in text:
        text = f"{text} {ORACLE_TAG}"
    if dummy and DUMMY_TAG not in text:
        text = f"{text} {DUMMY_TAG}"
    return SeriesStyle(
        name=name,
        label=text,
        color=color,
        edgecolor="#000000" if contrast_ratio(color) < 3.0 else color,
        marker=DUMMY_MARKER if dummy else MARKERS[index % len(MARKERS)],
        linestyle=ORACLE_LINESTYLE if oracle else LINESTYLES[(index // len(colours)) % 4],
        hatch=DUMMY_HATCH if dummy else "",
        linewidth=1.0,
        oracle=oracle,
        dummy=dummy,
    )


@dataclass(frozen=True)
class StyleMap:
    """Deterministic name -> :class:`SeriesStyle` mapping of one figure set.

    Attributes:
        names: Canonical (sorted, unique) estimator names.
        palette: ``"okabe_ito"`` or ``"tol_muted"``.
        styles: Style per name.
    """

    names: tuple[str, ...]
    palette: str
    styles: Mapping[str, SeriesStyle]

    @classmethod
    def from_names(
        cls,
        names: Iterable[str],
        *,
        oracle: Iterable[str] = (),
        dummy: Iterable[str] = (),
        labels: Mapping[str, str] | None = None,
    ) -> StyleMap:
        """Build the mapping from every estimator name of the sources (order-independent).

        Pass *all* names (oracle arms included) even when a figure omits some, so that
        toggling ``include_oracle`` never changes another series' style.

        Args:
            names: Estimator names (duplicates allowed; sorted here).
            oracle: Names of oracle arms (names tagged ``[ORACLE]`` are oracle anyway).
            dummy: Names of dummy-model series.
            labels: Optional legend text per name (default: the name).
        """
        canonical = tuple(sorted(set(names)))
        oracle_set, dummy_set = set(oracle), set(dummy)
        palette, _ = palette_for(len(canonical))
        styles = {
            name: series_style(
                name,
                index=i,
                n_series=len(canonical),
                oracle=name in oracle_set or is_oracle_name(name),
                dummy=name in dummy_set,
                label=(labels or {}).get(name),
            )
            for i, name in enumerate(canonical)
        }
        return cls(canonical, palette, styles)

    def style(self, name: str) -> SeriesStyle:
        """Style of ``name``.

        Raises:
            ConfigError: ``name`` was not part of the figure set.
        """
        try:
            return self.styles[name]
        except KeyError as exc:
            raise ConfigError(f"Estimator {name!r} is not in this figure set's style map") from exc

    __getitem__ = style


# --------------------------------------------------------------------------- rcParams
Preset = Literal["paper", "screen"]
IEEE_SINGLE_IN = 3.5
"""IEEE single-column figure width [in]."""
IEEE_DOUBLE_IN = 7.16
"""IEEE double-column figure width [in]."""
SVG_HASHSALT = "thesisim-figures"
"""Fixed ``svg.hashsalt``: SVG element ids are identical across renders."""

_COMMON: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],  # bundled with matplotlib: identical glyphs everywhere
    "mathtext.fontset": "dejavusans",
    "text.usetex": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": SVG_HASHSALT,
    "svg.image_inline": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.edgecolor": "white",
    "savefig.transparent": False,
    "savefig.bbox": None,
    "figure.constrained_layout.use": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#B0B0B0",
    "grid.linewidth": 0.4,
    "grid.alpha": 0.5,
    "legend.frameon": False,
    "axes.prop_cycle": cycler(color=list(OKABE_ITO_ORDER)),
    "image.cmap": "viridis",
}
PRESETS: Mapping[str, Mapping[str, Any]] = {
    "paper": {
        **_COMMON,
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "figure.titlesize": 9.0,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "figure.dpi": 100.0,
        "savefig.dpi": 600.0,
    },
    "screen": {
        **_COMMON,
        "font.size": 10.0,
        "axes.labelsize": 10.0,
        "axes.titlesize": 11.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 9.0,
        "figure.titlesize": 11.0,
        "lines.linewidth": 1.4,
        "lines.markersize": 5.0,
        "axes.linewidth": 0.8,
        "figure.dpi": 100.0,
        "savefig.dpi": 200.0,
    },
}
"""rcParams per preset. ``paper``: IEEE sizes, 8–9 pt text, TrueType (42) PDF/PS fonts,
editable SVG text (``svg.fonttype none``: the viewer needs DejaVu Sans or substitutes it).
``screen``: larger text for the GUI and slides (not a publication preset)."""
PNG_DPI: Mapping[str, int] = {"paper": 600, "screen": 200}
"""Raster resolution of the PNG export per preset [dots per inch]."""


def check_preset(preset: str) -> Preset:
    """Return ``preset`` if known.

    Raises:
        ConfigError: unknown preset name.
    """
    if preset not in PRESETS:
        raise ConfigError(f"Unknown figure preset {preset!r}; choose from {sorted(PRESETS)}")
    return preset  # type: ignore[return-value]


@contextmanager
def rc_preset(preset: str) -> Iterator[Mapping[str, Any]]:
    """Apply a preset's rcParams for the duration of the block (create *and* save inside).

    Yields:
        The applied rcParams.

    Raises:
        ConfigError: unknown preset name.
    """
    params = PRESETS[check_preset(preset)]
    with mpl.rc_context(cast("Any", dict(params))):
        yield params


@dataclass(frozen=True)
class LegendShape:
    """Planned layout of a figure-level legend below the axes.

    Attributes:
        labels: Legend texts, wrapped at ``max_chars`` (line breaks inserted).
        ncols: Legend columns that fit the figure width.
        height_in: Approximate height the legend needs [in] (add it to the figure height).
    """

    labels: tuple[str, ...]
    ncols: int
    height_in: float


def legend_shape(
    labels: Sequence[str],
    width_in: float,
    *,
    max_chars: int = 32,
    font_pt: float = 8.0,
) -> LegendShape:
    """Wrap long labels and choose legend columns for a figure ``width_in`` wide.

    Uses a conservative glyph width of 0.6 em (DejaVu Sans) plus the handle; the legend
    text itself is not shortened, only wrapped.
    """
    import textwrap

    wrapped = tuple(
        textwrap.fill(label, max_chars, break_on_hyphens=False, break_long_words=False)
        for label in labels
    )
    longest = max((len(line) for text in wrapped for line in text.split("\n")), default=1)
    char_in = 0.6 * font_pt / 72.0
    ncols = max(1, min(len(wrapped) or 1, int(width_in // (char_in * longest + 0.55))))
    rows = [wrapped[i : i + ncols] for i in range(0, len(wrapped), ncols)]
    lines = sum(max(t.count("\n") + 1 for t in row) for row in rows)
    return LegendShape(wrapped, ncols, lines * font_pt * 1.45 / 72.0 + 0.1)


def figure_size(
    width: Literal["single", "double"] = "single",
    aspect: float = 0.75,
    *,
    height_in: float | None = None,
) -> tuple[float, float]:
    """Figure size ``(width, height)`` in inches for an IEEE column width.

    Args:
        width: ``"single"`` (3.5 in) or ``"double"`` (7.16 in).
        aspect: Height / width when ``height_in`` is not given.
        height_in: Explicit height [in].

    Raises:
        ConfigError: on an unknown width or a non-positive size.
    """
    widths = {"single": IEEE_SINGLE_IN, "double": IEEE_DOUBLE_IN}
    if width not in widths:
        raise ConfigError(f"Figure width must be 'single' or 'double', got {width!r}")
    w = widths[width]
    h = height_in if height_in is not None else w * aspect
    if not (math.isfinite(h) and h > 0):
        raise ConfigError("Figure height must be a positive number of inches")
    return (w, h)
