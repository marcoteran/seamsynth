"""Deterministic figure export with a provenance sidecar and a caption draft (no Qt).

:func:`save_figure` writes, for one figure id, into one output directory::

    <id>.pdf   vector, TrueType (Type 42) fonts, no creation date
    <id>.svg   vector, editable text (svg.fonttype none), fixed svg.hashsalt, no date
    <id>.png   raster at the preset's resolution (600 dpi for ``paper``), no Software chunk
    <id>.json  provenance sidecar (sources + SHA-256, config hash, seeds, n runs, versions,
               git commit or null, preset, CI method, oracle/dummy series, output hashes)
    <id>.txt   caption draft (ends with the synthetic-data statement)

Same figure + same inputs -> identical bytes for all five files (no timestamps anywhere;
tested by rendering twice). Existing files are never replaced unless ``force``
(:class:`~thesisim.core.errors.OutputExistsError`). Outputs under ``04_codebase/results/``
(frozen experiment results) or ``08_evidence/`` are refused.
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from thesisim.core.errors import ConfigError, OutputExistsError
from thesisim.figures.captions import SYNTHETIC_STATEMENT, check_neutral_wording
from thesisim.figures.style import PNG_DPI, check_preset

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from thesisim.figures.sources import SourceFile

FORMATS: tuple[str, ...] = ("pdf", "svg", "png")
SIDECAR_SCHEMA = 1
_FIGURE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}")
PROTECTED = (("04_codebase", "results"), ("08_evidence",))
"""Path component sequences under which figures are never written."""


@dataclass(frozen=True)
class FigureMeta:
    """Provenance facts of one rendered figure (everything except the source files).

    Attributes:
        number: Figure number in the §6.12 set (``None`` for ad-hoc figures).
        title: Short title.
        preset: rcParams preset used (``paper`` / ``screen``).
        n_runs: Runs that contributed data.
        seeds: Run seeds of those runs (sorted).
        config_hash: Sweep content hash (batch) or simulation config hash (run).
        n_samples: Data points drawn (e.g. scored outputs), if meaningful.
        ci_method: Interval method shown, ``None`` if no interval is drawn.
        estimators: Series drawn, in legend order.
        oracle_series: Oracle series drawn (empty unless oracle arms were selected).
        dummy_series: Dummy-model series drawn.
        design_points: Design points the figure covers.
        extra: Further JSON-serialisable facts (grid sizes, axis scale, bootstrap seed...).
    """

    number: int | None
    title: str
    preset: str
    n_runs: int
    seeds: tuple[int, ...] = ()
    config_hash: str | None = None
    n_samples: int | None = None
    ci_method: str | None = None
    estimators: tuple[str, ...] = ()
    oracle_series: tuple[str, ...] = ()
    dummy_series: tuple[str, ...] = ()
    design_points: tuple[int, ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FigureFiles:
    """The five files of one saved figure."""

    pdf: Path
    svg: Path
    png: Path
    sidecar: Path
    caption: Path

    def paths(self) -> tuple[Path, ...]:
        """All five paths (pdf, svg, png, json, txt)."""
        return (self.pdf, self.svg, self.png, self.sidecar, self.caption)


def figure_files(out_dir: Path, figure_id: str) -> FigureFiles:
    """Paths :func:`save_figure` would write for ``figure_id`` in ``out_dir``."""
    base = Path(out_dir)
    return FigureFiles(
        pdf=base / f"{figure_id}.pdf",
        svg=base / f"{figure_id}.svg",
        png=base / f"{figure_id}.png",
        sidecar=base / f"{figure_id}.json",
        caption=base / f"{figure_id}.txt",
    )


def protected_reason(path: Path) -> str | None:
    """Why ``path`` may not receive figures (``None`` if allowed)."""
    parts = Path(path).resolve().parts
    for guarded in PROTECTED:
        n = len(guarded)
        for i in range(len(parts) - n + 1):
            if tuple(parts[i : i + n]) == guarded:
                return (
                    f"{path}: figures are never written under {'/'.join(guarded)}/ "
                    "(frozen results / canonical evidence); choose another output directory"
                )
    return None


def check_output_dir(path: Path) -> Path:
    """Resolve ``path`` and refuse protected locations.

    Raises:
        ConfigError: the path lies under ``04_codebase/results/`` or ``08_evidence/``.
    """
    reason = protected_reason(path)
    if reason is not None:
        raise ConfigError(reason)
    return Path(path).resolve()


@functools.lru_cache(maxsize=1)
def git_commit() -> str | None:
    """Commit of the code that renders figures (read-only ``git rev-parse HEAD``), or ``None``.

    Runs in the ``thesisim`` package directory; any failure (no git, no repository, a
    staging copy) gives ``None``.
    """
    import thesisim

    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(thesisim.__file__).resolve().parent,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = out.stdout.strip()
    return text if out.returncode == 0 and re.fullmatch(r"[0-9a-f]{40,64}", text) else None


def _versions() -> dict[str, str]:
    import matplotlib
    import numpy

    from thesisim import __version__

    return dict(thesisim=__version__, matplotlib=matplotlib.__version__, numpy=numpy.__version__)


def _render(fig: Figure, fmt: str, title: str, preset: str) -> bytes:
    from thesisim import __version__

    creator = f"thesisim {__version__}"
    metadata: dict[str, Any]
    if fmt == "pdf":
        metadata = {
            "Title": title,
            "Subject": SYNTHETIC_STATEMENT,
            "Keywords": "thesisim; synthetic; E0",
            "Creator": creator,
            "CreationDate": None,
        }
    elif fmt == "svg":
        metadata = {
            "Title": title,
            "Description": SYNTHETIC_STATEMENT,
            "Creator": creator,
            "Date": None,
        }
    else:
        metadata = {"Title": title, "Description": SYNTHETIC_STATEMENT, "Software": None}
    buffer = io.BytesIO()
    fig.savefig(
        buffer,
        format=fmt,
        dpi=PNG_DPI[preset] if fmt == "png" else "figure",
        metadata=metadata,
    )
    return buffer.getvalue()


def _write_atomic(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def sidecar_document(
    figure_id: str,
    *,
    sources: Sequence[SourceFile],
    meta: FigureMeta,
    outputs: Mapping[str, bytes],
    source_root: str | None = None,
) -> dict[str, Any]:
    """The provenance sidecar of a figure as a JSON-ready dict (see module docstring)."""
    versions = _versions()
    unique = {s.relative: s for s in sources}
    return dict(
        schema_version=SIDECAR_SCHEMA,
        figure_id=figure_id,
        number=meta.number,
        title=meta.title,
        preset=meta.preset,
        evidence_label="E0",
        synthetic=True,
        statement=SYNTHETIC_STATEMENT,
        source_root=source_root,
        sources=[unique[k].as_json() for k in sorted(unique)],
        config_hash=meta.config_hash,
        seeds=sorted(meta.seeds),
        n_runs=meta.n_runs,
        n_samples=meta.n_samples,
        ci_method=meta.ci_method,
        estimators=list(meta.estimators),
        oracle_series=list(meta.oracle_series),
        oracle_present=bool(meta.oracle_series),
        dummy_series=list(meta.dummy_series),
        dummy_present=bool(meta.dummy_series),
        design_points=list(meta.design_points),
        extra=dict(meta.extra),
        thesisim_version=versions["thesisim"],
        matplotlib_version=versions["matplotlib"],
        numpy_version=versions["numpy"],
        git_commit=git_commit(),
        outputs={
            f"{figure_id}.{fmt}": hashlib.sha256(data).hexdigest()
            for fmt, data in sorted(outputs.items())
        },
        caption_file=f"{figure_id}.txt",
    )


def save_figure(
    fig: Figure,
    out_dir: Path,
    figure_id: str,
    *,
    sources: Sequence[SourceFile],
    meta: FigureMeta,
    caption: str,
    force: bool = False,
    source_root: str | None = None,
) -> FigureFiles:
    """Write ``<id>.pdf/.svg/.png/.json/.txt`` for one figure, byte-deterministically.

    Call it inside the :func:`~thesisim.figures.style.rc_preset` block that created the
    figure (fonts and SVG salt are rcParams read at save time).

    Args:
        fig: The matplotlib figure (``matplotlib.figure.Figure``; pyplot is not needed).
        out_dir: Output directory (created; protected locations refused).
        figure_id: File stem, e.g. ``"fig02_ecdf"`` (letters, digits, ``_``, ``-``).
        sources: Verified input files (from :class:`~thesisim.figures.sources.FigureSources`).
        meta: Provenance facts.
        caption: Caption draft (must end with the synthetic statement and be neutral).
        force: Replace existing files of this figure id.
        source_root: Absolute root the source paths are relative to (recorded).

    Returns:
        The written paths.

    Raises:
        ConfigError: invalid id, unknown preset, protected directory, or a caption that
            lacks the synthetic statement or uses ranking/superiority wording.
        OutputExistsError: one of the files exists and ``force`` is false.
    """
    if not _FIGURE_ID.fullmatch(figure_id):
        raise ConfigError(f"Invalid figure id {figure_id!r} (letters, digits, '_' and '-')")
    preset = check_preset(meta.preset)
    if SYNTHETIC_STATEMENT not in caption:
        raise ConfigError("A caption must contain the synthetic-data statement")
    check_neutral_wording(caption)
    directory = check_output_dir(out_dir)
    files = figure_files(directory, figure_id)
    existing = [p.name for p in files.paths() if p.exists()]
    if existing and not force:
        raise OutputExistsError(
            f"{directory}: {', '.join(existing)} exist; pass force (--force) to replace them"
        )
    outputs = {fmt: _render(fig, fmt, meta.title, preset) for fmt in FORMATS}
    sidecar = sidecar_document(
        figure_id, sources=sources, meta=meta, outputs=outputs, source_root=source_root
    )
    directory.mkdir(parents=True, exist_ok=True)
    for fmt, data in outputs.items():
        _write_atomic(getattr(files, fmt), data)
    text = json.dumps(sidecar, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _write_atomic(files.sidecar, text.encode("utf-8"))
    body = caption if caption.endswith("\n") else caption + "\n"
    _write_atomic(files.caption, body.encode("utf-8"))
    return files


# --------------------------------------------------------------------------- tables (M11 #19)
TABLE_FORMATS: tuple[str, ...] = ("tex", "csv")
"""Text formats of a table artefact, written next to the preview's ``.pdf/.svg/.png``."""


@dataclass(frozen=True)
class TableText:
    """The text forms of one table.

    Attributes:
        latex: Complete LaTeX source (a float using only ``booktabs`` beyond LaTeX).
        csv: CSV text (header line first, ``\\n`` line ends).
    """

    latex: str
    csv: str


@dataclass(frozen=True)
class TableFiles(FigureFiles):
    """The seven files of one saved table: the figure files plus ``.tex`` and ``.csv``."""

    tex: Path
    csv: Path

    def paths(self) -> tuple[Path, ...]:
        """All seven paths (pdf, svg, png, json, txt, tex, csv)."""
        return (*super().paths(), self.tex, self.csv)


def table_files(out_dir: Path, table_id: str) -> TableFiles:
    """Paths :func:`save_table` would write for ``table_id`` in ``out_dir``."""
    base = figure_files(out_dir, table_id)
    return TableFiles(
        pdf=base.pdf,
        svg=base.svg,
        png=base.png,
        sidecar=base.sidecar,
        caption=base.caption,
        tex=Path(out_dir) / f"{table_id}.tex",
        csv=Path(out_dir) / f"{table_id}.csv",
    )


def save_table(
    fig: Figure,
    out_dir: Path,
    table_id: str,
    *,
    table: TableText,
    sources: Sequence[SourceFile],
    meta: FigureMeta,
    caption: str,
    force: bool = False,
    source_root: str | None = None,
) -> TableFiles:
    """Write a table: ``<id>.tex/.csv``, a rendered preview ``.pdf/.svg/.png``, sidecar, caption.

    Same rules as :func:`save_figure` (byte-deterministic, protected directories refused,
    nothing replaced unless ``force``, caption neutral and ending with the synthetic
    statement); additionally the LaTeX must contain the synthetic statement. The sidecar
    records the SHA-256 of all five outputs (``pdf``, ``svg``, ``png``, ``tex``, ``csv``)
    and ``"artefact": "table"``.

    Args:
        fig: Rendered preview of the table.
        out_dir: Output directory.
        table_id: File stem, e.g. ``"tab19_summary_dp000"``.
        table: LaTeX and CSV text.
        sources: Verified input files.
        meta: Provenance facts.
        caption: Caption draft.
        force: Replace existing files of this id.
        source_root: Absolute root the source paths are relative to (recorded).

    Raises:
        ConfigError: as :func:`save_figure`, or a LaTeX text without the statement.
        OutputExistsError: one of the seven files exists and ``force`` is false.
    """
    if not _FIGURE_ID.fullmatch(table_id):
        raise ConfigError(f"Invalid table id {table_id!r} (letters, digits, '_' and '-')")
    preset = check_preset(meta.preset)
    if SYNTHETIC_STATEMENT not in caption:
        raise ConfigError("A caption must contain the synthetic-data statement")
    if SYNTHETIC_STATEMENT not in table.latex:
        raise ConfigError("A LaTeX table must contain the synthetic-data statement")
    check_neutral_wording(caption)
    directory = check_output_dir(out_dir)
    files = table_files(directory, table_id)
    existing = [p.name for p in files.paths() if p.exists()]
    if existing and not force:
        raise OutputExistsError(
            f"{directory}: {', '.join(existing)} exist; pass force (--force) to replace them"
        )
    outputs = {fmt: _render(fig, fmt, meta.title, preset) for fmt in FORMATS}
    outputs["tex"] = table.latex.encode("utf-8")
    outputs["csv"] = table.csv.encode("utf-8")
    sidecar = sidecar_document(
        table_id, sources=sources, meta=meta, outputs=outputs, source_root=source_root
    )
    sidecar["artefact"] = "table"
    directory.mkdir(parents=True, exist_ok=True)
    for fmt, data in outputs.items():
        _write_atomic(getattr(files, fmt), data)
    text = json.dumps(sidecar, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _write_atomic(files.sidecar, text.encode("utf-8"))
    body = caption if caption.endswith("\n") else caption + "\n"
    _write_atomic(files.caption, body.encode("utf-8"))
    return files
