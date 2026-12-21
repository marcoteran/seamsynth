"""Figure registry and figure-set generation (``thesisim figures``; no Qt).

A figure module defines a builder ``(FigureContext) -> Sequence[RenderedFigure]`` and
registers it with the :func:`figure` decorator; the module is listed in
:data:`FIGURE_MODULES` so :func:`figure_specs` imports it lazily. :func:`generate_figures`
loads the sources once, builds one :class:`~thesisim.figures.style.StyleMap` for the whole
set, skips figures whose requirements are unmet (with the reason), renders the rest under
the preset's rcParams, saves each with :func:`~thesisim.figures.output.save_figure` and
writes ``figures_index.json``.

Oracle arms are excluded from every figure unless ``include_oracle`` (REQ-EST-056); the
style map still contains them, so including them never changes another series' style.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from thesisim.core.errors import ConfigError, OutputExistsError, ThesisimError
from thesisim.core.rng import RandomStreams
from thesisim.figures.output import (
    FigureFiles,
    FigureMeta,
    _write_atomic,
    check_output_dir,
    TableText,
    figure_files,
    save_figure,
    save_table,
    table_files,
)
from thesisim.figures.sources import EstimatorInfo, FigureSources, RunSource, load_sources
from thesisim.figures.style import StyleMap, check_preset, rc_preset

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from thesisim.figures.sources import SourceFile

AppliesTo = Literal["run", "batch", "both"]
INDEX_FILE = "figures_index.json"
INDEX_SCHEMA = 1
FIGURE_MODULES: tuple[str, ...] = (
    "thesisim.figures.results_cdf",
    "thesisim.figures.results_sensitivity",
    "thesisim.figures.results_statistics",
    "thesisim.figures.results_cost",
    "thesisim.figures.tables",
    "thesisim.figures.domain_radio",
    "thesisim.figures.domain_detection",
    "thesisim.figures.domain_filters",
    "thesisim.figures.results_maps",
    "thesisim.figures.results_time",
    "thesisim.figures.results_distributions",
)
"""Modules whose import registers the built-in figures (add new figure modules here)."""
DEFAULT_N_RESAMPLES = 2_000
"""Bootstrap resamples per interval in figures (``--n-resamples``; the aggregate uses 10 000)."""


class FigureNotApplicable(ThesisimError):
    """Raised by a builder when the data cannot support the figure (recorded as skipped)."""


@dataclass(frozen=True)
class FigureOptions:
    """User options shared by every figure of a set.

    Attributes:
        include_oracle: Draw ``[ORACLE]`` arms (default excluded, REQ-EST-056).
        estimators: Draw only these estimator names (``None``: all non-excluded).
        ci_level: Confidence level of every interval (0..1).
        n_resamples: Bootstrap resamples per interval.
        seed: Figure master seed for bootstrap streams; ``None`` uses the batch master seed
            (or the run seed of a single run).
    """

    include_oracle: bool = False
    estimators: tuple[str, ...] | None = None
    ci_level: float = 0.95
    n_resamples: int = DEFAULT_N_RESAMPLES
    seed: int | None = None


@dataclass(frozen=True)
class FigureContext:
    """What a builder receives.

    Attributes:
        sources: Verified inputs and capability flags.
        styles: The figure set's style map (all estimators, oracle arms included).
        preset: Active rcParams preset (``paper`` / ``screen``); rcParams are already set.
        options: User options.
    """

    sources: FigureSources
    styles: StyleMap
    preset: str
    options: FigureOptions

    @property
    def estimators(self) -> tuple[EstimatorInfo, ...]:
        """Estimators to draw: oracle arms only if selected, then the name filter."""
        chosen = [e for e in self.sources.estimators if self.options.include_oracle or not e.oracle]
        if self.options.estimators is not None:
            wanted = set(self.options.estimators)
            chosen = [e for e in chosen if e.name in wanted]
        return tuple(chosen)

    @property
    def oracle_available(self) -> bool:
        """The sources contain at least one oracle arm."""
        return any(e.oracle for e in self.sources.estimators)

    @property
    def master_seed(self) -> int:
        """Master seed of the figure bootstrap streams."""
        if self.options.seed is not None:
            return self.options.seed
        return self.sources.master_seed if self.sources.master_seed is not None else 0

    def stream_seed(self, *identity: object) -> int:
        """Seed ``RandomStreams(master).seed("figures/<digest>")`` for one interval identity.

        The digest is the first 32 hex characters of the SHA-256 of the identity's JSON, so
        a result does not depend on which other figures or series are drawn.
        """
        payload = json.dumps([str(i) for i in identity], sort_keys=True)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
        return RandomStreams(self.master_seed).seed(f"figures/{digest}")

    def meta(
        self,
        spec: FigureSpec,
        runs: Sequence[RunSource],
        *,
        estimators: Sequence[str],
        n_samples: int | None = None,
        ci_method: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> FigureMeta:
        """Standard :class:`FigureMeta` for a figure drawn from ``runs``."""
        info = {e.name: e for e in self.sources.estimators}
        return FigureMeta(
            number=spec.number,
            title=spec.title,
            preset=self.preset,
            n_runs=len(runs),
            seeds=tuple(sorted(r.seed for r in runs if r.seed is not None)),
            config_hash=self.sources.config_hash,
            n_samples=n_samples,
            ci_method=ci_method,
            estimators=tuple(estimators),
            oracle_series=tuple(n for n in estimators if n in info and info[n].oracle),
            dummy_series=tuple(n for n in estimators if n in info and info[n].dummy),
            design_points=tuple(sorted({r.design_point for r in runs})),
            extra=dict(extra or {}),
        )


@dataclass
class RenderedFigure:
    """One figure produced by a builder, ready for :func:`save_figure`."""

    figure_id: str
    figure: Figure
    sources: Sequence[SourceFile]
    meta: FigureMeta
    caption: str


Builder = Callable[["FigureContext", "FigureSpec"], Sequence[RenderedFigure]]
"""`builder(context, spec)`: render zero or more figures of `spec` from `context`."""


@dataclass(frozen=True)
class FigureSpec:
    """A registered figure.

    Attributes:
        id: Stable id and file-stem prefix, e.g. ``"fig02_ecdf"``.
        number: Number in the §6.12 minimum set (1..20).
        title: Short title (caption first sentence).
        applies_to: ``"run"``, ``"batch"`` or ``"both"``.
        builder: Builder function.
        requires: :data:`~thesisim.figures.sources.Capability` names the sources must meet.
        description: One line for ``thesisim figures --list``.
    """

    id: str
    number: int
    title: str
    applies_to: AppliesTo
    builder: Builder
    requires: frozenset[str] = field(default_factory=frozenset)
    description: str = ""


_REGISTRY: dict[str, FigureSpec] = {}


def _origin(builder: Builder) -> tuple[str, str]:
    return (getattr(builder, "__module__", ""), getattr(builder, "__qualname__", repr(builder)))


def register(spec: FigureSpec) -> FigureSpec:
    """Add ``spec`` to the registry (re-registering the same builder is a no-op).

    Raises:
        ConfigError: another figure already uses the id.
    """
    current = _REGISTRY.get(spec.id)
    if current is not None and _origin(current.builder) != _origin(spec.builder):
        raise ConfigError(f"Figure id {spec.id!r} is already registered")
    _REGISTRY[spec.id] = spec
    return spec


def figure(
    *,
    id: str,
    number: int,
    title: str,
    applies_to: AppliesTo = "both",
    requires: Iterable[str] = (),
    description: str = "",
) -> Callable[[Builder], Builder]:
    """Decorator registering a builder as a :class:`FigureSpec`."""

    def decorate(builder: Builder) -> Builder:
        register(
            FigureSpec(
                id=id,
                number=number,
                title=title,
                applies_to=applies_to,
                builder=builder,
                requires=frozenset(requires),
                description=description,
            )
        )
        return builder

    return decorate


def figure_specs() -> tuple[FigureSpec, ...]:
    """Every registered figure, sorted by number then id (imports :data:`FIGURE_MODULES`)."""
    for name in FIGURE_MODULES:
        importlib.import_module(name)
    return tuple(sorted(_REGISTRY.values(), key=lambda s: (s.number, s.id)))


def select_specs(only: Iterable[int | str] | None) -> tuple[FigureSpec, ...]:
    """Specs selected by number or id (``None``: all).

    Raises:
        ConfigError: a selector matches no figure.
    """
    specs = figure_specs()
    if only is None:
        return specs
    chosen: list[FigureSpec] = []
    for key in only:
        text = str(key).strip()
        matches = [s for s in specs if s.id == text or (text.isdigit() and s.number == int(text))]
        if not matches:
            raise ConfigError(
                f"No figure {text!r}; known: " + ", ".join(f"{s.number} ({s.id})" for s in specs)
            )
        chosen += [m for m in matches if m not in chosen]
    return tuple(sorted(chosen, key=lambda s: (s.number, s.id)))


def skip_reason(spec: FigureSpec, sources: FigureSources) -> str | None:
    """Why ``spec`` does not apply to ``sources`` (``None`` if it applies)."""
    if spec.applies_to == "run" and sources.is_batch:
        return "not applicable: single-run figure (pass one run directory, e.g. runs/<run_id>)"
    if spec.applies_to == "batch" and not sources.is_batch:
        return "not applicable: batch figure (pass a batch directory)"
    have = sources.capabilities()
    for requirement in sorted(spec.requires):
        if requirement not in have:
            return sources.missing_reason(requirement)
    return None


@dataclass(frozen=True)
class GeneratedFigure:
    """One saved figure of a set."""

    spec_id: str
    number: int
    title: str
    figure_id: str
    files: FigureFiles


@dataclass(frozen=True)
class SkippedFigure:
    """A figure that was not drawn, with its reason (``status``: skipped | failed)."""

    spec_id: str
    number: int
    title: str
    reason: str
    status: Literal["skipped", "failed"] = "skipped"


@dataclass(frozen=True)
class FigureSetReport:
    """Outcome of :func:`generate_figures`."""

    source: Path
    kind: str
    preset: str
    out_dir: Path
    index_path: Path
    generated: tuple[GeneratedFigure, ...]
    skipped: tuple[SkippedFigure, ...]

    @property
    def failed(self) -> tuple[SkippedFigure, ...]:
        """Figures whose builder raised an engineering error."""
        return tuple(s for s in self.skipped if s.status == "failed")


def default_out_dir(sources: FigureSources, preset: str) -> Path:
    """``<run_or_batch_dir>/figures/<preset>/``."""
    return sources.root / "figures" / preset


def _index_entries(
    report_generated: Sequence[GeneratedFigure], report_skipped: Sequence[SkippedFigure]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    generated = [
        dict(
            spec=g.spec_id,
            number=g.number,
            title=g.title,
            figure_id=g.figure_id,
            files=[p.name for p in g.files.paths()],
        )
        for g in report_generated
    ]
    skipped = [
        dict(spec=s.spec_id, number=s.number, title=s.title, status=s.status, reason=s.reason)
        for s in report_skipped
    ]
    return generated, skipped


def _write_index(
    path: Path,
    sources: FigureSources,
    preset: str,
    options: FigureOptions,
    specs: Sequence[FigureSpec],
    generated: Sequence[GeneratedFigure],
    skipped: Sequence[SkippedFigure],
) -> None:
    """Write ``figures_index.json``, keeping entries of figures not processed this call."""
    from thesisim import __version__
    from thesisim.figures.captions import SYNTHETIC_STATEMENT

    processed = {s.id for s in specs}
    old_generated: list[dict[str, Any]] = []
    old_skipped: list[dict[str, Any]] = []
    if path.is_file():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            old_generated = [e for e in old.get("generated", []) if e.get("spec") not in processed]
            old_skipped = [e for e in old.get("skipped", []) if e.get("spec") not in processed]
        except (OSError, ValueError, AttributeError):
            old_generated, old_skipped = [], []
    new_generated, new_skipped = _index_entries(generated, skipped)
    document = dict(
        schema_version=INDEX_SCHEMA,
        evidence_label="E0",
        synthetic=True,
        statement=SYNTHETIC_STATEMENT,
        source=sources.root.as_posix(),
        kind=sources.kind,
        n_runs=sources.n_runs,
        preset=preset,
        include_oracle=options.include_oracle,
        estimators_filter=list(options.estimators) if options.estimators is not None else None,
        ci_level=options.ci_level,
        n_resamples=options.n_resamples,
        thesisim_version=__version__,
        generated=sorted(
            old_generated + new_generated, key=lambda e: (e["number"], e["figure_id"])
        ),
        skipped=sorted(old_skipped + new_skipped, key=lambda e: (e["number"], e["spec"])),
    )
    text = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _write_atomic(path, text.encode("utf-8"))


def generate_figures(
    path: Path,
    *,
    preset: str = "paper",
    out_dir: Path | None = None,
    only: Iterable[int | str] | None = None,
    include_oracle: bool = False,
    force: bool = False,
    options: FigureOptions | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> FigureSetReport:
    """Render every applicable registered figure of a run or batch directory.

    Args:
        path: Single run directory or batch directory (:func:`load_sources`).
        preset: ``"paper"`` (IEEE, 600 dpi PNG) or ``"screen"``.
        out_dir: Output directory; default ``<path>/figures/<preset>/``. Never under
            ``04_codebase/results/`` or ``08_evidence/``.
        only: Figure numbers or ids to render (``None``: all).
        include_oracle: Draw oracle arms (overrides ``options.include_oracle``).
        force: Replace existing figure files.
        options: Further shared options (CI level, resamples, seed, estimator filter).
        progress: Optional callback ``(figure spec id, index, total)`` before each figure.

    Returns:
        Generated and skipped figures; ``figures_index.json`` is written in ``out_dir``.

    Raises:
        ConfigError: unreadable sources, unknown preset or figure, protected output.
        OutputExistsError: a figure file exists and ``force`` is false (nothing of that
            figure is written; figures saved before it in this call stay).
    """
    check_preset(preset)
    specs = select_specs(only)
    sources = load_sources(path)
    opts = options or FigureOptions()
    if include_oracle and not opts.include_oracle:
        opts = dataclasses.replace(opts, include_oracle=True)
    directory = check_output_dir(
        out_dir if out_dir is not None else default_out_dir(sources, preset)
    )
    styles = StyleMap.from_names(
        (e.name for e in sources.estimators),
        oracle=(e.name for e in sources.estimators if e.oracle),
        dummy=(e.name for e in sources.estimators if e.dummy),
    )
    context = FigureContext(sources=sources, styles=styles, preset=preset, options=opts)
    generated: list[GeneratedFigure] = []
    skipped: list[SkippedFigure] = []
    for i, spec in enumerate(specs):
        if progress is not None:
            progress(spec.id, i, len(specs))
        reason = skip_reason(spec, sources)
        if reason is not None:
            skipped.append(SkippedFigure(spec.id, spec.number, spec.title, reason))
            continue
        with rc_preset(preset):
            try:
                rendered = list(spec.builder(context, spec))
            except FigureNotApplicable as exc:
                skipped.append(SkippedFigure(spec.id, spec.number, spec.title, str(exc)))
                continue
            except OutputExistsError:
                raise
            except ThesisimError as exc:
                skipped.append(
                    SkippedFigure(
                        spec.id, spec.number, spec.title, f"failed: {exc}", status="failed"
                    )
                )
                continue
            if not rendered:
                skipped.append(
                    SkippedFigure(spec.id, spec.number, spec.title, "not applicable: no data")
                )
                continue
            if not force:
                for item in rendered:
                    planned = (
                        table_files(directory, item.figure_id)
                        if isinstance(getattr(item, "table", None), TableText)
                        else figure_files(directory, item.figure_id)
                    )
                    clash = [p.name for p in planned.paths() if p.exists()]
                    if clash:
                        raise OutputExistsError(
                            f"{directory}: {', '.join(clash)} exist; pass force (--force) to "
                            "replace them"
                        )
            for item in rendered:
                table = getattr(item, "table", None)
                if isinstance(table, TableText):
                    table_out = save_table(
                        item.figure,
                        directory,
                        item.figure_id,
                        table=table,
                        sources=item.sources,
                        meta=item.meta,
                        caption=item.caption,
                        force=force,
                        source_root=sources.root.as_posix(),
                    )
                    generated.append(
                        GeneratedFigure(spec.id, spec.number, spec.title, item.figure_id, table_out)
                    )
                    continue
                files = save_figure(
                    item.figure,
                    directory,
                    item.figure_id,
                    sources=item.sources,
                    meta=item.meta,
                    caption=item.caption,
                    force=force,
                    source_root=sources.root.as_posix(),
                )
                generated.append(
                    GeneratedFigure(spec.id, spec.number, spec.title, item.figure_id, files)
                )
    if progress is not None:
        progress("done", len(specs), len(specs))
    directory.mkdir(parents=True, exist_ok=True)
    index_path = directory / INDEX_FILE
    _write_index(index_path, sources, preset, opts, specs, generated, skipped)
    return FigureSetReport(
        source=sources.root,
        kind=sources.kind,
        preset=preset,
        out_dir=directory,
        index_path=index_path,
        generated=tuple(generated),
        skipped=tuple(skipped),
    )


def describe_figures(path: Path | None = None) -> list[dict[str, Any]]:
    """Rows for ``thesisim figures --list``: every figure and, with ``path``, its status."""
    sources = load_sources(path) if path is not None else None
    rows: list[dict[str, Any]] = []
    for spec in figure_specs():
        row: dict[str, Any] = dict(
            number=spec.number,
            id=spec.id,
            title=spec.title,
            applies_to=spec.applies_to,
            requires=sorted(spec.requires),
            description=spec.description,
        )
        if sources is not None:
            reason = skip_reason(spec, sources)
            row["status"] = "applicable" if reason is None else reason
        rows.append(row)
    return rows
