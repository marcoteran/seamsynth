"""Publication figure suite (M11, spec §6.12, REQ-FIG); headless, no Qt; output is E0.

``thesisim figures <run_or_batch_dir> --preset paper`` renders every applicable figure as
PDF + SVG + 600 dpi PNG with a JSON provenance sidecar and a caption draft. Everything is
synthetic engineering output: no figure or caption ranks an estimator or calls one
accurate, superior, novel or validated.

Shared API for figure modules (stable; keep new figures on it)
---------------------------------------------------------------

``thesisim.figures.sources``
    ``load_sources(path) -> FigureSources`` for a single run directory (``run_single``
    root or a batch ``runs/<run_id>/``) or a batch directory (``batch_index.json``).
    ``FigureSources``: ``root``, ``kind`` (``"run"``/``"batch"``), ``runs:
    tuple[RunSource]``, ``design_points: tuple[DesignPoint]``, ``estimators:
    tuple[EstimatorInfo]`` (sorted; ``oracle``/``dummy``/``probe`` flags), ``aggregate_dir``,
    ``batch_index``, ``master_seed``, ``config_hash``, ``log_level``; flags ``is_batch``,
    ``n_runs``, ``has_truth``, ``has_full_logs``, ``has_aggregate``, ``capabilities()``,
    ``missing_reason(req)``; readers ``verified(run, stage, name) -> SourceFile``,
    ``read_parquet(run, stage, name, columns=None) -> (pyarrow.Table, SourceFile)``,
    ``aggregate_file(name) -> SourceFile``, ``batch_file(name) -> SourceFile``,
    ``runs_of(design_point)``. Every bundle read is checked against its manifest
    (``thesisim.models.sensor_log.verified_artifact``); collect the returned
    ``SourceFile`` objects for the sidecar.

``thesisim.figures.style``
    ``StyleMap.from_names(names, oracle=..., dummy=...)`` (built once per figure set by the
    registry; use ``ctx.styles[name]``) -> ``SeriesStyle`` with ``color``, ``edgecolor``,
    ``marker``, ``linestyle``, ``hatch``, ``label`` and ``line_kwargs()``,
    ``patch_kwargs()``, ``band_kwargs()``. Palettes ``OKABE_ITO`` (<= 8 series),
    ``TOL_MUTED`` (more); ``[ORACLE]`` dashed, ``[DUMMY]`` ``X`` marker + ``///`` hatch.
    ``SEGMENT_COLORS``, ``segment_color(label)``, ``segment_label(label)``,
    ``segment_intervals(times, labels)``, ``add_segment_bands(ax, intervals)``.
    ``rc_preset(preset)`` (``"paper"``/``"screen"``), ``figure_size("single"|"double",
    aspect, height_in=None)``, ``PNG_DPI``, ``TRUTH_COLOR``.

``thesisim.figures.captions``
    ``build_caption(label=, title=, content=, n=, ci_method=, oracle_shown=,
    oracle_available=, dummy_shown=, probe_shown=False, notes=()) -> str`` (ends with
    ``SYNTHETIC_STATEMENT``; refuses ranking words, ``check_neutral_wording``),
    ``n_statement(n_runs, n_samples=None, sample_unit=..., n_design_points=None)``.

``thesisim.figures.output``
    ``save_figure(fig, out_dir, figure_id, *, sources, meta, caption, force=False,
    source_root=None) -> FigureFiles`` (``.pdf .svg .png .json .txt``, byte-deterministic,
    ``OutputExistsError`` unless ``force``; ``04_codebase/results/`` and ``08_evidence/``
    refused). ``FigureMeta(number, title, preset, n_runs, seeds, config_hash, n_samples,
    ci_method, estimators, oracle_series, dummy_series, design_points, extra)``.
    Figure modules normally do not call it: the registry does.

``thesisim.figures.registry``
    Register a builder ``def build(ctx: FigureContext, spec: FigureSpec) ->
    list[RenderedFigure]`` with ``@figure(id="figNN_name", number=NN, title=...,
    applies_to="run"|"batch"|"both", requires=("full_logs", "truth", "aggregate",
    "multi_run", "batch"), description=...)`` and add the module to
    ``registry.FIGURE_MODULES``. In the builder: create ``matplotlib.figure.Figure``
    objects (rcParams of the preset are active; do not use pyplot), draw only
    ``ctx.estimators`` (oracle arms already filtered, REQ-EST-056) with ``ctx.styles``, get
    seeds for any bootstrap from ``ctx.stream_seed(...)`` and intervals from
    ``thesisim.evaluation.montecarlo``, build ``ctx.meta(spec, runs, estimators=...,
    n_samples=..., ci_method=..., extra=...)`` and a caption with ``build_caption``, and
    return ``RenderedFigure(figure_id, figure, sources, meta, caption)``. Raise
    ``FigureNotApplicable(reason)`` for data-dependent skips. ``generate_figures(path, *,
    preset="paper", out_dir=None, only=None, include_oracle=False, force=False,
    options=None, progress=None) -> FigureSetReport`` writes the set and
    ``figures_index.json``; ``describe_figures(path=None)`` lists them.

Figures: 2 ``results_cdf`` (empirical CDF of horizontal error; pilot of the suite).
"""
