"""M11 figure foundation: style, output, sources, captions, registry, CLI and figure 2."""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
from pathlib import Path

import matplotlib as mpl
import pytest
from figure_fixtures import FigureBatches, figure_batches, figure_run
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from thesisim.batch.single_run import RunBundles
from thesisim.core.errors import ConfigError, OutputExistsError
from thesisim.figures import captions, registry, style
from thesisim.figures.output import FigureMeta, check_output_dir, git_commit, save_figure
from thesisim.figures.sources import SourceFile, load_sources

pytestmark = pytest.mark.slow

__all__ = ["figure_batches", "figure_run"]  # fixtures imported for pytest

OKABE_ITO_HEX = {
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#F0E442",
    "#0072B2",
    "#D55E00",
    "#CC79A7",
    "#000000",
}
TOL_MUTED_HEX = (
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


def _digests(folder: Path) -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.iterdir())
        if p.is_file()
    }


# ---------------------------------------------------------------------------- style
def test_palettes_are_the_published_colour_blind_safe_values() -> None:
    assert set(style.OKABE_ITO.values()) == OKABE_ITO_HEX
    assert len(style.OKABE_ITO_ORDER) == 8
    assert style.TOL_MUTED == TOL_MUTED_HEX
    assert style.palette_for(8)[0] == "okabe_ito"
    assert style.palette_for(9) == ("tol_muted", TOL_MUTED_HEX)
    # the first five Okabe-Ito series colours reach 3:1 contrast on white
    assert all(style.contrast_ratio(c) >= 3.0 for c in style.OKABE_ITO_ORDER[:5])
    assert style.contrast_ratio("#000000") == pytest.approx(21.0)
    assert style.contrast_ratio("#FFFFFF") == pytest.approx(1.0)


def test_style_map_is_deterministic_and_order_independent() -> None:
    names = [f"est_{i:02d}" for i in range(30)] + ["pdr_ekf/oracle_labels [ORACLE]"]
    shuffled = names[:]
    random.Random(4).shuffle(shuffled)
    a = style.StyleMap.from_names(names, dummy=["est_03"])
    b = style.StyleMap.from_names(shuffled + names[:5], dummy=["est_03"])
    assert a == b and a.palette == "tol_muted"
    triples = {(s.color, s.marker, str(s.linestyle)) for s in a.styles.values()}
    assert len(triples) == len(names)  # redundant encoding keeps every series distinct
    oracle = a["pdr_ekf/oracle_labels [ORACLE]"]
    assert oracle.oracle and oracle.linestyle == "--" and oracle.label.count("[ORACLE]") == 1
    assert all(s.linestyle != "--" for s in a.styles.values() if not s.oracle)
    dummy = a["est_03"]
    assert dummy.dummy and dummy.marker == "X" and dummy.hatch == "///"
    assert dummy.label == "est_03 [DUMMY]"
    assert dummy.patch_kwargs()["hatch"] == "///"
    with pytest.raises(ConfigError):
        a.style("unknown")


def test_small_sets_use_okabe_ito_and_low_contrast_colours_get_dark_edges() -> None:
    names = [f"e{i}" for i in range(8)]
    styles = style.StyleMap.from_names(names)
    assert styles.palette == "okabe_ito"
    assert [styles[n].color for n in names] == list(style.OKABE_ITO_ORDER)
    yellow = styles["e7"]  # yellow is the last Okabe-Ito colour
    assert yellow.color == "#F0E442" and yellow.edgecolor == "#000000"
    assert styles["e0"].edgecolor == styles["e0"].color
    kwargs = styles["e0"].line_kwargs()
    assert {"color", "linestyle", "marker", "label"} <= set(kwargs)
    with pytest.raises(ConfigError):
        style.series_style("x", index=3, n_series=3)


def test_segment_colours_match_the_gui_timeline() -> None:
    pytest.importorskip("PySide6")
    from thesisim.gui.theme import SEGMENT_COLORS

    assert dict(style.SEGMENT_COLORS) == dict(SEGMENT_COLORS)
    assert style.segment_color("transition_B") == SEGMENT_COLORS["transition"]
    assert style.segment_color("unknown") == style.SEGMENT_FALLBACK
    bands = style.segment_intervals(
        [0.0, 1.0, 2.0, 3.0], ["indoor_A", "indoor_A", "outdoor", "outdoor"]
    )
    assert bands == [
        style.SegmentInterval(0.0, 2.0, "indoor_A"),
        style.SegmentInterval(2.0, 3.0, "outdoor"),
    ]
    with pytest.raises(ConfigError):
        style.segment_intervals([0.0], [])
    fig = Figure()
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    style.add_segment_bands(ax, bands)
    assert len(ax.patches) == 2 and [t.get_text() for t in ax.texts] == ["indoor A", "outdoor"]


def test_rc_presets_set_embedded_fonts_and_ieee_sizes() -> None:
    before = mpl.rcParams["pdf.fonttype"]
    with style.rc_preset("paper") as params:
        assert mpl.rcParams["pdf.fonttype"] == 42
        assert mpl.rcParams["ps.fonttype"] == 42
        assert mpl.rcParams["svg.fonttype"] == "none"
        assert mpl.rcParams["svg.hashsalt"] == style.SVG_HASHSALT
        for key in ("font.size", "axes.labelsize", "xtick.labelsize", "legend.fontsize"):
            assert 8.0 <= float(mpl.rcParams[key]) <= 9.0
        assert float(mpl.rcParams["axes.titlesize"]) <= 9.0
        assert params["savefig.dpi"] == 600.0
    assert mpl.rcParams["pdf.fonttype"] == before
    with style.rc_preset("screen"):
        assert mpl.rcParams["pdf.fonttype"] == 42
    with pytest.raises(ConfigError):
        with style.rc_preset("poster"):
            pass
    assert style.figure_size("single") == (3.5, 3.5 * 0.75)
    assert style.figure_size("double", height_in=2.0) == (7.16, 2.0)
    assert style.PNG_DPI["paper"] == 600
    with pytest.raises(ConfigError):
        style.figure_size("triple")  # type: ignore[arg-type]
    shape = style.legend_shape(["name [probe branch_units gnss x100] extra words", "b", "c"], 7.16)
    assert "\n" in shape.labels[0] and shape.ncols >= 1 and shape.height_in > 0


# ---------------------------------------------------------------------------- output
def _demo_figure(preset: str = "paper") -> Figure:
    fig = Figure(figsize=style.figure_size("single"))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    styles = style.StyleMap.from_names(["a", "b [ORACLE]"])
    ax.plot([0, 1, 2], [0, 0.5, 1], **styles["a"].line_kwargs())
    ax.fill_between([0, 1, 2], [0, 0.4, 0.9], [0, 0.6, 1], **styles["a"].band_kwargs())
    ax.plot([0, 1, 2], [0, 0.7, 1], **styles["b [ORACLE]"].line_kwargs())
    ax.set_xlabel("Horizontal error (m)")
    ax.set_ylabel("Empirical CDF (fraction)")
    ax.legend()
    return fig


def _demo_source(tmp: Path) -> SourceFile:
    path = tmp / "input.bin"
    path.write_bytes(b"demo input")
    return SourceFile(path, "input.bin", hashlib.sha256(b"demo input").hexdigest(), "demo")


def _demo_caption() -> str:
    return captions.build_caption(
        label="Figure 0",
        title="Demo",
        content="A demonstration line",
        n=captions.n_statement(1, n_samples=3),
        ci_method=None,
        oracle_shown=True,
        oracle_available=True,
        dummy_shown=False,
    )


def _save_demo(out: Path, source: SourceFile, *, force: bool = False) -> Path:
    meta = FigureMeta(
        number=0,
        title="Demo",
        preset="paper",
        n_runs=1,
        seeds=(5, 3),
        config_hash="c" * 64,
        n_samples=3,
        estimators=("a", "b [ORACLE]"),
        oracle_series=("b [ORACLE]",),
    )
    with style.rc_preset("paper"):
        save_figure(
            _demo_figure(),
            out,
            "fig00_demo",
            sources=[source],
            meta=meta,
            caption=_demo_caption(),
            force=force,
        )
    return out


def test_save_figure_is_byte_deterministic_and_metadata_free(tmp_path: Path) -> None:
    source = _demo_source(tmp_path)
    first = _digests(_save_demo(tmp_path / "a", source))
    second = _digests(_save_demo(tmp_path / "b", source))
    assert set(first) == {f"fig00_demo.{x}" for x in ("pdf", "svg", "png", "json", "txt")}
    assert first == second
    pdf = (tmp_path / "a" / "fig00_demo.pdf").read_bytes()
    svg = (tmp_path / "a" / "fig00_demo.svg").read_text("utf-8")
    png = (tmp_path / "a" / "fig00_demo.png").read_bytes()
    assert b"/CreationDate" not in pdf and b"/FontFile2" in pdf  # Type 42 TrueType embedded
    assert "<dc:date>" not in svg and "<text" in svg  # editable SVG text
    assert b"Software" not in png
    from PIL import Image

    with Image.open(tmp_path / "a" / "fig00_demo.png") as image:
        dpi = image.info["dpi"]
        assert round(dpi[0]) == 600
        assert image.size[0] == round(3.5 * 600)


def test_sidecar_records_sources_hashes_and_versions(tmp_path: Path) -> None:
    source = _demo_source(tmp_path)
    out = _save_demo(tmp_path / "out", source)
    side = json.loads((out / "fig00_demo.json").read_text("utf-8"))
    assert side["sources"] == [
        dict(path="input.bin", sha256=hashlib.sha256(b"demo input").hexdigest(), role="demo")
    ]
    assert side["seeds"] == [3, 5] and side["n_runs"] == 1 and side["config_hash"] == "c" * 64
    assert side["oracle_present"] is True and side["dummy_present"] is False
    assert side["preset"] == "paper" and side["figure_id"] == "fig00_demo"
    assert side["evidence_label"] == "E0" and side["synthetic"] is True
    assert side["matplotlib_version"] == mpl.__version__
    assert side["thesisim_version"]
    commit = side["git_commit"]
    assert commit is None or re.fullmatch(r"[0-9a-f]{40,64}", commit)
    assert commit == git_commit()
    for name, digest in side["outputs"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    caption = (out / "fig00_demo.txt").read_text("utf-8")
    assert caption.rstrip().endswith(captions.SYNTHETIC_STATEMENT)


def test_save_figure_refuses_overwrite_and_protected_dirs(tmp_path: Path) -> None:
    source = _demo_source(tmp_path)
    out = _save_demo(tmp_path / "out", source)
    with pytest.raises(OutputExistsError):
        _save_demo(out, source)
    _save_demo(out, source, force=True)
    for protected in ("04_codebase/results/figs", "08_evidence/figs"):
        with pytest.raises(ConfigError, match="never written"):
            check_output_dir(tmp_path / protected)
        with pytest.raises(ConfigError, match="never written"):
            _save_demo(tmp_path / protected, source)
    assert not (tmp_path / "04_codebase").exists()
    meta = FigureMeta(number=0, title="t", preset="paper", n_runs=1)
    with style.rc_preset("paper"), pytest.raises(ConfigError, match="synthetic"):
        save_figure(_demo_figure(), tmp_path / "x", "fig", sources=[], meta=meta, caption="c")
    with style.rc_preset("paper"), pytest.raises(ConfigError, match="figure id"):
        save_figure(
            _demo_figure(),
            tmp_path / "x",
            "../bad",
            sources=[],
            meta=meta,
            caption=_demo_caption(),
        )


# ---------------------------------------------------------------------------- captions
def test_caption_statement_and_neutral_wording() -> None:
    text = _demo_caption()
    assert text.rstrip().endswith(captions.SYNTHETIC_STATEMENT)
    assert "n = 1 run" in text and captions.ORACLE_NOTE in text
    assert captions.forbidden_words(text) == []
    for sentence in (
        "Estimator A is better than B",
        "the best curve",
        "B outperforms A",
        "A is superior",
        "A wins",
        "a novel filter",
        "the most accurate arm",
    ):
        assert captions.forbidden_words(sentence)
        with pytest.raises(ConfigError, match="ranking"):
            captions.build_caption(
                label="Figure 9",
                title="t",
                content=sentence,
                n="n = 1 run",
                ci_method=None,
                oracle_shown=False,
                oracle_available=False,
                dummy_shown=False,
            )
    assert captions.forbidden_words("window, winter, best-effort-free text") == []
    excluded = captions.build_caption(
        label="Figure 9",
        title="t",
        content="c",
        n="n = 2 runs",
        ci_method="95 % CI",
        oracle_shown=False,
        oracle_available=True,
        dummy_shown=True,
        probe_shown=True,
    )
    assert captions.ORACLE_EXCLUDED_NOTE in excluded and captions.DUMMY_NOTE in excluded
    assert captions.PROBE_NOTE in excluded and "95 % CI." in excluded


# ---------------------------------------------------------------------------- sources
def test_sources_of_a_single_run(figure_run: RunBundles) -> None:
    sources = load_sources(figure_run.root)
    assert sources.kind == "run" and not sources.is_batch and sources.n_runs == 1
    assert sources.has_truth and sources.has_full_logs and not sources.has_aggregate
    assert sources.capabilities() == frozenset({"truth", "full_logs"})
    run = sources.runs[0]
    assert run.bundles["evaluation"] == figure_run.evaluation.resolve()
    assert run.seed is not None and run.config_hash
    names = [e.name for e in sources.estimators]
    assert names == sorted(names)
    assert any(e.oracle for e in sources.estimators)
    assert any(e.dummy and e.name.startswith("source:") for e in sources.estimators)
    source = sources.verified(run, "evaluation", "error_series.parquet")
    assert source.relative.startswith("evaluation/")
    assert source.sha256 == hashlib.sha256(source.path.read_bytes()).hexdigest()
    with pytest.raises(ConfigError):
        sources.verified(run, "evaluation", "no_such.parquet")
    assert load_sources(figure_run.root).runs[0].bundles == run.bundles  # newest bundle rule


def test_sources_verify_hashes(figure_batches: FigureBatches, tmp_path: Path) -> None:
    run_dir = figure_batches.full / "runs" / "dp000_r0000"
    copy = tmp_path / "copy"
    shutil.copytree(run_dir, copy)
    sources = load_sources(copy)
    assert sources.kind == "run" and sources.runs[0].run_id == "dp000_r0000"
    errors = next((copy / "evaluation").iterdir()) / "error_series.parquet"
    errors.write_bytes(errors.read_bytes() + b"tampered")
    with pytest.raises(ConfigError, match="does not match the manifest"):
        load_sources(copy).verified(sources.runs[0], "evaluation", "error_series.parquet")
    with pytest.raises(ConfigError, match="evaluation bundle"):
        load_sources(tmp_path / "copy" / "sensors")
    with pytest.raises(ConfigError):
        load_sources(tmp_path / "missing")


def test_sources_of_full_and_summary_batches(figure_batches: FigureBatches) -> None:
    full = load_sources(figure_batches.full)
    assert full.kind == "batch" and full.is_batch and full.n_runs == 6
    assert [p.index for p in full.design_points] == [0, 1]
    assert [len(p.run_ids) for p in full.design_points] == [3, 3]
    assert full.design_points[1].levels == {"shift": 2.0}
    assert "shift=2.0" in full.design_points[1].label()
    assert full.has_full_logs and full.has_truth and full.has_aggregate
    assert full.capabilities() == frozenset(
        {"truth", "full_logs", "aggregate", "multi_run", "batch"}
    )
    assert full.aggregate_file("summary_ci.csv").sha256
    assert full.config_hash and full.master_seed is not None and full.log_level == "full"
    assert {r.seed for r in full.runs} == {r.seed for r in full.runs if r.seed is not None}
    info = {e.name: e for e in full.estimators}
    assert info["gamma [ORACLE]"].oracle and info["source:dummy_ble"].dummy
    summary = load_sources(figure_batches.summary)
    assert summary.log_level == "summary"
    assert not summary.has_full_logs and not summary.has_truth and not summary.has_aggregate
    assert summary.capabilities() == frozenset({"multi_run", "batch"})
    assert "needs log_level full" in summary.missing_reason("full_logs")
    assert "pruned in 6 of 6" in summary.missing_reason("full_logs")
    assert "batch aggregate" in summary.missing_reason("aggregate")
    with pytest.raises(ConfigError, match="aggregate"):
        summary.aggregate_file("summary_ci.csv")
    run = summary.runs[0]
    summary.verified(run, "evaluation", "error_series.parquet")  # never pruned
    with pytest.raises(ConfigError, match="missing"):
        summary.verified(run, "sensors", "truth_log.parquet")


# ---------------------------------------------------------------------------- registry
def test_registry_lists_figure_two_and_skip_reasons(figure_batches: FigureBatches) -> None:
    specs = registry.figure_specs()
    fig2 = next(s for s in specs if s.id == "fig02_ecdf")
    assert fig2.number == 2 and fig2.applies_to == "both"
    assert registry.select_specs([2]) == (fig2,) == registry.select_specs(["fig02_ecdf"])
    with pytest.raises(ConfigError, match="No figure"):
        registry.select_specs([99])
    summary = load_sources(figure_batches.summary)

    def builder(
        ctx: registry.FigureContext, spec: registry.FigureSpec
    ) -> list[registry.RenderedFigure]:
        raise AssertionError("must not be called")

    needs_logs = registry.FigureSpec(
        "fig98_test", 98, "t", "both", builder, frozenset({"full_logs"})
    )
    run_only = registry.FigureSpec("fig97_test", 97, "t", "run", builder)
    batch_only = registry.FigureSpec("fig96_test", 96, "t", "batch", builder)
    assert "needs log_level full" in str(registry.skip_reason(needs_logs, summary))
    assert "single-run figure" in str(registry.skip_reason(run_only, summary))
    assert registry.skip_reason(batch_only, summary) is None
    assert registry.skip_reason(fig2, summary) is None
    with pytest.raises(ConfigError, match="already registered"):
        registry.register(registry.FigureSpec("fig02_ecdf", 2, "dup", "both", builder))


def test_generate_skips_with_reason_and_records_the_index(
    figure_batches: FigureBatches, tmp_path: Path
) -> None:
    def builder(
        ctx: registry.FigureContext, spec: registry.FigureSpec
    ) -> list[registry.RenderedFigure]:
        raise AssertionError("must not be called")

    def not_applicable(
        ctx: registry.FigureContext, spec: registry.FigureSpec
    ) -> list[registry.RenderedFigure]:
        raise registry.FigureNotApplicable("not applicable: no two-factor design")

    added = [
        registry.register(
            registry.FigureSpec(
                "fig98_test", 98, "Needs logs", "both", builder, frozenset({"full_logs"})
            )
        ),
        registry.register(
            registry.FigureSpec("fig99_test", 99, "Data skip", "batch", not_applicable)
        ),
    ]
    try:
        report = registry.generate_figures(figure_batches.summary, out_dir=tmp_path, only=[98, 99])
    finally:
        for spec in added:
            registry._REGISTRY.pop(spec.id, None)
    assert report.generated == () and len(report.skipped) == 2 and not report.failed
    index = json.loads((tmp_path / registry.INDEX_FILE).read_text("utf-8"))
    reasons = {s["spec"]: s["reason"] for s in index["skipped"]}
    assert "needs log_level full" in reasons["fig98_test"]
    assert reasons["fig99_test"] == "not applicable: no two-factor design"
    assert index["synthetic"] is True and index["kind"] == "batch"


def test_figure_two_for_a_run_excludes_oracle_unless_selected(
    figure_run: RunBundles, tmp_path: Path
) -> None:
    report = registry.generate_figures(figure_run.root, only=[2])
    assert report.out_dir == (figure_run.root / "figures" / "paper").resolve()
    assert [g.figure_id for g in report.generated] == ["fig02_ecdf"]
    files = report.generated[0].files
    assert all(p.is_file() for p in files.paths())
    side = json.loads(files.sidecar.read_text("utf-8"))
    assert side["oracle_series"] == [] and side["dummy_present"] is True
    assert not any("[ORACLE]" in e for e in side["estimators"])
    assert side["ci_method"] is None and side["n_runs"] == 1
    assert side["sources"][0]["path"].endswith("error_series.parquet")
    caption = files.caption.read_text("utf-8")
    assert captions.ORACLE_EXCLUDED_NOTE in caption and captions.forbidden_words(caption) == []
    assert "No confidence interval" in caption and "n = 1 run" in caption
    index = json.loads(report.index_path.read_text("utf-8"))
    assert [g["figure_id"] for g in index["generated"]] == ["fig02_ecdf"]
    with pytest.raises(OutputExistsError):
        registry.generate_figures(figure_run.root, only=[2])
    with_oracle = registry.generate_figures(
        figure_run.root, only=[2], include_oracle=True, out_dir=tmp_path / "oracle"
    )
    side = json.loads(with_oracle.generated[0].files.sidecar.read_text("utf-8"))
    assert side["oracle_series"] and all("[ORACLE]" in n for n in side["oracle_series"])
    assert captions.ORACLE_NOTE in with_oracle.generated[0].files.caption.read_text("utf-8")


def test_figure_two_for_a_batch_is_deterministic_with_bootstrap_bands(
    figure_batches: FigureBatches, tmp_path: Path
) -> None:
    options = registry.FigureOptions(n_resamples=300)
    first = registry.generate_figures(
        figure_batches.full, out_dir=tmp_path / "a", options=options, only=[2]
    )
    registry.generate_figures(
        figure_batches.full, out_dir=tmp_path / "b", options=options, only=[2]
    )
    ids = [g.figure_id for g in first.generated]
    assert ids == ["fig02_ecdf_dp000", "fig02_ecdf_dp001"]
    assert _digests(tmp_path / "a") == _digests(tmp_path / "b")
    side = json.loads(first.generated[1].files.sidecar.read_text("utf-8"))
    assert side["n_runs"] == 3 and side["design_points"] == [1] and len(side["seeds"]) == 3
    assert "percentile bootstrap" in side["ci_method"] and side["extra"]["n_resamples"] == 300
    assert side["extra"]["levels"] == {"shift": 2.0}
    assert len(side["sources"]) == 4  # three error series + batch_index.json
    assert side["dummy_series"] == ["source:dummy_ble"]
    caption = first.generated[1].files.caption.read_text("utf-8")
    assert "Figure 2 (dp001 (shift=2.0))" in caption and "pointwise" in caption
    assert "n = 3 runs" in caption and captions.forbidden_words(caption) == []
    summary = registry.generate_figures(
        figure_batches.summary, out_dir=tmp_path / "s", options=options, only=[2]
    )
    assert len(summary.generated) == 2  # error series survive log_level summary
    with pytest.raises(ConfigError, match="never written"):
        registry.generate_figures(figure_batches.full, out_dir=tmp_path / "04_codebase" / "results")


# ---------------------------------------------------------------------------- CLI
def test_cli_list_and_run(
    figure_batches: FigureBatches, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from thesisim.cli import main

    assert main(["figures", "--list"]) == 0
    assert "fig02_ecdf" in capsys.readouterr().out
    assert main(["figures", str(figure_batches.summary), "--list"]) == 0
    assert "applicable" in capsys.readouterr().out
    out = tmp_path / "cli"
    args = [
        "figures",
        str(figure_batches.full),
        "--out",
        str(out),
        "--only",
        "2",
        "--n-resamples",
        "50",
    ]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "SYNTHETIC figure set (E0): 2 written" in text
    assert (out / "fig02_ecdf_dp000.png").is_file()
    assert main(args) == 2  # refuses to overwrite
    assert "--force" in capsys.readouterr().err
    assert main([*args, "--force"]) == 0
    assert main(["figures"]) == 2
