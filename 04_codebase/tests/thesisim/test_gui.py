"""M8 GUI shell and playback: headless scene/clock/executor tests and pytest-qt smoke tests.

The Qt tests run offscreen (``QT_QPA_PLATFORM=offscreen``); settings go to a temporary INI
directory, never to the user's registry or AppData.
"""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

from thesisim.batch.single_run import (  # noqa: E402
    RunBundles,
    latest_run,
    save_inertial_project,
    speed_commands,
    with_duration,
    with_speed_command,
)
from thesisim.core.errors import ConfigError, OutputExistsError  # noqa: E402
from thesisim.render.playback import MAX_RATE, MIN_RATE, PlaybackClock  # noqa: E402
from thesisim.render.scene import CATEGORIES, categorize, load_scene  # noqa: E402
from thesisim.sensors.project import load_inertial_project  # noqa: E402
from thesisim.sensors.suite import default_sensor_suite  # noqa: E402

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------- headless
def test_clock_rates_steps_jumps_and_end() -> None:
    clock = PlaybackClock(0.0, 10.0, steps=[0, 1, 2, 5, 10], marks=[3.0, 7.0])
    assert clock.set_rate(100) == MAX_RATE and clock.set_rate(0) == MIN_RATE
    clock.set_rate(1.0)
    assert clock.faster() == 2.0 and clock.slower() == 1.0
    assert clock.step(1) == 1.0 and clock.step(1) == 2.0 and clock.step(-1) == 1.0
    assert clock.jump_mark(1) == 3.0 and clock.jump_mark(1) == 7.0 and clock.jump_mark(1) == 10.0
    assert clock.jump_mark(-1) == 7.0
    clock.seek(9.0)
    clock.set_rate(4.0)
    assert clock.toggle() is True
    assert clock.advance(1.0) == 10.0 and clock.playing is False
    assert clock.toggle() is True and clock.time == 0.0  # replay from the start
    with pytest.raises(ValueError):
        PlaybackClock(2.0, 1.0)


def test_categories_cover_every_default_layer_name() -> None:
    names = {
        "source:gnss": "Raw sensors",
        "source:dummy_ble": "ML models",
        "pdr_only": "Dead reckoning",
        "pedometer": "Dead reckoning",
        "pdr_ekf/detector_switching": "Kalman family",
        "thesis/ukf": "Kalman family",
        "map_pf": "Particle",
        "thesis/pf": "Particle",
        "federated/observability_weighted": "Federated & MFKF",
        "thesis/mfkf": "Federated & MFKF",
        "factor_graph (smoothed)": "Factor graph",
        "thesis/fgo": "Factor graph",
    }
    for name, group in names.items():
        assert categorize(name, False) == group
    assert categorize("pdr_ekf/oracle_labels [ORACLE]", True) == "Oracle"
    assert set(names.values()) | {"Oracle"} <= set(CATEGORIES)


def test_speed_commands_are_appended_validated_and_round_trip(tmp_path: Path) -> None:
    base = with_duration(default_sensor_suite(), 30.0)
    project = with_speed_command(base, 12.0, 1.6)
    assert speed_commands(project) == [(12.0, 1.6)]
    assert speed_commands(base) == []  # the original is never edited
    with pytest.raises(ConfigError):
        with_speed_command(project, 11.0, 1.2)  # not after the last command
    with pytest.raises(ConfigError):
        with_speed_command(project, 20.0, 2.5)  # outside 0.5–2.0 m/s
    with pytest.raises(ConfigError):
        with_duration(base, 0.0)
    path = tmp_path / "p.thesisim.yaml"
    save_inertial_project(project, path)
    assert load_inertial_project(path) == project
    with pytest.raises(OutputExistsError):
        save_inertial_project(project, path)


# ---------------------------------------------------------------------- one short run
@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> RunBundles:
    from thesisim.batch.single_run import run_single

    stages: list[str] = []
    root = tmp_path_factory.mktemp("m8_run")
    bundles = run_single(
        with_duration(default_sensor_suite(), 20.0),
        root,
        progress=lambda stage, i, n: stages.append(stage),
    )
    assert stages == ["sensors", "models", "estimation", "evaluation", "done"]
    return bundles


def _digests(path: Path) -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.rglob("*") if p.is_file()
    }


def test_scene_loads_and_running_metrics_end_at_the_s5_scores(run: RunBundles) -> None:
    assert latest_run(run.root) == run
    scene = load_scene(run.sensors, run.estimation, run.evaluation)
    assert scene.start == 0.0 and scene.end == pytest.approx(20.0)
    assert len(scene.tracks) >= 20 and all(t.category in CATEGORIES for t in scene.tracks.values())
    assert any(t.oracle for t in scene.tracks.values()) and any(
        t.probe for t in scene.tracks.values()
    )
    assert scene.transmitters and scene.segment_bands()[0][0] == 0.0
    overall = {r["estimator"]: r for r in scene.metrics if r["scope_kind"] == "overall"}
    final = scene.running_metrics(scene.end + 1.0)
    checked = 0
    for row in final:
        reference = overall.get(row["estimator"])
        if reference is not None and reference["rmse_m"] is not None and row["rmse_m"] is not None:
            assert row["rmse_m"] == pytest.approx(reference["rmse_m"], rel=1e-12)
            assert row["p75_m"] == pytest.approx(reference["p75_m"], rel=1e-12)
            checked += 1
    assert checked >= 10
    assert all(r["n"] == 0 for r in scene.running_metrics(-1.0))
    for g in scene.gammas:
        assert "SCIENTIFIC_FREEZE" in g.label


def test_scene_refuses_bundles_of_different_runs(run: RunBundles, tmp_path: Path) -> None:
    from thesisim.batch.single_run import run_single

    other = run_single(with_duration(default_sensor_suite(), 8.0), tmp_path)
    with pytest.raises(ConfigError, match="not scored on"):
        load_scene(run.sensors, other.estimation, run.evaluation)


def test_cancellation_between_stages(tmp_path: Path) -> None:
    from thesisim.batch.single_run import RunCancelled, run_single

    with pytest.raises(RunCancelled):
        run_single(with_duration(default_sensor_suite(), 5.0), tmp_path, cancelled=lambda: True)


# ---------------------------------------------------------------------- Qt smoke tests
@pytest.fixture
def window(qtbot, run: RunBundles, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "ini"))
    from thesisim.gui.app import create_window

    w = create_window(tmp_path / "gui_runs", run.root)
    qtbot.addWidget(w)
    w.resize(1400, 900)
    w.show()
    yield w
    w.project_tab.dirty = False


def test_app_starts_loads_plays_toggles_and_snapshots(
    window, qtbot, tmp_path: Path, run: RunBundles
) -> None:  # type: ignore[no-untyped-def]
    w = window
    before = _digests(run.root)
    assert w.scene is not None and "SYNTHETIC SIMULATION" in w.windowTitle()
    # play 5 s of simulated time at 4x
    w.clock.set_rate(4.0)
    w.toggle_play()
    qtbot.waitUntil(lambda: w.clock.time >= 5.0, timeout=20000)
    w.toggle_play()
    assert not w.clock.playing and w.clock.time >= 5.0
    assert w.metrics.table.rowCount() == len(w.scene.errors)
    # toggle layers: hide, solo, mute and the quick filter
    name = "map_pf"
    w.layers.set_style(name, replace(w.styles[name], visible=False))
    assert name not in w.layers.visible_names()
    w.layers.set_style(name, replace(w.styles[name], visible=True, solo=True))
    assert w.layers.visible_names() == [name]
    w.layers.set_style(name, replace(w.styles[name], solo=False, mute=True))
    assert name not in w.layers.visible_names()
    # every display option renders without error
    w.layers.set_style(
        name,
        replace(
            w.styles[name],
            mute=False,
            display="points+line",
            ellipse="95%",
            error_vector=True,
            particles=True,
            trail_s=None,
        ),
    )
    fg = "factor_graph"
    if fg in w.styles:
        w.layers.set_style(fg, replace(w.styles[fg], fgo_nodes=True, ellipse="2σ"))
    w._seek(10.0)
    # snapshots: PNG at a chosen dpi, SVG and PDF; never overwritten silently
    for suffix in ("png", "svg", "pdf"):
        path = w.snapshot(tmp_path / f"canvas.{suffix}", dpi=120)
        assert path.stat().st_size > 1000
    with pytest.raises(OutputExistsError):
        w.snapshot(tmp_path / "canvas.png", dpi=120)
    dock = w.snapshot(tmp_path / "error.png", dpi=96, target=w.error_panel.widget)
    assert dock.stat().st_size > 1000
    # visualization settings never change computed results (§5.1 principle 3)
    assert _digests(run.root) == before


def test_undo_redo_theme_and_speed_command(window, qtbot, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    from thesisim.gui.theme import DARK, LIGHT

    w = window
    name = "pdr_only"
    old = w.styles[name]
    w.layers.tree.setCurrentItem(w.layers._items[name])
    w.layers.marker.setValue(old.marker_size + 4)
    assert w.styles[name].marker_size == old.marker_size + 4
    w.undo.undo()
    assert w.layers.styles[name] == old
    w.undo.redo()
    assert w.layers.styles[name].marker_size == old.marker_size + 4
    w.set_theme(DARK)
    w.set_theme(LIGHT)
    calls: list[object] = []
    monkeypatch.setattr(w, "run_project", lambda project, root: calls.append(project))
    w._seek(6.0)
    w.apply_walking_speed(1.7)
    assert calls and speed_commands(calls[0]) == [(6.0, 1.7)]  # type: ignore[arg-type]
    assert w.project_tab.dirty
    w.project_tab.dirty = False  # qtbot closes the window before fixture teardown


def test_run_from_the_project_tab_in_a_worker_thread(qtbot, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "ini"))
    from thesisim.gui.app import create_window

    w = create_window(tmp_path / "runs")
    qtbot.addWidget(w)
    w.project_tab.set_project(with_duration(default_sensor_suite(), 6.0), None, False)
    w.project_tab.full.setChecked(False)
    w.project_tab.duration.setValue(6.0)
    w.project_tab.run_button.click()
    qtbot.waitUntil(lambda: w.scene is not None, timeout=300000)
    assert w.scene is not None and w.scene.end == pytest.approx(6.0)
    rows = pq.read_table(w.scene.bundles["evaluation"] / "run_metrics.parquet").num_rows
    assert rows > 0 and np.isfinite(w.clock.end)
    # automatic garbage collection is suspended only while a worker runs (S-025)
    import gc

    from thesisim.gui.workers import GuiThreadGc

    qtbot.waitUntil(lambda: GuiThreadGc.instance().active == 0, timeout=10000)
    assert gc.isenabled()


def test_cli_gui_help() -> None:
    import subprocess

    out = subprocess.run(
        [sys.executable, "-m", "thesisim", "gui", "--help"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "04_codebase/src")},
        check=True,
    )
    assert "--run" in out.stdout


# ---------------------------------------------------------------------- M8 block 2
def test_block2_signals_come_from_the_published_bundles(run: RunBundles) -> None:
    from thesisim.estimation.transition import STATES

    scene = load_scene(run.sensors, run.estimation, run.evaluation, run.models)
    s = scene.signals
    assert s is not None and scene.bundles["models"] == run.models
    assert {t.id for t in scene.transmitters} >= set(s.radio)
    assert s.radio and all(np.all(np.diff(r.time) >= 0) for r in s.radio.values())
    assert s.gnss.time.size and np.all(np.isnan(s.gnss.sigma_m[~s.gnss.valid]))
    assert s.heading.time.size and s.heading.reference_ut > 0
    assert s.steps.time.size and np.all(np.diff(s.steps.count) >= 0)
    assert set(s.models) == {"dummy_ble", "dummy_ble_wifi", "dummy_magnetic", "dummy_wifi"}
    for m in s.models.values():
        assert np.all(np.isnan(m.sigma_m[~m.valid]))
        assert all(m.reasons[i] for i in np.flatnonzero(~m.valid))
    for d in s.detectors.values():
        assert d.posterior.shape == (d.time.size, len(STATES))
        if d.posterior_kind == "posterior":
            assert np.allclose(d.posterior.sum(axis=1), 1.0, atol=1e-6)
    assert "pdr_imm" in s.modes
    assert np.allclose(s.modes["pdr_imm"].probability.sum(axis=1), 1.0)
    graph = s.graphs["factor_graph"]
    assert graph.nodes.max() <= 20 and "prior" in graph.factors
    assert {r.stage for r in s.timing} == {"estimation", "models"}
    stages = {stage.name: stage for stage in s.preview(10.0)}
    assert len(stages["rss/encoded"].values) == len(scene.transmitters)
    assert stages["rss/encoded"].labels == tuple(t.id for t in scene.transmitters)
    assert s.preview(0.0) == ()
    # the panel shows exactly the dummy fixes the estimators received
    track = scene.tracks["source:dummy_ble"]
    assert track.time.size == int(s.models["dummy_ble"].valid.sum())


def test_block2_signals_never_read_truth(run: RunBundles, tmp_path: Path) -> None:
    import json
    import shutil

    from thesisim.render.signals import load_signals

    sensors = tmp_path / "sensors_without_truth"
    shutil.copytree(run.sensors, sensors)
    (sensors / "truth_log.parquet").unlink()
    manifest = json.loads((sensors / "run_manifest.json").read_text(encoding="utf-8"))
    del manifest["artifact_hashes"]["truth_log.parquet"]
    (sensors / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    signals = load_signals(sensors, run.estimation, run.models)
    assert signals.heading.time.size and signals.models


def test_block2_refuses_a_model_bundle_of_another_run(run: RunBundles, tmp_path: Path) -> None:
    from thesisim.batch.single_run import run_single

    other = run_single(with_duration(default_sensor_suite(), 6.0), tmp_path)
    with pytest.raises(ConfigError, match="not consumed"):
        load_scene(run.sensors, run.estimation, run.evaluation, other.models)


def test_overlays_match_the_generator_models(run: RunBundles) -> None:
    from thesisim.render.overlay import overlay_raster
    from thesisim.rf.propagation import make_propagation

    scene = load_scene(run.sensors, run.estimation, run.evaluation, signals=False)
    project, world, txs = scene.project, scene.world, scene.transmitters
    assert project is not None and project.radio is not None
    height = scene.receiver_height_m
    rss = {
        t.id: overlay_raster(
            project, world, txs, "rss", transmitter_id=t.id, spacing_m=2.0, height_m=height
        )
        for t in txs
    }
    coverage = overlay_raster(project, world, txs, "coverage", spacing_m=2.0, height_m=height)
    profile = project.radio.receiver
    # independent recount of the coverage raster from the per-transmitter RSS rasters
    expected = np.zeros_like(coverage.values)
    for t in txs:
        floor = (
            profile.ble_sensitivity.value
            if t.technology == "ble"
            else profile.wifi_sensitivity.value
        )
        expected += (profile.gain.value * rss[t.id].values + profile.offset.value) >= floor
    finite = np.isfinite(coverage.values)
    assert finite.any() and np.array_equal(coverage.values[finite], expected[finite])
    # one RSS cell equals the propagation model evaluated directly at that cell
    tx = txs[0]
    raster = rss[tx.id]
    j, i = np.argwhere(np.isfinite(raster.values))[0]
    point = np.array([[raster.east_m[i], raster.north_m[j], raster.height_m]])
    direct = make_propagation(project.radio.propagation).mean_rss_dbm(tx, point, world, tx.band)
    assert raster.values[j, i] == pytest.approx(float(direct[0]), abs=1e-9)
    gnss = overlay_raster(project, world, txs, "gnss_quality", spacing_m=2.0, height_m=height)
    magnetic = overlay_raster(project, world, txs, "magnetic", spacing_m=2.0, height_m=height)
    assert gnss.finite_range[0] >= 1.0 and 10.0 < magnetic.finite_range[0] < 100.0
    for other in (gnss, magnetic):
        assert np.array_equal(np.isfinite(other.values), finite)  # same walkable mask
    with pytest.raises(ConfigError, match="Unknown transmitter"):
        overlay_raster(project, world, txs, "rss", transmitter_id="nope", spacing_m=2.0)
    # deterministic: the same request gives the same raster
    again = overlay_raster(project, world, txs, "magnetic", spacing_m=2.0, height_m=height)
    assert np.array_equal(again.values, magnetic.values, equal_nan=True)


def test_block2_panels_overlay_tour_and_no_result_change(  # type: ignore[no-untyped-def]
    window, qtbot, tmp_path: Path, run: RunBundles
) -> None:
    from thesisim.gui.overlays import KIND_LABELS
    from thesisim.gui.panels import BLOCK2_PANELS
    from thesisim.gui.tour import ONBOARDING_KEY, TOUR, TOUR_SECONDS

    w = window
    before = _digests(run.root)
    assert w.scene is not None and w.scene.signals is not None
    assert [t for t, _ in BLOCK2_PANELS] == list(w.block2)
    for title, panel in w.block2.items():
        assert panel.selected, title  # every panel has data on the default run
        w.docks[title].show()
        w.docks[title].raise_()
        qtbot.wait(10)
        w._seek(12.0 + len(title) * 0.01)
        assert panel.readout.isVisible() and panel.readout.text(), title
        name = title.replace(" ", "_").replace("&", "and")
        out = w.snapshot(tmp_path / f"{name}.png", dpi=96, target=panel.widget)
        assert out.stat().st_size > 1000
    assert "stage rss/encoded" in w.block2["Preprocessing"].readout.text()
    # heatmap overlays: computed in a worker, the latest request wins, results are cached
    kinds = [kind for _, kind in KIND_LABELS]
    w.overlay_bar.kind.setCurrentIndex(kinds.index("rss"))
    w.overlay_bar.transmitter.setCurrentIndex(1)
    wanted = w.overlay_bar.transmitter.currentData()
    qtbot.waitUntil(
        lambda: w.canvas.overlay is not None and wanted in w.canvas.overlay.title, timeout=60000
    )
    w.overlay_bar.kind.setCurrentIndex(kinds.index("magnetic"))
    qtbot.waitUntil(
        lambda: w.canvas.overlay is not None and w.canvas.overlay.kind == "magnetic",
        timeout=60000,
    )
    w.overlay_bar.opacity.setValue(40)
    assert w.canvas.overlay_opacity == pytest.approx(0.4)
    assert w.snapshot(tmp_path / "overlay.png", dpi=96).stat().st_size > 1000
    w.overlay_bar.kind.setCurrentIndex(0)
    assert w.canvas.overlay is None
    # first-run onboarding: default project loaded, tour offered, six steps of about 60 s
    assert sum(step.seconds for step in TOUR) == TOUR_SECONDS == 60
    qtbot.waitUntil(lambda: w.tour.isVisible(), timeout=5000)
    duration = w.project_tab.project.acquisition_duration
    assert duration is not None and duration.value == 60.0
    w.tour.next.click()
    for _ in TOUR:
        assert w.tour.isVisible()
        w.tour.next.click()
    assert not w.tour.isVisible() and w.settings.value(ONBOARDING_KEY, False, type=bool)
    w.set_panel_grid(True)
    w._seek(20.0)
    w.set_panel_grid(False)
    # visualization never changes computed results (§5.1 principle 3)
    assert _digests(run.root) == before
