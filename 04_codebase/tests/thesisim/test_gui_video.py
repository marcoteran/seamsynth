"""M11 video export from the GUI (REQ-GUI-056) and the §9.2 GUI smoke test (pytest-qt).

The Qt tests run offscreen (``QT_QPA_PLATFORM=offscreen``); settings go to a temporary INI
directory, never to the user's registry or AppData.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

from thesisim.batch.single_run import RunBundles, run_single, with_duration  # noqa: E402
from thesisim.render import video  # noqa: E402
from thesisim.render.scene import load_scene  # noqa: E402
from thesisim.sensors.suite import default_sensor_suite  # noqa: E402

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> RunBundles:
    return run_single(with_duration(default_sensor_suite(), 20.0), tmp_path_factory.mktemp("gv"))


def _digests(path: Path) -> dict[str, str]:
    return {
        p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in path.rglob("*")
        if p.is_file()
    }


@pytest.fixture
def window(qtbot, run: RunBundles, tmp_path: Path):  # type: ignore[no-untyped-def]
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "ini"))
    from thesisim.gui.app import create_window

    w = create_window(tmp_path / "gui_runs", run.root, onboarding=False)
    qtbot.addWidget(w)
    w.resize(1400, 900)
    w.show()
    yield w
    w.project_tab.dirty = False


def _menu_action(w, text: str):  # type: ignore[no-untyped-def]
    for menu in w.menuBar().actions():
        for action in menu.menu().actions():
            if action.text() == text:
                return action
    raise AssertionError(f"no menu action {text!r}")


def test_headless_palette_matches_the_gui_layer_styles(run: RunBundles) -> None:
    from thesisim.gui import layers, theme

    assert {k: v.lower() for k, v in theme.OKABE_ITO.items()} == {
        k: v.lower() for k, v in video.CATEGORY_COLORS.items()
    }
    assert theme.SEGMENT_COLORS == video.SEGMENT_COLORS
    assert layers.ELLIPSE_SCALE == video.ELLIPSE_SCALE
    assert len(theme.SYMBOLS) == len(video.SYMBOLS)
    for category in video.CATEGORY_COLORS:
        for k in range(8):
            assert video.layer_color(category, k) == theme.layer_color(category, k).lower()
    scene = load_scene(run.sensors, run.estimation, run.evaluation, run.models, signals=False)
    gui = layers.default_styles(scene)
    looks = video.default_looks(scene)
    for name, look in looks.items():
        assert look.color == gui[name].color.lower()
        assert theme.SYMBOLS.index(gui[name].symbol) == video.SYMBOLS.index(look.symbol)
        assert look.marker_px == gui[name].marker_size
    assert set(video.default_layers(scene)) == {
        n for n, s in gui.items() if s.visible and n != layers.TRUTH
    }


def test_smoke_load_play_snapshot_and_export_a_2s_video(  # type: ignore[no-untyped-def]
    window, qtbot, tmp_path: Path, run: RunBundles
) -> None:
    """§9.2: the app loads a run, plays, toggles layers, snapshots and exports a 2 s video."""
    from thesisim.gui.video_dialog import VideoDialog
    from thesisim.gui.workers import GuiThreadGc

    w = window
    before = _digests(run.root)
    assert w.scene is not None
    w.clock.set_rate(4.0)
    w.toggle_play()
    qtbot.waitUntil(lambda: w.clock.time >= 2.0, timeout=20000)
    w.toggle_play()
    w.layers.set_style("map_pf", replace(w.styles["map_pf"], visible=False))
    snap = w.snapshot(tmp_path / "canvas.png", dpi=96)
    assert snap.stat().st_size > 1000
    _menu_action(w, "Export video…").trigger()
    dialog = w._video
    assert isinstance(dialog, VideoDialog) and dialog.isVisible()
    assert "map_pf" not in dialog.selected_layers()  # starts from the canvas selection
    dialog.start.setValue(2.0)
    dialog.end.setValue(4.0)
    dialog.fps.setValue(10)
    dialog.resolution.setCurrentText("720p")
    dialog.path.setText(str(tmp_path / "smoke.mp4"))
    assert "20 frames" in dialog.summary.text()
    spec = dialog.spec()
    assert spec.colors and all(spec.colors[n] == w.styles[n].color for n in spec.colors)
    seen: list[tuple[int, int]] = []
    dialog.export_button.click()
    assert dialog.busy and dialog._worker is not None
    dialog._worker.progress.connect(lambda d, n: seen.append((d, n)))
    qtbot.waitUntil(
        lambda: dialog.video_result is not None or dialog.error is not None, timeout=180000
    )
    assert dialog.error is None, dialog.error
    result = dialog.video_result
    assert result is not None and result.frames == 20
    assert result.path.stat().st_size > 1000 and result.sidecar.is_file()
    record = json.loads(result.sidecar.read_text(encoding="utf-8"))
    assert record["frames"]["count"] == 20 and record["spec"]["resolution"] == "720p"
    assert record["evidence_label"] == "E0"
    assert seen and seen[-1] == (20, 20)
    # the dialog renders exactly what the headless exporter renders for the same spec
    headless = video.export_video(w.scene, spec, tmp_path / "headless.mp4")
    assert headless.frames_digest == result.frames_digest
    assert headless.sha256 == result.sha256
    qtbot.waitUntil(lambda: GuiThreadGc.instance().active == 0, timeout=10000)
    # visualization settings never change computed results (§5.1 principle 3)
    assert _digests(run.root) == before


def test_cancel_from_the_dialog_leaves_no_file(  # type: ignore[no-untyped-def]
    window, qtbot, tmp_path: Path
) -> None:
    w = window
    w.video_dialog()
    dialog = w._video
    dialog.start.setValue(0.0)
    dialog.end.setValue(20.0)
    dialog.codec.setCurrentIndex(1)  # GIF
    dialog.path.setText(str(tmp_path / "out" / "long.gif"))
    dialog.export()
    assert dialog.busy
    dialog._worker.progress.connect(lambda d, n: dialog.cancel())
    qtbot.waitUntil(
        lambda: dialog.error is not None or dialog.video_result is not None, timeout=60000
    )
    qtbot.waitUntil(lambda: not dialog.busy, timeout=10000)
    assert dialog.video_result is None and dialog.error is not None and "cancelled" in dialog.error
    out = tmp_path / "out"
    assert not out.exists() or list(out.iterdir()) == []
    # an existing file is refused unless the overwrite box is ticked
    target = tmp_path / "exists.mp4"
    target.write_bytes(b"x")
    dialog.codec.setCurrentIndex(0)
    dialog.path.setText(str(target))
    dialog.end.setValue(0.3)
    dialog.export()
    qtbot.waitUntil(
        lambda: dialog.error is not None or dialog.video_result is not None, timeout=60000
    )
    assert dialog.error is not None and "OutputExistsError" in dialog.error
    assert target.read_bytes() == b"x"
    dialog.close()
