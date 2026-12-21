"""M12 canvas performance hardening (REQ-GUI-057, §6.13): same pixels' data, less work.

The canvas now draws from the look-ahead ring buffer and sets an item's data only when what
it shows changes. These tests prove that a canvas that has played, sought, restyled and
degraded shows exactly the item data a fresh canvas draws at the same time, that an
unchanged frame touches no layer item, and that published bundles never change.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

from thesisim.batch.single_run import RunBundles, run_single, with_duration  # noqa: E402
from thesisim.render.scene import PlaybackScene, load_scene  # noqa: E402
from thesisim.sensors.suite import default_sensor_suite  # noqa: E402

pytestmark = pytest.mark.slow

ITEMS = ("trail", "head", "ellipse", "vector", "cloud", "nodes")


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> RunBundles:
    return run_single(with_duration(default_sensor_suite(), 12.0), tmp_path_factory.mktemp("cp"))


@pytest.fixture(scope="module")
def scene(run: RunBundles) -> PlaybackScene:
    return load_scene(run.sensors, run.estimation, run.evaluation, run.models, signals=False)


def _digests(path: Path) -> dict[str, str]:
    return {
        p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in path.rglob("*")
        if p.is_file()
    }


def _styles(scene: PlaybackScene) -> dict[str, Any]:
    from thesisim.gui.layers import default_styles

    styles = default_styles(scene)
    for name in ("map_pf", "pdr_ekf", "factor_graph"):
        styles[name] = replace(
            styles[name],
            ellipse="95%",
            error_vector=True,
            particles=name == "map_pf",
            fgo_nodes=name == "factor_graph",
            display="points+line" if name == "pdr_ekf" else styles[name].display,
        )
    return styles


def _data(item: Any) -> tuple[np.ndarray, np.ndarray]:
    x, y = item.getData()
    return (
        np.asarray([] if x is None else x, dtype=float),
        np.asarray([] if y is None else y, dtype=float),
    )


def _state(canvas: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, items in canvas._layers.items():
        for attr in ITEMS:
            item = getattr(items, attr)
            out[f"{name}.{attr}"] = _data(item)
            if attr == "trail" and len(out[f"{name}.{attr}"][0]):
                opts = item.opts
                out[f"{name}.trail.opts"] = (
                    opts["symbol"],
                    opts["pen"].color().name() if opts["pen"] is not None else None,
                    opts["pen"].widthF() if opts["pen"] is not None else None,
                    opts["symbolSize"],
                )
    out["truth.pen"] = canvas._truth.opts["pen"].widthF()
    out["avatar"] = _data(canvas._avatar)
    out["heading"] = _data(canvas._heading)
    out["mode"] = canvas._mode.textItem.toPlainText()
    return out


def _assert_same(a: dict[str, Any], b: dict[str, Any]) -> None:
    assert a.keys() == b.keys()
    for key, value in a.items():
        if isinstance(value, tuple) and value and isinstance(value[0], np.ndarray):
            for left, right in zip(value, b[key], strict=True):
                np.testing.assert_array_equal(left, right, err_msg=key)
        else:
            assert value == b[key], key


def _fresh(scene: PlaybackScene, t: float, styles: dict[str, Any], decimate: int) -> Any:
    from thesisim.gui.canvas import SceneCanvas

    canvas = SceneCanvas()
    canvas.set_scene(scene)
    canvas.decimate = decimate
    canvas.render_at(t, styles, [n for n, s in styles.items() if s.visible])
    return canvas


def test_played_canvas_shows_what_a_fresh_canvas_draws(qtbot, scene, run) -> None:  # type: ignore[no-untyped-def]
    from thesisim.gui.canvas import SceneCanvas

    before = _digests(run.root)
    styles = _styles(scene)
    canvas = SceneCanvas()
    qtbot.addWidget(canvas)
    canvas.set_scene(scene)
    checks = 0
    plan = [(t, 1) for t in np.arange(0.0, 6.0, 1 / 30)]
    plan += [(t, 2) for t in np.arange(6.0, 8.0, 1 / 30)]  # degraded: decimated trails
    plan += [(3.0, 1), (11.5, 1), (2.0, 4)]  # seeks back and forth
    for i, (t, decimate) in enumerate(plan):
        if i == 100:  # a style edit mid-playback, then hide and show a layer
            styles["pdr_only"] = replace(styles["pdr_only"], trail_s=None, color="#123456")
        if i == 120:
            styles["pdr_ukf"] = replace(styles["pdr_ukf"], visible=False)
        if i == 140:
            styles["pdr_ukf"] = replace(styles["pdr_ukf"], visible=True, ellipse="1σ")
        canvas.decimate = decimate
        visible = [n for n, s in styles.items() if s.visible]
        canvas.render_at(float(t), styles, visible)
        if i % 37 == 0 or i >= len(plan) - 3:
            reference = _fresh(scene, float(t), styles, decimate)
            _assert_same(_state(canvas), _state(reference))
            reference.deleteLater()
            checks += 1
    assert checks >= 10
    assert canvas.buffer is not None and canvas.buffer.hits > 0  # the look-ahead was used
    assert _digests(run.root) == before  # visualization never changes a result (§5.1 p3)


def test_an_unchanged_frame_touches_no_layer_item(qtbot, scene, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import pyqtgraph as pg

    from thesisim.gui.canvas import SceneCanvas

    styles = _styles(scene)
    canvas = SceneCanvas()
    qtbot.addWidget(canvas)
    canvas.set_scene(scene)
    visible = [n for n, s in styles.items() if s.visible]
    canvas.render_at(5.0, styles, visible)
    calls: list[str] = []
    for cls in (pg.PlotDataItem, pg.ScatterPlotItem):
        original = cls.setData

        def spy(self: Any, *args: Any, _o: Any = original, **kwargs: Any) -> Any:
            calls.append(type(self).__name__)
            return _o(self, *args, **kwargs)

        monkeypatch.setattr(cls, "setData", spy)
    monkeypatch.setattr(pg.PlotDataItem, "setPen", lambda *a, **k: calls.append("setPen"))
    canvas.render_at(5.0, styles, visible)  # same playhead: nothing to change
    assert calls == []
    canvas.render_at(5.0 + 1e-6, styles, visible)  # no layer has a new output in 1 µs
    assert "setPen" not in calls and len(calls) <= 2  # at most the avatar and heading


def test_canvas_stops_its_producer_thread(qtbot, scene) -> None:  # type: ignore[no-untyped-def]
    from thesisim.gui.canvas import SceneCanvas

    canvas = SceneCanvas()
    canvas.set_scene(scene)
    first = canvas.buffer
    assert first is not None and first._thread is not None
    canvas.set_scene(scene)  # a new scene replaces the buffer and stops the old producer
    assert first._thread is None and canvas.buffer is not first
    second = canvas.buffer
    assert second is not None
    canvas.deleteLater()
    qtbot.waitUntil(lambda: second._thread is None, timeout=5000)
