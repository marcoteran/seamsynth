"""M11 deterministic offscreen video export (REQ-GUI-056): headless tests, no Qt.

Small frames (320×180 or 640×360) and a 2 s range keep the tests fast; the run is one short
``run_single`` shared by the module.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from thesisim.batch.single_run import RunBundles, run_single, with_duration
from thesisim.core.errors import ConfigError, OutputExistsError
from thesisim.render import video
from thesisim.render.scene import PlaybackScene, load_scene
from thesisim.render.video import (
    BADGE_COLOR,
    STATEMENT,
    FrameRenderer,
    VideoCancelled,
    VideoSpec,
    default_layers,
    export_video,
    frame_count,
    frame_sha256,
    frame_state,
    frame_times,
    frames_digest,
    sidecar_path,
)
from thesisim.sensors.suite import default_sensor_suite

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[3]
SMALL = (320, 180)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> RunBundles:
    return run_single(with_duration(default_sensor_suite(), 20.0), tmp_path_factory.mktemp("vid"))


@pytest.fixture(scope="module")
def scene(run: RunBundles) -> PlaybackScene:
    return load_scene(run.sensors, run.estimation, run.evaluation, run.models, signals=False)


def _spec(**changes: object) -> VideoSpec:
    values: dict[str, object] = dict(start_s=4.0, end_s=6.0, fps=10, size_px=SMALL)
    values.update(changes)
    return VideoSpec(**values)  # type: ignore[arg-type]


def _digests(path: Path) -> dict[str, str]:
    return {
        p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in path.rglob("*")
        if p.is_file()
    }


def _frame_digest(scene: PlaybackScene, spec: VideoSpec, order: list[int] | None = None) -> str:
    renderer = FrameRenderer(scene, spec)
    ks = list(range(len(renderer.times))) if order is None else order
    hashes = {k: frame_sha256(renderer.render_index(k)) for k in ks}
    renderer.close()
    return frames_digest([hashes[k] for k in sorted(hashes)])


# ---------------------------------------------------------------- time grid
def test_frame_times_come_from_simulation_time_with_an_exclusive_end() -> None:
    assert frame_count(0.0, 2.0, 1.0, 10) == 20  # 2 s at 1x and 10 fps
    assert frame_count(0.0, 2.0, 2.0, 10) == 10  # 2x: half the frames, same range
    assert frame_count(0.0, 2.0, 0.5, 10) == 40
    assert frame_count(0.0, 2.0, 1.0, 30) == 60
    assert frame_count(0.0, 2.05, 1.0, 10) == 21  # a partial last step still gets its frame
    assert frame_count(0.0, 0.01, 1.0, 10) == 1
    times = frame_times(4.0, 6.0, 1.0, 10)
    assert len(times) == 20 and times[0] == 4.0 and times[-1] < 6.0
    np.testing.assert_allclose(times, 4.0 + np.arange(20) * 0.1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.diff(frame_times(0.0, 8.0, 4.0, 10)), 0.4, atol=1e-12)
    with pytest.raises(ConfigError):
        frame_count(2.0, 2.0, 1.0, 10)


def test_spec_validation() -> None:
    assert VideoSpec().size == (1280, 720)
    assert VideoSpec(resolution="1080p").size == (1920, 1080)
    assert VideoSpec(resolution="4K").size == (3840, 2160)
    for bad in (
        dict(size_px=(321, 180)),  # yuv420p needs even sizes
        dict(start_s=3.0, end_s=3.0),
        dict(rate=32.0),
        dict(fps=0),
        dict(codec="gif", fps=60),
        dict(colors={"pdr_only": "red"}),
        dict(panels=("error", "error")),
        dict(codec="avi"),
    ):
        with pytest.raises(ValidationError):
            VideoSpec(**bad)  # type: ignore[arg-type]
    spec = _spec(panels=("error", "nees"), ellipse="2σ", colors={"pdr_only": "#123456"})
    assert VideoSpec.model_validate_json(json.dumps(spec.model_dump(mode="json"))) == spec


def test_range_and_layers_are_checked_against_the_run(scene: PlaybackScene) -> None:
    with pytest.raises(ConfigError):
        FrameRenderer(scene, _spec(end_s=scene.end + 1.0))
    with pytest.raises(ConfigError):
        FrameRenderer(scene, _spec(layers=("no_such_layer",)))
    defaults = default_layers(scene)
    assert defaults and not any(scene.tracks[n].oracle or scene.tracks[n].probe for n in defaults)
    whole = FrameRenderer(scene, _spec(start_s=None, end_s=None))
    assert whole.t0 == scene.start and whole.t1 == scene.end
    assert len(whole.times) == frame_count(scene.start, scene.end, 1.0, 10)
    whole.close()


# ---------------------------------------------------------------- the frame shows the state at t
def test_frame_state_is_the_sample_and_hold_scene_state(scene: PlaybackScene) -> None:
    layers = default_layers(scene)
    for t in (4.0, 4.004, 5.37, 9.999):
        state = frame_state(scene, t, layers)
        k = scene.truth.index_at(t)
        assert state.truth_index == k and scene.truth.time[k] <= t
        np.testing.assert_array_equal(state.truth_xy, scene.truth.xy[k])
        assert state.segment == scene.truth.segment[k]
        for name in layers:
            track, layer = scene.tracks[name], state.layers[name]
            assert layer.index == track.index_at(t)
            if layer.head is not None:
                np.testing.assert_array_equal(layer.head, track.xy[layer.index])
                assert track.time[layer.index] <= t
            assert np.all(np.isfinite(layer.trail))


def test_the_drawn_truth_marker_is_at_the_truth_position_at_t(scene: PlaybackScene) -> None:
    spec = _spec(size_px=(640, 360))
    renderer = FrameRenderer(scene, spec)
    for k in (0, 7, 19):
        t = float(renderer.times[k])
        frame = renderer.render_index(k)
        truth = scene.truth.xy[scene.truth.index_at(t)]
        x, y = renderer.avatar.get_data()
        assert (float(x[0]), float(y[0])) == (float(truth[0]), float(truth[1]))  # type: ignore[index]
        px, py = renderer.map.transData.transform(truth)
        col, row = int(px), renderer.height - 1 - int(py)
        assert tuple(frame[row, col]) == (255, 255, 255)  # the avatar's white centre
        for name in renderer.layers:
            head = renderer.state(t).layers[name].head
            data = renderer.artists[name].head.get_data()
            if head is None:
                assert len(data[0]) == 0  # type: ignore[arg-type]
            else:
                assert float(data[0][0]) == float(head[0])  # type: ignore[index]
        assert renderer.playheads[0].get_xdata()[0] == t  # type: ignore[index]
    renderer.close()


def test_every_frame_carries_the_synthetic_badge(scene: PlaybackScene) -> None:
    badge = np.array([int(BADGE_COLOR[i : i + 2], 16) for i in (1, 3, 5)])
    for spec in (_spec(), _spec(legend=False, time_overlay=False, panels=())):
        renderer = FrameRenderer(scene, spec)
        for k in range(len(renderer.times)):
            frame = renderer.render_index(k)
            corner = frame[: frame.shape[0] // 10, frame.shape[1] // 2 :].astype(int)
            close = np.abs(corner - badge).sum(axis=2) < 30
            assert close.sum() > 50, f"frame {k} lacks the badge"
        renderer.close()


# ---------------------------------------------------------------- determinism
def test_frames_are_identical_across_renders_orders_and_processes(scene: PlaybackScene) -> None:
    spec = _spec(panels=("error", "nees"), ellipse="95%")
    first = _frame_digest(scene, spec)
    assert _frame_digest(scene, spec) == first
    assert _frame_digest(scene, spec, order=list(range(19, -1, -1))) == first
    lone = FrameRenderer(scene, spec)
    sequence = FrameRenderer(scene, spec)
    seq = [frame_sha256(sequence.render_index(k)) for k in range(20)]
    assert frame_sha256(lone.render(float(lone.times[13]))) == seq[13]
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from thesisim.render.scene import load_scene\n"
        "from thesisim.render.video import VideoSpec, FrameRenderer, frame_sha256\n"
        "b = [Path(p) for p in sys.argv[1:5]]\n"
        "scene = load_scene(b[0], b[1], b[2], b[3], signals=False)\n"
        "spec = VideoSpec.model_validate_json(sys.argv[5])\n"
        "r = FrameRenderer(scene, spec)\n"
        "print(json.dumps([frame_sha256(r.render_index(k)) for k in (0, 13, 19)]))\n"
    )
    bundles = scene.bundles
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            *(str(bundles[k]) for k in ("sensors", "estimation", "evaluation", "models")),
            spec.model_dump_json(),
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "04_codebase/src")},
    )
    assert json.loads(out.stdout) == [seq[0], seq[13], seq[19]]


def test_wall_clock_and_progress_speed_cannot_change_the_output(
    scene: PlaybackScene, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time as real_time

    spec = _spec()
    base = export_video(scene, spec, tmp_path / "base.mp4")
    ticks = iter(np.random.default_rng(1).uniform(0, 1e6, 10_000).tolist())
    monkeypatch.setattr(video.time, "perf_counter", lambda: next(ticks))
    calls: list[tuple[int, int]] = []

    def slow(done: int, total: int) -> None:
        calls.append((done, total))
        real_time.sleep(0.03 if done % 3 else 0.0)

    other = export_video(scene, spec, tmp_path / "slow.mp4", progress=slow)
    assert calls == [(k, 20) for k in range(1, 21)]
    assert other.frames == base.frames == 20
    assert other.frames_digest == base.frames_digest
    assert other.sha256 == base.sha256
    assert (tmp_path / "slow.mp4").read_bytes() == (tmp_path / "base.mp4").read_bytes()


# ---------------------------------------------------------------- encoders and files
def test_mp4_is_h264_bit_identical_and_has_a_sidecar(
    scene: PlaybackScene, run: RunBundles, tmp_path: Path
) -> None:
    import imageio_ffmpeg  # type: ignore[import-untyped]

    before = _digests(run.root)
    spec = _spec()
    a = export_video(scene, spec, tmp_path / "a.mp4")
    b = export_video(scene, spec, tmp_path / "b.mp4")
    assert (tmp_path / "a.mp4").read_bytes() == (tmp_path / "b.mp4").read_bytes()
    assert a.sha256 == b.sha256 == hashlib.sha256((tmp_path / "a.mp4").read_bytes()).hexdigest()
    n, secs = imageio_ffmpeg.count_frames_and_secs(str(tmp_path / "a.mp4"))
    assert n == 20 and secs == pytest.approx(2.0, abs=0.11)
    probe = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(tmp_path / "a.mp4")],
        capture_output=True,
        text=True,
        check=False,
    ).stderr
    assert "h264" in probe and "yuv420p" in probe and "320x180" in probe
    record = json.loads(sidecar_path(tmp_path / "a.mp4").read_text(encoding="utf-8"))
    assert record["evidence_label"] == "E0" and record["statement"] == STATEMENT
    assert record["frames"]["count"] == 20 and len(record["frames"]["sha256"]) == 20
    assert record["frames"]["end_inclusive"] is False
    assert record["frames"]["digest"] == a.frames_digest
    assert record["output"] == dict(name="a.mp4", sha256=a.sha256, size_bytes=a.size_bytes)
    assert record["encoding"]["encoder"] == "libx264" and record["encoding"]["ffmpeg"]["version"]
    assert set(record["sources"]) == {"sensors", "models", "estimation", "evaluation"}
    for entry in record["sources"].values():
        assert len(entry["run_manifest_sha256"]) == 64 and entry["artifact_hashes"]
    assert VideoSpec.model_validate_json(json.dumps(record["spec"])) == spec
    assert "not tested" in record["determinism"]
    # sidecars of identical exports differ only in the output name
    other = json.loads(sidecar_path(tmp_path / "b.mp4").read_text(encoding="utf-8"))
    other["output"]["name"] = "a.mp4"
    assert other == record
    # visualization settings never change computed results (§5.1 principle 3)
    assert _digests(run.root) == before


def test_gif_is_bit_identical_with_the_frame_count_and_delay(
    scene: PlaybackScene, tmp_path: Path
) -> None:
    from PIL import Image

    spec = _spec(codec="gif")
    a = export_video(scene, spec, tmp_path / "a.gif")
    export_video(scene, spec, tmp_path / "b.gif")
    assert (tmp_path / "a.gif").read_bytes() == (tmp_path / "b.gif").read_bytes()
    with Image.open(tmp_path / "a.gif") as image:
        assert image.n_frames == 20 and image.size == SMALL
        assert image.info["duration"] == 100
    assert a.frames_digest == _frame_digest(scene, spec)
    record = json.loads(sidecar_path(tmp_path / "a.gif").read_text(encoding="utf-8"))
    assert record["encoding"]["codec"] == "gif" and record["encoding"]["frame_delay_ms"] == 100


def test_overwrite_is_refused_unless_confirmed(scene: PlaybackScene, tmp_path: Path) -> None:
    spec = _spec(end_s=4.5)
    path = tmp_path / "clip.mp4"
    first = export_video(scene, spec, path)
    with pytest.raises(OutputExistsError):
        export_video(scene, spec, path)
    sidecar_path(path).unlink()
    with pytest.raises(OutputExistsError):  # the video alone also blocks
        export_video(scene, spec, path)
    path.unlink()
    sidecar_path(path).write_text("{}", encoding="utf-8")
    with pytest.raises(OutputExistsError):  # and so does a stray sidecar
        export_video(scene, spec, path)
    again = export_video(scene, spec, path, overwrite=True)
    assert again.sha256 == first.sha256
    assert json.loads(sidecar_path(path).read_text(encoding="utf-8"))["frames"]["count"] == 5
    with pytest.raises(ConfigError):
        export_video(scene, spec, tmp_path / "clip.gif")  # suffix must match the codec
    assert sorted(p.name for p in tmp_path.iterdir()) == ["clip.mp4", "clip.mp4.json"]


@pytest.mark.parametrize("codec", ["mp4", "gif"])
def test_cancellation_leaves_no_partial_output(
    scene: PlaybackScene, tmp_path: Path, codec: str
) -> None:
    spec = _spec(codec=codec)
    seen: list[int] = []
    with pytest.raises(VideoCancelled):
        export_video(
            scene,
            spec,
            tmp_path / f"cancel.{codec}",
            progress=lambda done, total: seen.append(done),
            cancelled=lambda: len(seen) >= 5,
        )
    assert seen == [1, 2, 3, 4, 5]
    assert list(tmp_path.iterdir()) == []  # neither the video, the sidecar nor a work folder


def test_cli_video_command(run: RunBundles, tmp_path: Path) -> None:
    command = [sys.executable, "-m", "thesisim", "video", str(run.root)]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "04_codebase/src")}
    out = tmp_path / "cli.gif"
    done = subprocess.run(
        [*command, "--out", str(out), "--start", "4", "--end", "4.5", "--fps", "10"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "SYNTHETIC video (E0)" in done.stdout and out.is_file()
    record = json.loads(sidecar_path(out).read_text(encoding="utf-8"))
    assert record["frames"]["count"] == 5 and record["spec"]["codec"] == "gif"
    again = subprocess.run(
        [*command, "--out", str(out), "--start", "4", "--end", "4.5", "--fps", "10"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
        check=False,
    )
    assert again.returncode == 2 and "exists" in again.stderr  # overwrite refused
    bad = subprocess.run(
        [*command, "--out", str(tmp_path / "x.avi")],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
        check=False,
    )
    assert bad.returncode == 2 and "Invalid video settings" in bad.stderr


def test_missing_h264_is_reported_not_switched(
    scene: PlaybackScene, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert video.h264_available()  # the pinned imageio-ffmpeg build ships libx264
    monkeypatch.setattr(video, "h264_available", lambda: False)
    with pytest.raises(ConfigError, match="libx264"):
        export_video(scene, _spec(), tmp_path / "x.mp4")
    assert list(tmp_path.iterdir()) == []
