"""Independent semantic, crossing-time and deterministic truth-export checks."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from thesisim.cli import main
from thesisim.core.config import PresentationConfig, save_project
from thesisim.core.errors import ConfigError, OutputExistsError, PlanningError
from thesisim.io.trajectory import write_trajectory
from thesisim.pedestrian.device import (
    DeviceProject,
    default_device,
    load_device_project,
    schedule_device,
)
from thesisim.pedestrian.doors import DoorPortal, world_portals
from thesisim.pedestrian.gait import default_gait, schedule_gait
from thesisim.pedestrian.motion import MotionConfig, schedule_motion
from thesisim.pedestrian.posture import default_posture, schedule_posture
from thesisim.pedestrian.route import RouteConfig
from thesisim.pedestrian.smoothing import CurvePiece, SmoothLeg, SmoothRoute, default_smoothing
from thesisim.pedestrian.trajectory import (
    _contacts,
    _time_at_distance,
    plan_trajectory,
    schedule_trajectory,
)
from thesisim.world.composition import compose_world

from test_gait import straight_posture
from test_geometry import scalar
from test_motion import fixture_config, stop


@pytest.fixture(scope="module")
def project():
    base = load_device_project()
    motion = MotionConfig(**{**base.motion.model_dump(), "sample_rate": scalar(1, "Hz")})
    return DeviceProject(**{**base.model_dump(), "motion": motion})


@pytest.fixture(scope="module")
def world(project):
    return compose_world(project.world)


@pytest.fixture(scope="module")
def plan(world, project):
    return plan_trajectory(world, project)


def path_through(points):
    return SmoothRoute(
        route=RouteConfig(waypoints=tuple(stop(str(i), p, 0) for i, p in enumerate(points))),
        smoothing=default_smoothing(),
        legs=tuple(
            SmoothLeg(start=a, end=b, pieces=() if a == b else (CurvePiece(start=a, end=b),))
            for a, b in zip(points, points[1:])
        ),
    )


@pytest.mark.parametrize(
    "points,expected",
    [
        (((-1.0, 0.0), (1.0, 0.0)), [(1.0, 1)]),
        (((1.0, 0.0), (-1.0, 0.0)), [(1.0, -1)]),
        (((-1.0, 0.0), (0.0, 0.0), (1.0, 0.0)), [(1.0, 1)]),
        (((-1.0, 0.0), (0.0, 0.0), (-1.0, 0.0)), []),
        (((-1.0, 0.0), (0.0, 0.0)), []),
        (((0.0, 0.0), (1.0, 0.0)), []),
        (((-1.0, 2.0), (1.0, 2.0)), []),
        (((-1.0, 0.0), (1.0, 0.0), (-1.0, 0.0)), [(1.0, 1), (3.0, -1)]),
    ],
)
def test_crossings_require_two_sided_finite_portal_passage(points, expected):
    portal = DoorPortal(
        building_id="A", door_id="d", center=(0.0, 0.0), normal=(1.0, 0.0), width_m=1.0
    )
    assert _contacts(path_through(points), portal) == expected


def test_ambiguous_motion_along_portal_rejected():
    portal = DoorPortal(
        building_id="A", door_id="d", center=(0.0, 0.0), normal=(1.0, 0.0), width_m=1.0
    )
    with pytest.raises(PlanningError, match="ambiguous"):
        _contacts(path_through(((0.0, -0.4), (0.0, 0.4))), portal)


def test_crossing_time_plateau_keeps_arrival_and_departure(world):
    points = ((1.0, -1.5), (6.0, -1.5), (11.0, -1.5))
    base = path_through(points)
    route = RouteConfig(
        waypoints=tuple(stop(str(i), p, 3 if i == 1 else 0) for i, p in enumerate(points))
    )
    path = base.model_copy(update={"route": route})
    posture = schedule_posture(
        world, schedule_motion(path, world.free_space(), fixture_config()), default_posture()
    )
    device = schedule_device(schedule_gait(posture, default_gait()), default_device())
    arrival = _time_at_distance(device, 5.0, departure=False)
    departure = _time_at_distance(device, 5.0, departure=True)
    assert departure - arrival == pytest.approx(3.0, abs=1e-6)
    assert device.at(arrival - 1e-4).body.route_distance_m < 5
    assert device.at(departure + 1e-4).body.route_distance_m > 5


def test_default_labels_and_crossings_match_physical_geometry(plan, world):
    first = plan.at(0)
    assert first.building_id == "A"
    assert first.segment_label == "indoor_A"
    assert first.activity_label == "seated"
    assert first.device.body.dwell
    assert plan.at(plan.duration_s).building_id == "B"
    assert len(plan.crossings) == 9
    portals = {p.key: p for p in world_portals(world)}
    for crossing in plan.crossings:
        portal = portals[(crossing.building_id, crossing.door_id)]
        sample = plan.at(crossing.time_s)
        assert math.dist(sample.device.body.position_enu_m[:2], crossing.position_enu_m) < 1e-7
        before = plan.at(crossing.time_s - 1e-3).device.body.position_enu_m[:2]
        after = plan.at(crossing.departure_time_s + 1e-3).device.body.position_enu_m[:2]
        assert portal.side(before) * portal.side(after) < 0
        assert np.sign(portal.side(after) - portal.side(before)) == crossing.direction
    entrance = next(e for e in plan.crossings if e.door_id == "A-entrance")
    assert "transition-A" in plan.at(entrance.time_s).zone_ids
    assert plan.at(entrance.time_s).segment_label == "transition_A"
    from thesisloc.simulation.scenario import Segment

    for time in np.linspace(0, plan.duration_s, 100):
        assert Segment(plan.at(float(time)).segment_label)
    assert plan.at(entrance.time_s + 20).building_id is None
    assert first.device == plan.device.at(0)


def test_no_crossings_and_sample_grid(world):
    device = schedule_device(
        schedule_gait(straight_posture(world, rate=2), default_gait()), default_device()
    )
    plan = schedule_trajectory(world, device)
    assert plan.crossings == ()
    assert [s.device.body.time_s for s in plan.samples()] == [i / 2 for i in range(15)]


def test_export_roundtrip_hashes_schemas_and_byte_determinism(tmp_path, project, plan):
    one = write_trajectory(project, output_root=tmp_path, run_id="one")
    displayed = project.model_copy(
        update={"presentation": PresentationConfig(playback_rate=4.0, theme="dark")}
    )
    two = write_trajectory(displayed, output_root=tmp_path, run_id="two")
    for name in ("truth.parquet", "steps.parquet", "crossings.parquet", "carrying_events.parquet"):
        assert (one / name).read_bytes() == (two / name).read_bytes()
    truth = pq.read_table(one / "truth.parquet")
    assert truth.num_rows == math.floor(plan.duration_s) + 1
    assert truth.schema.metadata[b"thesisim.evidence_label"] == b"E0"
    assert truth.column("time_s").to_pylist() == list(range(truth.num_rows))
    assert truth.column("body_position_enu_m")[0].as_py() == list(
        plan.at(0).device.body.position_enu_m
    )
    crossings = pq.read_table(one / "crossings.parquet")
    assert crossings.column("time_s").to_pylist() == [e.time_s for e in plan.crossings]
    assert pq.read_table(one / "carrying_events.parquet").num_rows == 0
    manifest = json.loads((one / "run_manifest.json").read_text())
    assert (one / "data_card.yaml").exists()
    assert manifest["evidence_label"] == "E0" and not manifest["registered_experiment"]
    assert len(manifest["git_commit"]) == 40
    for name, checksum in manifest["artifact_sha256"].items():
        assert hashlib.sha256((one / name).read_bytes()).hexdigest() == checksum
    assert load_device_project(one / "project.thesisim.yaml") == project
    with pytest.raises(OutputExistsError):
        write_trajectory(project, output_root=tmp_path, run_id="one")
    assert not list(tmp_path.glob(".incomplete-*"))


def test_export_rejects_paths_limits_and_preserves_failed_work(tmp_path, project, monkeypatch):
    import thesisim.io.trajectory as io

    for run_id in ("../outside", "a/b", "with space"):
        with pytest.raises(ConfigError, match="run_id"):
            write_trajectory(project, output_root=tmp_path, run_id=run_id)
    for limit in (0, True, -1):
        with pytest.raises(ConfigError, match="max_samples"):
            write_trajectory(project, output_root=tmp_path, max_samples=limit)
    with pytest.raises(ConfigError, match="max_samples"):
        write_trajectory(project, output_root=tmp_path, max_samples=1)
    with pytest.raises(ConfigError, match="restricted"):
        write_trajectory(project, output_root=Path("04_codebase/results/sim/metrics"))

    def fail(*args, **kwargs):
        raise OSError("injected writer failure")

    monkeypatch.setattr(io, "_write_table", fail)
    with pytest.raises(ConfigError, match="incomplete files preserved"):
        write_trajectory(project, output_root=tmp_path, run_id="failed")
    assert not (tmp_path / "failed").exists()
    assert len(list(tmp_path.glob(".incomplete-failed-*"))) == 1


def test_truth_cli(tmp_path, project, capsys):
    path = tmp_path / "project.yaml"
    save_project(project, path)
    assert (
        main(["route", "truth", str(path), "--output-root", str(tmp_path), "--run-id", "cli"]) == 0
    )
    assert "SYNTHETIC trajectory truth (E0)" in capsys.readouterr().out
    assert main(["route", "truth", str(path), "--max-samples", "0"]) == 2


def test_supplied_world_must_certify_the_route(world, plan):
    with pytest.raises(PlanningError, match="walking space"):
        schedule_trajectory(world.model_copy(update={"buildings": ()}), plan.device)


def test_stream_writer_has_fixed_groups_and_no_dropped_boundary_row(tmp_path):
    import pyarrow as pa
    from thesisim.io.trajectory import _write_table

    path = tmp_path / "groups.parquet"
    count = _write_table(
        path, pa.schema([("index", pa.int64())]), ({"index": i} for i in range(4097))
    )
    assert count == 4097
    metadata = pq.read_metadata(path)
    assert [metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)] == [4096, 1]
    assert pq.read_table(path).column("index").to_pylist() == list(range(4097))
