"""Continuous survey geometry, clocks, RF state persistence and split fragments."""

import csv
import hashlib
import json
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
from shapely import Point

from thesisim.cli import main
from thesisim.core.config import save_project
from thesisim.core.errors import ConfigError, PlanningError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.rng import RandomStreams
from thesisim.radiomap.design import SplitConfig, reference_points
from thesisim.radiomap.generate import write_radiomap
from thesisim.radiomap.project import (
    CollectionConfig,
    RadioMapProject,
    WalkConfig,
    as_walk_project,
    load_radiomap_project,
)
from thesisim.radiomap.walk import plan_walk
from thesisim.rf.placement import PlacementConfig, RadioLayout, place_transmitters
from thesisim.rf.propagation import make_propagation
from thesisim.rf.stochastic import RadioLink
from thesisim.world.composition import compose_world


def q(value, unit):
    return PhysicalParameter(
        value=value,
        unit=unit,
        provenance=Provenance(kind="declared_assumption", note="Synthetic walk test"),
    )


def test_static_config_hash_is_unchanged_by_optional_walking_field():
    """The old S2 hash must survive loading/reserializing a static configuration."""
    static = load_radiomap_project()
    original_fields = static.model_dump(mode="json", exclude={"presentation", "walking"})
    original_hash = hashlib.sha256(
        json.dumps(original_fields, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    assert static.computation_hash() == original_hash
    assert "walking" not in static.model_dump()
    explicit_null = RadioMapProject.model_validate_json(
        json.dumps(static.model_dump(mode="json") | {"walking": None})
    )
    assert explicit_null.computation_hash() == original_hash
    assert "walking" in as_walk_project(static).model_dump()


@pytest.fixture(scope="module")
def project():
    base = as_walk_project(load_radiomap_project())
    return RadioMapProject(
        **(
            base.model_dump()
            | {
                "radios": RadioLayout(
                    **(
                        base.radios.model_dump()
                        | {
                            "default": PlacementConfig(
                                **(
                                    base.radios.default.model_dump()
                                    | {"ble_count": 1, "wifi_count": 1}
                                )
                            )
                        }
                    )
                )
            }
        )
    )


@pytest.fixture(scope="module")
def world(project):
    return compose_world(project.world)


def test_certified_walk_replay_seed_and_analytic_clock(project, world):
    first = plan_walk(world, project)
    replay = plan_walk(world, project)
    assert first.captures == replay.captures
    assert first.motion.path.route == replay.motion.path.route
    changed = plan_walk(
        world, RadioMapProject(**(project.model_dump() | {"survey_seed": project.survey_seed + 1}))
    )
    assert changed.motion.path.route != first.motion.path.route
    samples = first.captures
    times = np.array([sample.time_s for sample in samples])
    np.testing.assert_array_equal(times, np.arange(len(times)) * project.collection.interval.value)
    xy = np.array([sample.position_enu_m for sample in samples])
    assert all(world.free_space().covers(Point(p)) for p in xy)
    assert np.all(
        np.linalg.norm(np.diff(xy, axis=0), axis=1)
        <= project.walking.motion.maximum_speed.value * np.diff(times) + 1e-10
    )
    assert all(s.speed_mps <= project.walking.motion.maximum_speed.value + 1e-10 for s in samples)
    assert all(
        abs(s.yaw_rate_radps) <= project.walking.motion.turn_rate.value + 1e-10 for s in samples
    )
    assert times[-1] <= first.motion.duration_s < times[-1] + project.collection.interval.value
    assert first.planning_attempt >= 1


def test_walk_config_and_resource_guards(project, world):
    assert as_walk_project(project) is project
    base = load_radiomap_project()
    with pytest.raises(ConfigError, match="before enabling"):
        as_walk_project(
            RadioMapProject(
                **(
                    base.model_dump()
                    | {
                        "split": SplitConfig(
                            **(base.split.model_dump() | {"method": "reference_point"})
                        )
                    }
                )
            )
        )
    with pytest.raises(ValidationError, match="samples_per_point"):
        RadioMapProject(
            **(
                project.model_dump()
                | {
                    "collection": CollectionConfig(
                        **(project.collection.model_dump() | {"samples_per_point": 2})
                    )
                }
            )
        )
    with pytest.raises(ValidationError, match="per-tick"):
        RadioMapProject(
            **(
                project.model_dump()
                | {
                    "split": SplitConfig(
                        **(project.split.model_dump() | {"method": "reference_point"})
                    )
                }
            )
        )
    with pytest.raises(ValidationError, match="if and only if"):
        RadioMapProject(**(project.model_dump() | {"walking": None}))
    with pytest.raises(ConfigError, match="continuous"):
        reference_points(world, project.survey, RandomStreams(1))
    with pytest.raises(ConfigError, match="required"):
        plan_walk(world, load_radiomap_project())
    clearance = type(project.walking.smoothing)(
        **(project.walking.smoothing.model_dump() | {"clearance": q(1e6, "m")})
    )
    empty = RadioMapProject(
        **(
            project.model_dump()
            | {"walking": WalkConfig(**(project.walking.model_dump() | {"smoothing": clearance}))}
        )
    )
    with pytest.raises(PlanningError, match="No extra-clearance"):
        plan_walk(world, empty)
    for interval, match in ((1e-5, "10000"), (1e5, "two scans")):
        altered = RadioMapProject(
            **(
                project.model_dump()
                | {
                    "collection": CollectionConfig(
                        **(project.collection.model_dump() | {"interval": q(interval, "s")})
                    )
                }
            )
        )
        with pytest.raises(ConfigError, match=match):
            plan_walk(world, altered)


def test_failed_attempts_are_bounded_and_explicit_route_is_preserved(project, world, monkeypatch):
    import thesisim.radiomap.walk as module

    resolved = plan_walk(world, project)
    fixed = RadioMapProject(
        **(
            project.model_dump()
            | {
                "walking": WalkConfig(
                    **(project.walking.model_dump() | {"route": resolved.motion.path.route})
                )
            }
        )
    )
    assert plan_walk(world, fixed).captures == resolved.captures
    original = module.plan_smooth_route
    calls = []

    def first_fails(*args):
        calls.append(args[1])
        if len(calls) == 1:
            raise PlanningError("Deliberate infeasible fixture")
        return original(*args)

    monkeypatch.setattr(module, "plan_smooth_route", first_fails)
    retry = plan_walk(world, project)
    assert retry.planning_attempt >= 2
    assert calls[0] != calls[1]
    calls.clear()
    with pytest.raises(PlanningError, match="after 1 attempt"):
        plan_walk(world, fixed)


def test_walking_bundle_persistent_rf_and_contiguous_export_fragments(
    project, world, tmp_path, monkeypatch
):
    calls = defaultdict(list)
    original = RadioLink.sample

    def tracked(self, *args, **kwargs):
        calls[self].append(float(args[0]))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RadioLink, "sample", tracked)
    path = write_radiomap(project, output_root=tmp_path, run_id="walking")
    rows = pq.read_table(path / "fingerprints.parquet").to_pylist()
    planned = plan_walk(world, project)
    assert len(rows) == len(planned.captures)
    radios = place_transmitters(world, project.radios, make_propagation(project.propagation))
    assert len(calls) == sum(len(tx.channels) for tx in radios)
    assert all(times == [s.time_s for s in planned.captures] for times in calls.values())
    for row, capture in zip(rows, planned.captures, strict=True):
        assert row["position_enu_m"][:2] == list(capture.position_enu_m)
        assert row["heading_rad"] == capture.heading_rad
        assert row["velocity_enu_mps"] == [*capture.velocity_enu_mps, 0.0]
        rotation = np.array(row["rotation_device_to_enu"]).reshape(3, 3)
        np.testing.assert_allclose(
            rotation @ row["magnetic_device_ut"], row["magnetic_enu_ut"], atol=1e-12
        )
    groups = defaultdict(set)
    fragments = defaultdict(list)
    for row in rows:
        groups[row["split_group"]].add(row["split"])
        fragments[row["burst_id"]].append(row)
    assert all(len(partitions) == 1 for partitions in groups.values())
    assert len(fragments) > 1
    for fragment in fragments.values():
        assert len({r["split"] for r in fragment}) == 1
        assert all(
            b["sample_index"] == a["sample_index"] + 1 for a, b in zip(fragment, fragment[1:])
        )
    for split in ("train", "validation", "test"):
        with (path / "exports" / split / "sequences.csv").open() as handle:
            sequences = list(csv.DictReader(handle))
        assert [r["burst_id"] for r in sequences] == [
            r["burst_id"] for r in rows if r["split"] == split
        ]
    saved = json.loads((path / "walk_plan.json").read_text())
    assert saved["captures"] == len(rows)
    assert saved["duration_s"] == planned.motion.duration_s
    replay = write_radiomap(project, output_root=tmp_path, run_id="walking_replay")
    assert (path / "fingerprints.parquet").read_bytes() == (
        replay / "fingerprints.parquet"
    ).read_bytes()


def test_cli_walk_flag(tmp_path, capsys):
    config = load_radiomap_project()
    path = tmp_path / "static.yaml"
    save_project(config, path)
    # The row guard exercises CLI selection/planning without writing a large bundle.
    assert (
        main(
            [
                "radiomap",
                "generate",
                str(path),
                "--walk",
                "--max-rows",
                "1",
                "--output-root",
                str(tmp_path),
            ]
        )
        == 2
    )
    assert "max_rows" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [path]
