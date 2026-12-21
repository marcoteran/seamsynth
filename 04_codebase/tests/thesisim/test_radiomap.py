"""Synthetic survey geometry, group isolation, physics integration and export checks."""

import csv
import hashlib
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml
from pydantic import ValidationError
from shapely import Point

from thesisim.cli import main
from thesisim.core.config import save_project
from thesisim.core.errors import ConfigError, OutputExistsError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.rng import RandomStreams
from thesisim.magnetic.field import MagneticConfig
from thesisim.radiomap.design import (
    SurveyDesign,
    SurveyPoint,
    SplitConfig,
    group_key,
    import_points,
    reference_points,
    split_groups,
)
from thesisim.radiomap.generate import write_radiomap
from thesisim.radiomap.project import (
    CollectionConfig,
    RadioMapProject,
    SurveySession,
    load_radiomap_project,
)
from thesisim.rf.config import PropagationConfig
from thesisim.rf.placement import PlacementConfig, RadioLayout, place_transmitters
from thesisim.rf.propagation import make_propagation
from thesisim.rf.stochastic import RFNoiseConfig
from thesisim.world.composition import compose_world


def q(value, unit):
    return PhysicalParameter(
        value=value,
        unit=unit,
        provenance=Provenance(kind="declared_assumption", note="Synthetic test fixture"),
    )


@pytest.fixture(scope="module")
def project():
    base = load_radiomap_project()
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
                ),
                "survey": SurveyDesign(
                    **(base.survey.model_dump() | {"method": "random", "random_count": 9})
                ),
                "propagation": PropagationConfig(
                    **(base.propagation.model_dump() | {"model": "log_distance"})
                ),
                "rf_noise": RFNoiseConfig(
                    **(
                        base.rf_noise.model_dump()
                        | {
                            f"{key}_enabled": False
                            for key in ("shadowing", "fading", "temporal", "body", "detection")
                        }
                    )
                ),
                "collection": CollectionConfig(
                    **(
                        base.collection.model_dump()
                        | {"samples_per_point": 2, "headings": base.collection.headings[:2]}
                    )
                ),
                "split": SplitConfig(**(base.split.model_dump() | {"method": "reference_point"})),
            }
        )
    )


def test_grid_random_geometry_and_seed(project):
    world = compose_world(project.world)
    first = reference_points(world, project.survey, RandomStreams(15))
    assert first == reference_points(world, project.survey, RandomStreams(15))
    assert first != reference_points(world, project.survey, RandomStreams(16))
    grid = reference_points(
        world, SurveyDesign(**(project.survey.model_dump() | {"method": "grid"})), RandomStreams(15)
    )
    assert all(world.free_space().covers(Point(p.position_enu_m[:2])) for p in (*first, *grid))
    assert all(x % 1 == y % 1 == 0 for x, y, _ in (p.position_enu_m for p in grid))


@pytest.mark.parametrize("method", ["spatial_block", "reference_point", "device", "session"])
def test_group_split_isolation_and_replay(project, method):
    config = SplitConfig(**(project.split.model_dump() | {"method": method}))
    points = tuple(
        SurveyPoint(
            id=f"rp_{i}", position_enu_m=(float(i * 5), 0.0, 1.0), provenance=q(0.0, "m").provenance
        )
        for i in range(20)
    )
    keys = tuple(
        group_key(p, config, f"phone_{i % 4}", f"session_{i % 3}") for i, p in enumerate(points)
    )
    assignment = split_groups(keys, config, RandomStreams(3))
    assert assignment == split_groups(tuple(reversed(keys)) + keys, config, RandomStreams(3))
    assert set(assignment.values()) == {"train", "validation", "test"}
    assert len(assignment) == len(set(keys))
    with pytest.raises(ConfigError, match="Too few"):
        split_groups(("only_one",), config, RandomStreams(3))
    negative = points[0].model_copy(update={"position_enu_m": (-0.1, -5.1, 1.0)})
    if method == "spatial_block":
        assert group_key(negative, config, "d", "s") == "block_-1_-2"


def test_imports_explicit_frame_hash_and_rejections(tmp_path, project):
    source = tmp_path / "points.csv"
    source.write_text("id,east_m,north_m,up_m\na,1,2,1.2\n", encoding="utf-8")
    points = import_points(source)
    assert points[0].position_enu_m == (1.0, 2.0, 1.2)
    assert hashlib.sha256(source.read_bytes()).hexdigest() in points[0].provenance.note
    geo = tmp_path / "points.geojson"
    raw = dict(
        type="FeatureCollection",
        thesisim_frame="ENU_m",
        features=[
            dict(
                type="Feature",
                properties=dict(id="a"),
                geometry=dict(type="Point", coordinates=[1.0, 2.0, 1.2]),
            )
        ],
    )
    geo.write_text(json.dumps(raw), encoding="utf-8")
    assert import_points(geo)[0].position_enu_m == points[0].position_enu_m
    del raw["thesisim_frame"]
    geo.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="ENU_m"):
        import_points(geo)
    source.write_text("id,east_m,north_m,up_m\na,NaN,2,1.2\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        import_points(source)
    with pytest.raises(ValidationError, match="unique"):
        SurveyDesign(**(project.survey.model_dump() | {"method": "custom", "custom": points * 2}))
    invalid = points[0].model_copy(update={"position_enu_m": (1e6, 1e6, 1.0)})
    with pytest.raises(ConfigError, match="body-clear"):
        reference_points(
            compose_world(project.world),
            SurveyDesign(
                **(project.survey.model_dump() | {"method": "custom", "custom": (invalid,)})
            ),
            RandomStreams(0),
        )


def test_config_validation_and_yaml_roundtrip(project, tmp_path):
    path = tmp_path / "project.yaml"
    save_project(project, path)
    assert load_radiomap_project(path) == project
    for change in (
        {"spacing": q(0.1, "m")},
        {"height": q(1.0, "s")},
        {
            "custom": (
                SurveyPoint(
                    id="a", position_enu_m=(0.0, 0.0, 1.0), provenance=q(0.0, "m").provenance
                ),
            )
        },
    ):
        with pytest.raises(ValidationError):
            SurveyDesign(**(project.survey.model_dump() | change))
    for fractions in ((0.5, 0.5, 0.5), (-0.1, 0.5, 0.6)):
        with pytest.raises(ValidationError):
            SplitConfig(**(project.split.model_dump() | {"fractions": fractions}))
    with pytest.raises(ValidationError):
        CollectionConfig(**(project.collection.model_dump() | {"headings": (q(0.0, "rad"),) * 2}))


def test_bundle_physics_splits_sessions_exports_and_replay(project, tmp_path):
    world = compose_world(project.world)
    radios = place_transmitters(world, project.radios, make_propagation(project.propagation))
    failed = next(tx for tx in radios if tx.technology == "wifi")
    shifted = next(tx for tx in radios if tx.technology == "ble")
    session = SurveySession(
        id="session_changed",
        start_time=q(86400.0, "s"),
        failed_transmitters=(failed.id,),
        power_offsets={shifted.id: q(10.0, "dB")},
    )
    project = RadioMapProject(
        **(
            project.model_dump()
            | {
                "collection": CollectionConfig(
                    **(
                        project.collection.model_dump()
                        | {"sessions": (*project.collection.sessions, session)}
                    )
                )
            }
        )
    )
    path = write_radiomap(project, output_root=tmp_path, run_id="first")
    replay = write_radiomap(project, output_root=tmp_path, run_id="replay")
    table = pq.read_table(path / "fingerprints.parquet")
    assert table.num_rows == 72
    assert table.schema.metadata[b"thesisim.evidence_label"] == b"E0"
    assert (path / "fingerprints.parquet").read_bytes() == (
        replay / "fingerprints.parquet"
    ).read_bytes()
    rows = table.to_pylist()
    for reference in {r["reference_id"] for r in rows}:
        assert len({r["split"] for r in rows if r["reference_id"] == reference}) == 1
    base_rows = {
        r["burst_id"].split("/", 1)[1] + str(r["sample_index"]): r
        for r in rows
        if r["session_id"] == "session_0"
    }
    for row in rows:
        rotation = np.array(row["rotation_device_to_enu"]).reshape(3, 3)
        np.testing.assert_allclose(
            rotation @ row["magnetic_device_ut"], row["magnetic_enu_ut"], atol=1e-12
        )
        assert np.linalg.norm(row["magnetic_device_ut"]) == pytest.approx(
            row["magnetic_magnitude_ut"]
        )
        if row["session_id"] == "session_changed":
            assert row[f"rss_{failed.id}"] is None
            original = base_rows[row["burst_id"].split("/", 1)[1] + str(row["sample_index"])]
            if original[f"rss_{shifted.id}"] is not None:
                assert row[f"rss_{shifted.id}"] == pytest.approx(original[f"rss_{shifted.id}"] + 10)
    manifest = json.loads((path / "run_manifest.json").read_text())
    assert manifest["evidence_label"] == "E0" and not manifest["verified"]
    for name, checksum in manifest["artifact_hashes"].items():
        assert hashlib.sha256((path / name).read_bytes()).hexdigest() == checksum
    card = yaml.safe_load((path / "data_card.yaml").read_text())
    assert "not E4" in card["statements"][0]
    mapping = json.loads((path / "exports/mapping.json").read_text())
    failed_column = next(
        column for column, tx_id in mapping["columns"].items() if tx_id == failed.id
    )
    for split in ("train", "validation", "test"):
        selected = [r for r in rows if r["split"] == split]
        with (path / "exports" / split / "uji.csv").open() as handle:
            exported = list(csv.DictReader(handle))
        assert len(exported) == len(selected)
        for original, converted in zip(selected, exported, strict=True):
            if original["session_id"] == "session_changed":
                assert float(converted[failed_column]) == 100
        for file in ("rss.csv", "coordinates.csv", "device.csv"):
            assert len((path / "exports" / split / file).read_text().splitlines()) == len(selected)
    with pytest.raises(OutputExistsError):
        write_radiomap(project, output_root=tmp_path, run_id="first")


def test_generation_guards_cli_and_schema(project, tmp_path, capsys):
    with pytest.raises(ConfigError, match="max_rows"):
        write_radiomap(project, output_root=tmp_path, max_rows=1)
    with pytest.raises(ConfigError, match="positive"):
        write_radiomap(project, output_root=tmp_path, max_rows=0)
    assert not list(tmp_path.iterdir())
    assert main(["radiomap", "schema"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert "survey" in schema["properties"]
    path = tmp_path / "project.yaml"
    save_project(project, path)
    assert (
        main(["radiomap", "generate", str(path), "--output-root", str(tmp_path), "--run-id", "cli"])
        == 0
    )
    assert "E0" in capsys.readouterr().out


def test_stochastic_itu_fallback_dynamic_field_and_seed_boundary(project, tmp_path):
    """Exercise the integrated stochastic path, fallback metadata and dynamic field."""
    defaults = load_radiomap_project()
    selected = RadioMapProject(
        **(
            project.model_dump()
            | {
                "survey": SurveyDesign(**(project.survey.model_dump() | {"random_count": 3})),
                "propagation": PropagationConfig(
                    **(
                        project.propagation.model_dump()
                        | {"model": "itu_p1238_style", "itu_out_of_domain": "native_fallback"}
                    )
                ),
                "rf_noise": defaults.rf_noise,
                "magnetic": MagneticConfig(
                    **(project.magnetic.model_dump() | {"modulation_fraction": q(0.5, "1")})
                ),
                "collection": CollectionConfig(
                    **(
                        project.collection.model_dump()
                        | {"headings": project.collection.headings[:1]}
                    )
                ),
            }
        )
    )
    first = write_radiomap(selected, output_root=tmp_path, run_id="stochastic")
    changed_run = RadioMapProject(**(selected.model_dump() | {"run_seed": selected.run_seed + 1}))
    second = write_radiomap(changed_run, output_root=tmp_path, run_id="separate_run_seed")
    assert (first / "fingerprints.parquet").read_bytes() == (
        second / "fingerprints.parquet"
    ).read_bytes()
    rows = pq.read_table(first / "fingerprints.parquet").to_pylist()
    assert any(
        rows[i]["magnetic_magnitude_ut"] != rows[i + 1]["magnetic_magnitude_ut"]
        for i in range(0, len(rows), 2)
    )
    regimes = set()
    for field in (first / "mean_fields").glob("*.npz"):
        with np.load(field, allow_pickle=False) as data:
            regimes.update(data["regime"])
    assert "native_fallback" in regimes
    assert (first / "qa/overview.png").stat().st_size > 10000


def test_single_split_custom_points_and_config_guards(project):
    world = compose_world(project.world)
    points = reference_points(world, project.survey, RandomStreams(1))
    custom = SurveyDesign(**(project.survey.model_dump() | {"method": "custom", "custom": points}))
    assert reference_points(world, custom, RandomStreams(999)) == points
    config = SplitConfig(**(project.split.model_dump() | {"fractions": (1.0, 0.0, 0.0)}))
    assert split_groups(("one",), config, RandomStreams(3)) == {"one": "train"}
    for changes in (
        {"carrying_modes": ()},
        {"sessions": project.collection.sessions * 2},
        {"headings": (q(7.0, "rad"),)},
    ):
        with pytest.raises(ValidationError):
            CollectionConfig(**(project.collection.model_dump() | changes))
    with pytest.raises(ValidationError):
        SurveySession(id="duplicate", start_time=q(0.0, "s"), failed_transmitters=("tx", "tx"))
    with pytest.raises(ValidationError):
        SurveyDesign(
            **(
                custom.model_dump()
                | {"custom": (points[0], points[0].model_copy(update={"id": "different"}))}
            )
        )
