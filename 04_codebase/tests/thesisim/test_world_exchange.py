"""Project and editable GeoJSON round trips, including adversarial input."""

from copy import deepcopy
from pathlib import Path

import pytest

from thesisim.core.config import save_project
from thesisim.core.errors import ConfigError, GeometryError
from thesisim.io.geojson import export_geojson, import_geojson
from thesisim.world.composition import compose_world
from thesisim.world.project import load_world_project


def test_project_roundtrip_and_yaml_boundary(tmp_path: Path) -> None:
    project = load_world_project()
    destination = tmp_path / "project.yaml"
    save_project(project, destination)
    assert load_world_project(destination) == project
    destination.write_text("schema_version: 1\nschema_version: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Duplicate"):
        load_world_project(destination)


@pytest.mark.parametrize("frame", ["local_enu", "wgs84"])
def test_scene_roundtrip(frame: str) -> None:
    world = compose_world(load_world_project().world)
    restored = import_geojson(export_geojson(world, frame=frame))
    if frame == "local_enu":
        assert restored == world
    else:
        for a, b in zip(restored.buildings, world.buildings, strict=True):
            assert a.footprint.shape().equals_exact(b.footprint.shape(), 1e-6)


def test_geojson_applies_edits_and_rejects_collisions() -> None:
    world = compose_world(load_world_project().world)
    doc = export_geojson(world)
    feature = next(f for f in doc["features"] if f["id"] == "/buildings/0/access_points/0")
    feature["geometry"]["coordinates"][0] += 0.1
    assert import_geojson(doc).buildings[0].access_points[0].position[0] == 16.1
    feature["geometry"]["coordinates"] = [0, 0]
    with pytest.raises(GeometryError):
        import_geojson(doc)


@pytest.mark.parametrize("damage", ["missing", "duplicate", "unknown", "type", "unclosed", "nan"])
def test_invalid_geojson(damage: str) -> None:
    doc = export_geojson(compose_world(load_world_project().world))
    if damage == "missing":
        doc["features"].pop()
    elif damage == "duplicate":
        doc["features"].append(deepcopy(doc["features"][0]))
    elif damage == "unknown":
        doc["features"][0]["id"] = "/config/seed"
    elif damage == "type":
        doc["features"][0]["geometry"]["type"] = "Point"
    elif damage == "unclosed":
        doc["features"][0]["geometry"]["coordinates"][0].pop()
    else:
        doc["features"][0]["geometry"]["coordinates"][0][0][0] = float("nan")
    with pytest.raises(GeometryError):
        import_geojson(doc)
