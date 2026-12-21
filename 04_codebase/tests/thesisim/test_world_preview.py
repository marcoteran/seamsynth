"""Static rendering and E0 bundle integrity; no frozen outputs or evidence upgrades."""

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from thesisim.cli import main
from thesisim.core.errors import ConfigError, OutputExistsError
from thesisim.io.preview import repository_root, write_world_preview
from thesisim.render.world import render_world
from thesisim.world.composition import compose_world
from thesisim.world.project import load_world_project


def test_bundle_manifest_hashes_and_no_overwrite(tmp_path: Path) -> None:
    project = load_world_project()
    world = compose_world(project.world)
    output = write_world_preview(project, world, output_root=tmp_path, run_id="test", dpi=60)
    manifest = json.loads((output / "run_manifest.json").read_text())
    schema = json.loads(
        (repository_root() / "docs/reproducibility/run_manifest_schema.json").read_text()
    )
    assert set(schema) <= set(manifest)
    assert manifest["evidence_label"] == manifest["evidence_target"] == "E0"
    assert manifest["verified"] is False and manifest["registered_experiment"] is False
    assert manifest["experiment_id"] == ""
    assert len(manifest["git_commit"]) == 40
    for name, expected in manifest["artifact_sha256"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == expected
    card = yaml.safe_load((output / "data_card.yaml").read_text(encoding="utf-8"))
    assert "not E4" in card["statements"][0]
    assert "S3-R1" in card["statements"][1]
    with pytest.raises(OutputExistsError):
        write_world_preview(project, world, output_root=tmp_path, run_id="test")
    second = tmp_path / "second.png"
    render_world(world, second, dpi=60)
    assert second.read_bytes() == (output / "world.png").read_bytes()
    with pytest.raises(OutputExistsError):
        render_world(world, second, dpi=60)
    with pytest.raises(ValueError, match="dpi"):
        render_world(world, tmp_path / "bad.png", dpi=1)


def test_forbidden_paths_and_interrupted_preview(tmp_path: Path) -> None:
    project = load_world_project()
    world = compose_world(project.world)
    with pytest.raises(ConfigError, match="restricted"):
        write_world_preview(project, world, output_root=repository_root() / "08_evidence")
    with pytest.raises(ConfigError, match="run_id"):
        write_world_preview(project, world, output_root=tmp_path, run_id="../unsafe")
    with pytest.raises(ConfigError, match="incomplete files preserved"):
        write_world_preview(project, world, output_root=tmp_path, run_id="failure", dpi=1)
    assert not (tmp_path / "failure").exists()
    assert len(list(tmp_path.glob(".incomplete-failure-*"))) == 1


def test_world_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["world", "validate"]) == 0
    assert "2 buildings" in capsys.readouterr().out
    assert main(["world", "schema"]) == 0
    assert "WorldConfig" in json.loads(capsys.readouterr().out)["$defs"]
    assert (
        main(["world", "render", "--output-root", str(tmp_path), "--run-id", "cli", "--dpi", "60"])
        == 0
    )
    assert main(["world", "validate", "--geojson", str(tmp_path / "cli/world.local.geojson")]) == 0
    assert main(["world", "validate", "missing.yaml"]) == 2
    assert "missing.yaml" in capsys.readouterr().err
