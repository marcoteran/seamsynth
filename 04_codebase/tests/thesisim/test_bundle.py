"""Shared engineering output provenance, protection and interrupted-run contracts."""

import hashlib
import json

import pytest
import yaml

from thesisim.core.config import ProjectConfig
from thesisim.core.errors import ConfigError, OutputExistsError
from thesisim.io.bundle import EngineeringBundle


def test_bundle_hashes_labels_nested_products_and_no_overwrite(tmp_path):
    bundle = EngineeringBundle(
        ProjectConfig(), "test", output_root=tmp_path, run_id="test", command="pytest"
    )
    (bundle.path / "nested").mkdir()
    (bundle.path / "nested/data.txt").write_text("sample", encoding="utf-8")
    (bundle.path / "summary.json").write_text("{}", encoding="utf-8")
    result = bundle.finish(
        summary="summary.json", dataset="nested/data.txt", card={"evidence_label": "E4"}
    )
    card = yaml.safe_load((result / "data_card.yaml").read_text(encoding="utf-8"))
    manifest = json.loads((result / "run_manifest.json").read_text())
    assert card["evidence_label"] == manifest["evidence_label"] == "E0"
    assert not manifest["verified"] and not manifest["registered_experiment"]
    assert len(manifest["git_commit"]) == 40
    for name, digest in manifest["artifact_hashes"].items():
        assert hashlib.sha256((result / name).read_bytes()).hexdigest() == digest
    with pytest.raises(OutputExistsError):
        bundle.finish(summary="summary.json", dataset="nested/data.txt", card={})
    with pytest.raises(OutputExistsError):
        EngineeringBundle(
            ProjectConfig(), "test", output_root=tmp_path, run_id="test", command="pytest"
        )


def test_invalid_paths_and_partial_preservation(tmp_path):
    with pytest.raises(ConfigError):
        EngineeringBundle(
            ProjectConfig(), "test", output_root=tmp_path, run_id="../bad", command="pytest"
        )
    with pytest.raises(ConfigError):
        EngineeringBundle(
            ProjectConfig(),
            "test",
            output_root=__import__("pathlib").Path("04_codebase/results/sim"),
            command="pytest",
        )
    bundle = EngineeringBundle(
        ProjectConfig(), "test", output_root=tmp_path, run_id="partial", command="pytest"
    )
    with pytest.raises(ConfigError):
        bundle.finish(summary="../absent", dataset="project.thesisim.yaml", card={})
    assert bundle.path.is_dir() and bundle.path.name.startswith(".incomplete-")
    assert not bundle.destination.exists()
