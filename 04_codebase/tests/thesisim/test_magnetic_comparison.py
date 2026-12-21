"""Conditional orientation conventions, archive admission and report provenance."""

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from thesisim.core.errors import ConfigError
from thesisim.io.bundle import EngineeringBundle
from thesisim.magnetic import comparison
from thesisim.magnetic.project import load_magnetic_project


def test_components_known_android_tilts_and_legacy_difference():
    sensor = np.zeros((3, 10))
    sensor[:, 1:4] = [3.0, 4.0, 12.0]
    sensor[1, 8] = 90.0
    sensor[2, 9] = 90.0
    android, legacy = comparison.magnetic_components(sensor)
    np.testing.assert_allclose(android[:, 0], 13.0)
    np.testing.assert_allclose(android[:, 2], [12.0, -4.0, -3.0], atol=1e-12)
    np.testing.assert_allclose(legacy[:, 2], [12.0, -3.0, 4.0], atol=1e-12)
    np.testing.assert_allclose(np.sum(android[:, 1:] ** 2, axis=1), 169.0)
    with pytest.raises(ConfigError):
        comparison.magnetic_components(np.zeros((1, 9)))
    with pytest.raises(ConfigError):
        comparison.distribution_summary(np.empty((0, 3)), "empty", "E0")


def test_checksum_failure_precedes_output(tmp_path):
    archive = tmp_path / "wrong.zip"
    archive.write_bytes(b"wrong")
    with pytest.raises(ConfigError, match="checksum"):
        comparison.compare_magnetic_archive(
            load_magnetic_project(), archive, output_root=tmp_path, run_id="bad"
        )
    assert not (tmp_path / "bad").exists()


def test_comparison_fixture_full_bundle(tmp_path, monkeypatch):
    archive = tmp_path / "fixture.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for split, count in (("lines", 270), ("tests", 11)):
            for i in range(count):
                z.writestr(
                    f"fixture/{split}/{i}.txt",
                    "0 3 4 12 0 0 0 0 0 0\n100 3 4 12 0 0 0 0 10 20\n<1>\n0 0 0 0.001 0 1\n",
                )
    manifest = tmp_path / "08_evidence/manifests/ujiindoorloc_mag.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                name="Synthetic unit-test fixture, not real UJI data",
                source_record="fixture",
                license="fixture",
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(comparison, "repository_root", lambda: tmp_path)

    def bundle(*args, **kwargs):
        kwargs["extra_sources"] = ()
        return EngineeringBundle(*args, **kwargs)

    monkeypatch.setattr(comparison, "EngineeringBundle", bundle)
    result = comparison.compare_magnetic_archive(
        load_magnetic_project(), archive, output_root=tmp_path / "outputs", run_id="comparison"
    )
    summary = json.loads((result / "summary.json").read_text())
    assert summary["reference_trajectory_counts"] == {"train": 270, "test": 11}
    assert len(summary["rows"]) == 15
    assert summary["fitted_parameters"] == []
    assert (result / "distributions.png").stat().st_size > 1000
    manifest = json.loads((result / "run_manifest.json").read_text())
    assert manifest["evidence_label"] == "E0" and not manifest["verified"]
    data = np.load(result / "synthetic_grid.npz")
    assert set(data.files) == {"position_enu_m", "field_enu_ut"}
    assert not list(Path(result).glob("parse-*"))
