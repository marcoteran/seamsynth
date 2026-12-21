"""Descriptive dataset calibration script (REQ-PRV-004) on tiny synthetic fixtures."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from thesisim.core.provenance import PhysicalParameter, Provenance

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "04_codebase/scripts/thesisim_calibrate_from_datasets.py"
WAPS = [f"WAP{i:03d}" for i in range(1, 521)]
META = [
    "LONGITUDE",
    "LATITUDE",
    "FLOOR",
    "BUILDINGID",
    "SPACEID",
    "RELATIVEPOSITION",
    "USERID",
    "PHONEID",
    "TIMESTAMP",
]


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("thesisim_calibrate_from_datasets", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _uji_csv(path: Path, detections: list[dict[str, float]]) -> None:
    lines = [",".join(WAPS + META)]
    for row in detections:
        values = [str(row.get(name, 100)) for name in WAPS]
        lines.append(
            ",".join(values + ["-7600.0", "4864900.0", "0", "1", "101", "2", "1", "1", "0"])
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _mag_file(path: Path, steps_ms: list[int], fields: list[tuple[float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stamps = np.cumsum([1_398_238_653_939, *steps_ms])
    rows = [
        f"{stamp} {mx} {my} {mz} 0.1 0.2 0.3 10.0 -30.0 -2.0"
        for stamp, (mx, my, mz) in zip(stamps, fields, strict=True)
    ]
    rows += ["<1>", f"39.99 -0.07 39.98 -0.08 0 {len(rows) - 1}"]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _tampere(root: Path, prefix: str, detections: list[dict[int, float]], z: list[float]) -> None:
    rss = [[str(row.get(column, 100)) for column in range(992)] for row in detections]
    (root / f"{prefix}_rss_21Aug17.csv").write_text(
        "\n".join(",".join(row) for row in rss) + "\n", encoding="utf-8"
    )
    coordinates = "\n".join(f"{10.0 + i},{20.0 + i},{level}" for i, level in enumerate(z))
    (root / f"{prefix}_coordinates_21Aug17.csv").write_text(coordinates + "\n", encoding="utf-8")
    devices = "\n".join(str(i + 1) for i in range(len(z)))
    (root / f"{prefix}_device_21Aug17.csv").write_text(devices + "\n", encoding="utf-8")
    (root / f"{prefix}_date_21Aug17.csv").write_text(devices + "\n", encoding="utf-8")


def _manifest(folder: Path, slug: str, local: str, extracted: str, sha: str, check: dict) -> Path:
    path = folder / f"{slug}.json"
    body = {
        "name": slug,
        "version": "fixture",
        "source_url": "https://example.invalid/fixture.zip",
        "license": "fixture",
        "sha256": sha,
        "local_path": local,
        "extracted_path": extracted,
        "verified": True,
        "verification": check,
    }
    path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    return path


@pytest.fixture
def fixture_tree(tmp_path: Path) -> tuple[Path, Path]:
    data, manifests = tmp_path / "data_root", tmp_path / "manifests"
    manifests.mkdir()
    uji = data / "data/uji/UJIndoorLoc"
    uji.mkdir(parents=True)
    _uji_csv(
        uji / "trainingData.csv",
        [{"WAP001": -50, "WAP002": -104}, {"WAP003": 0}, {}],
    )
    _uji_csv(uji / "validationData.csv", [{"WAP520": -70}, {"WAP001": -60, "WAP010": -80}])
    archive = data / "data/archives/uji.zip"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"synthetic uji archive")
    _manifest(
        manifests,
        "ujiindoorloc",
        "data/archives/uji.zip",
        "data/uji/UJIndoorLoc",
        hashlib.sha256(b"synthetic uji archive").hexdigest(),
        {"wap_features": 520, "missing_sentinel": 100, "training_rows": 3, "validation_rows": 2},
    )
    mag = data / "data/mag/UJIIndoorLoc-Mag"
    five, forty = (3.0, 4.0, 0.0), (0.0, 0.0, 40.0)
    _mag_file(mag / "lines/l1/a.txt", [100, 100, 100, 100], [five, five, forty, five, five])
    _mag_file(mag / "curves/c1/b.txt", [100, 100, 110], [five] * 4)
    _mag_file(mag / "tests/t.txt", [90, 100], [five] * 3)
    _manifest(
        manifests,
        "ujiindoorloc_mag",
        "data/archives/absent_mag.zip",
        "data/mag/UJIIndoorLoc-Mag",
        "0" * 64,
        {
            "sampling_period_s": 0.1,
            "total_files": 3,
            "training_trajectories": 2,
            "test_trajectories": 1,
        },
    )
    tampere = data / "data/tampere/FINGERPRINTING_DB"
    tampere.mkdir(parents=True)
    _tampere(tampere, "Training", [{0: -99, 1: -14}, {5: -50}], [0.0, 3.7])
    _tampere(tampere, "Test", [{0: -102}, {2: -40, 3: -30}], [7.4, 0.0])
    (data / "data/archives/tampere.zip").write_bytes(b"different bytes")
    _manifest(
        manifests,
        "tampere_crowdsourced_wifi",
        "data/archives/tampere.zip",
        "data/tampere/FINGERPRINTING_DB",
        hashlib.sha256(b"original bytes").hexdigest(),
        {
            "wap_features": 992,
            "missing_sentinel": 100,
            "observed_rss_range_db": [-99, -14],
            "training_rows": 2,
            "test_rows": 2,
        },
    )
    return data, manifests


def _snapshot(folder: Path) -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.glob("*.json")
    }


def _values(report: dict, slug: str) -> dict[str, float]:
    entry = next(item for item in report["datasets"] if item["dataset"] == slug)
    assert entry["status"] == "computed", entry
    return {key: block["value"] for key, block in entry["values"].items()}


def test_descriptive_values_on_synthetic_fixtures(script, fixture_tree, tmp_path, capsys):
    data, manifests = fixture_tree
    before = _snapshot(manifests)
    output = tmp_path / "report"
    code = script.main(
        ["--output", str(output), "--manifests", str(manifests), "--data-root", str(data)]
    )
    assert code == 0
    assert _snapshot(manifests) == before  # manifests are read only
    report = json.loads((output / "calibration_report.json").read_text(encoding="utf-8"))
    assert report["changes_defaults"] is False and report["changes_presets"] is False
    assert "changes NO thesisim default and NO preset" in report["header"]
    page = (output / "calibration_report.md").read_text(encoding="utf-8")
    assert "changes NO thesisim default and NO preset" in page and "E0" in page

    uji = _values(report, "ujiindoorloc")
    assert uji["wap_columns"] == 520
    assert uji["training_rows"] == 3 and uji["validation_rows"] == 2
    assert uji["missing_sentinel_count"] == 5 * 520 - 6
    assert uji["missing_fraction"] == pytest.approx((5 * 520 - 6) / (5 * 520))
    assert (uji["detected_rss_min"], uji["detected_rss_max"]) == (-104, 0)
    assert uji["detected_rss_median"] == -65
    assert (uji["validation_detected_rss_min"], uji["validation_detected_rss_max"]) == (-80, -60)
    assert [uji[f"detected_waps_per_scan_{k}"] for k in ("min", "median", "max")] == [0, 1, 2]

    mag = _values(report, "ujiindoorloc_mag")
    steps = np.array([100, 100, 100, 100, 100, 100, 110, 90, 100]) / 1000.0
    assert (mag["total_files"], mag["training_files"], mag["test_files"]) == (3, 2, 1)
    assert mag["sensor_fields"] == 10 and mag["samples"] == 12 and mag["parse_failures"] == 0
    assert mag["sampling_interval_median"] == pytest.approx(0.1)
    assert mag["sampling_interval_p05"] == pytest.approx(np.percentile(steps, 5))
    assert mag["sampling_interval_p95"] == pytest.approx(np.percentile(steps, 95))
    assert (mag["magnetic_magnitude_min"], mag["magnetic_magnitude_max"]) == (5, 40)

    tam = _values(report, "tampere_crowdsourced_wifi")
    assert tam["wap_columns"] == 992 and tam["missing_sentinel_count"] == 4 * 992 - 6
    assert (tam["detected_rss_min"], tam["detected_rss_max"]) == (-102, -14)
    assert tam["detected_rss_median"] == -45
    assert (tam["training_detected_rss_min"], tam["training_detected_rss_max"]) == (-99, -14)
    entries = {item["dataset"]: item for item in report["datasets"]}
    agreement = entries["tampere_crowdsourced_wifi"]["manifest_agreement"]
    assert agreement["observed_rss_range_db"]["agrees"] is False
    assert agreement["observed_rss_range_db_training"]["agrees"] is True
    assert entries["ujiindoorloc"]["manifest_agreement"]["wap_features"]["agrees"] is True
    assert entries["ujiindoorloc_mag"]["manifest_agreement"]["sampling_period_s"]["agrees"]
    assert "MISSING archive" in capsys.readouterr().out  # the absent magnetic archive


def test_every_value_is_a_valid_dataset_derived_provenance_block(script, fixture_tree, tmp_path):
    data, manifests = fixture_tree
    report = script.calibrate(tmp_path / "out", manifests=manifests, data_root=data)
    verified = {
        "ujiindoorloc": True,  # archive hash equals the manifest
        "ujiindoorloc_mag": False,  # archive absent
        "tampere_crowdsourced_wifi": False,  # archive hash differs
    }
    for entry in report["datasets"]:
        assert entry["values"]
        for block in entry["values"].values():
            parameter = PhysicalParameter.model_validate(block)
            provenance = Provenance.model_validate(block["provenance"])
            assert provenance == parameter.provenance
            assert provenance.kind == "dataset_derived"
            expected = (manifests / f"{entry['dataset']}.json").resolve().as_posix()
            assert provenance.reference == expected
            assert provenance.verified is verified[entry["dataset"]]
    assert report["datasets"][2]["archive_sha256_matches_manifest"] is False


def test_missing_datasets_exit_cleanly_with_a_message(script, tmp_path, capsys):
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    _manifest(manifests, "ujiindoorloc", "data/a.zip", "data/none", "0" * 64, {})
    _manifest(manifests, "ujiindoorloc_mag", "data/b.zip", "data/none_mag", "0" * 64, {})
    output = tmp_path / "report"
    code = script.main(
        ["--output", str(output), "--manifests", str(manifests), "--data-root", str(tmp_path)]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "MISSING extracted dataset" in out and "MISSING manifest" in out
    assert "absent on this machine" in out
    report = json.loads((output / "calibration_report.json").read_text(encoding="utf-8"))
    assert [entry["status"] for entry in report["datasets"]] == ["missing"] * 3
    assert all("values" not in entry for entry in report["datasets"])


def test_unverified_manifest_is_not_used(script, fixture_tree, tmp_path):
    data, manifests = fixture_tree
    path = manifests / "ujiindoorloc.json"
    body = json.loads(path.read_text(encoding="utf-8")) | {"verified": False}
    path.write_text(json.dumps(body), encoding="utf-8")
    report = script.calibrate(tmp_path / "out", manifests=manifests, data_root=data)
    assert report["datasets"][0]["status"] == "manifest_not_verified"
    assert "values" not in report["datasets"][0]


def test_refuses_evidence_results_dataset_destinations_and_silent_overwrite(
    script, fixture_tree, tmp_path, capsys
):
    data, manifests = fixture_tree
    for forbidden in (
        ROOT / "08_evidence" / "calibration_must_not_exist",
        ROOT / "04_codebase" / "results" / "calibration_must_not_exist",
        data / "data/tampere/FINGERPRINTING_DB/report",
        manifests / "report",
    ):
        code = script.main(
            ["--output", str(forbidden), "--manifests", str(manifests), "--data-root", str(data)]
        )
        assert code == 1 and not forbidden.exists()
        assert "Refusing" in capsys.readouterr().err
    output = tmp_path / "report"
    arguments = ["--output", str(output), "--manifests", str(manifests), "--data-root", str(data)]
    assert script.main(arguments) == 0
    assert script.main(arguments) == 1
    assert "--overwrite" in capsys.readouterr().err
    assert script.main([*arguments, "--overwrite"]) == 0
