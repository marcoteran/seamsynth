"""Packaging, CLI and no-Qt-import smoke checks for the engineering skeleton."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from thesisim import __version__
from thesisim.cli import main
from thesisim.core import errors
from thesisim.core.config import ProjectConfig


def test_published_schema_matches_model_without_integer_rounding(repo_root: Path) -> None:
    path = repo_root / "04_codebase/docs/thesisim/assets/project.schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    assert schema == ProjectConfig.model_json_schema()
    assert schema["properties"]["run_seed"]["maximum"] == 2**63 - 1


@pytest.mark.parametrize(
    "name",
    [
        "core",
        "world",
        "pedestrian",
        "rf",
        "magnetic",
        "gnss",
        "sensors",
        "radiomap",
        "models",
        "estimation",
        "truth",
        "evaluation",
        "figures",
        "io",
        "batch",
        "render",
        "gui",
        "presets",
    ],
)
def test_namespaces_import(name: str) -> None:
    assert importlib.import_module(f"thesisim.{name}").__doc__


def test_cli_version_and_no_arguments(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--version"])
    assert caught.value.code == 0
    assert capsys.readouterr().out.strip() == f"thesisim {__version__}"
    assert main([]) == 0
    out = " ".join(capsys.readouterr().out.split())  # argparse may wrap the description
    assert "SYNTHETIC SIMULATION" in out and "evidence label E0" in out


def test_cli_validation_schema_and_error(
    repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["config", "schema"]) == 0
    assert '"schema_version"' in capsys.readouterr().out
    path = repo_root / "04_codebase/configs/thesisim/skeleton.thesisim.yaml"
    assert main(["config", "validate", str(path)]) == 0
    assert "Valid M0 envelope" in capsys.readouterr().out
    assert main(["config", "validate", "nonexistent-config.yaml"]) == 2
    assert "nonexistent-config.yaml" in capsys.readouterr().err


def test_headless_import_does_not_load_qt(repo_root: Path) -> None:
    code = (
        "import thesisim.cli, thesisim.core.config, thesisim.core.rng, sys; "
        "assert not any(n.startswith(('PySide6', 'pyqtgraph')) for n in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=repo_root, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    version = subprocess.run(
        [sys.executable, "-m", "thesisim", "--version"], capture_output=True, text=True
    )
    assert version.returncode == 0, version.stderr
    assert version.stdout.strip() == f"thesisim {__version__}"


def test_expected_errors_share_frontend_boundary() -> None:
    for name in (
        "ConfigError",
        "GeometryError",
        "PlanningError",
        "ModelLoadError",
        "LeakageError",
        "PluginError",
        "OutputExistsError",
    ):
        assert issubclass(getattr(errors, name), errors.ThesisimError)
