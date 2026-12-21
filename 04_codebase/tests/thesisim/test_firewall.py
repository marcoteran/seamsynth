"""Enforce package boundaries and prove direct/indirect truth imports fail."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _lint(config: Path, cwd: Path) -> subprocess.CompletedProcess[str]:
    executable = Path(sys.executable).with_name(
        "lint-imports.exe" if os.name == "nt" else "lint-imports"
    )
    return subprocess.run(
        [str(executable), "--config", str(config), "--no-cache", "--no-logo"],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(cwd)},
        capture_output=True,
        text=True,
    )


def test_repository_import_contracts(repo_root: Path) -> None:
    result = _lint(repo_root / "pyproject.toml", repo_root)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "3 kept, 0 broken" in result.stdout


@pytest.mark.parametrize("indirect", [False, True])
def test_import_contract_rejects_truth_leaks(tmp_path: Path, indirect: bool) -> None:
    package = tmp_path / "firewall_fixture"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "truth.py").write_text("VALUE = 1\n", encoding="utf-8")
    (package / "bridge.py").write_text("from .truth import VALUE\n", encoding="utf-8")
    source = "from .bridge import VALUE\n" if indirect else "from .truth import VALUE\n"
    (package / "estimation.py").write_text(source, encoding="utf-8")
    config = tmp_path / "pyproject.toml"
    config.write_text(
        '[tool.importlinter]\nroot_package = "firewall_fixture"\n'
        '[[tool.importlinter.contracts]]\nname = "test firewall"\ntype = "forbidden"\n'
        'source_modules = ["firewall_fixture.estimation"]\n'
        'forbidden_modules = ["firewall_fixture.truth"]\n',
        encoding="utf-8",
    )
    result = _lint(config, tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "BROKEN" in result.stdout


def test_headless_source_cannot_import_qt_directly(repo_root: Path) -> None:
    root = repo_root / "04_codebase/src/thesisim"
    for path in root.rglob("*.py"):
        if "gui" in path.relative_to(root).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            assert not any(n.startswith(("PySide6", "pyqtgraph")) for n in modules), str(path)


def _imported_modules(path: Path) -> list[str]:
    modules: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules.append(node.module or "")
    return modules


def test_only_dummy_models_reach_the_oracle_channel(repo_root: Path) -> None:
    """REQ-MDL-043, REQ-EST-056: each oracle module has exactly one allow-listed importer."""
    root = repo_root / "04_codebase/src/thesisim"
    importers = {
        path.relative_to(root).as_posix(): sorted(
            m for m in _imported_modules(path) if m.startswith("thesisim.oracle")
        )
        for path in root.rglob("*.py")
        if "oracle" not in path.relative_to(root).parts
        and any(m.startswith("thesisim.oracle") for m in _imported_modules(path))
    }
    assert importers == {
        "models/dummy.py": ["thesisim.oracle.channel"],
        "estimation/oracle_arms.py": ["thesisim.oracle.segments"],
    }
    for path in (root / "oracle").rglob("*.py"):
        forbidden = ("thesisim.estimation", "thesisim.models.dummy", "thesisim.models.runner")
        assert not any(m.startswith(forbidden) for m in _imported_modules(path)), str(path)
