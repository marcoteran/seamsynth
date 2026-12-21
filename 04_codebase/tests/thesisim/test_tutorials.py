"""The tutorials are executable and their commands exist (REQ-DOC-001, spec section 9.3).

The full end-to-end execution of all six tutorials takes several minutes and is run with
``04_codebase/scripts/thesisim_run_tutorials.py`` (its log is recorded at milestone gates).
This module runs the fast tutorial 1 end to end, checks that every executable Python block
compiles, that every ``thesisim`` command written in a tutorial (executed or illustrative)
is accepted by the real command-line parser, and that executed commands write only under
the redirected tutorial prefix.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from thesisim.cli import main

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "04_codebase/scripts/thesisim_run_tutorials.py"
OUTPUT_FLAGS = ("--output-root", "--output", "--out")


def _runner() -> ModuleType:
    spec = importlib.util.spec_from_file_location("thesisim_run_tutorials", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Parsed(Exception):
    """Raised instead of executing a command once the CLI parser accepted it."""


def _parses(arguments: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the real ``thesisim`` parser on ``arguments``; stop before any command runs."""
    original = argparse.ArgumentParser.parse_args

    def parse_only(self: argparse.ArgumentParser, args: object = None, namespace: object = None):  # type: ignore[no-untyped-def]
        original(self, args, namespace)  # type: ignore[arg-type]
        raise _Parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_only)
    with pytest.raises(_Parsed):
        main(arguments)


def _thesisim_lines(block: object) -> list[list[str]]:
    import shlex

    commands = []
    for raw in block.code.splitlines():  # type: ignore[attr-defined]
        text = raw.strip()
        if text.startswith("thesisim "):
            commands.append(shlex.split(text, posix=True)[1:])
    return commands


def test_six_numbered_tutorials_with_executed_blocks() -> None:
    runner = _runner()
    pages = runner.tutorial_pages()
    assert [p.name[:3] for p in pages] == ["01_", "02_", "03_", "04_", "05_", "06_"]
    for page in pages:
        blocks = runner.blocks(page)
        assert any(b.run for b in blocks), page.name
        text = page.read_text(encoding="utf-8")
        assert "SYNTHETIC SIMULATION, E0" in text, page.name
    assert (runner.TUTORIALS / "index.md").is_file()


def test_executable_python_blocks_compile() -> None:
    runner = _runner()
    for page in runner.tutorial_pages():
        for block in runner.blocks(page):
            if block.language == "python":
                compile(block.code, f"{page.name}:{block.line}", "exec")


def test_every_tutorial_command_is_accepted_by_the_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _runner()
    seen = 0
    for page in runner.tutorial_pages():
        for block in runner.blocks(page):
            if block.language != "powershell":
                continue
            if block.run:
                assert block.commands() == _thesisim_lines(block), (page.name, block.line)
            for arguments in _thesisim_lines(block):
                _parses(arguments, monkeypatch)
                seen += 1
    assert seen >= 20


def test_executed_commands_write_only_under_the_tutorial_prefix() -> None:
    runner = _runner()
    for page in runner.tutorial_pages():
        for block in runner.blocks(page):
            if not block.run:
                continue
            if block.language == "python":
                for literal in ("data/thesisim/", 'Path("data'):
                    for line in block.code.splitlines():
                        if literal in line:
                            assert runner.OUTPUT_PREFIX in line, (page.name, line)
                continue
            for arguments in block.commands():
                for flag in OUTPUT_FLAGS:
                    if flag in arguments:
                        value = arguments[arguments.index(flag) + 1]
                        assert value.startswith(runner.OUTPUT_PREFIX), (page.name, value)


def test_marker_parsing_redirect_and_failure_stop(tmp_path: Path) -> None:
    runner = _runner()
    page = tmp_path / "01_example.md"
    page.write_text(
        "# x\n\n<!-- tutorial: run -->\n```python\nprint('data/thesisim/tutorials/a')\n```\n\n"
        "```python\nraise SystemExit(3)\n```\n\n<!-- tutorial: run -->\n```python\n"
        "raise SystemExit(4)\n```\n\n<!-- tutorial: run -->\n```python\nprint(1)\n```\n",
        encoding="utf-8",
    )
    found = runner.blocks(page)
    assert [b.run for b in found] == [True, False, True, True]
    assert runner.redirect("x data/thesisim/tutorials/a", tmp_path / "w") == (
        f"x {(tmp_path / 'w').as_posix()}/a"
    )
    outcome = runner.run_page(page, tmp_path / "out", timeout_s=120, echo=False)
    assert [b.status for b in outcome.blocks] == [0, 4]  # stops at the first failure
    bad = tmp_path / "02_bad.md"
    bad.write_text("<!-- tutorial: run -->\n```text\nx\n```\n", encoding="utf-8")
    with pytest.raises(ValueError, match="python or powershell"):
        runner.blocks(bad)
    bad.write_text("<!-- tutorial: run -->\nprose\n```python\nx\n```\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not followed by a fence"):
        runner.blocks(bad)


def test_tutorial_1_runs_end_to_end(tmp_path: Path) -> None:
    runner = _runner()
    page = runner.tutorial_pages()[0]
    outcome = runner.run_page(page, tmp_path, timeout_s=600, echo=False)
    failed = [(b.line, b.status, b.detail) for b in outcome.blocks if b.status != 0]
    assert not failed, failed
    assert len(outcome.blocks) == sum(b.run for b in runner.blocks(page))
    office = tmp_path / "office"
    assert (office / "render" / "my_office" / "world.png").is_file()
    assert (office / "sensors" / "my_project" / "sensor_log.parquet").is_file()
    assert (office / "sensors" / "my_project" / "truth_log.parquet").is_file()
