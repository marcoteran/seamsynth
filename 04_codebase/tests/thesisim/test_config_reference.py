"""The committed configuration reference equals a fresh generation (REQ-DOC-001)."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

from thesisim import __version__

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "04_codebase/scripts/thesisim_config_reference.py"


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("thesisim_config_reference", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_committed_page_equals_the_generated_page() -> None:
    generator = _generator()
    page = generator.build_page()
    committed = generator.PAGE.read_text(encoding="utf-8")
    assert committed == page, (
        "config_reference.md is stale; run python 04_codebase/scripts/thesisim_config_reference.py"
    )
    assert f"thesisim {__version__}" in page
    assert page == generator.build_page()  # deterministic


def test_every_schema_command_is_covered_and_every_link_resolves() -> None:
    generator = _generator()
    page = generator.build_page()
    commands = {command for _, _, command, *_ in generator.DOCUMENTS}
    assert len(commands) == len(generator.DOCUMENTS) == 19
    anchors = {line.split("{#", 1)[1].rstrip("}") for line in page.splitlines() if "{#" in line}
    targets = set(re.findall(r"\]\(#([a-z0-9-]+)\)", page))
    assert targets <= anchors, sorted(targets - anchors)


def test_check_mode_reports_a_stale_page(tmp_path: Path) -> None:
    generator = _generator()
    stale = tmp_path / "config_reference.md"
    stale.write_text("old\n", encoding="utf-8")
    assert generator.main(["--check", "--output", str(stale)]) == 1
    assert generator.main(["--output", str(stale)]) == 0
    assert generator.main(["--check", "--output", str(stale)]) == 0
