"""REQ-PRV-001 / REQ-PRV-005: every shipped preset quantity carries a valid provenance block.

The walk covers every ``*.yaml`` packaged under ``thesisim.presets``. A mapping that holds
both ``value`` and ``unit`` is a physical quantity and must carry a ``provenance`` mapping
that validates as :class:`thesisim.core.provenance.Provenance`. Every provenance block found
anywhere must validate, and a ``literature`` entry may claim ``verified: true`` only when its
reference is a key of the thesis bibliography (REQ-PRV-005). Recording a source does not
verify its science; these checks concern completeness, not correctness.
"""

import re
from importlib.resources import files
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from thesisim.core.provenance import Provenance

ROOT = Path(__file__).resolve().parents[3]
BIB = ROOT / "06_thesis/latex/bibliography/thesis.bib"
PRESETS = sorted(
    Path(str(p))
    for p in files("thesisim.presets").iterdir()
    if str(p).endswith(".yaml")  # packaged with setuptools package-data presets/*.yaml
)


def walk(node, path=()):
    """Yield ``(path, mapping)`` for every mapping in a loaded YAML document."""
    if isinstance(node, dict):
        yield path, node
        for key, value in node.items():
            yield from walk(value, (*path, str(key)))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from walk(value, (*path, str(index)))


def quantities(document):
    return [(p, m) for p, m in walk(document) if "value" in m and "unit" in m]


def provenance_blocks(document):
    return [(p, m["provenance"]) for p, m in walk(document) if "provenance" in m]


def load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def bib_keys():
    return set(re.findall(r"^@\w+\s*\{\s*([^,\s]+)\s*,", BIB.read_text(encoding="utf-8"), re.M))


def test_presets_are_found_and_hold_quantities():
    assert len(PRESETS) >= 30
    names = {p.name for p in PRESETS}
    assert {"default_project.thesisim.yaml", "itu_p1238_13.yaml", "radios.yaml"} <= names
    assert sum(len(quantities(load(p))) for p in PRESETS) > 500


@pytest.mark.parametrize("path", PRESETS, ids=lambda p: p.name)
def test_every_preset_quantity_has_a_valid_provenance_block(path):
    failures = []
    for where, mapping in quantities(load(path)):
        block = mapping.get("provenance")
        if not isinstance(block, dict):
            failures.append(f"{'/'.join(where)}: provenance missing")
            continue
        try:
            Provenance.model_validate(block)
        except ValidationError as exc:
            failures.append(f"{'/'.join(where)}: {exc.errors()[0]['msg']}")
    for where, block in provenance_blocks(load(path)):
        try:
            Provenance.model_validate(block)
        except ValidationError as exc:
            failures.append(f"{'/'.join(where)}/provenance: {exc.errors()[0]['msg']}")
    assert not failures, f"{path.name}: " + "; ".join(failures)


def test_verified_literature_cites_a_thesis_bibliography_key():
    """REQ-PRV-005: verified literature provenance must resolve to thesis.bib."""
    keys = bib_keys()
    assert len(keys) > 50
    offending = []
    for path in PRESETS:
        for where, block in provenance_blocks(load(path)):
            prov = Provenance.model_validate(block)
            if prov.kind == "literature" and prov.verified and prov.reference not in keys:
                offending.append(f"{path.name}:{'/'.join(where)} -> {prov.reference}")
    assert not offending, offending


def test_walk_detects_missing_and_invalid_provenance():
    """The checker itself rejects the defects it is meant to find (no vacuous pass)."""
    good = {"kind": "declared_assumption", "note": "fixture"}
    doc = {
        "a": {"value": 1.0, "unit": "m", "provenance": good},
        "b": [{"value": 2.0, "unit": "s"}],
        "c": {"value": 3.0, "unit": "Hz", "provenance": good | {"verified": True}},
    }
    found = dict(quantities(doc))
    assert set(found) == {("a",), ("b", "0"), ("c",)}
    assert "provenance" not in found[("b", "0")]
    with pytest.raises(ValidationError):
        Provenance.model_validate(found[("c",)]["provenance"])
