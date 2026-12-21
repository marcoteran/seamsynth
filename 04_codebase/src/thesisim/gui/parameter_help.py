"""Shared parameter tooltips and the unverified marker (REQ-GUI-059, REQ-PRV-006).

Every editor that shows a ``PhysicalParameter`` builds its tooltip here, so the tooltips
state the same four things everywhere: **meaning** (field name and the section it belongs
to), **unit**, **valid range** and **provenance**; an unverified value carries the
:data:`UNVERIFIED_MARK` in the tooltip and as the spin box prefix.

The valid range of a physical parameter is not a declared field constraint (the value of
``PhysicalParameter`` is a plain float; the limits live in the owning section's schema
validators). It is therefore *probed*: the owning section is revalidated with trial values
(negative, zero, small positive, one, just above one, a large value; bisection where a
limit lies between them), the other values of the section kept as they are. Limits that
depend on other sections are still checked when an edit is made and refused inline.
Plain-number fields use their declared pydantic constraints (:func:`field_range`).
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ValidationError

from thesisim.core.errors import ThesisimError
from thesisim.core.provenance import PhysicalParameter

UNVERIFIED_MARK = "⚠"
"""Small warning marker of an unverified value (tooltip and spin-box prefix)."""
UNVERIFIED_TEXT = f"{UNVERIFIED_MARK} unverified"
"""Tooltip wording of the marker."""
_PROBE_LIMIT = 1e6
_CACHE: dict[tuple[str, str, str], str] = {}
_CACHE_SIZE = 4096


def _section(model: BaseModel, path: tuple[str | int, ...]) -> Any:
    node: Any = model
    for key in path:
        node = node[key] if isinstance(key, int) else getattr(node, key)
    return node


def _accepts(parent: BaseModel, name: str, parameter: PhysicalParameter, value: float) -> bool:
    fields = {key: getattr(parent, key) for key in type(parent).model_fields}
    fields[name] = PhysicalParameter(
        value=value, unit=parameter.unit, provenance=parameter.provenance
    )
    try:
        type(parent)(**fields)
    except (ValidationError, ValueError, ThesisimError):
        return False
    return True


def _bisect(accepts: Any, good: float, bad: float) -> float:
    """Boundary between an accepted ``good`` and a refused ``bad`` value (40 halvings)."""
    for _ in range(40):
        middle = (good + bad) / 2
        if accepts(middle):
            good = middle
        else:
            bad = middle
    return good


def probed_range(model: BaseModel, path: tuple[str | int, ...]) -> str:
    """Valid range of the physical parameter at ``path``, probed from its section's schema.

    Args:
        model: The saved configuration (inertial project, survey, run document).
        path: Location of the parameter (keys and tuple indices), as in
            ``thesisim.batch.project_edits``.

    Returns:
        A short text such as ``"value > 0"``, ``"0 ≤ value ≤ 1"`` or
        ``"no limit within ±1e+06"``; ``"checked on edit"`` when the section cannot be
        probed.
    """
    try:
        parent = _section(model, path[:-1])
        name = str(path[-1])
        parameter = getattr(parent, name)
    except (AttributeError, IndexError, KeyError, TypeError):
        return "checked on edit"
    if not isinstance(parent, BaseModel) or not isinstance(parameter, PhysicalParameter):
        return "checked on edit"
    key = (type(parent).__qualname__, name, parent.model_dump_json())
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    def accepts(value: float) -> bool:
        return _accepts(parent, name, parameter, value)

    current = parameter.value
    lower: str | None
    negative = min(current, -1.0)
    if accepts(negative):
        lower = (
            None
            if accepts(-_PROBE_LIMIT)
            else f"about {_bisect(accepts, negative, -_PROBE_LIMIT):.4g} ≤"
        )
    elif accepts(0.0):
        lower = "0 ≤"
    elif accepts(1e-9):
        lower = "0 <"
    elif current > 0 and accepts(current):
        lower = f"about {_bisect(accepts, current, 0.0):.4g} ≤"
    else:
        lower = None
    upper: str | None
    if accepts(1.0) and not accepts(1.0 + 1e-9):
        upper = "≤ 1"
    elif not accepts(1.0) and accepts(1.0 - 1e-9):
        upper = "< 1"
    elif not accepts(_PROBE_LIMIT) and accepts(current):
        upper = f"≤ about {_bisect(accepts, current, _PROBE_LIMIT):.4g}"
    else:
        upper = None
    if lower is None and upper is None:
        text = f"no limit within ±{_PROBE_LIMIT:g}"
    elif upper is None:
        assert lower is not None
        text = {"0 ≤": "value ≥ 0", "0 <": "value > 0"}.get(
            lower, f"value ≥ {lower.removesuffix(' ≤')}"
        )
    elif lower is None:
        text = f"value {upper}"
    else:
        text = f"{lower} value {upper}"
    if len(_CACHE) >= _CACHE_SIZE:
        _CACHE.clear()
    _CACHE[key] = text
    return text


def field_range(cls: type[BaseModel], name: str) -> str | None:
    """Declared pydantic constraints of a plain-number field (``gt``/``ge``/``lt``/``le``).

    Returns:
        For example ``"0 < value ≤ 600"``; ``None`` when the field declares none.
    """
    info = cls.model_fields.get(name)
    if info is None:
        return None
    low = high = None
    for item in info.metadata:
        for attribute, symbol, side in (
            ("gt", "<", "low"),
            ("ge", "≤", "low"),
            ("lt", "<", "high"),
            ("le", "≤", "high"),
        ):
            bound = getattr(item, attribute, None)
            if isinstance(bound, (int, float)) and math.isfinite(bound):
                if side == "low":
                    low = f"{bound:g} {symbol}"
                else:
                    high = f"{symbol} {bound:g}"
    if low is None and high is None:
        return None
    return " ".join(part for part in (low, "value", high) if part is not None)


def _meaning(model: BaseModel, path: tuple[str | int, ...]) -> str:
    name = str(path[-1]).replace("_", " ")
    try:
        parent = _section(model, path[:-1])
    except (AttributeError, IndexError, KeyError, TypeError):
        return name
    doc = (type(parent).__doc__ or "").strip().splitlines()
    return f"{name} — {doc[0].rstrip('.')}" if doc and isinstance(parent, BaseModel) else name


def provenance_line(parameter: PhysicalParameter) -> str:
    """``Provenance: <reference or kind>`` plus the unverified marker when it applies."""
    source = parameter.provenance.reference or parameter.provenance.kind
    marker = "" if parameter.provenance.verified else f" ({UNVERIFIED_TEXT})"
    return f"Provenance: {source}{marker}"


def parameter_tooltip(
    model: BaseModel, path: tuple[str | int, ...], label: str | None = None
) -> str:
    """Tooltip of the physical parameter at ``path``: meaning, unit, range, provenance.

    Args:
        model: The configuration that holds the parameter.
        path: Location of the parameter (as in ``thesisim.batch.project_edits``).
        label: First-line name; defaults to the field name.
    """
    parameter = _section(model, path)
    if not isinstance(parameter, PhysicalParameter):
        raise TypeError(f"{path} is not a physical parameter")
    return "\n".join(
        (
            f"{label or path[-1]} [{parameter.unit}]",
            f"Meaning: {_meaning(model, path)}",
            f"Valid range: {probed_range(model, path)} {parameter.unit} "
            "(schema check of this section; cross-section limits are checked on edit)",
            parameter.provenance.note,
            provenance_line(parameter),
        )
    )


def number_tooltip(meaning: str, unit: str, cls: type[BaseModel], name: str, note: str = "") -> str:
    """Tooltip of a plain-number field: meaning, unit, declared range and provenance note.

    Plain numbers (dummy targets, model timing, RSS encodings) carry no provenance record;
    the tooltip says so instead of inventing one.
    """
    declared = field_range(cls, name)
    lines = [
        f"{name} [{unit or '1'}]",
        f"Meaning: {meaning}",
        f"Valid range: {declared} {unit}".rstrip() if declared else "Valid range: checked on edit",
    ]
    if note:
        lines.append(note)
    lines.append("Provenance: plain number of the run document (no provenance record)")
    return "\n".join(lines)


def mark_unverified(box: Any, parameter: PhysicalParameter) -> None:
    """Show :data:`UNVERIFIED_MARK` as the prefix of ``box`` when the value is unverified.

    Args:
        box: A ``QDoubleSpinBox`` (anything with ``setPrefix``).
        parameter: The parameter shown in ``box``.
    """
    box.setPrefix("" if parameter.provenance.verified else f"{UNVERIFIED_MARK} ")
