"""Caption drafts for figures: content, n, CI method and the synthetic-data statement.

Every caption ends with :data:`SYNTHETIC_STATEMENT` and passes :func:`check_neutral_wording`,
which refuses ranking or superiority vocabulary (REQ-FIG, thesis governance: thesisim never
claims that an estimator is superior, novel or validated). Captions are drafts for the
author to edit; they describe synthetic E0 engineering output only.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from thesisim.core.errors import ConfigError

SYNTHETIC_STATEMENT = (
    "Synthetic data (thesisim, evidence label E0); not real acquisition data; not a "
    "validation of any thesis hypothesis."
)
"""Mandatory last sentence of every caption (BRIEF M11, REQ-FIG)."""

ORACLE_NOTE = (
    "Dashed [ORACLE] series are upper-bound comparators that receive true segment labels "
    "(REQ-EST-056); they are not estimators."
)
ORACLE_EXCLUDED_NOTE = "Oracle arms are excluded (REQ-EST-056)."
DUMMY_NOTE = (
    "[DUMMY] series (X marker) are model fixes generated from truth through the labelled "
    "oracle-error-model channel."
)
PROBE_NOTE = (
    "Rows labelled [probe ...] are a representation-probe illustration — not thesis "
    "evidence; see SCIENTIFIC_FREEZE.md."
)

FORBIDDEN_WORDS: tuple[str, ...] = (
    "better",
    "best",
    "superior",
    "superiority",
    "outperform",
    "outperforms",
    "outperformed",
    "outperforming",
    "win",
    "wins",
    "winner",
    "winning",
    "beat",
    "beats",
    "dominate",
    "dominates",
    "dominant",
    "state-of-the-art",
    "breakthrough",
    "novel",
    "most accurate",
    "more accurate",
)
"""Ranking/superiority vocabulary refused in captions (whole words, case-insensitive)."""
_FORBIDDEN = re.compile(
    r"(?<![\w-])(" + "|".join(re.escape(w) for w in FORBIDDEN_WORDS) + r")(?![\w-])",
    re.IGNORECASE,
)


def forbidden_words(text: str) -> list[str]:
    """Ranking/superiority words found in ``text`` (lower-case, in order of appearance)."""
    return [m.group(1).lower() for m in _FORBIDDEN.finditer(text)]


def check_neutral_wording(text: str) -> str:
    """Return ``text`` unchanged if it has no ranking/superiority wording.

    Raises:
        ConfigError: listing the offending words.
    """
    found = forbidden_words(text)
    if found:
        raise ConfigError(f"Caption uses ranking/superiority wording {sorted(set(found))}")
    return text


def n_statement(
    n_runs: int,
    *,
    n_samples: int | None = None,
    sample_unit: str = "scored outputs",
    n_design_points: int | None = None,
) -> str:
    """``"n = 3 runs (2 design points); 1 204 scored outputs"`` style sentence fragment."""
    text = f"n = {n_runs} run{'s' if n_runs != 1 else ''}"
    if n_design_points is not None and n_design_points > 1:
        text += f" over {n_design_points} design points"
    if n_samples is not None:
        text += f"; {n_samples} {sample_unit}"
    return text


def build_caption(
    *,
    label: str,
    title: str,
    content: str,
    n: str,
    ci_method: str | None,
    oracle_shown: bool,
    oracle_available: bool,
    dummy_shown: bool,
    probe_shown: bool = False,
    notes: Sequence[str] = (),
) -> str:
    """Assemble a neutral caption draft.

    Args:
        label: Figure label, e.g. ``"Figure 2"`` or ``"Figure 2 (dp001)"``.
        title: Short title (one sentence fragment, no full stop).
        content: What is drawn: axes with units, encodings, panels.
        n: Sample-size statement (see :func:`n_statement`).
        ci_method: Uncertainty display, e.g. ``"pointwise 95 % percentile bootstrap ..."``;
            ``None`` states that no interval is shown.
        oracle_shown: Oracle series are drawn.
        oracle_available: The sources contain oracle arms (states their exclusion).
        dummy_shown: Dummy-model series are drawn.
        probe_shown: Representation-probe series are drawn.
        notes: Further neutral sentences (warnings, axis choices).

    Returns:
        The caption, ending with :data:`SYNTHETIC_STATEMENT`.

    Raises:
        ConfigError: if any part uses ranking/superiority wording.
    """
    parts = [f"{label}. {title.rstrip('.')}.", content.strip().rstrip(".") + ".", n + "."]
    parts.append(
        (ci_method.rstrip(".") + ".")
        if ci_method
        else "No confidence interval is shown (single run)."
    )
    if oracle_shown:
        parts.append(ORACLE_NOTE)
    elif oracle_available:
        parts.append(ORACLE_EXCLUDED_NOTE)
    if dummy_shown:
        parts.append(DUMMY_NOTE)
    if probe_shown:
        parts.append(PROBE_NOTE)
    parts.extend(note.strip().rstrip(".") + "." for note in notes if note.strip())
    parts.append(SYNTHETIC_STATEMENT)
    return check_neutral_wording(" ".join(parts)) + "\n"
