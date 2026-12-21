"""M12: Radio Map Studio parameter tooltips and the unverified marker (REQ-GUI-059,
REQ-PRV-006).

Every studio spin box of a physical survey parameter uses the shared
``gui.parameter_help`` tooltip (meaning, unit, probed valid range, provenance) and shows
the ⚠ prefix exactly when the value's provenance is unverified. pytest-qt, offscreen;
settings go to a temporary INI directory. Everything is synthetic E0.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from thesisim.batch import project_edits as edits  # noqa: E402
from thesisim.gui.parameter_help import (  # noqa: E402
    UNVERIFIED_MARK,
    UNVERIFIED_TEXT,
    parameter_tooltip,
    probed_range,
)

pytest.importorskip("pytestqt")


@pytest.fixture
def window(qtbot, tmp_path: Path):  # type: ignore[no-untyped-def]
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "ini"))
    from thesisim.gui.main_window import MainWindow

    w = MainWindow(tmp_path / "data", onboarding=False)
    qtbot.addWidget(w)
    w.project_tab.confirm_discard = lambda: True  # type: ignore[method-assign]
    return w


def test_studio_spin_boxes_show_range_provenance_and_the_unverified_marker(window) -> None:  # type: ignore[no-untyped-def]
    from thesisim.gui.main_window import TABS

    w = window
    w.nav.setCurrentRow([t for t, _ in TABS].index("Radio Map Studio"))
    tab = w.radiomap_tab
    survey = tab.survey
    assert survey is not None
    forms = (
        tab.propagation_form,
        tab.noise_form,
        tab.design_form,
        tab.collection_form,
        tab.split_form,
    )
    checked = unverified = 0
    for form in forms:
        for path, box in form.boxes.items():
            parameter = edits.get_parameter(survey, path)
            tip = box.toolTip()
            assert tip == parameter_tooltip(survey, path), path
            for part in (f"[{parameter.unit}]", "Meaning:", "Valid range:", "Provenance:"):
                assert part in tip, (path, part)
            assert f"Valid range: {probed_range(survey, path)}" in tip, path
            if parameter.provenance.verified:
                assert box.prefix() == "" and UNVERIFIED_TEXT not in tip, path
            else:
                assert box.prefix() == f"{UNVERIFIED_MARK} ", path
                assert UNVERIFIED_TEXT in tip, path
                unverified += 1
            checked += 1
    assert checked >= 5 and unverified >= 1
    # the survey grid spacing: a probed two-sided range (the schema refuses outside it)
    spacing = tab.design_form.boxes[("survey", "spacing")]
    text = probed_range(survey, ("survey", "spacing"))
    assert "0.25" in text and "5" in text and "≤ value ≤" in text
    assert f"Valid range: {text} m" in spacing.toolTip()
    # an edited value is a user assumption: still marked after the edit
    spacing.setValue(3.0)
    assert tab.survey is not None and tab.survey.survey.spacing.value == 3.0
    edited = tab.survey.survey.spacing
    assert edited.provenance.verified is False
    assert spacing.prefix() == f"{UNVERIFIED_MARK} "
    assert UNVERIFIED_TEXT in spacing.toolTip()
