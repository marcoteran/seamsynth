"""M12: the factor-graph dock readout shows the residual cost by factor type (REQ-GUI-052,
REQ-FIG-024 series ``GraphSeries.residual_cost``).

A small hand-built series (no run needed): at the playhead the readout lists every factor
type present in the window with its robust-weighted residual cost, leaves out absent
types (0) and says so when an older output did not log the diagnostic (NaN).
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from thesisim.gui.panels import residual_text  # noqa: E402
from thesisim.render.signals import GraphSeries  # noqa: E402

pytest.importorskip("pytestqt")


def _series(residuals: dict[str, list[float]]) -> GraphSeries:
    one = np.asarray([1.0, 2.0])
    return GraphSeries(
        time=np.asarray([0.0, 1.0]),
        nodes=np.asarray([3.0, 4.0]),
        factors={"imu": np.asarray([2.0, 3.0]), "gnss": np.asarray([0.0, 1.0])},
        iterations=one,
        cost=np.asarray([0.5, 1.25]),
        marginalised=np.asarray([0.0, 1.0]),
        residual_cost={k: np.asarray(v) for k, v in residuals.items()},
    )


def test_residual_text_by_factor_type() -> None:
    logged = {"gnss": np.asarray([0.0, 0.25]), "imu": np.asarray([0.5, 1.0])}
    assert residual_text(logged, 0) == "residual cost by type imu 0.5"
    assert residual_text(logged, 1) == "residual cost by type gnss 0.25, imu 1"
    assert residual_text({"imu": np.asarray([0.0])}, 0) == "residual cost by type none"
    old = {"imu": np.asarray([np.nan])}
    assert "not logged" in residual_text(old, 0) and "not logged" in residual_text({}, 0)


def test_graph_panel_readout_at_the_playhead(qtbot) -> None:  # type: ignore[no-untyped-def]
    from thesisim.gui.panels import GraphPanel

    panel = GraphPanel()
    qtbot.addWidget(panel)
    panel.selected = ["fgo"]
    scene = SimpleNamespace(
        signals=SimpleNamespace(graphs={"fgo": _series({"gnss": [0.0, 0.25], "imu": [0.5, 1.0]})})
    )
    text = panel.readout_at(scene, 1.5)  # type: ignore[arg-type]
    assert text is not None
    assert "cost 1.25" in text and "residual cost by type gnss 0.25, imu 1" in text
    early = panel.readout_at(scene, 0.2)  # type: ignore[arg-type]
    assert early is not None and "residual cost by type imu 0.5;" in early
    scene.signals.graphs["fgo"] = _series({})
    legacy = panel.readout_at(scene, 1.5)  # type: ignore[arg-type]
    assert legacy is not None and "not logged" in legacy
