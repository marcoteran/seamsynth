"""M9 block 4b: headless catch-up of one estimator on a finished run (REQ-GUI-018; ADR-066).

The decisive property: an estimator the loaded run did not compute, caught up alone over that
run's bundles, produces exactly the rows a full run that included it publishes (estimators
are independent and their seeds are keyed by name). Also: chunk-size invariance, causality of
partial results, refusals, and the playback-scene layer built from in-memory rows.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

from thesisim.batch import run_edits
from thesisim.core.errors import ConfigError
from thesisim.estimation.catch_up import CatchUp, belongs_to, isolated_project, run_project
from thesisim.estimation.runner import (
    EstimationProject,
    default_estimation_project,
    run_estimation,
)

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[3]

CAUGHT = (
    ("filters", "pdr_ukf"),
    ("filters", "map_pf"),
    ("filters", "pdr_ekf/detector_switching"),
    ("filters", "pdr_ekf/oracle_labels [ORACLE]"),
    ("federated", "federated/observability_weighted"),
    ("graphs", "factor_graph"),
    ("thesis", "thesis/pf"),
    ("thesis", "thesis/fgo"),
)
"""Entries left out of the base run: every family, a seeded PF, a detector-driven policy,
an oracle arm, a federated arm with a probe twin, the native graph and two thesis adapters."""


def _without(project: EstimationProject, names: set[str]) -> EstimationProject:
    raw = project.model_dump()
    for family in ("filters", "federated", "graphs", "thesis"):
        raw[family] = tuple(c for c in raw[family] if c["name"] not in names)
    return EstimationProject(**raw)


def _config(name: str) -> dict:  # type: ignore[type-arg]
    return run_edits.entry_config(default_estimation_project(), name)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):  # type: ignore[no-untyped-def]
    from thesisim.models.runner import default_model_run, run_models
    from thesisim.sensors.generate import write_inertial
    from thesisim.sensors.suite import default_sensor_suite

    sys.path.insert(0, str(ROOT / "04_codebase/scripts"))
    import thesisim_paired_replay as replay

    out = tmp_path_factory.mktemp("m9_catch_up")
    sensors = write_inertial(
        replay.with_duration(default_sensor_suite(), 20.0), output_root=out / "sensors"
    )
    models = run_models(default_model_run(), sensors, base_dir=out, output_root=out / "models")
    full = run_estimation(default_estimation_project(), sensors, models, output_root=out / "full")
    base_project = _without(default_estimation_project(), {n for _, n in CAUGHT})
    base = run_estimation(base_project, sensors, models, output_root=out / "base")
    return out, sensors, models, full, base


def _published(bundle: Path, layers: set[str]) -> list[dict]:  # type: ignore[type-arg]
    rows = pq.read_table(bundle / "estimator_outputs.parquet").to_pylist()
    return [r for r in rows if r["estimator"] in layers]


def _in_file_order(rows: dict[str, list[dict]]) -> list[dict]:  # type: ignore[type-arg]
    """Catch-up rows in the published order (time, estimator, layer; production order)."""
    flat = [
        (r["time_s"], r["estimator"], r["layer"], i, r)
        for v in rows.values()
        for i, r in enumerate(v)
    ]
    return [x[4] for x in sorted(flat, key=lambda x: x[:4])]


@pytest.mark.parametrize(("family", "name"), CAUGHT)
def test_catch_up_equals_the_full_run(runs, family: str, name: str) -> None:  # type: ignore[no-untyped-def]
    _, sensors, models, full, base = runs
    published_names = {
        r["estimator"]
        for r in pq.read_table(
            base / "estimator_outputs.parquet", columns=["estimator"]
        ).to_pylist()
    }
    assert not any(belongs_to(n, name) for n in published_names)
    job = CatchUp(base, sensors, models, family, _config(name))
    rows = job.run(chunk=500)
    # every output layer of the estimator (for example "factor_graph (smoothed)")
    assert name in rows and not set(rows) & published_names
    expected = _published(full, set(rows))
    assert expected, name
    assert _in_file_order(rows) == expected
    if family == "federated":
        assert len(job.names) == 2 and any("[probe " in n for n in job.names)


def test_chunk_size_does_not_change_rows_and_partials_are_causal(runs) -> None:  # type: ignore[no-untyped-def]
    _, sensors, models, _, base = runs
    whole = CatchUp(base, sensors, models, "filters", _config("pdr_ukf")).run(chunk=10**6)
    job = CatchUp(base, sensors, models, "filters", _config("pdr_ukf"))
    assert job.consumed == 0 and job.time_s == float("-inf") and not job.done
    seen = 0
    while not job.advance(37):
        assert job.consumed > seen
        seen = job.consumed
        assert all(r["time_s"] <= job.time_s for v in job.rows.values() for r in v)
    assert job.done and job.consumed == job.total_events and job.advance(5)
    assert job.rows == whole


def test_refusals(runs, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    _, sensors, models, _, base = runs
    # a detector-driven policy needs a detector the loaded run computed
    minimal = run_edits.ESTIMATION_PRESETS["Minimal: reference, PDR-EKF, complementary"]()
    with pytest.raises(ConfigError, match="did not compute"):
        isolated_project(minimal, "filters", _config("pdr_ekf/detector_switching"))
    # only estimator families
    with pytest.raises(ConfigError, match="caught up"):
        isolated_project(minimal, "detectors", {"name": "extended"})
    # the isolated project keeps heading, reference and detectors and only that estimator
    iso = isolated_project(run_project(base), "filters", _config("pdr_ukf"))
    assert [f.name for f in iso.filters] == ["pdr_ukf"]
    assert not (iso.federated or iso.graphs or iso.thesis)
    assert iso.detectors == run_project(base).detectors
    # bundles that do not belong together
    with pytest.raises(ConfigError, match="model outputs"):
        CatchUp(base, sensors, None, "filters", _config("pdr_ukf"))
    # a saved project that no longer matches the bundle's config hash
    copy = tmp_path / base.name
    shutil.copytree(base, copy)
    saved = yaml.safe_load((copy / "project.thesisim.yaml").read_text(encoding="utf-8"))
    saved["max_outputs"] = 1_999_999
    (copy / "project.thesisim.yaml").write_text(yaml.safe_dump(saved), encoding="utf-8")
    with pytest.raises(ConfigError, match="config_hash"):
        run_project(copy)


def test_scene_layer_from_rows_equals_the_published_layer(runs) -> None:  # type: ignore[no-untyped-def]
    from thesisim.render.scene import _tracks, track_from_rows

    _, sensors, models, full, base = runs
    rows = CatchUp(base, sensors, models, "filters", _config("map_pf")).run()
    built = track_from_rows("map_pf", rows["map_pf"])
    published = _tracks(full)["map_pf"]
    assert (built.name, built.label, built.layer, built.oracle, built.category) == (
        published.name,
        published.label,
        published.layer,
        published.oracle,
        published.category,
    )
    for attr in ("time", "xy", "cov", "valid"):
        np.testing.assert_array_equal(getattr(built, attr), getattr(published, attr))
    with pytest.raises(ConfigError, match="no output rows"):
        track_from_rows("map_pf", [])
