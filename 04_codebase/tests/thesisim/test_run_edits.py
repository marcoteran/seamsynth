"""M9 block 4a: headless edits of the model-run and estimation documents (ADR-065).

Every edit is immutable, revalidated and reversible by keeping the old document; previews
only read configuration. One short end-to-end run checks that ``run_single`` consumes the
edited documents. Everything is synthetic E0.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from thesisim.batch import project_edits as edits
from thesisim.batch import run_edits as re
from thesisim.batch.single_run import run_single, with_duration
from thesisim.core.errors import ConfigError, OutputExistsError
from thesisim.estimation.runner import EstimationProject, default_estimation_project
from thesisim.models.dummy import default_dummies, preset_block
from thesisim.models.matchers import KnnConfig
from thesisim.models.preprocessing import RssEncoding
from thesisim.models.runner import DummySpec, KnnSpec, ModelRunProject
from thesisim.sensors.suite import default_sensor_suite

ORACLE = "pdr_ekf/oracle_labels [ORACLE]"


@pytest.fixture(scope="module")
def models() -> ModelRunProject:
    return re.model_document_from_default()


@pytest.fixture(scope="module")
def roster() -> EstimationProject:
    return default_estimation_project()


def _knn_document() -> ModelRunProject:
    encoding = RssEncoding.model_validate_json(json.dumps(preset_block("exp_ml_07_encoding")))
    knn = KnnSpec(
        radio_map="not_a_bundle",
        config=KnnConfig(technologies=("ble", "wifi"), encoding=encoding),
    )
    return ModelRunProject(models=(DummySpec(config=default_dummies()[0]), knn))


# ---------------------------------------------------------------------- documents
def test_documents_save_load_round_trip_and_refuse_overwrite(
    models: ModelRunProject, roster: EstimationProject, tmp_path: Path
) -> None:
    edited_models = re.set_dummy_target(models, "dummy_ble", "rmse", 4.5)
    edited_roster = re.set_estimator_enabled(roster, "pdr_ukf", False, re.catalog())
    model_path, roster_path = tmp_path / "run.models.yaml", tmp_path / "run.estimation.yaml"
    re.save_document(edited_models, model_path)
    re.save_document(edited_roster, roster_path)
    assert re.load_models(model_path) == edited_models
    assert re.load_estimation(roster_path) == edited_roster
    with pytest.raises(OutputExistsError):
        re.save_document(edited_models, model_path)
    re.save_document(models, model_path, overwrite=True)
    assert re.load_models(model_path) == models
    assert re.documents_json(models, roster) != re.documents_json(edited_models, roster)


# ---------------------------------------------------------------------- models
def test_default_models_are_labelled_dummies(models: ModelRunProject) -> None:
    rows = re.model_rows(models)
    assert [r.name for r in rows] == [d.name for d in default_dummies()]
    assert all(r.kind == "dummy" and r.label.startswith("DUMMY") for r in rows)
    status = re.leakage_status(models, default_sensor_suite())
    assert {s.model for s in status} == set(re.model_names(models))
    assert all(s.severity == "warning" and "oracle-error-model" in s.message for s in status)


def test_add_remove_dummy_keeps_names_unique_and_one_model(models: ModelRunProject) -> None:
    before = models.model_dump()
    added = re.add_dummy(models, "dummy_ble")
    assert models.model_dump() == before  # never changed in place
    assert re.model_names(added)[-1] == "dummy_ble_2"
    assert re.remove_model(added, "dummy_ble_2") == models
    with pytest.raises(ConfigError, match="No default dummy"):
        re.add_dummy(models, "dummy_custom")
    single = models
    for name in re.model_names(models)[1:]:
        single = re.remove_model(single, name)
    with pytest.raises(ConfigError, match="at least one model"):
        re.remove_model(single, re.model_names(single)[0])


def test_dummy_target_edit_records_provenance_and_validation_table(
    models: ModelRunProject,
) -> None:
    edited = re.set_dummy_target(models, "dummy_wifi", "rmse", 6.0)
    target = re.dummy_config(edited, "dummy_wifi").target
    assert target is not None and target.rmse is not None
    assert target.rmse.value == 6.0 and target.rmse.provenance.kind == "declared_assumption"
    table = re.validation_table(edited, "dummy_wifi")
    row = next(r for r in table.rows if r.statistic == "rmse")
    assert row.target_m == 6.0 and row.relative_error is not None and row.relative_error < 0.05
    with pytest.raises(ConfigError, match="positive length"):
        re.set_dummy_target(models, "dummy_wifi", "rmse", -1.0)
    with pytest.raises(ConfigError, match="Unknown statistic"):
        re.set_dummy_target(models, "dummy_wifi", "p99", 1.0)


def test_dummy_family_and_timing_edits(models: ModelRunProject) -> None:
    t = re.set_dummy_family(models, "dummy_ble", "student_t", dof=4.0)
    assert re.dummy_config(t, "dummy_ble").distribution.dof == 4.0
    with pytest.raises(ConfigError):
        re.set_dummy_family(models, "dummy_ble", "student_t")  # needs dof
    mixed = re.set_dummy_family(
        models, "dummy_ble", "gaussian_outlier", outlier_probability=0.1, outlier_scale=5.0
    )
    assert re.dummy_config(mixed, "dummy_ble").distribution.outlier_scale == 5.0
    timed = re.set_model_timing(models, "dummy_ble", "rate_hz", 2.0)
    assert re.model_timing(timed, "dummy_ble")["rate_hz"] == 2.0
    assert re.set_model_timing(timed, "dummy_ble", "rate_hz", 2.0) is timed
    with pytest.raises(ConfigError):
        re.set_model_timing(models, "dummy_ble", "rate_hz", 0.0)


def test_package_and_matcher_inputs_are_verified(models: ModelRunProject, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Model package rejected"):
        re.add_package(models, tmp_path)
    with pytest.raises(ConfigError, match="Not a radio-map bundle"):
        re.add_matcher(models, "knn", tmp_path)
    with pytest.raises(ConfigError, match="Unknown matcher"):
        re.add_matcher(models, "svm", tmp_path)


def test_encoding_edits_fill_from_preset_and_preview_is_the_pipeline_encoding() -> None:
    doc = _knn_document()
    assert re.encoding_of(doc, "knn_matcher").encoding == "exponential"
    powed = re.set_encoding(doc, "knn_matcher", "encoding", "powed")
    encoding = re.encoding_of(powed, "knn_matcher")
    assert encoding.encoding == "powed" and encoding.beta == 2.0  # preset value, not invented
    floor = re.set_encoding(powed, "knn_matcher", "sensitivity_floor_dbm", -100.0)
    assert re.encoding_of(floor, "knn_matcher").sensitivity_floor_dbm == -100.0
    with pytest.raises(ConfigError, match="Unknown encoding"):
        re.set_encoding(doc, "knn_matcher", "encoding", "linear")
    with pytest.raises(ConfigError, match="only kNN"):
        re.set_encoding(doc, "dummy_ble", "encoding", "powed")
    dbm, encoded, missing = re.encoding_preview(re.encoding_of(doc, "knn_matcher"))
    assert dbm.shape == encoded.shape and np.all(np.isfinite(encoded))
    above = dbm >= -104.0  # detected readings: at or above the sensitivity floor
    assert np.all(np.diff(encoded[above]) >= 0)  # stronger signal never encodes lower
    assert missing <= encoded[above].min() + 1e-12
    rows = re.leakage_status(doc, default_sensor_suite())
    assert any(r.model == "knn_matcher" and r.severity == "error" for r in rows)


# ---------------------------------------------------------------------- estimators
def test_catalog_rows_mark_oracle_probe_and_pinned(roster: EstimationProject) -> None:
    rows = {r.name: r for r in re.roster_rows(roster, re.catalog())}
    assert rows["reference_pdr_ekf"].pinned and rows["reference_pdr_ekf"].family == "reference"
    assert rows[ORACLE].oracle and rows[ORACLE].policy == "oracle_labels"
    assert rows["federated/observability_weighted"].probes == 1
    assert all(r.enabled for r in rows.values())
    assert re.estimation_check(roster, re.model_document_from_default()) == ([], [])


def test_enable_disable_restores_catalog_order(roster: EstimationProject) -> None:
    entries = re.catalog()
    off = re.set_estimator_enabled(roster, "pdr_ukf", False, entries)
    assert "pdr_ukf" not in [f.name for f in off.filters]
    back = re.set_estimator_enabled(off, "pdr_ukf", True, entries)
    assert back == roster  # same configuration, same position
    with pytest.raises(ConfigError, match="pinned"):
        re.set_estimator_enabled(roster, "reference_pdr_ekf", False, entries)
    with pytest.raises(ConfigError, match="read by"):
        re.set_estimator_enabled(roster, "extended", False, entries)


def test_policy_selector_rules(roster: EstimationProject) -> None:
    assert re.policy_choices(roster, ORACLE) == ("oracle_labels",)
    assert re.policy_choices(roster, "federated/observability_weighted") == (
        "observability_weighted",
    )
    assert "oracle_labels" not in re.policy_choices(roster, "pdr_ekf")
    switched = re.set_policy(roster, "pdr_ekf", "detector_switching", "thesis_hmm")
    assert switched.filters[0].policy.detector == "thesis_hmm"
    defaulted = re.set_policy(roster, "pdr_ukf", "soft_weighting")
    assert defaulted.filters[1].policy.detector == "thesis_hmm"
    with pytest.raises(ConfigError, match="not allowed"):
        re.set_policy(roster, "pdr_ekf", "oracle_labels")
    with pytest.raises(ConfigError, match="unknown or disabled"):
        re.set_policy(roster, "pdr_ekf", "detector_switching", "nope")


def test_noise_form_layer_switch_presets_and_source_warning(roster: EstimationProject) -> None:
    section = re.noise_section(roster, "pdr_ekf")
    assert section is not None
    name, path = edits.parameter_fields(roster, section)[0]
    edited = edits.set_parameter(roster, path, 0.25)
    assert edits.get_parameter(edited, path).value == 0.25
    assert re.noise_section(roster, "thesis/ekf") is None
    off = re.set_layer_switch(roster, "gnss_layer", False)
    assert not off.layers.gnss_layer
    for factory in re.ESTIMATION_PRESETS.values():
        assert re.estimation_check(factory()) == ([], [])
    assert all(not r.oracle for r in re.roster_rows(re._no_oracle(), re.catalog()) if r.enabled)
    minimal = re.ESTIMATION_PRESETS["Minimal: reference, PDR-EKF, complementary"]()
    assert [f.name for f in minimal.filters] == ["pdr_ekf", "complementary"]
    fewer = re.remove_model(re.model_document_from_default(), "dummy_ble_wifi")
    errors, warnings = re.estimation_check(roster, fewer)
    assert not errors and "dummy_ble_wifi" in warnings[0]
    assert "reference PDR-EKF" in re.roster_summary(minimal)


def test_run_single_consumes_the_edited_documents(tmp_path: Path) -> None:
    models = re.model_document_from_default()
    for name in ("dummy_wifi", "dummy_magnetic"):
        models = re.remove_model(models, name)
    roster = re.ESTIMATION_PRESETS["Minimal: reference, PDR-EKF, complementary"]()
    bundles = run_single(
        with_duration(default_sensor_suite(), 8.0), tmp_path, models=models, estimation=roster
    )
    summary = json.loads((bundles.models / "summary.json").read_text(encoding="utf-8"))
    assert sorted(summary["models"]) == ["dummy_ble", "dummy_ble_wifi"]
    specs = json.loads((bundles.estimation / "estimator_specs.json").read_text(encoding="utf-8"))
    names = set(specs if isinstance(specs, dict) else [s["name"] for s in specs])
    assert {"pdr_ekf", "complementary"} <= names
    assert not any(n.startswith(("pdr_ukf", "federated/", "thesis/")) for n in names)
