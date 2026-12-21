"""M5 dummy models: error-law fitting, oracle channel firewall, correlations, availability."""

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml
from pydantic import ValidationError

from thesisim.core.errors import ConfigError, LeakageError
from thesisim.models.dummy import (
    DummyConfig,
    DummyModel,
    ErrorDistribution,
    default_dummies,
    fit_error_model,
    unit_statistic,
)
from thesisim.models.sensor_log import SensorLog
from thesisim.oracle.channel import LABEL, OracleErrorModelChannel

ROOT = Path(__file__).resolve().parents[3]
SEED = 20260917


def m(value):
    return dict(value=value, unit="m", provenance=dict(kind="declared_assumption", note="test"))


def dummy(**changes):
    raw = dict(
        name="dummy_t", type="dummy_ble", target=dict(median=m(2.0)), rate_hz=100.0, window_s=0.5
    )
    return DummyConfig.model_validate_json(json.dumps(raw | changes))


@pytest.fixture(scope="module")
def sensors(tmp_path_factory):
    from thesisim.sensors.generate import write_inertial
    from thesisim.sensors.suite import default_sensor_suite

    sys.path.insert(0, str(ROOT / "04_codebase/scripts"))
    import thesisim_paired_replay as replay

    out = tmp_path_factory.mktemp("m5_dummy")
    return write_inertial(replay.with_duration(default_sensor_suite(), 6.0), output_root=out)


@pytest.fixture(scope="module")
def log(sensors):
    return SensorLog.from_bundle(sensors)


def truth_xy(sensors, times):
    table = pq.read_table(sensors / "truth_log.parquet", columns=["time_s", "body_position_enu_m"])
    t = table.column("time_s").to_numpy()
    xy = np.asarray(table.column("body_position_enu_m").to_pylist())[:, :2]
    return np.column_stack([np.interp(times, t, xy[:, 0]), np.interp(times, t, xy[:, 1])])


def run(model, log, ticks):
    outputs = []
    for k in ticks:
        t = k / model.config.rate_hz
        features = model.preprocess(log.window(t, model.config.window_s))
        outputs.append(model.predict(features))
    return outputs


@pytest.mark.parametrize(
    "family",
    [
        dict(family="gaussian"),
        dict(family="student_t", dof=5.0),
        dict(family="gaussian_outlier", outlier_probability=0.1, outlier_scale=5.0),
    ],
)
def test_fit_reproduces_targets_analytically_and_by_monte_carlo(family):
    config = dummy(target=dict(median=m(2.0), p75=m(3.0), p95=m(6.0)), distribution=family)
    fitted = fit_error_model(config)
    unit = {r.statistic: r.analytic_m / fitted.scale_m for r in fitted.rows}
    for row in fitted.rows:
        assert math.isclose(row.monte_carlo_m, row.analytic_m, rel_tol=0.02), row
        assert math.isclose(unit[row.statistic], unit_statistic(row.statistic, config.distribution))
    single = fit_error_model(dummy(distribution=family))
    median = next(r for r in single.rows if r.statistic == "median")
    assert (
        math.isclose(median.analytic_m, 2.0, rel_tol=1e-12) and abs(median.relative_error) < 1e-12
    )


def test_gaussian_closed_form_and_validation_rules():
    fitted = fit_error_model(dummy())
    assert math.isclose(fitted.scale_m, 2.0 / math.sqrt(2 * math.log(2)), rel_tol=1e-12)
    assert math.isclose(fitted.per_axis_sigma_m, fitted.scale_m)
    for changes, match in (
        (dict(bias_covariance=dict(covariance_m2=[1, 0, 0, 1])), "exactly one"),
        (dict(type="dummy_custom"), "modality subset"),
        (dict(modalities=["wifi"]), "fixed modalities"),
        (dict(spatial_fraction=0.5), "spatial_length"),
        (dict(availability=[dict(modality="wifi", min_count=1)]), "own modalities"),
        (dict(distribution=dict(family="student_t")), "dof"),
        (dict(distribution=dict(family="gaussian_outlier", outlier_probability=0.1)), "scale > 1"),
        (
            dict(target=dict(median=dict(value=2.0, unit="dB", provenance=m(1)["provenance"]))),
            "length",
        ),
    ):
        with pytest.raises(ValidationError, match=match):
            dummy(**changes)
    bias = fit_error_model(
        dummy(target=None, bias_covariance=dict(bias_m=[1.0, 0.0], covariance_m2=[4, 0, 0, 1]))
    )
    assert bias.family == "bias_covariance" and bias.scale_m is None


def test_oracle_channel_refuses_ordinary_consumers_and_tampered_truth(sensors, tmp_path):
    class Estimator:
        pass

    with pytest.raises(LeakageError, match="not a declared dummy"):
        OracleErrorModelChannel(sensors, Estimator())
    copy = tmp_path / "tampered"
    shutil.copytree(sensors, copy)
    (copy / "truth_log.parquet").write_bytes(b"x")
    with pytest.raises(ConfigError, match="does not match"):
        DummyModel(dummy(), copy, SEED)


def test_iid_errors_match_target_statistics(sensors, log):
    model = DummyModel(dummy(target=dict(median=m(2.0), p75=m(3.0))), sensors, SEED)
    outputs = run(model, log, range(1, 591))
    times = np.array([o.time_s for o in outputs])
    position = np.array([o.position_enu_m for o in outputs])
    radii = np.linalg.norm(position - truth_xy(sensors, times), axis=1)
    target = fit_error_model(model.config)
    analytic = {r.statistic: r.analytic_m for r in target.rows}
    assert abs(np.median(radii) / analytic["median"] - 1) < 0.12
    assert abs(np.quantile(radii, 0.75) / analytic["p75"] - 1) < 0.12
    assert all(o.label == LABEL and o.valid for o in outputs)
    sigma2 = target.per_axis_sigma_m**2
    assert outputs[0].covariance_m2 == (sigma2, 0.0, 0.0, sigma2)
    again = run(DummyModel(model.config, sensors, SEED), log, range(1, 591))
    assert [o.position_enu_m for o in again] == [o.position_enu_m for o in outputs]
    other = run(DummyModel(model.config, sensors, SEED + 1), log, range(1, 5))
    assert other[0].position_enu_m != outputs[0].position_enu_m


def test_temporal_ar1_and_spatial_field(sensors, log):
    ar = DummyModel(dummy(ar1_coefficient=0.6), sensors, SEED)
    outputs = run(ar, log, range(1, 591))
    times = np.array([o.time_s for o in outputs])
    error = np.array([o.position_enu_m for o in outputs]) - truth_xy(sensors, times)
    lag1 = np.mean([np.corrcoef(error[:-1, c], error[1:, c])[0, 1] for c in range(2)])
    assert abs(lag1 - 0.6) < 0.12
    iid = run(DummyModel(dummy(), sensors, SEED), log, range(1, 591))
    iid_error = np.array([o.position_enu_m for o in iid]) - truth_xy(sensors, times)
    assert abs(np.corrcoef(iid_error[:-1, 0], iid_error[1:, 0])[0, 1]) < 0.12
    spatial = DummyModel(dummy(spatial_fraction=1.0, spatial_length=m(5.0)), sensors, SEED)
    seated = run(spatial, log, range(100, 400, 50))  # the walker is seated at the start
    seated_truth = truth_xy(sensors, np.array([o.time_s for o in seated]))
    seated_error = np.array([o.position_enu_m for o in seated]) - seated_truth
    assert np.allclose(seated_error, seated_error[0], atol=1e-6)
    # Random-Fourier-feature covariance approaches exp(-d^2 / 2 l^2) across realisations.
    d, length = 4.0, 5.0
    a, b = [], []
    for seed in range(300):
        field = DummyModel(dummy(spatial_fraction=1.0, spatial_length=m(length)), sensors, seed)
        a.append(field._spatial((0.0, 0.0))[0])
        b.append(field._spatial((d, 0.0))[0])
    assert abs(np.var(a) - 1) < 0.2
    assert abs(np.corrcoef(a, b)[0, 1] - math.exp(-(d**2) / (2 * length**2))) < 0.12


def test_availability_reads_measurements_and_never_shifts_draws(sensors, log):
    base = DummyModel(dummy(rate_hz=10.0, window_s=0.3), sensors, SEED)
    gated = DummyModel(
        dummy(rate_hz=10.0, window_s=0.3, availability=[dict(modality="ble", min_count=4)]),
        sensors,
        SEED,
    )
    free = run(base, log, range(1, 59))
    limited = run(gated, log, range(1, 59))
    assert any(not o.valid for o in limited) and any(o.valid for o in limited)
    assert all(o.reason.startswith("availability") for o in limited if not o.valid)
    for a, b in zip(free, limited, strict=True):
        if b.valid:
            assert a.position_enu_m == b.position_enu_m


def test_zone_scale_calibration_factor_and_classes(sensors, log):
    truth = pq.read_table(sensors / "truth_log.parquet", columns=["building_id"])
    building = truth.column("building_id").to_pylist()[100]
    zone = "zone_under_test"
    base = DummyModel(dummy(rate_hz=1.0, window_s=1.0), sensors, SEED)
    scaled = DummyModel(
        dummy(
            rate_hz=1.0,
            window_s=1.0,
            zone_scales=[dict(zone_id=zone, scale=3.0)],
            reported_sigma_factor=2.0,
            classes=[dict(level="building", labels=[building, "other"], accuracy=1.0)],
        ),
        sensors,
        SEED,
    )
    # The short seated walk never enters a zone; place the truth in one for this check.
    inside = scaled.channel.membership
    scaled.channel.membership = lambda t: (*inside(t)[:2], (zone,))
    a, b = run(base, log, [1])[0], run(scaled, log, [1])[0]
    t = truth_xy(sensors, np.array([1.0]))[0]
    assert np.allclose(np.subtract(b.position_enu_m, t), 3 * np.subtract(a.position_enu_m, t))
    assert math.isclose(b.covariance_m2[0], a.covariance_m2[0] * 36)
    assert b.class_probabilities[0].probabilities == (1.0, 0.0)
    wrong = DummyModel(
        dummy(
            rate_hz=1.0,
            window_s=1.0,
            classes=[dict(level="building", labels=["X", "Y"], accuracy=0.9)],
        ),
        sensors,
        SEED,
    )
    with pytest.raises(ConfigError, match="not a listed label"):
        run(wrong, log, [1])
    noisy = DummyModel(
        dummy(classes=[dict(level="building", labels=[building, "b2", "b3"], accuracy=0.6)]),
        sensors,
        SEED,
    )
    hits = [
        o.class_probabilities[0].labels[int(np.argmax(o.class_probabilities[0].probabilities))]
        == building
        for o in run(noisy, log, range(1, 591))
    ]
    assert abs(np.mean(hits) - 0.6) < 0.08


def test_bias_covariance_mode_and_heavy_tails(sensors, log):
    biased = DummyModel(
        dummy(
            target=None, bias_covariance=dict(bias_m=[1.5, -0.5], covariance_m2=[0.25, 0, 0, 0.25])
        ),
        sensors,
        SEED,
    )
    outputs = run(biased, log, range(1, 591))
    error = np.array([o.position_enu_m for o in outputs]) - truth_xy(
        sensors, np.array([o.time_s for o in outputs])
    )
    assert np.allclose(error.mean(axis=0), [1.5, -0.5], atol=0.08)
    assert outputs[0].covariance_m2 == (0.25, 0.0, 0.0, 0.25)
    heavy = DummyModel(dummy(distribution=dict(family="student_t", dof=3.0)), sensors, SEED)
    radii = np.linalg.norm(
        np.array([o.position_enu_m for o in run(heavy, log, range(1, 591))])
        - truth_xy(sensors, np.arange(1, 591) / 100.0),
        axis=1,
    )
    assert np.quantile(radii, 0.99) / np.median(radii) > 3.5  # heavier than Rayleigh's ~2.6


def test_default_dummies_and_runner_labels(sensors, tmp_path):
    from thesisim.models.runner import ModelRunProject, run_models

    defaults = default_dummies()
    assert [d.name for d in defaults] == [
        "dummy_ble",
        "dummy_wifi",
        "dummy_ble_wifi",
        "dummy_magnetic",
    ]
    assert all(d.target is not None for d in defaults)
    ErrorDistribution.model_validate(defaults[3].distribution.model_dump())
    project = ModelRunProject.model_validate_json(
        json.dumps(
            dict(
                models=[
                    dict(kind="dummy", config=json.loads(d.model_dump_json())) for d in defaults
                ]
            )
        )
    )
    root = sensors.parent.parent / "dummy_runs"
    first = run_models(project, sensors, base_dir=tmp_path, output_root=root)
    second = run_models(project, sensors, base_dir=tmp_path, output_root=root)
    assert (first / "model_outputs.parquet").read_bytes() == (
        second / "model_outputs.parquet"
    ).read_bytes()
    table = pq.read_table(first / "model_outputs.parquet")
    assert set(table.column("label").to_pylist()) == {LABEL}
    assert json.loads(table.schema.metadata[b"thesisim.dummy_models"]) == sorted(
        d.name for d in defaults
    )
    manifest = json.loads((first / "run_manifest.json").read_text())
    assert manifest["dummy_models"] == sorted(d.name for d in defaults)
    card = yaml.safe_load((first / "data_card.yaml").read_text(encoding="utf-8"))
    assert card["dummy_label"] == LABEL
    saved = yaml.safe_load((first / "models/dummy_ble/model_card.yaml").read_text(encoding="utf-8"))
    assert saved["framework"] == "dummy" and LABEL in saved["description"]
    assert saved["training_data_fingerprint"] == []
    assert (first / "models/dummy_ble/error_model_validation.json").is_file()
    summary = json.loads((first / "summary.json").read_text())
    assert summary["models"]["dummy_magnetic"]["valid"] > 0


def test_models_replay_script_short_pair(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "thesisim_models_replay_test", ROOT / "04_codebase/scripts/thesisim_models_replay.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    record = module.run(4.0, (ROOT / "data/thesisim/test_m5_replay" / tmp_path.name).resolve(), 30)
    assert record["identical"] >= 8
    assert set(record["models"]) == {
        "dummy_ble",
        "dummy_wifi",
        "dummy_ble_wifi",
        "dummy_magnetic",
        "knn_matcher",
    }
