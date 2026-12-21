"""M5 ML model layer: interface, truth-free log, cards, preprocessing, loaders, matchers, runner."""

import hashlib
import io
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from pydantic import ValidationError
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from thesisloc.preprocessing.conditioning import Conditioner
from thesisloc.preprocessing.magnetic import magnetic_features
from thesisloc.preprocessing.rssi import encode_rssi
from thesisloc.simulation.sensors import rss_log_distance_dbm

from thesisim.core.errors import ConfigError, LeakageError, ModelLoadError
from thesisim.models.artifacts import ArtifactRef
from thesisim.models.card import ModelCard, TrainingDataset, load_model_card
from thesisim.models.interface import (
    ClassProbabilities,
    InputSpec,
    ModelOutput,
    RadioReports,
    SensorWindow,
    VectorReports,
)
from thesisim.models.leakage import (
    RadioMapIdentity,
    RunContext,
    check_card,
    check_matcher_map,
)
from thesisim.models.loaders import load_model
from thesisim.models.matchers import (
    KnnConfig,
    KnnMatcher,
    Multilateration,
    MultilaterationConfig,
    RadioMap,
)
from thesisim.models.preprocessing import (
    Pipeline,
    PipelineConfig,
    RssEncoding,
    android_orientation_deg,
)
from thesisim.models.sensor_log import SensorLog, sensor_log_from_rows

pytestmark = pytest.mark.slow

HEX = "0" * 64
EXP_ML_07 = dict(
    encoding="exponential",
    sensitivity_floor_dbm=-104.0,
    below_floor_margin_db=6.0,
    c_dbm=-110.0,
    alpha=24.0,
)
BLE = ("b0", "b1", "b2", "b3")
LOG_SCHEMA = pa.schema(
    [
        ("sensor", pa.string()),
        ("index", pa.int64()),
        ("timestamp_s", pa.float64()),
        ("report_time_s", pa.float64()),
        ("value", pa.list_(pa.float64())),
        ("unit", pa.string()),
        (
            "radio",
            pa.struct([("technology", pa.string()), ("transmitter_id", pa.string())]),
        ),
    ],
    metadata={b"thesisim.schema_version": b"3", b"thesisim.product": b"sensor observations"},
)


def radio_row(t, tech, tx, rssi):
    return dict(
        sensor=tech,
        index=0,
        timestamp_s=t,
        report_time_s=t,
        value=[rssi],
        unit="dBm",
        radio=dict(technology=tech, transmitter_id=tx),
    )


def vector_row(t, kind, value):
    unit = {"magnetometer": "uT", "accelerometer": "m/s2"}[kind]
    return dict(
        sensor=kind,
        index=0,
        timestamp_s=t,
        report_time_s=t,
        value=list(value),
        unit=unit,
        radio=None,
    )


def small_log():
    rows = []
    for k in range(1, 41):
        t = k * 0.1
        rows.append(vector_row(t, "accelerometer", (0.0, 0.0, 9.81)))
        rows.append(vector_row(t + 0.01, "magnetometer", (0.0, 20.0 + 0.1 * k, -30.0)))
        if k % 5 == 0:
            for j, tx in enumerate(BLE):
                if not (tx == "b3" and t >= 2.0):
                    rows.append(radio_row(t + 0.02, "ble", tx, -60.0 - 5 * j - 0.1 * k))
    rows.sort(key=lambda r: r["report_time_s"])
    return sensor_log_from_rows(rows, LOG_SCHEMA)


def rss_pipeline(**changes):
    block = dict(
        kind="rss", name="ble", technologies=["ble"], transmitter_ids=list(BLE), encoding=EXP_ML_07
    )
    return PipelineConfig.model_validate_json(json.dumps(dict(blocks=[block | changes])))


def spec(**changes):
    raw = dict(modalities=["ble"], transmitter_ids=list(BLE), window_s=1.0, rate_hz=1.0)
    return InputSpec.model_validate_json(json.dumps(raw | changes))


def test_input_spec_and_output_contracts():
    with pytest.raises(ValidationError, match="unique"):
        spec(modalities=["ble", "ble"])
    with pytest.raises(ValidationError, match="unique"):
        spec(transmitter_ids=["a", "a"])
    base = dict(model="m", label="x", time_s=1.0, report_time_s=1.0)
    with pytest.raises(ValidationError, match="presence"):
        ModelOutput(**base, valid=True)
    with pytest.raises(ValidationError, match="before"):
        ModelOutput(**(base | {"report_time_s": 0.5}), valid=False)
    with pytest.raises(ValidationError, match="symmetric"):
        ModelOutput(**base, valid=True, position_enu_m=(0, 0), covariance_m2=(1, 0.2, 0.1, 1))
    with pytest.raises(ValidationError, match="semidefinite"):
        ModelOutput(**base, valid=True, position_enu_m=(0, 0), covariance_m2=(1, 2, 2, 1))
    with pytest.raises(ValidationError, match="no covariance"):
        ModelOutput(**base, valid=False, covariance_m2=(1, 0, 0, 1))
    with pytest.raises(ValidationError, match="sum to one"):
        ClassProbabilities(level="building", labels=("A", "B"), probabilities=(0.5, 0.6))
    ok = ModelOutput(**base, valid=True, position_enu_m=(1.0, 2.0), covariance_m2=(1, 0, 0, 2))
    assert ok.position_enu_m == (1.0, 2.0)


def test_sensor_log_refuses_truth_and_cuts_causal_windows():
    log = small_log()
    window = log.window(2.0, 1.0)
    assert window.start_s == 1.0
    assert (window.magnetometer.report_time_s > 1.0).all()
    assert (window.magnetometer.report_time_s <= 2.0).all()
    assert (window.radio.report_time_s <= 2.0).all()
    assert window.detected("ble") == BLE
    truth = pa.table({"sensor": ["x"], "report_time_s": [0.0], "body_position_enu_m": [[0, 0, 0]]})
    with pytest.raises(LeakageError, match="forbidden columns"):
        SensorLog.from_table(truth, HEX)
    audit = pa.table(
        {"sensor": ["x"], "report_time_s": [0.0], "timestamp_s": [0.0], "value": [[1.0]]}
    ).replace_schema_metadata({b"thesisim.product": b"radio audit - forbidden for inference"})
    with pytest.raises(LeakageError, match="truth or audit"):
        SensorLog.from_table(audit, HEX)
    unordered = pa.table(
        {
            "sensor": ["x", "x"],
            "report_time_s": [1.0, 0.0],
            "timestamp_s": [0, 0],
            "value": [[1], [1]],
        }
    )
    with pytest.raises(ConfigError, match="ordered"):
        SensorLog.from_table(unordered, HEX)


def test_future_reports_never_change_earlier_features():
    log = small_log()
    pipeline = Pipeline(rss_pipeline(aggregation="mean"), spec(), None)
    before = pipeline.run(log.window(2.0, 1.0))
    rows = [radio_row(2.0001, "ble", "b0", -20.0), radio_row(3.5, "ble", "b1", -20.0)]
    later = sensor_log_from_rows(
        sorted(
            [*(_rows_of(log)), *rows],
            key=lambda r: r["report_time_s"],
        ),
        LOG_SCHEMA,
    )
    after = Pipeline(rss_pipeline(aggregation="mean"), spec(), None).run(later.window(2.0, 1.0))
    assert np.array_equal(before.vector, after.vector)


def _rows_of(log):
    rows = []
    for t, tech, tx, v in zip(
        log.radio.report_time_s, log.radio.technology, log.radio.transmitter_id, log.radio.rssi_dbm
    ):
        rows.append(radio_row(float(t), str(tech), str(tx), float(v)))
    for kind, reports in (("magnetometer", log.magnetometer), ("accelerometer", log.accelerometer)):
        for t, v in zip(reports.report_time_s, reports.value):
            rows.append(vector_row(float(t), kind, v))
    return rows


@pytest.mark.parametrize("aggregation", ["last", "mean", "max"])
def test_rss_block_reuses_encode_rssi_unchanged(aggregation):
    log = small_log()
    window = log.window(3.0, 1.0)
    features = Pipeline(rss_pipeline(aggregation=aggregation), spec(), None).run(window)
    assert features.valid and features.trace[0].name == "ble/aggregated_dbm"
    expected = []
    for tx in BLE:
        heard = window.radio.rssi_dbm[window.radio.transmitter_id == tx]
        expected.append(
            np.nan
            if not heard.size
            else {"last": heard[-1], "mean": heard.mean(), "max": heard.max()}[aggregation]
        )
    expected = np.array(expected)
    assert np.isnan(expected[3])  # b3 silent after 2 s: missing, never a sentinel
    missing = np.isnan(expected)
    direct = encode_rssi(np.where(missing, 0, expected)[None], missing[None], EXP_ML_07)[0]
    assert np.array_equal(features.vector, direct)
    strict = Pipeline(rss_pipeline(min_detected=4), spec(), None).run(window)
    assert not strict.valid and "3 of 4" in strict.reason


def test_encoding_and_pipeline_validation():
    with pytest.raises(ValidationError, match="alpha"):
        RssEncoding(encoding="exponential", sensitivity_floor_dbm=-104, below_floor_margin_db=6)
    with pytest.raises(ValidationError, match="min_detected"):
        rss_pipeline(min_detected=5)
    with pytest.raises(ValidationError, match="stored parameters"):
        PipelineConfig.model_validate_json(
            json.dumps(
                dict(
                    blocks=[rss_pipeline().blocks[0].model_dump()], conditioning={"mode": "zscore"}
                )
            )
        )
    with pytest.raises(ConfigError, match="RSS block order"):
        Pipeline(rss_pipeline(), spec(transmitter_ids=list(reversed(BLE))), None)


def artifact(package: Path, name: str, data: bytes) -> dict:
    (package / name).write_bytes(data)
    return dict(path=name, sha256=hashlib.sha256(data).hexdigest())


def test_stored_conditioning_and_pca_are_applied_without_fitting(tmp_path, monkeypatch):
    location, scale = np.array([0.1, 0.2, 0.3, 0.4]), np.array([1.0, 2.0, 0.5, 4.0])
    buffer = io.BytesIO()
    np.savez(buffer, location=location, scale=scale)
    params = artifact(tmp_path, "cond.npz", buffer.getvalue())
    pca = PCA(n_components=2).fit(np.random.default_rng(0).normal(size=(30, 4)))
    pca_buffer = io.BytesIO()
    joblib.dump(pca, pca_buffer)
    pca_ref = artifact(tmp_path, "pca.joblib", pca_buffer.getvalue())
    config = PipelineConfig.model_validate_json(
        json.dumps(
            dict(
                blocks=[rss_pipeline().blocks[0].model_dump()],
                conditioning=dict(mode="zscore", parameters=params),
                pca=dict(artifact=pca_ref, n_components=2),
            )
        )
    )
    monkeypatch.setattr(Conditioner, "fit", lambda *a, **k: pytest.fail("fit called"))
    monkeypatch.setattr(PCA, "fit", lambda *a, **k: pytest.fail("fit called"))
    window = small_log().window(3.0, 1.0)
    features = Pipeline(config, spec(), tmp_path).run(window)
    raw = Pipeline(rss_pipeline(), spec(), None).run(window).vector
    conditioned = (raw - location) / scale
    assert np.allclose(features.trace[-2].values, conditioned, rtol=1e-6)
    assert np.allclose(
        features.vector, pca.transform(conditioned[None].astype(np.float32))[0], rtol=1e-5
    )
    assert [s.name for s in features.trace][-2:] == ["conditioned", "pca"]
    (tmp_path / "cond.npz").write_bytes(b"tampered")
    with pytest.raises(ModelLoadError, match="does not match"):
        Pipeline(config, spec(), tmp_path)


def test_artifact_paths_cannot_escape_the_package(tmp_path):
    for bad in ("../x.bin", "/abs.bin", "C:/x.bin", "a\\b.bin"):
        with pytest.raises(ValidationError, match="relative"):
            ArtifactRef(path=bad, sha256=HEX)
    with pytest.raises(ModelLoadError, match="missing"):
        ArtifactRef(path="none.bin", sha256=HEX).resolve(tmp_path)


def test_android_orientation_known_attitudes():
    flat = android_orientation_deg(np.array([0, 0, 9.81]), np.array([0, 20.0, -30.0]))
    assert np.allclose(flat, [0, 0, 0], atol=1e-9)
    east = android_orientation_deg(np.array([0, 0, 9.81]), np.array([-20.0, 0, -30.0]))
    assert math.isclose(east[0], 90.0, abs_tol=1e-9)  # device top points east
    pitched = android_orientation_deg(np.array([0, 9.81, 0]), np.array([0, 30.0, 20.0]))
    assert math.isclose(pitched[1], -90.0, abs_tol=1e-9)  # upright, top up
    assert android_orientation_deg(np.array([0, 0, 9.81]), np.array([0, 0, 5.0])) is None


def test_magnetic_block_reuses_thesisloc_features_on_measured_attitude():
    log = small_log()
    window = log.window(2.0, 1.0)
    config = PipelineConfig.model_validate_json(
        json.dumps(
            dict(blocks=[dict(kind="magnetic", features=["magnitude", "vertical", "raw_axes"])])
        )
    )
    s = spec(modalities=["magnetic", "accelerometer"], transmitter_ids=[])
    features = Pipeline(config, s, None).run(window)
    assert features.valid
    last = window.magnetometer.value[-1]
    row = np.concatenate((last, [0, 0, 0], android_orientation_deg(np.array([0, 0, 9.81]), last)))
    expected = magnetic_features(
        row[None], {"features": ["magnitude", "vertical", "raw_axes"], "epsilon": 1e-8}
    )
    assert np.allclose(features.vector, expected[0])
    assert features.trace[-1].labels == ("magnitude", "vertical", "mx", "my", "mz")
    wavelet = PipelineConfig.model_validate_json(
        json.dumps(
            dict(
                blocks=[
                    dict(
                        kind="magnetic",
                        features=["magnitude"],
                        wavelet=dict(level=1),
                        smoothing=dict(method="savgol", window_length=5),
                        min_samples=4,
                    )
                ]
            )
        )
    )
    denoised = Pipeline(wavelet, s, None).run(window)
    assert denoised.valid and denoised.vector.shape == (1,)
    empty = Pipeline(config, s, None).run(log.window(0.05, 0.04))
    assert not empty.valid


def write_card(package: Path, card: dict) -> None:
    (package / "model_card.yaml").write_text(yaml.safe_dump(card), encoding="utf-8")


def card_dict(framework, art, **extra):
    return dict(
        name=f"{framework}_model",
        version="1.0",
        framework=framework,
        input=dict(
            modalities=["ble"], transmitter_ids=list(BLE), window_s=1.0, rate_hz=1.0, latency_s=0.25
        ),
        preprocessing=json.loads(rss_pipeline().model_dump_json()),
        output=dict(position_mean_m=[10.0, -5.0], position_scale_m=[2.0, 4.0]),
        training_data_fingerprint=[dict(dataset_id="external_set", sha256="1" * 64)],
        artifact=art,
        **extra,
    )


def linear_package(tmp_path):
    X = np.random.default_rng(1).normal(size=(40, 4))
    W = np.array([[1, 0], [0, 1], [0.5, -0.5], [0.2, 0.1]])
    estimator = LinearRegression().fit(X, X @ W + [0.3, -0.2])
    buffer = io.BytesIO()
    joblib.dump(estimator, buffer)
    return estimator, artifact(tmp_path, "model.joblib", buffer.getvalue())


def onnx_bytes(weight, bias):
    """Hand-encoded ONNX graph y = x @ W + B (protobuf wire format, opset 13)."""

    def varint(n):
        out = bytearray()
        while True:
            b, n = n & 0x7F, n >> 7
            out.append(b | 0x80 if n else b)
            if not n:
                return bytes(out)

    def ld(field, payload):
        return varint(field << 3 | 2) + varint(len(payload)) + payload

    def vi(field, n):
        return varint(field << 3) + varint(n)

    def s(field, text):
        return ld(field, text.encode())

    def tensor(name, array):
        a = np.ascontiguousarray(array, dtype="<f4")
        return b"".join(vi(1, d) for d in a.shape) + vi(2, 1) + s(8, name) + ld(9, a.tobytes())

    def value_info(name, dims):
        shape = b"".join(ld(1, s(2, d) if isinstance(d, str) else vi(1, d)) for d in dims)
        return s(1, name) + ld(2, ld(1, vi(1, 1) + ld(2, shape)))

    def node(op, inputs, outputs):
        return b"".join(s(1, i) for i in inputs) + b"".join(s(2, o) for o in outputs) + s(4, op)

    graph = (
        ld(1, node("MatMul", ["x", "W"], ["h"]))
        + ld(1, node("Add", ["h", "B"], ["y"]))
        + s(2, "g")
        + ld(5, tensor("W", weight))
        + ld(5, tensor("B", bias))
        + ld(11, value_info("x", ["n", weight.shape[0]]))
        + ld(12, value_info("y", ["n", weight.shape[1]]))
    )
    return vi(1, 8) + ld(7, graph) + ld(8, s(1, "") + vi(2, 13))


def test_sklearn_package_round_trip_and_tamper(tmp_path):
    estimator, art = linear_package(tmp_path)
    write_card(tmp_path, card_dict("sklearn_joblib", art))
    model, card_sha = load_model(tmp_path)
    assert card_sha == hashlib.sha256((tmp_path / "model_card.yaml").read_bytes()).hexdigest()
    window = small_log().window(3.0, 1.0)
    features = model.preprocess(window)
    output = model.predict(features)
    raw = estimator.predict(features.vector[None])[0]
    assert np.allclose(output.position_enu_m, np.array([10.0, -5.0]) + np.array([2.0, 4.0]) * raw)
    assert output.report_time_s == 3.25 and output.label == "scikit-learn model"
    (tmp_path / "model.joblib").write_bytes(b"not the pinned file")
    with pytest.raises(ModelLoadError, match="does not match"):
        load_model(tmp_path)


def test_onnx_and_torchscript_and_autoencoder_packages(tmp_path):
    torch = pytest.importorskip("torch")
    weight = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.float32) / 10
    bias = np.array([0.5, -1.0], dtype=np.float32)
    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir()
    write_card(
        onnx_dir, card_dict("onnx", artifact(onnx_dir, "m.onnx", onnx_bytes(weight, bias)), onnx={})
    )
    window = small_log().window(3.0, 1.0)
    onnx_model, _ = load_model(onnx_dir)
    features = onnx_model.preprocess(window)
    expected = np.array([10.0, -5.0]) + np.array([2.0, 4.0]) * (features.vector @ weight + bias)
    assert np.allclose(onnx_model.predict(features).position_enu_m, expected, rtol=1e-6)

    ts_dir = tmp_path / "ts"
    ts_dir.mkdir()
    linear = torch.nn.Linear(4, 2)
    with torch.no_grad():
        linear.weight.copy_(torch.from_numpy(weight.T.copy()))
        linear.bias.copy_(torch.from_numpy(bias))
    buffer = io.BytesIO()
    torch.jit.save(torch.jit.script(linear), buffer)
    write_card(ts_dir, card_dict("torchscript", artifact(ts_dir, "m.pt", buffer.getvalue())))
    ts_model, _ = load_model(ts_dir)
    assert np.allclose(ts_model.predict(features).position_enu_m, expected, rtol=1e-6)

    from thesisloc.models.autoencoders import LocalizationAutoencoder, predict_array

    ae_dir = tmp_path / "ae"
    ae_dir.mkdir()
    arch = dict(
        input_dim=4,
        latent_dim=3,
        hidden_dims=[5],
        model_type="dae",
        activation="relu",
        dropout=0.0,
        n_buildings=2,
        n_floors=1,
    )
    torch.manual_seed(0)
    network = LocalizationAutoencoder(**arch)
    buffer = io.BytesIO()
    torch.save(network.state_dict(), buffer)
    card = card_dict(
        "thesisloc_autoencoder", artifact(ae_dir, "ae.pt", buffer.getvalue()), autoencoder=arch
    )
    card["output"]["class_levels"] = [dict(level="building", labels=["A", "B"])]
    write_card(ae_dir, card)
    ae_model, _ = load_model(ae_dir)
    output = ae_model.predict(features)
    direct = predict_array(network, features.vector[None], 1)
    assert np.allclose(
        output.position_enu_m, np.array([10.0, -5.0]) + np.array([2.0, 4.0]) * direct["position"][0]
    )
    assert output.predicted_classes[0].label == ["A", "B"][int(direct["building"][0])]
    assert output.covariance_m2 is None and output.class_probabilities == ()


def test_card_validation_rules(tmp_path):
    _, art = linear_package(tmp_path)
    base = card_dict("sklearn_joblib", art)
    for change, match in (
        ({"artifact": None}, "artifact"),
        ({"preprocessing": None}, "pipeline"),
        ({"onnx": {}}, "onnx options"),
        ({"output": {"covariance": "reported"}}, None),
        ({"reference_data": [dict(dataset_id="m")]}, "training-free"),
    ):
        raw = base | change
        if match is None:
            write_card(tmp_path, raw)
            with pytest.raises(ModelLoadError, match="no covariance"):
                load_model(tmp_path)
            continue
        with pytest.raises(ValidationError, match=match):
            ModelCard.model_validate_json(json.dumps(raw))
    with pytest.raises(ValidationError, match="never trained"):
        ModelCard.model_validate_json(
            json.dumps(dict(base, framework="knn_matcher", artifact=None, preprocessing=None))
        )
    (tmp_path / "model_card.yaml").write_text("name: a\nname: b\n", encoding="utf-8")
    with pytest.raises(ModelLoadError, match="Duplicate"):
        load_model_card(tmp_path)


CONTEXT = RunContext(sensor_log_sha256="a" * 64, run_seed=1, survey_seed=2, world_hash="b" * 64)


def test_leakage_guard_rules():
    card = ModelCard.model_validate_json(
        json.dumps(
            card_dict(
                "sklearn_joblib",
                dict(path="m.joblib", sha256=HEX),
            )
            | dict(
                training_data_fingerprint=[
                    dict(dataset_id="same_survey", world_hash="b" * 64, survey_seed=2),
                    dict(dataset_id="by_hash", sha256="c" * 64),
                    dict(dataset_id="own_log", sha256="a" * 64),
                    dict(dataset_id="other", world_hash="b" * 64, survey_seed=3),
                ]
            )
        )
    )
    shared = RadioMapIdentity(
        dataset_id="m", sha256="c" * 64, world_hash="b" * 64, survey_seed=2, run_seed=9
    )
    codes = [
        (f.code, f.message.split()[4])
        for f in check_card(card, CONTEXT, [shared])
        if "dataset" in f.message
    ]
    assert ("training_map_shares_run_survey", "same_survey") in codes
    assert ("training_map_shares_run_survey", "by_hash") in codes
    assert all("other" not in m for _, m in codes)
    assert any(f.code == "trained_on_run_sensor_log" for f in check_card(card, CONTEXT, [shared]))
    unknown = card.model_copy(update={"training_data_fingerprint": ()})
    assert [f.code for f in check_card(unknown, CONTEXT)] == ["unknown_training_data"]
    run_seed_map = shared.model_copy(update={"survey_seed": 1})
    with pytest.raises(LeakageError, match="different survey seed"):
        check_matcher_map("knn", run_seed_map, CONTEXT)
    assert check_matcher_map("knn", shared, CONTEXT) == []
    other = shared.model_copy(update={"world_hash": "d" * 64})
    assert check_matcher_map("knn", other, CONTEXT)[0].code == "matcher_map_other_world"


def synthetic_map(rss, positions, refs=None, tx_xy=None):
    ids = tuple(f"b{j}" for j in range(rss.shape[1]))
    return RadioMap(
        identity=RadioMapIdentity(
            dataset_id="map", sha256=HEX, world_hash=HEX, survey_seed=5, run_seed=6
        ),
        transmitter_ids=ids,
        technology={t: "ble" for t in ids},
        transmitter_xy=tx_xy or {t: (float(j), 0.0) for j, t in enumerate(ids)},
        reference_ids=np.asarray(refs if refs is not None else [f"rp{i}" for i in range(len(rss))]),
        position_xy=np.asarray(positions, dtype=float),
        rss_dbm=np.asarray(rss, dtype=float),
        split=np.asarray(["train"] * len(rss)),
    )


def window_with(rssi, t=1.0):
    ids = [f"b{j}" for j, v in enumerate(rssi) if not np.isnan(v)]
    values = [v for v in rssi if not np.isnan(v)]
    n = len(ids)
    return SensorWindow(
        time_s=t,
        start_s=t - 1,
        radio=RadioReports(
            np.full(n, t),
            np.full(n, t),
            np.asarray(["ble"] * n),
            np.asarray(ids),
            np.asarray(values, float),
        ),
        magnetometer=VectorReports(np.empty(0), np.empty(0), np.empty((0, 3))),
        accelerometer=VectorReports(np.empty(0), np.empty(0), np.empty((0, 3))),
    )


def test_knn_uniform_weighted_and_point_mean():
    rss = np.array([[-50, -70, -90], [-90, -70, -50], [-70, -50, -70], [-52, -72, -88]])
    positions = [[0, 0], [10, 0], [5, 5], [1, 0]]
    radio_map = synthetic_map(rss, positions)
    config = KnnConfig(
        technologies=("ble",), k=2, weighting="uniform", encoding=RssEncoding(**EXP_ML_07)
    )
    knn = KnnMatcher(config, radio_map)
    output = knn.predict(knn.preprocess(window_with([-51, -71, -89])))
    assert output.position_enu_m == (0.5, 0.0)
    weighted = KnnMatcher(config.model_copy(update={"weighting": "inverse_distance"}), radio_map)
    x = weighted.predict(weighted.preprocess(window_with([-50, -70, -90]))).position_enu_m[0]
    assert 0.0 < x < 0.5  # the exact match dominates
    card = knn.model_card()
    assert card.framework == "knn_matcher" and card.reference_data[0].dataset_id == "map"
    grouped = synthetic_map(
        np.array([[-50, np.nan, -90], [-60, -70, np.nan], [-90, -70, -50]]),
        [[0, 0], [0, 0], [10, 0]],
        refs=["a", "a", "b"],
    )
    one = KnnMatcher(config.model_copy(update={"k": 1}), grouped)
    assert np.allclose(
        one.references[0],
        encode_rssi(np.array([[-55.0, -70.0, -90.0]]), np.zeros((1, 3), bool), EXP_ML_07)[0],
    )
    silent = knn.preprocess(window_with([np.nan, np.nan, np.nan]))
    assert not silent.valid and knn.predict(silent).valid is False
    with pytest.raises(ConfigError, match="fewer than k"):
        KnnMatcher(config.model_copy(update={"k": 5}), radio_map)


def corpus(value, unit):
    return dict(
        value=value,
        unit=unit,
        provenance=dict(kind="thesis_corpus", reference="EQ-004", note="corpus"),
    )


def test_multilateration_recovers_noise_free_position_and_guards_geometry():
    anchors = {"b0": (0.0, 0.0), "b1": (10.0, 0.0), "b2": (0.0, 10.0), "b3": (10.0, 10.0)}
    radio_map = synthetic_map(np.full((1, 4), -60.0), [[0, 0]], tx_xy=anchors)
    config = MultilaterationConfig.model_validate_json(
        json.dumps(
            dict(
                rss_at_d0=corpus(-41.5, "dBm"),
                d0=corpus(1.0, "m"),
                path_loss_exponent=corpus(2.0, "1"),
                aggregation="last",
            )
        )
    )
    model = Multilateration(config, radio_map)
    truth = np.array([3.0, 4.0])
    rssi = [
        rss_log_distance_dbm(float(np.linalg.norm(truth - np.array(a))), -41.5, 1.0, 2.0)
        for a in anchors.values()
    ]
    output = model.predict(model.preprocess(window_with(rssi)))
    assert np.allclose(output.position_enu_m, truth, atol=1e-6)
    two = model.preprocess(window_with([rssi[0], rssi[1], np.nan, np.nan]))
    assert not two.valid and "anchors" in two.reason
    line = synthetic_map(
        np.full((1, 3), -60.0), [[0, 0]], tx_xy={"b0": (0, 0), "b1": (5, 0), "b2": (10, 0)}
    )
    flat = Multilateration(config, line).preprocess(window_with(rssi[:3]))
    assert not flat.valid and "collinear" in flat.reason
    far = model.predict(model.preprocess(window_with([-140.0, -140.0, -140.0, -40.0])))
    assert not far.valid and "diverged" in far.reason
    with pytest.raises(ValidationError, match="exponent"):
        MultilaterationConfig.model_validate_json(
            json.dumps(
                dict(
                    rss_at_d0=corpus(-41.5, "dBm"),
                    d0=corpus(1.0, "m"),
                    path_loss_exponent=corpus(2.0, "dB"),
                )
            )
        )


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    """A short default-suite sensor run and a coarse radio map from the default survey seed."""
    import sys

    from thesisim.radiomap.design import SurveyDesign
    from thesisim.radiomap.generate import write_radiomap
    from thesisim.radiomap.project import CollectionConfig, RadioMapProject, load_radiomap_project
    from thesisim.sensors.generate import write_inertial
    from thesisim.sensors.suite import default_sensor_suite

    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "04_codebase/scripts"))
    import thesisim_paired_replay as replay

    out = tmp_path_factory.mktemp("m5")
    base = load_radiomap_project()
    survey = SurveyDesign(**(base.survey.model_dump() | {"method": "random", "random_count": 40}))
    collection = CollectionConfig(
        **(
            base.collection.model_dump()
            | {"samples_per_point": 1, "headings": base.collection.headings[:1]}
        )
    )
    radio_map = write_radiomap(
        RadioMapProject(**(base.model_dump() | {"survey": survey, "collection": collection})),
        output_root=out / "maps",
    )
    sensors = write_inertial(
        replay.with_duration(default_sensor_suite(), 6.0), output_root=out / "sensors"
    )
    return out, radio_map, sensors


def run_file(tmp_path, radio_map, models):
    path = tmp_path / "models.yaml"
    path.write_text(
        yaml.safe_dump(dict(schema_version=1, trace=True, models=models)), encoding="utf-8"
    )
    return path


def test_runner_replays_byte_identically_and_records_the_guard(bundles, tmp_path):
    from thesisim.cli import main
    from thesisim.models.runner import load_model_run, run_models

    out, radio_map, sensors = bundles
    package = tmp_path / "pkg"
    package.mkdir()
    rng = np.random.default_rng(2)
    ids = ["A_ble_000", "A_ble_001", "A_ble_002", "A_ble_003"]
    X = rng.normal(size=(30, 4))
    estimator = LinearRegression().fit(X, X[:, :2])
    buffer = io.BytesIO()
    joblib.dump(estimator, buffer)
    card = card_dict("sklearn_joblib", artifact(package, "m.joblib", buffer.getvalue()))
    card["input"]["transmitter_ids"] = ids
    card["preprocessing"]["blocks"][0]["transmitter_ids"] = ids
    card["preprocessing"]["blocks"][0]["min_detected"] = 0
    card["training_data_fingerprint"] = [
        dict(
            dataset_id="default_survey",
            world_hash=yaml.safe_load((radio_map / "data_card.yaml").read_text())["world_hash"],
            survey_seed=20260918,
        )
    ]
    write_card(package, card)
    models = [
        dict(kind="package", package="pkg"),
        dict(
            kind="knn",
            radio_map=str(radio_map),
            config=dict(technologies=["ble", "wifi"], encoding=EXP_ML_07),
        ),
    ]
    project = load_model_run(run_file(tmp_path, radio_map, models))
    first = run_models(project, sensors, base_dir=tmp_path, output_root=out / "runs")
    second = run_models(project, sensors, base_dir=tmp_path, output_root=out / "runs")
    for name in (
        "model_outputs.parquet",
        "feature_trace.parquet",
        "leakage_report.json",
        "summary.json",
    ):
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
    assert (first / "models/sklearn_joblib_model/model_card.yaml").is_file()
    manifest = json.loads((first / "run_manifest.json").read_text())
    assert manifest["evidence_label"] == "E0" and manifest["synthetic"] is True
    codes = [f["code"] for f in manifest["leakage_guard"]["findings"]]
    assert codes == ["training_map_shares_run_survey"]
    table = pq.read_table(first / "model_outputs.parquet")
    rows = table.to_pylist()
    assert table.schema.metadata[b"thesisim.evidence_label"] == b"E0"
    assert {r["model"] for r in rows} == {"sklearn_joblib_model", "knn_matcher"}
    assert all(
        r["report_time_s"] == r["time_s"] + (0.25 if r["model"] != "knn_matcher" else 0.0)
        for r in rows
    )
    assert [r["report_time_s"] for r in rows] == sorted(r["report_time_s"] for r in rows)
    timing = json.loads((first / "model_timing.json").read_text())
    assert timing["models"]["knn_matcher"]["calls"] == 6
    card_text = (first / "data_card.yaml").read_text(encoding="utf-8")
    assert "SYNTHETIC" in card_text and "not E4" in card_text
    seeded = dict(models[1], config=dict(models[1]["config"], name="knn_b"))
    bad = run_file(tmp_path, radio_map, [seeded])
    with pytest.raises(LeakageError):
        run_models(
            load_model_run(bad).model_copy(),
            _with_seed(sensors, tmp_path, 20260918),
            base_dir=tmp_path,
            output_root=out / "runs",
        )
    assert (
        main(
            [
                "models",
                "run",
                str(sensors),
                str(run_file(tmp_path, radio_map, models[1:])),
                "--output-root",
                str(out / "cli"),
            ]
        )
        == 0
    )


def _with_seed(sensors, tmp_path, seed):
    """Copy of a sensor bundle whose saved project claims a different run seed."""
    import shutil

    copy = tmp_path / f"sensors_seed_{seed}"
    shutil.copytree(sensors, copy)
    project = yaml.safe_load((copy / "project.thesisim.yaml").read_text(encoding="utf-8"))
    project["run_seed"] = seed
    (copy / "project.thesisim.yaml").write_text(yaml.safe_dump(project), encoding="utf-8")
    return copy


def test_training_dataset_rejects_bad_hash():
    with pytest.raises(ValidationError):
        TrainingDataset(dataset_id="x", sha256="XYZ")


def test_loader_error_paths(tmp_path):
    torch = pytest.importorskip("torch")
    cases = tmp_path / "cases"

    def package(name, framework, data, **extra):
        folder = cases / name
        folder.mkdir(parents=True)
        card = card_dict(framework, artifact(folder, "m.bin", data), **extra)
        write_card(folder, card)
        return folder

    def dumped(obj):
        buffer = io.BytesIO()
        joblib.dump(obj, buffer)
        return buffer.getvalue()

    with pytest.raises(ModelLoadError, match="no predict"):
        load_model(package("nopredict", "sklearn_joblib", dumped({"a": 1})))
    wide = LinearRegression().fit(np.zeros((3, 5)) + np.arange(3)[:, None], np.zeros((3, 2)))
    with pytest.raises(ModelLoadError, match="expects 5 features"):
        load_model(package("wide", "sklearn_joblib", dumped(wide)))
    with pytest.raises(ModelLoadError, match="cannot load ONNX"):
        load_model(package("badonnx", "onnx", b"not a graph"))
    three = LinearRegression().fit(np.random.default_rng(3).normal(size=(9, 4)), np.zeros((9, 3)))
    model, _ = load_model(package("three", "sklearn_joblib", dumped(three)))
    with pytest.raises(ModelLoadError, match="shape"):
        model.predict(model.preprocess(small_log().window(3.0, 1.0)))
    arch = dict(
        input_dim=4,
        latent_dim=3,
        hidden_dims=[5],
        model_type="dae",
        activation="relu",
        dropout=0.0,
        n_buildings=2,
        n_floors=1,
    )
    other = torch.nn.Linear(4, 2)
    buffer = io.BytesIO()
    torch.save(other.state_dict(), buffer)
    with pytest.raises(ModelLoadError, match="does not fit"):
        load_model(package("aebad", "thesisloc_autoencoder", buffer.getvalue(), autoencoder=arch))
    from thesisloc.models.autoencoders import LocalizationAutoencoder

    buffer = io.BytesIO()
    torch.save(LocalizationAutoencoder(**arch).state_dict(), buffer)
    labelled = card_dict("thesisloc_autoencoder", None, autoencoder=arch)
    folder = cases / "aelevels"
    folder.mkdir()
    labelled["artifact"] = artifact(folder, "m.bin", buffer.getvalue())
    labelled["output"]["class_levels"] = [dict(level="building", labels=["only"])]
    write_card(folder, labelled)
    with pytest.raises(ModelLoadError, match="labels must number 2"):
        load_model(folder)
    invalid = model.invalid(model.preprocess(small_log().window(0.05, 0.04)), "test")
    assert invalid.valid is False and invalid.report_time_s == pytest.approx(0.3)


def test_bundle_reader_error_paths(tmp_path):
    from thesisim.models.leakage import radiomap_identity, run_context
    from thesisim.models.sensor_log import verified_artifact

    with pytest.raises(ConfigError, match="no published manifest"):
        verified_artifact(tmp_path, "sensor_log.parquet")
    (tmp_path / "run_manifest.json").write_text(
        json.dumps({"artifact_hashes": {"sensor_log.parquet": HEX, "fingerprints.parquet": HEX}})
    )
    with pytest.raises(ConfigError, match="missing"):
        verified_artifact(tmp_path, "sensor_log.parquet")
    (tmp_path / "fingerprints.parquet").write_bytes(b"x")
    with pytest.raises(ConfigError, match="does not match"):
        radiomap_identity(tmp_path)
    (tmp_path / "project.thesisim.yaml").write_text("- not a mapping\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        run_context(tmp_path, HEX)
    (tmp_path / "project.thesisim.yaml").write_text("run_seed: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="lacks seeds"):
        run_context(tmp_path, HEX)
    no_identity = pa.table(
        {"sensor": ["ble"], "report_time_s": [1.0], "timestamp_s": [1.0], "value": [[-60.0]]}
    )
    with pytest.raises(ConfigError, match="radio identity"):
        SensorLog.from_table(no_identity, HEX)
    vectors = pa.table(
        {
            "sensor": ["magnetometer"],
            "report_time_s": [1.0],
            "timestamp_s": [1.0],
            "value": [[1.0, 2.0]],
        }
    )
    with pytest.raises(ConfigError, match="three components"):
        SensorLog.from_table(vectors, HEX)
