"""REQ-PED-015 at S3/S4: a saved speed command at t* leaves every earlier estimator output.

Extends the paired-replay pattern of ``test_sensor_suite.py::
test_speed_control_keeps_every_earlier_sensor_report`` through the model and estimator
stages: two short runs of the default suite, identical except for one saved
``with_speed_command(t*)``, must produce identical model outputs and estimator/detector
rows for every report time before t*. Estimators are causal (ADR-051, receipt-time
processing); the fixed-lag smoother's ``smoothed`` layer is revised after the fact by
design and is checked separately. Synthetic E0 engineering check, not evidence.
"""

import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from thesisim.batch.single_run import with_speed_command
from thesisim.estimation.runner import default_estimation_project, run_estimation
from thesisim.models.runner import default_model_run, run_models
from thesisim.sensors.generate import write_inertial
from thesisim.sensors.suite import default_sensor_suite

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[3]
T_STAR = 12.0  # [s]
DURATION = 20.0  # [s]


@pytest.fixture(scope="module")
def paired(tmp_path_factory):
    sys.path.insert(0, str(ROOT / "04_codebase/scripts"))
    import thesisim_paired_replay as replay

    out = tmp_path_factory.mktemp("m12_speed_replay")
    plain = replay.with_duration(default_sensor_suite(), DURATION)
    steered = with_speed_command(plain, T_STAR, 1.8)
    assert steered.computation_hash() != plain.computation_hash()
    bundles = {}
    for name, project in (("plain", plain), ("steered", steered)):
        root = out / name
        sensors = write_inertial(project, output_root=root / "sensors")
        models = run_models(default_model_run(), sensors, base_dir=root, output_root=root / "m")
        estimates = run_estimation(
            default_estimation_project(), sensors, models, output_root=root / "est"
        )
        bundles[name] = (sensors, models, estimates)
    return bundles


def table(path, name):
    return pq.read_table(path / name).to_pylist()


def split(rows, key):
    return [r for r in rows if r[key] < T_STAR], [r for r in rows if r[key] >= T_STAR]


def test_sensor_and_model_rows_before_t_star_are_identical(paired):
    for index, name, key in (
        (0, "sensor_log.parquet", "report_time_s"),
        (1, "model_outputs.parquet", "report_time_s"),
    ):
        before_a, after_a = split(table(paired["plain"][index], name), key)
        before_b, after_b = split(table(paired["steered"][index], name), key)
        assert before_a and before_a == before_b, name
        assert after_a != after_b, name


def test_estimator_and_detector_rows_before_t_star_are_identical(paired):
    plain, steered = paired["plain"][2], paired["steered"][2]
    a = table(plain, "estimator_outputs.parquet")
    b = table(steered, "estimator_outputs.parquet")
    causal_a = [r for r in a if r["layer"] != "smoothed"]
    causal_b = [r for r in b if r["layer"] != "smoothed"]
    before_a, after_a = split(causal_a, "time_s")
    before_b, after_b = split(causal_b, "time_s")
    assert before_a and before_a == before_b
    assert after_a != after_b  # the command does reach the estimators after t*
    # The prefix covers the filter families of the default roster (the GNSS source layer
    # has no fix before t* on this indoor start, so it is not required here).
    early = {r["estimator"] for r in before_a}
    assert {
        "pdr_only",
        "pdr_ekf",
        "pdr_ukf",
        "pdr_imm",
        "complementary",
        "map_pf",
        "federated/observability_weighted",
        "factor_graph",
        "thesis/ekf",
        "pdr_ekf/oracle_labels [ORACLE]",
    } <= early, sorted(early)
    for name in ("detector_outputs.parquet",):
        da, _ = split(table(plain, name), "time_s")
        db, _ = split(table(steered, name), "time_s")
        assert da and da == db, name


def test_smoothed_layer_is_the_only_after_the_fact_revision(paired):
    """Documented exception: fixed-lag smoothing may revise rows up to its lag before t*."""
    a = table(paired["plain"][2], "estimator_outputs.parquet")
    smoothed = [r for r in a if r["layer"] == "smoothed"]
    assert smoothed, "the default roster includes the factor-graph smoothed layer"
    assert {r["estimator"] for r in smoothed} == {"factor_graph (smoothed)"}
