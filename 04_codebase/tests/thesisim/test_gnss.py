"""GNSS lock clocks, covariance/replay, immutable zones and nullable observations."""

import json
import math

import numpy as np
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from thesisim.cli import main
from thesisim.core.config import save_project
from thesisim.core.errors import ConfigError, GeometryError
from thesisim.core.measurements import GnssObservation, GnssQuality
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.rng import RandomStreams
from thesisim.gnss.receiver import GnssConfig, GnssReceiver, default_gnss
from thesisim.sensors.clock import AcquisitionAttempt
from thesisim.sensors.faults import FaultRule
from thesisim.sensors.generate import write_inertial
from thesisim.sensors.project import InertialProject, load_inertial_project
from thesisim.world.composition import compose_world
from thesisim.world.geometry import Polygon2, Zone
from thesisim.world.outdoor import QualityZone, buffered_quality_zone


def q(x, u):
    return PhysicalParameter(
        value=float(x),
        unit=u,
        provenance=Provenance(kind="declared_assumption", note="GNSS engineering fixture"),
    )


def config(**changes):
    base = default_gnss()
    return GnssConfig(
        **(
            base.model_dump()
            | dict(
                warm_min=q(0, "s"),
                warm_max=q(0, "s"),
                hot_min=q(0, "s"),
                hot_max=q(0, "s"),
                loss_min=q(0, "s"),
                loss_max=q(0, "s"),
                transition_availability=q(1, "1"),
            )
            | changes
        )
    )


def event(i, time=None, dropped=False):
    t = float(i) if time is None else float(time)
    return AcquisitionAttempt("gnss", i, t, t + 0.001, t + 0.2, dropped)


@pytest.fixture(scope="module")
def world():
    return compose_world(load_inertial_project().world)


def receiver(world, c=None, rules=()):
    return GnssReceiver(world, c or config(), rules, RandomStreams(11))


def custom_zone(name="test", scale=4.0, bias=5.0, probability=0.1):
    return QualityZone(
        zone=Zone(
            id=name,
            footprint=Polygon2(
                exterior=((-2.0, -12.0), (2.0, -12.0), (2.0, -8.0), (-2.0, -8.0)),
                provenance=q(0, "m").provenance,
            ),
            tags=("custom",),
        ),
        sigma_scale=q(scale, "1"),
        bias_m=q(bias, "m"),
        outlier_probability=q(probability, "1"),
        availability_probability=q(0.7, "1"),
        tau_s=q(50, "s"),
    )


def test_environment_apertures_deep_indoor_and_immutable_extent(world):
    r = receiver(world)
    assert r.environment((4.0, 4.0, 1.0)).regime == "deep_indoor"
    assert r.environment((0.0, -10.0, 1.0)).regime == "outdoor"
    opening = r.apertures["A"][0].interpolate(0.5, normalized=True)
    assert r.environment((opening.x, opening.y, 1.0)).regime == "transition"
    before = world.model_dump_json()
    zone = custom_zone()
    modified = receiver(world, config(quality_zones=(zone,)))
    inside = modified.environment((0.0, -10.0, 1.0))
    outside = modified.environment((3.0, -10.0, 1.0))
    assert (
        inside.sigma_scale == 4
        and inside.bias_m == 5
        and inside.availability == 0.7
        and inside.tau_s == 50
    )
    assert inside.zone_ids == ("test",) and np.linalg.norm(inside.bias_direction) == pytest.approx(
        1.0
    )
    assert outside.sigma_scale == 1 and not outside.zone_ids
    assert world.model_dump_json() == before
    with pytest.raises(ConfigError):
        r.environment((math.nan, 0.0, 1.0))
    collision = QualityZone(
        **(
            zone.model_dump()
            | dict(
                zone=Zone(
                    **(zone.zone.model_dump() | dict(id=world.outdoor.quality_zones[0].zone.id))
                )
            )
        )
    )
    with pytest.raises(ConfigError, match="collides"):
        receiver(world, config(quality_zones=(collision,)))


def test_acquisition_loss_hot_reacquisition_and_no_stale_coordinates(world):
    r = receiver(
        world,
        config(
            warm_min=q(2, "s"),
            warm_max=q(2, "s"),
            hot_min=q(1, "s"),
            hot_max=q(1, "s"),
            loss_min=q(2, "s"),
            loss_max=q(2, "s"),
        ),
    )
    fixes = []
    for i in range(9):
        position = (4.0, 4.0, 1.0) if 4 <= i <= 6 else (0.0, -10.0, 1.0)
        fix, _, _ = r.sample(event(i), position)
        fixes.append(fix)
    assert [f.gnss.valid for f in fixes] == [
        False,
        False,
        True,
        True,
        True,
        True,
        False,
        False,
        True,
    ]
    for fix in fixes:
        if not fix.gnss.valid:
            assert (
                fix.value is None
                and fix.gnss.latitude_deg is None
                and fix.gnss.satellites_in_use == 0
            )
        else:
            geo = r.frame.to_geodetic(fix.value)
            assert fix.gnss.latitude_deg == pytest.approx(math.degrees(geo.latitude_rad))
            assert fix.gnss.longitude_deg == pytest.approx(math.degrees(geo.longitude_rad))
    # Expired hot memory falls back to the two-second warm interval.
    r.sample(event(9, 10), (4.0, 4.0, 1.0))
    r.sample(event(10, 12), (4.0, 4.0, 1.0))
    assert not r.sample(event(11, 100), (0.0, -10.0, 1.0))[0].gnss.valid
    assert not r.sample(event(12, 101), (0.0, -10.0, 1.0))[0].gnss.valid
    assert r.sample(event(13, 102), (0.0, -10.0, 1.0))[0].gnss.valid


def test_replay_dropout_and_reporting_factor_do_not_change_physical_error(world):
    a, b = receiver(world), receiver(world, config(reporting_factor=q(0.5, "1")))
    for i in range(8):
        fa, _, _ = a.sample(event(i), (0.0, -10.0, 1.0))
        fb, _, _ = b.sample(event(i, dropped=i % 2 == 0), (0.0, -10.0, 1.0))
        if i % 2 == 0:
            assert fb is None
        else:
            assert fa.value == fb.value
            assert fb.gnss.horizontal_sigma_m == fa.gnss.horizontal_sigma_m * 0.5
    with pytest.raises(ValidationError):
        GnssObservation(**(fa.model_dump() | {"true_position": (0.0, -10.0, 1.0)}))
    with pytest.raises(ValidationError):
        GnssObservation(**(fa.model_dump() | {"value": None}))
    with pytest.raises(ConfigError):
        a.sample(event(7), (0.0, -10.0, 1.0))


def test_stationary_gauss_markov_moments_and_lag_correlation(world):
    r = receiver(world, config(correlated_fraction=q(1, "1"), tau=q(1, "s")))
    values = np.array([r.sample(event(i), (0.0, -10.0, 1.0))[0].value for i in range(4000)])
    errors = values - np.array((0.0, -10.0, 1.0))
    rho = math.exp(-1)
    neff = len(errors) * (1 - rho) / (1 + rho)
    sigma = np.array([3.0, 3.0, 5.0])
    assert (np.abs(errors.mean(axis=0)) < 6 * sigma / np.sqrt(neff)).all()
    assert (np.abs(errors.var(axis=0) - sigma**2) < 6 * sigma**2 * np.sqrt(2 / neff)).all()
    for axis in range(3):
        assert abs(np.corrcoef(errors[:-1, axis], errors[1:, axis])[0, 1] - rho) < 6 / np.sqrt(neff)


def test_custom_zone_bias_direction_outliers_and_hard_fault(world):
    zone = QualityZone(
        **(custom_zone(probability=1.0).model_dump() | {"availability_probability": q(1, "1")})
    )
    zero = QualityZone(
        **(
            custom_zone(bias=0.0, probability=0.0).model_dump()
            | {"availability_probability": q(1, "1")}
        )
    )
    a, b = (
        receiver(world, config(quality_zones=(zone,))),
        receiver(world, config(quality_zones=(zero,))),
    )
    fa, _, env = a.sample(event(0), (0.0, -10.0, 1.0))
    fb, _, _ = b.sample(event(0), (0.0, -10.0, 1.0))
    assert np.dot(a.bias[:2], env.bias_direction) >= zone.bias_m.value
    assert fa.gnss.horizontal_sigma_m == 12.0 and fb.gnss.horizontal_sigma_m == 12.0
    assert fa.value != fb.value
    rule = FaultRule(
        id="blocked", sensor_id="gnss", channel_id="position", mode="hard", zones=("test",)
    )
    blocked = receiver(world, config(quality_zones=(zone,)), (rule,))
    f, audit, _ = blocked.sample(event(0), (0.0, -10.0, 1.0))
    assert not f.gnss.valid and audit.active_rule_ids == ("blocked",)


def buffered(anchor, radius=2.0, **changes):
    params = dict(
        sigma_scale=q(4, "1"),
        bias_m=q(0, "m"),
        outlier_probability=q(0, "1"),
        availability_probability=q(0.5, "1"),
        tau_s=q(40, "s"),
    )
    return buffered_quality_zone(
        changes.pop("zone_id", "buffer"),
        anchor,
        q(radius, "m"),
        changes.pop("kind", "custom"),
        **(params | changes),
    )


def test_buffered_zone_extent_from_point_and_polyline(world):
    point = buffered(((0.0, -10.0),))
    shape = point.zone.footprint.shape()
    assert point.zone.tags == ("custom", "gnss_degraded")
    assert shape.area == pytest.approx(math.pi * 4, rel=0.02)
    assert shape.area < math.pi * 4
    assert point.zone.footprint.provenance == q(0, "m").provenance
    larger = buffered(((0.0, -10.0),), radius=3.0)
    assert larger.zone.footprint.shape().contains(shape)
    line = buffered(((-5.0, -10.0), (5.0, -10.0)), radius=1.0, kind="urban_canyon")
    assert line.zone.footprint.shape().area == pytest.approx(10 * 2 + math.pi, rel=0.02)
    assert buffered(((0.0, -10.0),)) == point
    r = receiver(world, config(quality_zones=(point,)))
    assert r.environment((1.5, -10.0, 1.0)).zone_ids == ("buffer",)
    assert r.environment((2.5, -10.0, 1.0)).zone_ids == ()
    assert r.environment((1.5, -10.0, 1.0)).availability == 0.5
    saved = QualityZone.model_validate_json(point.model_dump_json())
    assert saved == point


@pytest.mark.parametrize(
    "anchor, radius, changes",
    [
        ((), 1.0, {}),
        (((0.0, math.inf),), 1.0, {}),
        (((1.0, 1.0), (1.0, 1.0)), 1.0, {}),
        (((0.0, 0.0),), 1.0, {"quad_segments": 0}),
    ],
)
def test_buffered_zone_geometry_guards(anchor, radius, changes):
    with pytest.raises(GeometryError):
        buffered(anchor, radius, **changes)


def test_buffered_zone_rejects_nonpositive_radius():
    with pytest.raises(ValueError):
        buffered(((0.0, 0.0),), radius=0.0)


@pytest.mark.parametrize(
    "changes",
    [
        dict(correlated_fraction=q(1.1, "1")),
        dict(tail_df=q(2, "1")),
        dict(warm_min=q(10, "s"), warm_max=q(1, "s")),
        dict(satellites_use=q(3, "1")),
        dict(satellites_view=q(18.5, "1")),
        dict(horizontal_sigma=q(3, "s")),
        dict(clock=default_gnss().clock.model_dump() | {"id": "accelerometer"}),
        dict(quality_zones=(custom_zone(), custom_zone())),
    ],
)
def test_parameter_guards(changes):
    with pytest.raises(ValidationError):
        config(**changes)


def test_invalid_quality_and_deadline_guards(world):
    deep = receiver(world).sample(event(0), (4.0, 4.0, 1.0))[0]
    assert deep.gnss.mean_cn0_dbhz is None and deep.gnss.satellites_in_view == 0
    data = deep.gnss.model_dump()
    for changes in ({"latitude_deg": 1.0}, {"satellites_in_use": 1}, {"valid": True}):
        with pytest.raises(ValidationError):
            GnssQuality(**(data | changes))
    extreme = receiver(world, config(warm_min=q(1e308, "s"), warm_max=q(1e308, "s")))
    with pytest.raises(ConfigError, match="deadline"):
        extreme.sample(event(0, 1e308), (0.0, -10.0, 1.0))


def test_gnss_bundle_nullable_fixes_and_legacy_hash(world, tmp_path, capsys):
    base = load_inertial_project()
    assert (
        base.computation_hash()
        == "e5fb8688a6275c69cb0f30cf001c0b3b64db4beb062ad0e82fc624fa4e1c9bc7"
    )
    assert "gnss" not in base.model_dump()
    project = InertialProject(**(base.model_dump() | dict(acquisition_duration=q(0.04, "s"))))
    path = tmp_path / "project.yaml"
    save_project(project, path)
    assert (
        main(
            [
                "sensors",
                "generate",
                str(path),
                "--gnss",
                "--output-root",
                str(tmp_path),
                "--run-id",
                "one",
            ]
        )
        == 0
    )
    capsys.readouterr()
    enabled = InertialProject(**(project.model_dump() | dict(gnss=default_gnss())))
    replay = write_inertial(enabled, output_root=tmp_path, run_id="two")
    first = tmp_path / "one"
    assert (first / "sensor_log.parquet").read_bytes() == (
        replay / "sensor_log.parquet"
    ).read_bytes()
    table = pq.read_table(first / "sensor_log.parquet")
    assert table.schema.metadata[b"thesisim.schema_version"] == b"2"
    rows = table.to_pylist()
    assert len(rows) == 14
    fixes = [row for row in rows if row["sensor"] == "gnss"]
    assert len(fixes) == 1 and fixes[0]["value"] is None
    payload = {k: v for k, v in fixes[0].items() if k != "clipped"}
    GnssObservation.model_validate_json(json.dumps(payload))
    assert all(row["gnss"] is None for row in rows if row["sensor"] != "gnss")
    assert pq.read_table(first / "gnss.parquet").num_rows == 1
    audit = pq.read_table(first / "synthesis_audit.parquet").to_pylist()
    assert next(r for r in audit if r["sensor"] == "gnss")["gnss_regime"] in (
        "deep_indoor",
        "transition",
    )
