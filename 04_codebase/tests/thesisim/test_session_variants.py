"""Session ageing mechanisms, immutable geometry, identity and between-tick safety."""

import json
from dataclasses import replace

import numpy as np
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
from shapely import LineString

from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.errors import ConfigError
from thesisim.core.rng import RandomStreams
from thesisim.magnetic.field import MagneticField, dipole_field
from thesisim.pedestrian.route import RouteConfig, Waypoint
from thesisim.pedestrian.smoothing import SmoothRoute, default_smoothing, smooth_polyline
from thesisim.radiomap.design import SurveyDesign, SurveyPoint, SplitConfig
from thesisim.radiomap.generate import write_radiomap
from thesisim.radiomap.project import (
    CollectionConfig,
    RadioMapProject,
    SurveySession,
    load_radiomap_project,
)
from thesisim.radiomap.variants import (
    FurnitureChange,
    RadioReplacement,
    SessionVariant,
    power_shift,
    realize_sessions,
    session_world,
    validate_captures,
)
from thesisim.rf.config import Transmitter
from thesisim.rf.placement import PlacementConfig, RadioLayout, place_transmitters
from thesisim.rf.propagation import NativePropagation, make_propagation
from thesisim.rf.stochastic import RFNoiseConfig
from thesisim.world.composition import World, compose_world
from thesisim.world.geometry import FloorPlan, Polygon2, Solid


def q(value, unit):
    return PhysicalParameter(
        value=value,
        unit=unit,
        provenance=Provenance(kind="declared_assumption", note="Synthetic session fixture"),
    )


@pytest.fixture(scope="module")
def project():
    base = load_radiomap_project()
    return RadioMapProject(
        **(
            base.model_dump()
            | {
                "radios": RadioLayout(
                    **(
                        base.radios.model_dump()
                        | {
                            "default": PlacementConfig(
                                **(
                                    base.radios.default.model_dump()
                                    | {"ble_count": 1, "wifi_count": 1}
                                )
                            )
                        }
                    )
                ),
                "survey": SurveyDesign(
                    **(base.survey.model_dump() | {"method": "random", "random_count": 6})
                ),
                "collection": CollectionConfig(
                    **(
                        base.collection.model_dump()
                        | {"samples_per_point": 3, "headings": base.collection.headings[:1]}
                    )
                ),
                "split": SplitConfig(**(base.split.model_dump() | {"method": "reference_point"})),
                "rf_noise": RFNoiseConfig(
                    **(
                        base.rf_noise.model_dump()
                        | {
                            f"{name}_enabled": False
                            for name in ("shadowing", "fading", "temporal", "body", "detection")
                        }
                    )
                ),
            }
        )
    )


@pytest.fixture(scope="module")
def world(project):
    return compose_world(project.world)


@pytest.fixture(scope="module")
def radios(project, world):
    return place_transmitters(world, project.radios, make_propagation(project.propagation))


def replacement(radios):
    old = next(tx for tx in radios if tx.technology == "wifi")
    return RadioReplacement(
        old_id=old.id,
        new=Transmitter(
            **(old.model_dump() | {"id": "replacement_wifi", "bssid": "02:fa:00:00:00:01"})
        ),
    )


def test_default_hash_and_linear_drift_contract():
    base = load_radiomap_project()
    assert (
        base.computation_hash()
        == "e89fc7e53dec9131fa6e33e277f0a40475f173f324acdb655c591b26780e2dc7"
    )
    session = SurveySession(
        id="drift",
        start_time=q(86400.0, "s"),
        power_offsets={"tx": q(-3.0, "dB")},
        power_drift_rates={"tx": q(0.25, "dB/s")},
    )
    assert power_shift(session, "tx", 12.0) == 0.0
    assert power_shift(session, "tx", 4.0) == -2.0
    assert power_shift(session, "unspecified", 123.0) == 0.0
    for time in (-1.0, float("nan")):
        with pytest.raises(ConfigError):
            power_shift(session, "tx", time)
    with pytest.raises(ValidationError):
        SurveySession(**(session.model_dump() | {"power_drift_rates": {"tx": q(1.0, "dB")}}))
    huge = SurveySession(**(session.model_dump() | {"power_drift_rates": {"tx": q(1e308, "dB/s")}}))
    with pytest.raises(ConfigError, match="overflows"):
        power_shift(huge, "tx", 2.0)


def test_replacement_union_activity_and_wireless_identity(world, radios, project):
    change = replacement(radios)
    base = project.collection.sessions[0]
    later = SurveySession(id="later", start_time=q(86400.0, "s"), replacements=(change,))
    union, variants = realize_sessions(world, radios, (base, later))
    assert union[:-1] == radios and union[-1] == change.new
    assert change.old_id in variants[0].active_ids and change.new.id not in variants[0].active_ids
    assert change.new.id in variants[1].active_ids and change.old_id not in variants[1].active_ids
    assert all(v.world is world for v in variants)
    failed_new = SurveySession(**(later.model_dump() | {"failed_transmitters": (change.new.id,)}))
    assert change.new.id not in realize_sessions(world, radios, (failed_new,))[1][0].active_ids
    duplicate = RadioReplacement(
        old_id=change.old_id,
        new=Transmitter(
            **(
                change.new.model_dump()
                | {"bssid": next(tx.bssid for tx in radios if tx.id == change.old_id)}
            )
        ),
    )
    with pytest.raises(ConfigError, match="wireless identity"):
        realize_sessions(
            world, radios, (SurveySession(**(later.model_dump() | {"replacements": (duplicate,)})),)
        )
    with pytest.raises(ConfigError, match="unknown or retired"):
        realize_sessions(
            world,
            radios,
            (
                SurveySession(
                    **(later.model_dump() | {"power_offsets": {change.old_id: q(1.0, "dB")}})
                ),
            ),
        )
    for changes in ({"old_id": "unknown"},):
        invalid = RadioReplacement(**(change.model_dump() | changes))
        with pytest.raises(ConfigError, match="distinct baseline"):
            realize_sessions(
                world,
                radios,
                (SurveySession(**(later.model_dump() | {"replacements": (invalid,)})),),
            )
    conflict = RadioReplacement(
        old_id=change.old_id,
        new=Transmitter(**(change.new.model_dump() | {"transmit_power": q(3.0, "dBm")})),
    )
    with pytest.raises(ConfigError, match="conflicting configurations"):
        realize_sessions(
            world,
            radios,
            (
                later,
                SurveySession(
                    **(later.model_dump() | {"id": "third", "replacements": (conflict,)})
                ),
            ),
        )
    with pytest.raises(ValidationError, match="distinct"):
        RadioReplacement(old_id=change.new.id, new=change.new)


def test_furniture_reconstruction_rf_and_magnetic_effects(world, project, radios):
    original = world.model_dump_json()
    obj = next(o for o in world.buildings[0].solids if o.kind == "server_rack")
    removal = FurnitureChange(building_id="A", object_id=obj.id)
    altered = session_world(world, (removal,))
    assert world.model_dump_json() == original
    assert obj.id not in {o.id for o in altered.buildings[0].solids}
    center = obj.footprint.shape().centroid
    x0, y0, x1, y1 = obj.footprint.shape().bounds
    tx = Transmitter(**(radios[0].model_dump() | {"position_enu_m": (x0 - 0.1, center.y, 1.2)}))
    receiver = np.array([[x1 + 0.1, center.y, 1.2]])
    model = NativePropagation(project.propagation)
    before = model.mean_rss_dbm(tx, receiver, world, tx.band)[0]
    after = model.mean_rss_dbm(tx, receiver, altered, tx.band)[0]
    loss = next(
        hit.loss_db
        for hit in model.obstructions(tx, tuple(receiver[0]), world, tx.band)
        if obj.id in hit.object_id
    )
    assert after - before == pytest.approx(loss)
    first = MagneticField(world, project.magnetic, RandomStreams(1))
    second = MagneticField(altered, project.magnetic, RandomStreams(1))
    source = next(s for s in first.sources if s.id == f"A_{obj.id}")
    expected = dipole_field(source, receiver, 0.0, project.magnetic.dipole_coefficient.value)
    np.testing.assert_allclose(
        first.at(receiver, 0.0, np.ones(1)) - second.at(receiver, 0.0, np.ones(1)),
        expected,
        atol=1e-12,
    )
    # Move and shrink within the original footprint, preserving surrounding circulation.
    moved_shape = Polygon2(
        exterior=tuple(
            (center.x + 0.8 * (x - center.x) + 0.01, center.y + 0.8 * (y - center.y))
            for x, y in obj.footprint.exterior
        ),
        provenance=q(0.0, "m").provenance,
    )
    moved = Solid(**(obj.model_dump() | {"footprint": moved_shape}))
    shifted = session_world(
        world, (FurnitureChange(building_id="A", object_id=obj.id, replacement=moved),)
    )
    assert next(o for o in shifted.buildings[0].solids if o.id == obj.id).footprint == moved_shape
    reinserted = session_world(altered, (FurnitureChange(building_id="A", replacement=obj),))
    assert {o.id for o in reinserted.buildings[0].solids} == {
        o.id for o in world.buildings[0].solids
    }


def test_furniture_guards(world):
    obj = next(o for o in world.buildings[0].solids if o.kind == "server_rack")
    column = next(o for o in world.buildings[0].solids if o.kind == "column")
    bad_polygon = Polygon2(
        exterior=((1000.0, 1000.0), (1001.0, 1000.0), (1001.0, 1001.0), (1000.0, 1001.0)),
        provenance=q(0.0, "m").provenance,
    )
    for changes, match in (
        ((FurnitureChange(building_id="missing", object_id=obj.id),), "Unknown furniture building"),
        ((FurnitureChange(building_id="A", object_id="missing"),), "Unknown furniture object"),
        ((FurnitureChange(building_id="A", object_id=column.id),), "structural"),
        ((FurnitureChange(building_id="A", replacement=obj),), "collides"),
        ((FurnitureChange(building_id="A", object_id=obj.id),) * 2, "only once"),
        (
            (
                FurnitureChange(
                    building_id="A",
                    object_id=obj.id,
                    replacement=Solid(**(obj.model_dump() | {"footprint": bad_polygon})),
                ),
            ),
            "Invalid session",
        ),
    ):
        with pytest.raises(ConfigError, match=match):
            session_world(world, changes)
    with pytest.raises(ValidationError):
        FurnitureChange(building_id="A")
    with pytest.raises(ValidationError):
        FurnitureChange(building_id="A", replacement=column)
    with pytest.raises(ValidationError):
        FurnitureChange(building_id="A", object_id="other", replacement=obj)


def test_continuous_path_guard_catches_obstacle_between_unblocked_ticks(world, project):
    free = world.free_space()
    a, b = next(
        ((float(x), float(y)), (float(x + 2), float(y)))
        for y in range(1, 10)
        for x in range(1, 14)
        if free.covers(LineString(((x, y), (x + 2, y))).buffer(0.35))
    )
    midpoint = ((a[0] + b[0]) / 2, a[1])
    r = 0.02
    obstacle = Solid(
        id="test_obstacle",
        kind="cabinet",
        footprint=Polygon2(
            exterior=tuple(
                (midpoint[0] + dx, midpoint[1] + dy)
                for dx, dy in ((-r, -r), (r, -r), (r, r), (-r, r))
            ),
            provenance=q(0.0, "m").provenance,
        ),
        material="metal",
        magnetic_moment=q(0.1, "A m2"),
    )
    building = FloorPlan(
        **(world.buildings[0].model_dump() | {"solids": (*world.buildings[0].solids, obstacle)})
    )
    altered = World(**(world.model_dump() | {"buildings": (building, world.buildings[1])}))
    points = tuple(
        SurveyPoint(id=f"p_{i}", position_enu_m=(*p, 1.2), provenance=q(0.0, "m").provenance)
        for i, p in enumerate((a, b))
    )
    config = project.collection.sessions[0]
    variant = SessionVariant(config, altered, frozenset(), frozenset())
    validate_captures(variant, points, None)
    route = RouteConfig(
        waypoints=tuple(
            Waypoint(id=p.id, position=p.position_enu_m[:2], provenance=p.provenance)
            for p in points
        )
    )
    smoothing = default_smoothing()
    path = SmoothRoute(
        route=route, smoothing=smoothing, legs=(smooth_polyline((a, b), free, smoothing),)
    )
    with pytest.raises(ConfigError, match="between captures"):
        validate_captures(variant, points, path)
    blocked = (
        SurveyPoint(
            id="blocked", position_enu_m=(*midpoint, 1.2), provenance=q(0.0, "m").provenance
        ),
    )
    with pytest.raises(ConfigError, match="blocks a survey capture"):
        validate_captures(variant, blocked, None)
    validate_captures(replace(variant, world=world), points, path)


def test_ageing_bundle_null_columns_drift_and_session_snapshots(project, world, radios, tmp_path):
    change = replacement(radios)
    ble = next(tx for tx in radios if tx.technology == "ble")
    removed = next(o for o in world.buildings[0].solids if o.kind == "server_rack")
    later = SurveySession(
        id="later",
        start_time=q(86400.0, "s"),
        replacements=(change,),
        power_offsets={change.new.id: q(2.0, "dB")},
        power_drift_rates={change.new.id: q(1.0, "dB/s")},
        failed_transmitters=(ble.id,),
        furniture_changes=(FurnitureChange(building_id="A", object_id=removed.id),),
    )
    configured = RadioMapProject(
        **(
            project.model_dump()
            | {
                "collection": CollectionConfig(
                    **(
                        project.collection.model_dump()
                        | {"sessions": (*project.collection.sessions, later)}
                    )
                )
            }
        )
    )
    path = write_radiomap(configured, output_root=tmp_path, run_id="ageing")
    rows = pq.read_table(path / "fingerprints.parquet").to_pylist()
    assert len(rows) == 36
    for row in rows:
        if row["session_id"] == "session_0":
            assert row[f"rss_{change.new.id}"] is None
        else:
            assert row[f"rss_{change.old_id}"] is None and row[f"rss_{ble.id}"] is None
    active_values = [
        (r["sample_index"], r[f"rss_{change.new.id}"]) for r in rows if r["session_id"] == "later"
    ]
    assert any(value is not None for _, value in active_values)
    for index in range(0, len(active_values), 3):
        values = [v for _, v in active_values[index : index + 3]]
        if all(v is not None for v in values):
            np.testing.assert_allclose(np.diff(values), [1.0, 1.0])
    snapshot = json.loads((path / "sessions/later/world.json").read_text())
    assert removed.id not in {obj["id"] for obj in snapshot["buildings"][0]["solids"]}
    entries = json.loads((path / "sessions.json").read_text())
    assert entries[0]["world_hash"] != entries[1]["world_hash"]
    with np.load(path / "sessions/later/mean_fields.npz", allow_pickle=False) as fields:
        ids = fields["transmitter_ids"].tolist()
        assert np.isnan(fields["geometry_mean_rss_dbm"][:, ids.index(change.old_id)]).all()
        assert fields["drift_rate_db_per_s"][ids.index(change.new.id)] == 1.0
        assert not fields["active"][ids.index(ble.id)]
    again = write_radiomap(configured, output_root=tmp_path, run_id="replay")
    assert (path / "fingerprints.parquet").read_bytes() == (
        again / "fingerprints.parquet"
    ).read_bytes()
