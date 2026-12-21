"""M12 radio-map gaps, headless: GNSS column (default off), ambient APs, S3-R1 statement,
transmitter-editor edits, device selector and the studio QA readers.

REQ-RMP-019 (optional GNSS availability/quality column, off by default with every default
hash unchanged), REQ-RF-015 (ambient APs and their validator), REQ-RMP-033 (S3-R1 card
statement), REQ-RMP-004 / REQ-RF-003 (per-transmitter edits and drag, headless),
REQ-RMP-006 (device models) and REQ-RMP-036/040/042 (QA readers). Everything is synthetic E0.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml
from pydantic import ValidationError
from shapely import Point

from thesisim.batch import radiomap_edits as studio
from thesisim.batch import radiomap_editor as ed
from thesisim.batch import radiomap_views as views
from thesisim.core.config import save_project
from thesisim.core.errors import ConfigError
from thesisim.core.rng import RandomStreams
from thesisim.gnss.receiver import GnssReceiver, default_gnss
from thesisim.io.preview import CROSSING_LIMIT, SYNTHETIC
from thesisim.radiomap.design import SurveyPoint
from thesisim.radiomap.generate import GNSS_COLUMNS, gnss_quality_columns, write_radiomap
from thesisim.radiomap.project import CollectionConfig, RadioMapProject, load_radiomap_project
from thesisim.rf.config import Transmitter, default_propagation
from thesisim.rf.placement import RadioLayout, default_layout, place_transmitters
from thesisim.rf.propagation import NativePropagation
from thesisim.world.composition import compose_world

pytestmark = pytest.mark.slow

DEFAULT_SURVEY_HASH = "e89fc7e53dec9131fa6e33e277f0a40475f173f324acdb655c591b26780e2dc7"
"""The shipped-survey reference of test_session_variants.py::test_default_hash_and_linear_drift_contract."""


@pytest.fixture(scope="module")
def base() -> RadioMapProject:
    return load_radiomap_project()


@pytest.fixture(scope="module")
def small(base: RadioMapProject) -> RadioMapProject:
    """1 BLE + 1 Wi-Fi per building, 9 random points, 2 samples, 1 heading, full noise."""
    s = base
    for building in studio.building_ids(s):
        s = studio.set_building_counts(s, building, 1, 1)
    s = studio.set_survey_method(s, "random")
    s = studio.set_random_count(s, 9)
    s = studio.set_heading_count(s, 1)
    s = studio.set_samples_per_point(s, 2)
    return studio.set_split_method(s, "reference_point")


@pytest.fixture(scope="module")
def small_rows(small: RadioMapProject) -> list[ed.EditorRow]:
    return ed.editor_rows(small)


@pytest.fixture(scope="module")
def bundles(small: RadioMapProject, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("m12_radiomap")
    on = ed.set_gnss_column(small, True)
    return {
        "off": write_radiomap(small, output_root=root, run_id="off"),
        "off_replay": write_radiomap(small, output_root=root, run_id="off_replay"),
        "on": write_radiomap(on, output_root=root, run_id="on"),
        "on_replay": write_radiomap(on, output_root=root, run_id="on_replay"),
    }


# ---------------------------------------------------------------------- REQ-RMP-019
def test_gnss_column_is_off_by_default_and_every_default_hash_is_unchanged(
    base: RadioMapProject, small: RadioMapProject, tmp_path: Path
) -> None:
    assert base.gnss_quality is None and base.disabled_transmitters == ()
    assert base.computation_hash() == DEFAULT_SURVEY_HASH
    explicit = RadioMapProject(
        **(base.model_dump() | {"gnss_quality": None, "disabled_transmitters": ()})
    )
    assert explicit == base and explicit.computation_hash() == DEFAULT_SURVEY_HASH
    dumped = base.model_dump(mode="json")
    assert "gnss_quality" not in dumped and "disabled_transmitters" not in dumped
    path = tmp_path / "default.radiomap.yaml"
    save_project(base, path)
    text = path.read_text(encoding="utf-8")
    assert "gnss_quality" not in text and "disabled_transmitters" not in text
    assert load_radiomap_project(path).computation_hash() == DEFAULT_SURVEY_HASH
    on = ed.set_gnss_column(small, True)
    assert on.gnss_quality == default_gnss()
    assert on.computation_hash() != small.computation_hash()
    assert ed.set_gnss_column(on, False) == small
    assert ed.set_gnss_column(small, False) is small
    save_project(on, tmp_path / "on.radiomap.yaml")
    assert load_radiomap_project(tmp_path / "on.radiomap.yaml") == on


def test_default_bundle_has_no_gnss_columns_and_replays_bit_for_bit(
    bundles: dict[str, Path],
) -> None:
    off = bundles["off"] / "fingerprints.parquet"
    assert off.read_bytes() == (bundles["off_replay"] / "fingerprints.parquet").read_bytes()
    names = pq.read_schema(off).names
    assert not any(n.startswith("gnss_") for n in names)
    card = yaml.safe_load((bundles["off"] / "data_card.yaml").read_text(encoding="utf-8"))
    assert card["modalities"] == ["BLE RSSI", "Wi-Fi RSSI", "ideal magnetic field"]
    assert "GNSS quality is not generated" in card["limitations"]
    assert "gnss_quality" not in card


def test_gnss_columns_are_appended_without_changing_any_other_value(
    bundles: dict[str, Path],
) -> None:
    off = pq.read_table(bundles["off"] / "fingerprints.parquet")
    on = pq.read_table(bundles["on"] / "fingerprints.parquet")
    assert on.schema.names[: len(off.schema.names)] == off.schema.names
    assert on.schema.names[len(off.schema.names) :] == [n for n, _ in GNSS_COLUMNS]
    assert on.num_rows == off.num_rows
    for name in off.schema.names:  # RF, magnetic and labels unchanged: no stream was touched
        assert on.column(name).to_pylist() == off.column(name).to_pylist(), name
    on_path = bundles["on"] / "fingerprints.parquet"
    assert on_path.read_bytes() == (bundles["on_replay"] / "fingerprints.parquet").read_bytes()
    rows = on.to_pylist()
    for row in rows:
        assert row["gnss_regime"] in {"outdoor", "transition", "deep_indoor"}
        assert 0.0 <= row["gnss_availability"] <= 1.0 and row["gnss_sigma_scale"] >= 1.0
        assert row["gnss_horizontal_sigma_m"] == pytest.approx(
            default_gnss().horizontal_sigma.value * row["gnss_sigma_scale"]
        )
        if row["building_id"] is None:
            assert row["gnss_regime"] != "deep_indoor"
    card = yaml.safe_load((bundles["on"] / "data_card.yaml").read_text(encoding="utf-8"))
    assert "GNSS availability/quality proxy" in card["modalities"]
    assert card["gnss_quality"]["columns"] == [n for n, _ in GNSS_COLUMNS]
    assert sum(card["gnss_quality"]["regime_counts"].values()) == card["reference_points"]
    assert "GNSS quality is not generated" not in card["limitations"]


def test_gnss_proxy_is_degraded_near_entrances_and_indoors(base: RadioMapProject) -> None:
    world = compose_world(base.world)
    config = default_gnss()
    receiver = GnssReceiver(world, config, (), RandomStreams(0))
    building = world.buildings[0]
    door = receiver.apertures[building.id][0].centroid
    shape = building.footprint.shape()
    inside = Point(door.x, door.y).buffer(0.3).intersection(shape).representative_point()
    deep = shape.buffer(-4.0).representative_point()
    outdoor = world.free_space().difference(shape.buffer(30.0)).representative_point()

    def point(name: str, p: Point) -> SurveyPoint:
        return SurveyPoint(
            id=name,
            position_enu_m=(p.x, p.y, 1.2),
            provenance=base.survey.height.provenance,
        )

    columns = gnss_quality_columns(
        world, config, (point("entrance", inside), point("deep", deep), point("out", outdoor))
    )
    regimes = [c["gnss_regime"] for c in columns]
    assert regimes[0] == "transition" and regimes[1] == "deep_indoor"
    assert columns[0]["gnss_availability"] < 1.0
    assert columns[0]["gnss_sigma_scale"] >= config.transition_sigma_scale.value
    assert columns == gnss_quality_columns(
        world, config, (point("entrance", inside), point("deep", deep), point("out", outdoor))
    )


# ---------------------------------------------------------------------- REQ-RMP-033
def test_every_data_card_states_the_s3r1_crossing_limit(bundles: dict[str, Path]) -> None:
    for key in ("off", "on"):
        card = yaml.safe_load((bundles[key] / "data_card.yaml").read_text(encoding="utf-8"))
        assert card["statements"] == [SYNTHETIC, CROSSING_LIMIT]
        assert (
            CROSSING_LIMIT
            == "does not constitute a verified indoor/outdoor crossing dataset (S3-R1)"
        )


# ---------------------------------------------------------------------- REQ-RF-015
def test_ambient_access_points_outside_buildings_and_their_validator() -> None:
    world = compose_world(load_radiomap_project().world)
    model = NativePropagation(default_propagation())
    layout = default_layout()
    assert layout.ambient == ()  # default count 0: exactly 4 + 4 per building
    assert len(place_transmitters(world, layout, model)) == 16
    template = next(t for t in place_transmitters(world, layout, model) if t.technology == "wifi")
    footprints = [b.footprint.shape() for b in world.buildings]
    outside = world.free_space().difference(footprints[0].union(footprints[1]))
    p = outside.representative_point()
    ambient = Transmitter(
        **(
            template.model_dump()
            | {
                "id": "neighbor_ap",
                "building_id": None,
                "mounting": "ambient",
                "position_enu_m": (p.x, p.y, 3.0),
                "bssid": "02:aa:bb:cc:dd:ee",
                "ssid": "thesisim_SYNTHETIC_neighbor",
            }
        )
    )
    with_ambient = RadioLayout(**(layout.model_dump() | {"ambient": (ambient,)}))
    radios = place_transmitters(world, with_ambient, model)
    assert len(radios) == 17 and radios[-1] == ambient
    assert [r for r in radios if r.building_id is not None] == list(
        place_transmitters(world, layout, model)
    )
    for change, message in (
        ({"building_id": world.buildings[0].id}, "null building_id"),
        ({"mounting": "wall"}, "ambient mounting"),
    ):
        bad = Transmitter(**(ambient.model_dump() | change))
        with pytest.raises(ValidationError, match=message):
            RadioLayout(**(layout.model_dump() | {"ambient": (bad,)}))
    centre = footprints[0].representative_point()
    indoors = Transmitter(**(ambient.model_dump() | {"position_enu_m": (centre.x, centre.y, 3.0)}))
    with pytest.raises(ConfigError, match="outside building footprints"):
        place_transmitters(
            world, RadioLayout(**(layout.model_dump() | {"ambient": (indoors,)})), model
        )


# ---------------------------------------------------------------------- REQ-RMP-004 / RF-003
def test_freezing_a_building_keeps_the_placed_radios_and_their_hash(
    small: RadioMapProject,
) -> None:
    building = studio.building_ids(small)[0]
    frozen = ed.freeze_manual(small, building)
    assert frozen != small and ed.is_manual(frozen, building)
    assert ed.placed(frozen) == ed.placed(small)
    assert ed.freeze_manual(frozen, building) is frozen
    first = next(r for r in ed.editor_rows(small) if r.building_id == building)
    assert ed.set_power(small, first.id, "reference_rss", first.reference_rss.value) is small
    back = ed.use_generated(frozen, building, "corners")
    assert ed.placed(back) == ed.placed(small) and not ed.is_manual(back, building)


def test_transmitter_field_edits_drag_and_round_trip(
    small: RadioMapProject, tmp_path: Path
) -> None:
    rows = ed.editor_rows(small)
    ble = next(r for r in rows if r.technology == "ble")
    wifi = next(r for r in rows if r.technology == "wifi")
    s = ed.move_transmitter(small, ble.id, ble.east_m + 0.4, ble.north_m - 0.3, snap_m=0.5)
    moved = next(r for r in ed.editor_rows(s) if r.id == ble.id)
    assert (moved.east_m / 0.5).is_integer() and (moved.north_m / 0.5).is_integer()
    assert moved.up_m == ble.up_m and moved.position_provenance.kind == "declared_assumption"
    assert "previous value" in moved.position_provenance.note
    s = ed.set_position(s, ble.id, moved.east_m, moved.north_m, 2.0)
    s = ed.set_power(s, ble.id, "reference_rss", -55.0)
    s = ed.set_power(s, ble.id, "transmit_power", 4.0)
    s = ed.set_interval(s, ble.id, 0.25)
    s = ed.set_channels(s, ble.id, ed.parse_channels("37, 39"))
    s = ed.set_band(s, wifi.id, "5GHz")
    s = ed.set_channels(s, wifi.id, (40,))
    edited = {r.id: r for r in ed.editor_rows(s)}
    b, w = edited[ble.id], edited[wifi.id]
    assert (b.up_m, b.reference_rss.value, b.transmit_power.value) == (2.0, -55.0, 4.0)
    assert (
        b.reference_rss.unit == "dBm" and "previous value -41.5" in b.reference_rss.provenance.note
    )
    assert (b.interval.value, b.channels) == (0.25, (37, 39))
    assert (w.band, w.channels) == ("5GHz", (40,))
    assert next(r for r in ed.editor_rows(small) if r.id == ble.id) == ble
    path = tmp_path / "edited.radiomap.yaml"
    studio.save_survey(s, path)
    loaded = studio.load_survey(path)
    assert loaded == s and ed.editor_rows(loaded) == ed.editor_rows(s)
    assert ed.placed(loaded) == ed.placed(s)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda s, b, w: ed.move_transmitter(s, b.id, 1e4, 1e4), "inside its building"),
        (lambda s, b, w: ed.move_transmitter(s, b.id, float("nan"), 0.0), "finite"),
        (lambda s, b, w: ed.move_transmitter(s, b.id, 0.0, 0.0, snap_m=-1.0), "Snap"),
        (lambda s, b, w: ed.set_position(s, b.id, b.east_m, b.north_m, 0.0), "above 0"),
        (lambda s, b, w: ed.set_power(s, b.id, "reference_rss", 5.0), "RSS at d0"),
        (lambda s, b, w: ed.set_power(s, b.id, "transmit_power", 99.0), "Tx power"),
        (lambda s, b, w: ed.set_power(s, b.id, "interval", 1.0), "not a power"),
        (lambda s, b, w: ed.set_interval(s, b.id, 0.0), "Interval"),
        (lambda s, b, w: ed.set_channels(s, b.id, (12,)), "37/38/39"),
        (lambda s, b, w: ed.set_channels(s, w.id, (1, 6)), "one channel"),
        (lambda s, b, w: ed.set_channels(s, w.id, (36,)), "one channel"),
        (lambda s, b, w: ed.set_band(s, b.id, "5GHz"), "BLE"),
        (lambda s, b, w: ed.set_band(s, w.id, "60GHz"), "Unknown band"),
        (lambda s, b, w: ed.parse_channels("37;x"), "integers"),
        (lambda s, b, w: ed.set_enabled(s, "nowhere", False), "Unknown transmitter"),
        (lambda s, b, w: ed.add_transmitter(s, "nowhere", "ble"), "Unknown building"),
        (lambda s, b, w: ed.add_transmitter(s, None, "uwb"), "technology"),
        (lambda s, b, w: ed.use_generated(s, studio.building_ids(s)[0], "manual"), "generated"),
    ],
)
def test_invalid_transmitter_edits_are_refused_with_a_readable_message(
    small: RadioMapProject, small_rows: list[ed.EditorRow], edit, message: str
) -> None:  # type: ignore[no-untyped-def]
    ble = next(r for r in small_rows if r.technology == "ble")
    wifi = next(r for r in small_rows if r.technology == "wifi")
    with pytest.raises(ConfigError, match=message):
        edit(small, ble, wifi)


def test_enable_add_remove_and_ambient_radios(small: RadioMapProject, tmp_path: Path) -> None:
    rows = ed.editor_rows(small)
    first = rows[0]
    off = ed.set_enabled(small, first.id, False)
    assert first.id not in {t.id for t in ed.placed(off)}
    assert [t.id for t in off.disabled_transmitters] == [first.id]
    assert [r.enabled for r in ed.editor_rows(off) if r.id == first.id] == [False]
    assert ed.set_enabled(off, first.id, False) is off
    on = ed.set_enabled(off, first.id, True)
    assert {t.id: t for t in ed.placed(on)} == {t.id: t for t in ed.placed(small)}
    assert on.disabled_transmitters == ()
    building = studio.building_ids(small)[0]
    added = ed.add_transmitter(small, building, "wifi")
    new = [t for t in ed.placed(added) if t.id not in {r.id for r in rows}]
    assert len(new) == 1 and new[0].building_id == building and new[0].technology == "wifi"
    assert studio.effective_placement(added, building).wifi_count == 2
    ambient = ed.add_transmitter(added, None, "wifi")
    amb = ambient.radios.ambient
    assert len(amb) == 1 and amb[0].building_id is None and amb[0].mounting == "ambient"
    world = studio.survey_world(ambient)
    assert not any(
        b.footprint.shape().covers(Point(amb[0].position_enu_m[:2])) for b in world.buildings
    )
    moved = ed.move_transmitter(
        ambient, amb[0].id, amb[0].position_enu_m[0] + 1.0, amb[0].position_enu_m[1]
    )
    assert moved.radios.ambient[0].position_enu_m[0] == amb[0].position_enu_m[0] + 1.0
    removed = ed.remove_transmitter(ambient, amb[0].id)
    assert removed.radios.ambient == () and removed == added
    path = tmp_path / "ambient.radiomap.yaml"
    studio.save_survey(ambient, path)
    assert studio.load_survey(path) == ambient
    # at least one radio stays active
    s = small
    for row in rows[:-1]:
        s = ed.remove_transmitter(s, row.id)
    with pytest.raises(ConfigError, match="at least one transmitter"):
        ed.remove_transmitter(s, rows[-1].id)
    with pytest.raises(ConfigError, match="at least one transmitter"):
        ed.set_enabled(s, rows[-1].id, False)


# ---------------------------------------------------------------------- REQ-RMP-006
def test_device_model_selector_one_or_several_presets(small: RadioMapProject) -> None:
    assert ed.device_choices(small) == ("declared_phone", "uji_legacy_floor")
    both = ed.set_devices(small, ["uji_legacy_floor", "declared_phone"])
    assert [d.id for d in both.collection.devices] == ["declared_phone", "uji_legacy_floor"]
    legacy = both.collection.devices[1].receiver
    assert legacy.wifi_sensitivity.value == -104.0
    assert legacy.ble_sensitivity == small.receiver.ble_sensitivity
    assert both.collection.devices[0] == small.collection.devices[0]
    assert studio.survey_size(both).rows == 2 * studio.survey_size(small).rows  # type: ignore[operator]
    only_legacy = ed.set_devices(both, ["uji_legacy_floor"])
    assert [d.id for d in only_legacy.collection.devices] == ["uji_legacy_floor"]
    assert ed.set_devices(small, ["declared_phone"]) is small
    with pytest.raises(ConfigError, match="at least one"):
        ed.set_devices(small, [])
    with pytest.raises(ConfigError, match="Unknown device"):
        ed.set_devices(small, ["pixel_9"])
    custom = RadioMapProject(
        **(
            small.model_dump()
            | {
                "collection": CollectionConfig(
                    **(
                        small.collection.model_dump()
                        | {
                            "devices": (
                                *small.collection.devices,
                                {"id": "yaml_phone", "receiver": small.receiver},
                            )
                        }
                    )
                )
            }
        )
    )
    assert ed.device_choices(custom)[-1] == "yaml_phone"


# ---------------------------------------------------------------------- QA readers
def test_qa_readers_rss_layers_recovery_and_sample_counts(bundles: dict[str, Path]) -> None:
    bundle = bundles["off"]
    maps = studio.read_qa(bundle)
    layers = views.read_rss_layers(bundle)
    assert list(layers.mean_rss_dbm) == sorted(maps.transmitter_ids)
    np.testing.assert_array_equal(layers.position_enu_m, maps.position_enu_m)
    for tx_id, values in layers.mean_rss_dbm.items():
        with np.load(bundle / "mean_fields" / f"{tx_id}.npz") as data:
            np.testing.assert_array_equal(values, data["mean_rss_dbm"])
        assert tx_id in layers.transmitter_enu_m
    recovery = views.read_recovery(bundle)
    meta = json.loads((bundle / "qa" / "recovery.json").read_text())
    assert recovery.passed is meta["passed"] is True
    assert recovery.fit.exponent == meta["fit"]["exponent"]
    assert recovery.target == tuple(meta["target"])
    assert abs(recovery.fit.exponent - recovery.target[1]) <= recovery.tolerances[1]
    np.testing.assert_allclose(
        recovery.fitted_dbm(np.array([recovery.reference_distance_m])), recovery.fit.intercept_dbm
    )
    scatter = views.world_scatter(layers, recovery.transmitter_id, recovery.reference_distance_m)
    assert scatter.range_m.shape == scatter.mean_rss_dbm.shape == (len(maps.position_enu_m),)
    assert "not a recovery" in scatter.note or scatter.fit is None
    with pytest.raises(ConfigError, match="No mean field"):
        views.world_scatter(layers, "nowhere", 1.0)
    rows = views.sample_counts(bundle)
    summary = json.loads((bundle / "summary.json").read_text())
    total = next(r for r in rows if r.key == "fingerprint rows").samples
    assert total == summary["rows"]
    for group in ("split", "building", "device", "session", "carrying_mode"):
        assert sum(r.samples for r in rows if r.group == group) == total, group
    card = yaml.safe_load((bundle / "data_card.yaml").read_text(encoding="utf-8"))
    assert {r.key: r.samples for r in rows if r.group == "split"} == card["split"]["counts"]
    assert {r.key: r.samples for r in rows if r.group == "detected"} == summary["detected_counts"]
    with pytest.raises(ConfigError):
        views.sample_counts(bundle / "qa")
