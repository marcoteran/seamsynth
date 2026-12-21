"""M10 sweep definitions: designs, factor addressing, provenance, seeds and validation."""

from __future__ import annotations

import json
import math
from collections import Counter
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from thesisim.batch.single_run import save_inertial_project
from thesisim.batch.sweep import (
    ALIASES,
    Factor,
    RunDocuments,
    SweepDefinition,
    apply_factor,
    full_factorial,
    latin_hypercube,
    load_base,
    load_sweep,
    one_at_a_time,
    prepare,
    replicate_seed,
    set_path,
    sweep_hash,
)
from thesisim.core.errors import ConfigError
from thesisim.core.rng import RandomStreams


def _sweep(**raw: Any) -> SweepDefinition:
    raw.setdefault("name", "test")
    return SweepDefinition.model_validate_json(json.dumps(raw))


def _factor(**raw: Any) -> Factor:
    return Factor.model_validate_json(json.dumps(raw))


@pytest.fixture(scope="module")
def base() -> RunDocuments:
    return load_base(_sweep())


def _levels(n: int, name: str = "f") -> Factor:
    return _factor(
        name=name,
        target="sensors",
        path="presentation.playback_rate",
        levels=list(float(i + 1) for i in range(n)),
    )


# ---------------------------------------------------------------------------- schema
def test_factor_addressing_rules() -> None:
    with pytest.raises(ValueError, match="either alias"):
        _factor(
            name="x",
            alias="rain",
            target="sensors",
            path="world.street.rain_enabled",
            levels=[True],
        )
    with pytest.raises(ValueError, match="both target and path"):
        _factor(name="x", target="sensors", levels=[1])
    with pytest.raises(ValueError, match="Unknown alias"):
        _factor(name="x", alias="no_such_alias", levels=[1])
    with pytest.raises(ValueError, match="seed rule"):
        _factor(name="x", target="sensors", path="run_seed", levels=[1])
    with pytest.raises(ValueError, match="survey_seed"):
        _factor(name="x", target="models", path="survey_seed", levels=[1])
    with pytest.raises(ValueError, match="distinct"):
        _factor(name="x", alias="rain", levels=[True, True])
    with pytest.raises(ValueError, match="baseline"):
        _factor(name="x", alias="rain", levels=[True], baseline=False)
    # 1, 1.0 and True are different levels (type-aware identity).
    assert len(_factor(name="x", target="sensors", path="a", levels=[1, 1.0, True]).levels) == 3


def test_sweep_rules() -> None:
    with pytest.raises(ValueError, match="unique"):
        _sweep(factors=[dict(name="a", alias="rain", levels=[True])] * 2)
    with pytest.raises(ValueError, match="n_points"):
        _sweep(
            design=dict(kind="latin_hypercube"),
            factors=[dict(name="a", alias="rain", levels=[True])],
        )
    with pytest.raises(ValueError, match="n_points"):
        _sweep(design=dict(kind="full_factorial", n_points=3))
    with pytest.raises(ValueError, match="at least one factor"):
        _sweep(design=dict(kind="latin_hypercube", n_points=3))
    with pytest.raises(ValueError, match="extra"):
        _sweep(unknown_key=1)


def test_example_preset_and_relative_base_paths(tmp_path: Path) -> None:
    example = Path(str(files("thesisim.presets").joinpath("sweep_example.yaml")))
    sweep = load_sweep(example)
    assert sweep.design.kind == "one_at_a_time" and len(sweep.factors) == 2
    est = tmp_path / "rosters" / "est.yaml"
    (tmp_path / "s.yaml").write_text(
        "schema_version: 1\nname: rel\nbase:\n  estimation: rosters/est.yaml\n", encoding="utf-8"
    )
    loaded = load_sweep(tmp_path / "s.yaml")
    assert loaded.base.estimation == str(est.resolve())
    (tmp_path / "dup.yaml").write_text("schema_version: 1\nname: a\nname: b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Duplicate"):
        load_sweep(tmp_path / "dup.yaml")


# ---------------------------------------------------------------------------- designs
def test_full_factorial_count_and_order() -> None:
    a, b = _levels(2, "a"), _levels(3, "b")
    points = full_factorial([a, b])
    assert len(points) == 6
    assert [dict(p)["b"] for p in points[:3]] == [1.0, 2.0, 3.0]  # last factor fastest
    assert full_factorial([]) == [()]


def test_one_at_a_time_semantics() -> None:
    a = _factor(name="a", target="sensors", path="p", levels=[1, 2, 3], baseline=2)
    b = _levels(2, "b")
    points = [dict(p) for p in one_at_a_time([a, b])]
    assert len(points) == 1 + (3 - 1) + (2 - 1)
    assert points[0] == {"a": 2, "b": 1.0}  # explicit baseline; default baseline = first
    assert points[1:3] == [{"a": 1, "b": 1.0}, {"a": 3, "b": 1.0}]
    assert points[3] == {"a": 2, "b": 2.0}


def test_latin_hypercube_is_seeded_and_stratified() -> None:
    a, b = _levels(4, "a"), _levels(2, "b")

    def design(seed: int) -> list[Any]:
        return latin_hypercube([a, b], 8, RandomStreams(seed).generator("batch/latin_hypercube"))

    assert design(1) == design(1)
    assert design(1) != design(2)
    points = design(1)
    assert Counter(dict(p)["a"] for p in points) == {1.0: 2, 2.0: 2, 3.0: 2, 4.0: 2}
    assert Counter(dict(p)["b"] for p in points) == {1.0: 4, 2.0: 4}


@settings(max_examples=30, deadline=None)
@given(levels=st.integers(1, 6), multiple=st.integers(1, 5), seed=st.integers(0, 2**32))
def test_latin_hypercube_balances_each_factor(levels: int, multiple: int, seed: int) -> None:
    factor = _levels(levels)
    points = latin_hypercube([factor], levels * multiple, RandomStreams(seed).generator("a/b"))
    assert set(Counter(dict(p)["f"] for p in points).values()) == {multiple}


def test_design_selected_by_the_sweep_is_seeded_by_the_master(base: RunDocuments) -> None:
    raw = dict(
        design=dict(kind="latin_hypercube", n_points=5),
        factors=[
            dict(
                name="r",
                target="sensors",
                path="presentation.playback_rate",
                levels=[1.0, 2.0, 3.0, 4.0, 5.0],
            )
        ],
    )
    one = prepare(_sweep(**raw, batch_master_seed=7), 1, base)
    two = prepare(_sweep(**raw, batch_master_seed=7), 1, base)
    other = prepare(_sweep(**raw, batch_master_seed=8), 1, base)
    assert one.points == two.points and one.points != other.points


# ---------------------------------------------------------------------------- addressing
def test_dotted_path_sets_a_physical_parameter_with_batch_provenance(base: RunDocuments) -> None:
    factor = _factor(
        name="sigma", target="sensors", path="world.street.canyon_sigma_scale", levels=[2.5]
    )
    edited = apply_factor(base, factor, 2.5).sensors.world.street.canyon_sigma_scale
    assert edited.value == 2.5 and edited.unit == "1"
    assert edited.provenance.kind == "declared_assumption"
    assert edited.provenance.note == "batch sweep level sigma=2.5"
    assert not edited.provenance.verified
    assert base.sensors.world.street.canyon_sigma_scale.value == 4.0  # input unchanged


def test_dotted_path_with_list_index_and_plain_values(base: RunDocuments) -> None:
    pf = next(i for i, f in enumerate(base.estimation.filters) if f.kind == "map_pf")
    edited = set_path(base.estimation, ("filters", pf, "particles", "particles"), 300, "n")
    assert edited.filters[pf].particles.particles == 300
    rain = set_path(base.sensors, ("world", "street", "rain_enabled"), True, "n")
    assert rain.world.street.rain_enabled is True


@pytest.mark.parametrize(
    ("path", "level", "message"),
    [
        ("world.street.no_such_field", 1.0, "No value"),
        ("world.street", 1.0, "configuration section"),
        ("world.street.canyon_sigma_scale", "high", "must be a number"),
        ("radio.radios.default.ble_count", 2.5, "invalid value"),
        ("radio.radios.default.strategy", "spiral", "invalid value"),
    ],
)
def test_invalid_levels_are_refused(
    base: RunDocuments, path: str, level: Any, message: str
) -> None:
    factor = _factor(name="f", target="sensors", path=path, levels=[level])
    with pytest.raises(ConfigError, match=message) as info:
        apply_factor(base, factor, level)
    assert "Factor f=" in str(info.value)


def test_aliases_map_onto_existing_values(base: RunDocuments) -> None:
    def apply(alias: str, level: Any) -> RunDocuments:
        return apply_factor(base, _factor(name="x", alias=alias, levels=[level]), level)

    assert apply("ble_beacons", 8).sensors.radio.radios.default.ble_count == 8
    assert apply("wifi_access_points", 2).sensors.radio.radios.default.wifi_count == 2
    assert apply("placement_strategy", "uniform_grid").sensors.radio.radios.default.strategy == (
        "uniform_grid"
    )
    assert apply("canyon_length_m", 30.0).sensors.world.street.canyon_length.value == 30.0
    assert apply("rain", True).sensors.world.street.rain_enabled is True
    assert apply("walking_speed_mps", 1.1).sensors.motion.nominal_speed.value == 1.1
    assert apply("carrying_mode", "trouser_pocket").sensors.device.initial_mode == "trouser_pocket"
    pf = [f for f in apply("particle_count", 250).estimation.filters if f.kind == "map_pf"]
    assert pf and all(f.particles.particles == 250 for f in pf)
    policies = apply("policy_detector", "thesis_hmm").estimation.filters
    driven = [f for f in policies if f.policy.kind in ("detector_switching", "soft_weighting")]
    assert driven and all(f.policy.detector == "thesis_hmm" for f in driven)
    with pytest.raises(ConfigError, match="policy_detector|detector"):
        apply("policy_detector", "no_such_detector")


def test_dummy_error_scale_rewrites_every_target_with_batch_provenance(
    base: RunDocuments,
) -> None:
    scaled = apply_factor(base, _factor(name="err", alias="dummy_error_scale", levels=[2.0]), 2.0)
    for old, new in zip(base.models.models, scaled.models.models, strict=True):
        assert old.config.target is not None and new.config.target is not None
        for stat in ("median", "p75"):
            before = getattr(old.config.target, stat)
            after = getattr(new.config.target, stat)
            assert math.isclose(after.value, 2 * before.value)
            assert after.provenance.note == "batch sweep level err=2.0"
    same = apply_factor(base, _factor(name="err", alias="dummy_error_scale", levels=[1.0]), 1.0)
    target = same.models.models[0].config.target
    assert "GUI" not in target.median.provenance.note
    with pytest.raises(ConfigError, match="positive"):
        apply_factor(base, _factor(name="err", alias="dummy_error_scale", levels=[0.0]), 0.0)


def test_dropout_duration_needs_a_scripted_fault(base: RunDocuments, tmp_path: Path) -> None:
    from thesisim.batch.project_edits import add_fault

    factor = _factor(name="drop", alias="dropout_duration_s", levels=[7.0])
    with pytest.raises(ConfigError, match="scripts no time-windowed"):
        apply_factor(base, factor, 7.0)
    faulted = add_fault(base.sensors, "gnss", "hard", start_s=2.0, end_s=3.0)
    edited = apply_factor(RunDocuments(faulted, base.models, base.estimation), factor, 7.0)
    rule = edited.sensors.faults[0]
    assert rule.start is not None and rule.end is not None
    assert rule.end.value == 9.0 and rule.end.provenance.note == "batch sweep level drop=7.0"
    path = tmp_path / "faulted.thesisim.yaml"
    save_inertial_project(faulted, path)
    sweep = _sweep(base=dict(sensors=str(path)), factors=[factor.model_dump(mode="json")])
    assert prepare(sweep, 1).documents[0].sensors.faults[0].end.value == 9.0


def test_every_alias_is_documented() -> None:
    assert {a.target for a in ALIASES.values()} == {"sensors", "models", "estimation"}
    assert all(a.description for a in ALIASES.values())


# ---------------------------------------------------------------------------- plan and seeds
def test_plan_seeds_ids_order_and_stability(base: RunDocuments) -> None:
    sweep = _sweep(factors=[_levels(3).model_dump(mode="json")])
    plan = prepare(sweep, 2, base)
    assert [r.run_id for r in plan.runs] == [
        "dp000_r0000", "dp001_r0000", "dp002_r0000",
        "dp000_r0001", "dp001_r0001", "dp002_r0001",
    ]  # fmt: skip
    assert [r.index for r in plan.runs] == list(range(6))
    master = base.sensors.batch_master_seed
    for r in plan.runs:
        assert r.seed == RandomStreams(master).seed(f"batch/replicate/{r.replicate}")
        assert r.seed == replicate_seed(master, r.replicate)
    assert len({r.seed for r in plan.runs}) == 2  # common random numbers
    again = prepare(sweep, 2, base)
    assert again.runs == plan.runs and again.sweep_hash == plan.sweep_hash
    longer = prepare(sweep, 3, base)
    assert {r.run_id: r.seed for r in longer.runs if r.replicate < 2} == {
        r.run_id: r.seed for r in plan.runs
    }
    override = prepare(_sweep(batch_master_seed=5), 1, base)
    assert override.runs[0].seed == replicate_seed(5, 0)


def test_run_seed_equal_to_a_survey_seed_is_refused(base: RunDocuments) -> None:
    master = base.sensors.batch_master_seed
    collision = replicate_seed(master, 0)
    sweep = _sweep(
        factors=[dict(name="survey", target="sensors", path="survey_seed", levels=[collision])]
    )
    with pytest.raises(ConfigError, match="survey seed"):
        prepare(sweep, 1, base)
    ok = _sweep(factors=[dict(name="survey", target="sensors", path="survey_seed", levels=[5])])
    plan = prepare(ok, 1, base)
    assert plan.documents[0].sensors.survey_seed == 5 and 5 in plan.survey_seeds


def test_invalid_level_names_factor_and_level(base: RunDocuments) -> None:
    sweep = _sweep(factors=[dict(name="ble", alias="ble_beacons", levels=[4, 500])])
    with pytest.raises(ConfigError, match="ble=500"):
        prepare(sweep, 1, base)
    with pytest.raises(ConfigError, match="n_runs"):
        prepare(_sweep(), 0, base)


def test_sweep_hash_follows_content_not_paths(base: RunDocuments, tmp_path: Path) -> None:
    first, second = tmp_path / "a.thesisim.yaml", tmp_path / "b.thesisim.yaml"
    save_inertial_project(base.sensors, first)
    save_inertial_project(base.sensors, second)
    a = load_base(_sweep(base=dict(sensors=str(first))))
    b = load_base(_sweep(base=dict(sensors=str(second))))
    assert sweep_hash(_sweep(base=dict(sensors=str(first))), a) == sweep_hash(
        _sweep(base=dict(sensors=str(second))), b
    )
    assert sweep_hash(_sweep(), base) != sweep_hash(_sweep(description="x"), base)
    edited = apply_factor(base, _factor(name="r", alias="rain", levels=[True]), True)
    assert sweep_hash(_sweep(), base) != sweep_hash(_sweep(), edited)
