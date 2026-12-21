"""Behavioral tests for the M0 config, provenance, RNG and registry contracts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from pydantic import ValidationError
from thesisloc.utils.random import derive_child_seed

from thesisim.core.config import (
    ConfigModel,
    PresentationConfig,
    ProjectConfig,
    load_project,
    migrate_config,
    save_project,
)
from thesisim.core.errors import ConfigError, OutputExistsError, PluginError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.registry import Registry
from thesisim.core.rng import RandomStreams


def test_yaml_roundtrip_hash_and_no_silent_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "project.thesisim.yaml"
    project = ProjectConfig(project_name="office-test")
    save_project(project, path)
    before = path.read_bytes()
    assert load_project(path) == project
    with pytest.raises(OutputExistsError, match="exists"):
        save_project(ProjectConfig(project_name="other"), path)
    assert path.read_bytes() == before
    save_project(ProjectConfig(project_name="other"), path, overwrite=True)
    assert load_project(path).project_name == "other"


@pytest.mark.parametrize("rate", [0.1, 1.0, 16.0])
def test_display_never_changes_computation_hash(rate: float) -> None:
    baseline = ProjectConfig()
    changed = ProjectConfig(presentation=PresentationConfig(playback_rate=rate, theme="dark"))
    assert changed.computation_hash() == baseline.computation_hash()
    assert ProjectConfig(run_seed=42).computation_hash() != baseline.computation_hash()


@pytest.mark.parametrize("version", [None, 0, 2, True, 1.0, "1"])
def test_unknown_schema_is_not_guessed(version: object) -> None:
    with pytest.raises(ConfigError, match="schema_version"):
        migrate_config({"schema_version": version})


def test_migration_does_not_alias_input() -> None:
    raw = {"schema_version": 1, "nested": {"value": 1}}
    migrated = migrate_config(raw)
    assert migrated == raw
    assert migrated is not raw
    assert migrated["nested"] is not raw["nested"]


@pytest.mark.parametrize(
    "text, message",
    [
        ("[]", "mapping"),
        ("schema_version: 1\nrun_seed: 1\nrun_seed: 2", "Duplicate YAML key"),
        ("schema_version: 1\ntruth: yes", "Extra inputs"),
        ("schema_version: 1\nrun_seed: true", "valid integer"),
        ("schema_version: 1\nrun_seed: -1", "greater than or equal"),
        ("schema_version: 1\nproject_name: ../escape", "pattern"),
        ("schema_version: 1\npresentation:\n  playback_rate: .nan", "finite"),
        ("schema_version: 1\npresentation:\n  playback_rate: 20", "less than or equal"),
        ("schema_version: [", "expected"),
        ("schema_version: 1\n1: value", "keys must be strings"),
        ("!!python/object:builtins.object {}", "constructor"),
    ],
)
def test_actionable_yaml_failures(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=message) as caught:
        load_project(path)
    assert str(path) in str(caught.value)


def test_missing_path_and_unwritable_parent(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="missing.yaml"):
        load_project(tmp_path / "missing.yaml")
    with pytest.raises(ConfigError, match="Cannot save"):
        save_project(ProjectConfig(), tmp_path / "absent" / "config.yaml")


def test_frozen_configs_and_provenance() -> None:
    with pytest.raises(ValidationError, match="frozen"):
        ProjectConfig().run_seed = 1
    assumption = Provenance(kind="declared_assumption", note="Engineering example; not sourced.")
    parameter = PhysicalParameter(value=0.25, unit="m", provenance=assumption)
    assert not parameter.provenance.verified
    with pytest.raises(ValidationError, match="verified requires"):
        Provenance(kind="declared_assumption", note="assumed", verified=True)
    with pytest.raises(ValidationError, match="verified requires"):
        Provenance(kind="literature", note="missing citation", verified=True)
    with pytest.raises(ValidationError, match="finite"):
        PhysicalParameter(value=float("inf"), unit="m", provenance=assumption)
    assert Provenance(
        kind="thesis_corpus", reference="EQ-004", note="Source identity only.", verified=True
    ).verified


@given(st.integers(min_value=0, max_value=2**63 - 1))
@settings(max_examples=40, database=None, derandomize=True)
def test_rng_preserves_thesis_derivation_and_stream_independence(seed: int) -> None:
    streams = RandomStreams(seed)
    assert streams.seed("sensors/ble") == derive_child_seed(seed, "sensors/ble")
    first = streams.generator("sensors/ble")
    reference = first.normal(size=20)
    streams.generator("sensors/unrelated").normal(size=500)
    assert np.array_equal(reference, streams.generator("sensors/ble").normal(size=20))
    assert not np.array_equal(reference, streams.generator("sensors/wifi").normal(size=20))


@pytest.mark.parametrize("seed", [-1, True, 1.0, 2**63])
def test_rng_rejects_invalid_seed(seed: int) -> None:
    with pytest.raises(ConfigError, match="master_seed"):
        RandomStreams(seed)


@pytest.mark.parametrize("name", ["", "ble", "/ble", "sensor//ble", "sensor/../ble"])
def test_rng_requires_stable_names(name: str) -> None:
    with pytest.raises(ConfigError, match="component/name"):
        RandomStreams(0).generator(name)


def test_plugin_registration_is_explicit_isolated_and_non_overwriting() -> None:
    registry: Registry[object] = Registry()
    register = registry.register(
        "example",
        config_model=ConfigModel,
        inputs=("measurements",),
        outputs=("positions",),
        documentation="example.md",
    )

    @register
    class Example:
        pass

    assert registry.get("example").implementation is Example
    assert registry.names() == ("example",)
    assert Registry().names() == ()
    with pytest.raises(PluginError, match="already registered"):
        register(Example)
    with pytest.raises(PluginError, match="available"):
        registry.get("absent")


@pytest.mark.parametrize(
    "name,outputs,documentation",
    [
        ("Bad", ("positions",), "page.md"),
        ("ok", (), "page.md"),
        ("ok", ("",), "page.md"),
        ("ok", ("positions",), ""),
    ],
)
def test_registry_rejects_incomplete_contracts(
    name: str, outputs: tuple[str, ...], documentation: str
) -> None:
    with pytest.raises(PluginError):
        Registry().register(
            name, config_model=ConfigModel, inputs=(), outputs=outputs, documentation=documentation
        )
