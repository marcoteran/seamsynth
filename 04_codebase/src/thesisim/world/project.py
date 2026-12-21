"""Saved project loading and shipped default world (S1 only)."""

from importlib.resources import as_file, files
from pathlib import Path

from thesisim.core.config import load_config
from thesisim.world.composition import WorldProject


def load_world_project(path: Path | None = None) -> WorldProject:
    """Load a schema-1 world YAML, or the packaged default; all geometry is ENU meters."""
    if path is not None:
        return load_config(path, WorldProject)
    with as_file(files("thesisim.presets").joinpath("default_project.thesisim.yaml")) as preset:
        return load_config(preset, WorldProject)
