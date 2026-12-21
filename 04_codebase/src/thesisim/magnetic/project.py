"""Saved world and magnetic scenario configuration, independent of RF sampling."""

from pathlib import Path

from thesisim.core.config import load_config
from thesisim.magnetic.field import MagneticConfig, default_magnetic
from thesisim.world.composition import WorldProject
from thesisim.world.project import load_world_project


class MagneticProject(WorldProject):
    """Versioned magnetic-field scenario with no measured acquisition claims."""

    magnetic: MagneticConfig


def load_magnetic_project(path: Path | None = None) -> MagneticProject:
    """Load explicit YAML or compose declared magnetic defaults and world."""
    if path is not None:
        return load_config(path, MagneticProject)
    return MagneticProject(**load_world_project().model_dump(), magnetic=default_magnetic())
