"""Actionable simulator exceptions, independent of GUI and physical frames."""


class ThesisimError(Exception):
    """Base for expected engineering errors that a frontend can display."""


class ConfigError(ThesisimError):
    """A project value, schema version, or config file is invalid."""


class GeometryError(ThesisimError):
    """World geometry violates a declared constraint."""


class PlanningError(ThesisimError):
    """A requested route cannot be planned in the walkable space."""


class ModelLoadError(ThesisimError):
    """An external inference model cannot be loaded safely."""


class LeakageError(ThesisimError):
    """Inference input violates the truth or dataset isolation contract."""


class PluginError(ThesisimError):
    """A plugin registration or lookup is invalid."""


class OutputExistsError(ThesisimError):
    """An output exists and replacement was not explicitly requested."""
