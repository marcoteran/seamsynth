"""Instance-owned typed plugin registries; registration never mutates global state."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from thesisim.core.config import ConfigModel
from thesisim.core.errors import PluginError

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class PluginSpec(Generic[T]):
    """Plugin contract: config type, named input/output products, docs, implementation.

    Units and coordinate frames must be specified by the plugin's documentation;
    the registry carries no numerical measurements.
    """

    name: str
    config_model: type[ConfigModel]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    documentation: str
    implementation: type[T]


class Registry(Generic[T]):
    """Explicitly injected catalog for one plugin family (sensors, metrics, etc.)."""

    def __init__(self) -> None:
        self._entries: dict[str, PluginSpec[T]] = {}

    def register(
        self,
        name: str,
        *,
        config_model: type[ConfigModel],
        inputs: tuple[str, ...],
        outputs: tuple[str, ...],
        documentation: str,
    ) -> Callable[[type[T]], type[T]]:
        """Decorate a plugin class, rejecting duplicate names and incomplete contracts."""
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise PluginError("Plugin name must use lowercase letters, digits and underscores.")
        if not documentation.strip() or not outputs or any(not s.strip() for s in inputs + outputs):
            raise PluginError(f"Plugin {name!r} needs named outputs and a documentation page.")
        if not isinstance(config_model, type) or not issubclass(config_model, ConfigModel):
            raise PluginError(f"Plugin {name!r} config must extend ConfigModel.")

        def decorate(implementation: type[T]) -> type[T]:
            if name in self._entries:
                raise PluginError(f"Plugin {name!r} already registered; choose a distinct name.")
            self._entries[name] = PluginSpec(
                name, config_model, inputs, outputs, documentation, implementation
            )
            return implementation

        return decorate

    def get(self, name: str) -> PluginSpec[T]:
        """Return a registered contract or an error naming available alternatives."""
        try:
            return self._entries[name]
        except KeyError as exc:
            raise PluginError(f"Unknown plugin {name!r}; available: {self.names()}.") from exc

    def names(self) -> tuple[str, ...]:
        """Return sorted names, independent of registration order."""
        return tuple(sorted(self._entries))
