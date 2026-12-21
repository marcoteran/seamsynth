"""Catch-up of one estimator on a finished run, in event chunks (REQ-GUI-018; no Qt).

When an estimator that a loaded run did not compute is enabled during playback, the GUI
computes it from t = 0 in the background up to the playhead and then lets it follow the
playback live (M9 block 4b, ADR-066). This module is that computation, headless:

- the base of the computation is the loaded run's own saved estimation project (heading,
  reference, detectors), read from its bundle after checking the bundle's configuration
  hash and that the sensor log and model outputs are the ones that run consumed;
- the enabled estimator (with its representation-probe twins, if it is a federated arm) is
  the only family member of an isolated copy of that project, which goes through the same
  ``PreparedRun`` front as ``run_estimation``; estimators are independent of each other and
  their seeds are keyed by name, so the rows equal, value for value, the rows a full run with
  that estimator added would publish (tested);
- events are consumed in receipt order, a chunk at a time, so a caller can show partial
  tracks and stop at any chunk boundary.

The rows stay in memory: they are never written into the published bundle, are not scored by
S5, and are synthetic E0 like everything else in thesisim. Nothing here claims that any
estimator is accurate, superior, novel or validated.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from thesisim.core.errors import ConfigError
from thesisim.estimation.interface import Estimator
from thesisim.estimation.runner import (
    EstimationProject,
    PreparedRun,
    load_estimation_project,
    output_row,
)

FAMILIES = ("filters", "federated", "graphs", "thesis")
"""Estimator families of ``EstimationProject`` that a catch-up can compute."""

PROBE_INFIX = " [probe "
"""Representation-probe twins are named ``"<federated arm> [probe ...]"``."""


def _manifest(bundle: Path) -> dict[str, Any]:
    try:
        manifest: dict[str, Any] = json.loads(
            (bundle / "run_manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{bundle}: no published run manifest") from exc
    return manifest


def run_project(estimation_bundle: Path) -> EstimationProject:
    """The estimation project a published bundle ran, checked against its data card hash.

    Raises:
        ConfigError: if the saved project is missing or its computation hash differs from
            the ``config_hash`` the bundle recorded.
    """
    project = load_estimation_project(estimation_bundle / "project.thesisim.yaml")
    try:
        card = yaml.safe_load((estimation_bundle / "data_card.yaml").read_text("utf-8"))
        recorded = card["config_hash"]
    except (OSError, KeyError, TypeError) as exc:
        raise ConfigError(f"{estimation_bundle}: no data card with a config_hash") from exc
    if project.computation_hash() != recorded:
        raise ConfigError(
            f"{estimation_bundle}: the saved estimation project does not match its config_hash"
        )
    return project


def isolated_project(
    base: EstimationProject, family: str, config: dict[str, Any]
) -> EstimationProject:
    """``base`` with ``config`` as the only estimator and the standalone layers switched off.

    Heading, reference and detectors stay those of ``base``, so detector-driven policies read
    the series the loaded run computed.

    Raises:
        ConfigError: unknown family, or a detector-driven policy whose detector ``base``
            does not compute.
    """
    if family not in FAMILIES:
        raise ConfigError(
            f"Only estimators of {FAMILIES} can be caught up, not the {family!r} family"
        )
    detector = (config.get("policy") or {}).get("detector")
    known = [d.name for d in base.detectors]
    kind = (config.get("policy") or {}).get("kind")
    if kind in ("detector_switching", "soft_weighting") and detector not in known:
        raise ConfigError(
            f"{config.get('name')}: its policy reads detector {detector!r}, which the loaded "
            f"run did not compute ({', '.join(known) or 'none'}); the next Run computes it"
        )
    raw = base.model_dump()
    for name in FAMILIES:
        raw[name] = ()
    raw[family] = (config,)
    raw["layers"] = dict(raw["layers"], gnss_layer=False, model_layers=False)
    try:
        return EstimationProject(**raw)
    except ValidationError as exc:
        raise ConfigError(f"{config.get('name')}: invalid configuration: {exc}") from exc


def belongs_to(layer: str, name: str) -> bool:
    """True when output layer ``layer`` is the estimator ``name`` or one of its probe twins."""
    return layer == name or layer.startswith(name + PROBE_INFIX)


class CatchUp:
    """One enabled estimator computed over a finished run, a chunk of events at a time.

    Args:
        estimation_bundle: The loaded run's published S4 estimation bundle.
        sensor_bundle: The S3 sensor bundle that estimation consumed.
        model_bundle: The S4 model bundle that estimation consumed (``None`` if none).
        family: One of ``FAMILIES``.
        config: The estimator's saved configuration (a ``run_edits`` catalog entry).

    Raises:
        ConfigError: if the bundles do not belong together, the configuration is invalid,
            or the policy needs a detector the run did not compute.
    """

    def __init__(
        self,
        estimation_bundle: Path,
        sensor_bundle: Path,
        model_bundle: Path | None,
        family: str,
        config: dict[str, Any],
    ) -> None:
        self.name = str(config.get("name", ""))
        base = run_project(estimation_bundle)
        project = isolated_project(base, family, config)
        self.max_outputs = project.max_outputs
        prepared = PreparedRun(project, sensor_bundle, model_bundle)
        manifest = _manifest(estimation_bundle)
        if prepared.inputs.sensor_log.sha256 != manifest.get("source_sensor_log_sha256"):
            raise ConfigError(
                f"{sensor_bundle.name}: not the sensor log the loaded estimation consumed"
            )
        if prepared.inputs.model_bundle_sha256 != manifest.get("source_model_outputs_sha256"):
            raise ConfigError(
                f"{model_bundle.name if model_bundle else 'no model bundle'}: not the model "
                "outputs the loaded estimation consumed"
            )
        self.estimators: list[Estimator] = [
            e for e in prepared.estimators if belongs_to(e.name, self.name)
        ]
        if not self.estimators:
            raise ConfigError(f"{self.name}: no estimator of that name was built")
        self.names = tuple(e.name for e in self.estimators)
        self.rows: dict[str, list[dict[str, Any]]] = {}
        """Output rows per output layer, in production order (``estimator_outputs`` rows)."""
        self._events = prepared.inputs.events
        self._next = 0
        self._count = 0
        self.done = False

    @property
    def total_events(self) -> int:
        """Events of the run's receipt-ordered stream."""
        return len(self._events)

    @property
    def consumed(self) -> int:
        """Events consumed so far."""
        return self._next

    @property
    def time_s(self) -> float:
        """Receipt time of the last consumed event [s] (``-inf`` before the first)."""
        if self.done and self._events:
            return float("inf")
        return self._events[self._next - 1].time_s if self._next else float("-inf")

    def _collect(self, e: Estimator, outs: list[Any]) -> None:
        for o in outs:
            self.rows.setdefault(o.estimator, []).append(output_row(e, o))
            self._count += 1
        if self._count > self.max_outputs:
            raise ConfigError(f"Outputs exceed max_outputs={self.max_outputs}")

    def advance(self, max_events: int) -> bool:
        """Consume up to ``max_events`` more events (then ``finish`` once); return ``done``."""
        if max_events < 1:
            raise ConfigError("max_events must be at least 1")
        if self.done:
            return True
        stop = min(self._next + max_events, len(self._events))
        for event in self._events[self._next : stop]:
            for e in self.estimators:
                self._collect(e, e.consume(event))
        self._next = stop
        if self._next >= len(self._events):
            for e in self.estimators:
                self._collect(e, e.finish())
            self.done = True
        return self.done

    def run(self, chunk: int = 2000) -> dict[str, list[dict[str, Any]]]:
        """Consume every event (in chunks) and return the rows."""
        while not self.advance(chunk):
            pass
        return self.rows
