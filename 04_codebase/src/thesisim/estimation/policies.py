"""Seamless indoor/outdoor policies: which absolute channels are admitted, and how weighted.

Selectable per estimator (REQ-EST-048..054, ADR-054). Every absolute channel has a
context: GNSS is an ``outdoor`` channel; position models (BLE, Wi-Fi, magnetic, kNN,
multilateration) are ``indoor`` channels. A policy returns a weight ``w`` per update: ``0``
rejects the update, otherwise the measurement covariance is divided by ``w``.

- ``always_all``: no context logic (``w = 1``).
- ``detector_switching``: hard switching on the latest detector decision at or before the
  update time; ``transition`` admits every channel.
- ``soft_weighting``: ``w = max(p_context + p_transition / 2, epsilon)`` from the detector
  posterior.
- ``covariance_driven``: admits every channel at its reported covariance; a failed NIS gate
  inflates the covariance by ``NIS / chi2-threshold`` instead of rejecting (handled by the
  estimator through :attr:`ChannelPolicy.inflate_on_gate`).
- ``observability_weighted``: the EQ-008/EQ-009 federated path (federated estimators only).
- ``oracle_labels``: ``detector_switching`` on true segment labels; ``[ORACLE]`` arms only.

The detector source is causal: a decision is used only at or after its own time.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import Field

from thesisim.core.config import ConfigModel

PolicyKind = Literal[
    "always_all",
    "detector_switching",
    "soft_weighting",
    "covariance_driven",
    "observability_weighted",
    "oracle_labels",
]
Context = Literal["indoor", "transition", "outdoor"]
CONTEXT_INDEX = {"indoor": 0, "transition": 1, "outdoor": 2}


class PolicyConfig(ConfigModel):
    """Policy selection; ``detector`` names a detector of the run (not for oracle arms)."""

    kind: PolicyKind = "always_all"
    detector: str | None = None
    epsilon: float = Field(default=0.05, gt=0, le=1)


class ContextSource(Protocol):
    """Anything that yields a context decision and optional posterior at a time."""

    def decision(self, time_s: float) -> tuple[str, tuple[float, float, float] | None]:
        """Latest decision at or before ``time_s``."""
        ...


@dataclass(slots=True)
class DetectorSeries:
    """Causal lookup over one detector's outputs (time-ordered)."""

    times: list[float]
    labels: list[str]
    posteriors: list[tuple[float, float, float] | None]

    def decision(self, time_s: float) -> tuple[str, tuple[float, float, float] | None]:
        """Latest output at or before ``time_s``; ``transition`` before the first output."""
        i = bisect.bisect_right(self.times, time_s) - 1
        if i < 0:
            return "transition", None
        return self.labels[i], self.posteriors[i]


def channel_context(channel: str) -> Context:
    """GNSS is outdoor; every model position source is indoor."""
    return "outdoor" if channel == "gnss" else "indoor"


@dataclass(slots=True)
class ChannelPolicy:
    """A policy bound to its context source (None for ``always_all``/``covariance_driven``)."""

    config: PolicyConfig
    source: ContextSource | None = None

    @property
    def inflate_on_gate(self) -> bool:
        """Whether a failed gate inflates the covariance instead of rejecting."""
        return self.config.kind == "covariance_driven"

    def weight(self, channel: str, time_s: float) -> tuple[float, str | None]:
        """Weight of an update and the decision it used (None without a source)."""
        kind = self.config.kind
        if kind in ("always_all", "covariance_driven", "observability_weighted"):
            return 1.0, None
        if self.source is None:
            raise ValueError(f"Policy {kind} needs a context source")
        label, posterior = self.source.decision(time_s)
        context = channel_context(channel)
        if kind in ("detector_switching", "oracle_labels"):
            return (1.0 if label in (context, "transition") else 0.0), label
        if posterior is None:
            return (1.0 if label in (context, "transition") else self.config.epsilon), label
        p = posterior[CONTEXT_INDEX[context]] + 0.5 * posterior[CONTEXT_INDEX["transition"]]
        return max(p, self.config.epsilon), label
