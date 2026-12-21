"""S4 estimator contract: one causal event stream in, typed per-step outputs out (REQ-EST-001..007).

Every estimator declares its state vector (names and units), the channels it consumes, its
noise parameters and its output rate, and runs on the identical, receipt-ordered event
stream of one sensor log. Times are elapsed simulation seconds, positions local ENU metres,
angles ENU radians (0 = east, counter-clockwise positive). Outputs are E0 synthetic
engineering products; they carry no claim that any estimator is accurate, superior, novel
or validated.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from scipy.stats import chi2  # type: ignore[import-untyped]

from thesisim.core.config import ConfigModel

FloatArray = NDArray[np.float64]
OutputRate = Literal["event", "epoch", "fusion_epoch", "step"]
ORACLE_SUFFIX = " [ORACLE]"
EQ_BOUNDARY = (
    "EQ-008/EQ-009 is adopted from the Neusypin-school lineage, never owned; in the tested "
    "implementation it is not representation-invariant end to end; the frozen result is a "
    "bounded counterexample, not an impossibility theorem (SCIENTIFIC_FREEZE.md)."
)
VEHICLE_APPROXIMATION = (
    "Engineering approximation: the thesis six-state vehicle model is applied to a "
    "pedestrian; this is not the thesis's validated setting."
)


class StateComponent(ConfigModel):
    """One named state component and its SI unit."""

    name: str = Field(min_length=1)
    unit: str = Field(min_length=1)


class EstimatorSpec(ConfigModel):
    """Declared state, process/measurement models, noise, channels and output rate."""

    kind: str = Field(min_length=1)
    state: tuple[StateComponent, ...]
    process_model: str = Field(min_length=1)
    measurement_models: tuple[tuple[str, str], ...]
    noise: tuple[tuple[str, float, str], ...] = ()
    channels: tuple[str, ...]
    output_rate: OutputRate
    notes: tuple[str, ...] = ()


class NisGate(ConfigModel):
    """Chi-square innovation gate: reject an update whose NIS exceeds the quantile."""

    enabled: bool = True
    probability: float = Field(default=0.999, gt=0.5, lt=1.0)

    def threshold(self, dof: int) -> float:
        """The chi-square quantile for ``dof`` degrees of freedom."""
        return float(chi2.ppf(self.probability, dof))


@dataclass(slots=True)
class EstimatorOutput:
    """One output step of one estimator (a row of ``estimator_outputs.parquet``).

    ``covariance_m2`` is the 2 x 2 ENU position covariance (row-major); ``state`` and
    ``state_covariance`` are optional full-state values in the declared units.
    ``updates``/``rejections`` name the channels applied or rejected at this step, with
    the NIS of each attempted update in ``nis``.
    """

    estimator: str
    label: str
    time_s: float
    position_enu_m: tuple[float, float] | None
    covariance_m2: tuple[float, float, float, float] | None = None
    state: tuple[float, ...] | None = None
    state_covariance: tuple[float, ...] | None = None
    updates: tuple[str, ...] = ()
    rejections: tuple[str, ...] = ()
    nis: tuple[tuple[str, float, int], ...] = ()
    diverged: bool = False
    layer: str = "filter"
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def row(self) -> dict[str, Any]:
        """Deterministic Arrow row; diagnostics are canonical sorted-key JSON."""
        return dict(
            estimator=self.estimator,
            label=self.label,
            layer=self.layer,
            time_s=self.time_s,
            valid=self.position_enu_m is not None,
            position_enu_m=list(self.position_enu_m) if self.position_enu_m else None,
            covariance_m2=list(self.covariance_m2) if self.covariance_m2 else None,
            state=list(self.state) if self.state is not None else None,
            state_covariance=(
                list(self.state_covariance) if self.state_covariance is not None else None
            ),
            updates=list(self.updates),
            rejections=list(self.rejections),
            nis=json.dumps([list(n) for n in self.nis]) if self.nis else None,
            diverged=self.diverged,
            diagnostics=canonical_json(self.diagnostics) if self.diagnostics else None,
        )


def canonical_json(value: Any) -> str:
    """Sorted-key, finite-only JSON; NumPy scalars and arrays become plain lists."""

    def plain(item: Any) -> Any:
        if isinstance(item, dict):
            return {str(k): plain(v) for k, v in item.items()}
        if isinstance(item, list | tuple):
            return [plain(v) for v in item]
        if isinstance(item, np.ndarray):
            return plain(item.tolist())
        if isinstance(item, np.generic):
            return plain(item.item())
        if isinstance(item, float) and not math.isfinite(item):
            return None
        return item

    return json.dumps(plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def position_outputs(
    name: str,
    label: str,
    time_s: float,
    x: FloatArray,
    p: FloatArray,
    **extra: Any,
) -> EstimatorOutput:
    """Output with position from state indices 0/1 and the full state and covariance."""
    return EstimatorOutput(
        estimator=name,
        label=label,
        time_s=time_s,
        position_enu_m=(float(x[0]), float(x[1])),
        covariance_m2=(float(p[0, 0]), float(p[0, 1]), float(p[1, 0]), float(p[1, 1])),
        state=tuple(float(v) for v in x),
        state_covariance=tuple(float(v) for v in p.ravel()),
        diverged=diverged(x, p),
        **extra,
    )


def diverged(x: FloatArray, p: FloatArray, trace_bound: float = 1e6) -> bool:
    """Numerical failure or covariance blow-up (recorded, never an exclusion)."""
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(p))):
        return True
    return bool(np.trace(p) > trace_bound)


def wrap(angle: float) -> float:
    """Wrap an angle to ``[-pi, pi)``."""
    return float((angle + math.pi) % math.tau - math.pi)


class Estimator(ABC):
    """S4 estimator plugin. Implementations never read truth.

    The runner calls :meth:`consume` with every event in receipt order and collects the
    outputs it returns. The only sanctioned truth path is an explicitly labelled
    ``[ORACLE]`` arm, which receives segment labels through the oracle segment channel.
    """

    name: str
    label: str
    oracle: bool = False

    @abstractmethod
    def spec(self) -> EstimatorSpec:
        """State, models, noise, channels and output rate."""

    @abstractmethod
    def consume(self, event: Any) -> list[EstimatorOutput]:
        """Process one event; return zero or more outputs (several layers allowed)."""

    def finish(self) -> list[EstimatorOutput]:
        """Outputs that become available only at the end (default none)."""
        return []
