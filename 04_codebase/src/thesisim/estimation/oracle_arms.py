"""The only estimation module allowed to reach truth: ``[ORACLE]`` segment labels (REQ-EST-056).

An oracle arm is an upper-bound comparator, never an ordinary estimator. Its name must
end with ``[ORACLE]``; the runner flags it in the manifest, the data card and every output
row, and later figure layers draw it dashed and exclude it from default sets.
"""

from __future__ import annotations

from pathlib import Path

from thesisim.oracle.segments import OracleSegmentChannel, declared_oracle_arm


@declared_oracle_arm
class OracleSegmentLabels:
    """Context source backed by true segment labels (``indoor``/``transition``/``outdoor``)."""

    kind = "oracle_labels"

    def __init__(self, bundle: Path) -> None:
        self._channel = OracleSegmentChannel(bundle, self)
        self.truth_sha256 = self._channel.sha256

    def decision(self, time_s: float) -> tuple[str, tuple[float, float, float] | None]:
        """True context at ``time_s`` as a decision with a one-hot posterior."""
        label = self._channel.at(time_s)
        posterior = tuple(1.0 if c == label else 0.0 for c in ("indoor", "transition", "outdoor"))
        return label, (posterior[0], posterior[1], posterior[2])

    @property
    def queries(self) -> int:
        """Number of truth queries made (reported in the manifest)."""
        return self._channel.queries
