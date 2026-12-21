"""Truth-bearing step matching; forbidden for ordinary inference and detector input."""

import math
from typing import Any

from thesisim.core.errors import ConfigError


def match_steps(
    detected_receipts: list[float], truth_times: list[float], tolerance_s: float
) -> list[dict[str, Any]]:
    """Pair earliest feasible times within ±tolerance, O(n+m) storage and time.

    Inputs are peak receipt times (including source latency) and planned step
    completion output-clock times in seconds. Ordered equal-width intervals give
    maximum-cardinality matching, not minimum timing residual. Each event occurs
    once in the audit; unmatched detection/truth means false/missed respectively.
    """
    if not math.isfinite(tolerance_s) or tolerance_s < 0:
        raise ConfigError("Step matching tolerance must be finite and nonnegative")
    for values in (detected_receipts, truth_times):
        if any(not math.isfinite(t) or t < 0 for t in values) or any(
            a >= b for a, b in zip(values, values[1:])
        ):
            raise ConfigError("Step audit times must be finite, nonnegative and increasing")
    rows: list[dict[str, Any]] = []
    i = j = 0
    while i < len(detected_receipts) or j < len(truth_times):
        d = detected_receipts[i] if i < len(detected_receipts) else None
        t = truth_times[j] if j < len(truth_times) else None
        if d is not None and t is not None and abs(d - t) <= tolerance_s:
            status = "matched"
        elif d is not None and (t is None or d < t - tolerance_s):
            status, t = "false", None
        else:
            status, d = "missed", None
        rows.append(
            dict(
                status=status,
                detected_index=i if d is not None else None,
                truth_index=j + 1 if t is not None else None,
                peak_receipt_s=d,
                truth_time_s=t,
                residual_s=d - t if d is not None and t is not None else None,
            )
        )
        i += d is not None
        j += t is not None
    return rows
