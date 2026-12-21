"""Factor-graph variables (ARCH-001 section 3.1).

Sliding window of platform states at measurement rate:
x_k = [x, y, theta, theta_dot, v, phi]^T (units: m, m, rad, rad/s, m/s, rad).
Landmark/anchor positions are known map constants in simulation (not
estimated). Optional bias variables (IMU rate bias, odometer scale) are
config-gated extensions, default off, to keep head-to-head state spaces
identical.
"""

from __future__ import annotations

from dataclasses import dataclass, field

STATE_DIM = 6


@dataclass
class StateVariable:
    """One platform-state variable node in the window."""

    step_index: int
    time_s: float
    estimate: tuple[float, ...] = field(default=(0.0,) * STATE_DIM)

    def __post_init__(self) -> None:
        if len(self.estimate) != STATE_DIM:
            raise ValueError(f"state variable must have dimension {STATE_DIM}")
