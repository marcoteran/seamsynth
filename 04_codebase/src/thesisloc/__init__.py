"""thesisloc — seamless indoor-outdoor micro-localization thesis code.

Day 7 harness (evidence status E0 for all code artifacts): working
implementations of the Day 3 design (`01_fable_outputs/day3/
filtering_factorgraph_architecture.md`, ARCH-001, and `01_fable_outputs/day3/
simulation_architecture.md`) — full filter bank (EKF/UKF/PF/IMM-EKF/FKF and
the EQ-008/EQ-009 observability-gated MFKF with and without feedback),
sliding-window WNLS factor-graph comparator (incl. the D5 magnetometer and D6
UWB factor arms), seeded simulator, non-oracle transition detectors, metrics
(incl. NEES/NIS and spike ratio), fingerprinting reproduction, the EQ-012
INS-error battery, and loaders. The formerly [MATH REVIEW]-blocked paths are
resolved by the EXP-REPRO-03 derivation notebook
(`notebooks/exp_repro_03_derivations.md`); the EQ-010 naive summation exists
only as a labeled legacy/reference arm. No thesis-level scientific result is
claimed by any code module; run manifests cover only the executions they
record (E3 execution evidence, never contribution validation).
"""

__version__ = "0.3.0"
