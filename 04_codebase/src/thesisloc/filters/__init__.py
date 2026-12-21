"""Filter bank (ARCH-001 section 2): EKF, UKF, PF, IMM-EKF, FKF, MFKF.

All filters share one (f, h, Q, R, b_k) interface so comparisons isolate the
fusion policy, not the dropout plumbing. Day 7 state: the full bank is
working code (E0 code artifacts), including the EQ-008/EQ-009
observability-gated MFKF (no-feedback and feedback) and the FKF feedback
reset under the derivation-notebook reading
(`notebooks/exp_repro_03_derivations.md`). The EQ-010 naive full-posterior
summation exists only as the labeled legacy/reference arm
(``fusion_rule="eq010_naive"``).
"""
