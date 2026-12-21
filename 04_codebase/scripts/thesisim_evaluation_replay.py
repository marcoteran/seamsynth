"""Paired replay of the M7 single-run evaluation, end to end (E0 engineering).

The script generates a default-suite sensor bundle of the requested duration, runs the
section 7 default models once, runs the default estimation roster twice (paired runs A and
B) and evaluates them with the default evaluation project. It requires:

- byte-identical products (every file of ``thesisim.evaluation.runner.PRODUCTS``) when the
  same estimation bundle A is evaluated twice;
- byte-identical metric products (``run_metrics.parquet``, ``error_series.parquet``,
  ``transition_events.parquet``, ``detector_metrics.json``) between the evaluations of A and
  B. Their summaries and reports differ only through the source bundle names and the
  machine-dependent ``estimator_timing.json`` hash, which are not compared;
- verified manifest artifact hashes and E0/synthetic manifests in every evaluation bundle;
- unchanged source bundles (every file hash before and after evaluation).

Outputs go to ``data/thesisim/replay/m7`` (ignored). This is a determinism check, not
evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "04_codebase/scripts"))

import thesisim_paired_replay as replay  # noqa: E402

METRICS = (
    "run_metrics.parquet",
    "error_series.parquet",
    "transition_events.parquet",
    "detector_metrics.json",
)


def _digests(bundle: Path) -> dict[str, str]:
    return {
        p.relative_to(bundle).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(bundle.rglob("*"))
        if p.is_file()
    }


def check(path: Path) -> dict[str, object]:
    """Verify hashes and E0/synthetic statements of one evaluation bundle."""
    manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
    digests = _digests(path)
    for name, digest in manifest["artifact_hashes"].items():
        if digests.get(name) != digest:
            raise SystemExit(f"FAILED: {path / name} hash mismatch")
    if manifest["evidence_label"] != "E0" or manifest["synthetic"] is not True:
        raise SystemExit(f"FAILED: {path} is not an E0 synthetic bundle")
    report = (path / "report.md").read_text(encoding="utf-8")
    if "SYNTHETIC" not in report or "S3-R1" not in report:
        raise SystemExit(f"FAILED: {path} report lacks the synthetic-data statement")
    return dict(artifacts=len(manifest["artifact_hashes"]), oracle_arms=manifest["oracle_arms"])


def run(duration: float | None, root: Path) -> dict[str, object]:
    """Generate inputs, run estimation twice, evaluate A twice and B once, and compare."""
    from thesisim.estimation.runner import default_estimation_project, run_estimation
    from thesisim.evaluation.runner import PRODUCTS, EvaluationProject, run_evaluation
    from thesisim.models.runner import default_model_run, run_models
    from thesisim.sensors.generate import write_inertial
    from thesisim.sensors.suite import default_sensor_suite

    sensors = write_inertial(
        replay.with_duration(default_sensor_suite(), duration), output_root=root / "sensors"
    )
    models = run_models(default_model_run(), sensors, base_dir=root, output_root=root / "models")
    estimation = default_estimation_project()
    a = run_estimation(estimation, sensors, models, output_root=root / "estimation")
    b = run_estimation(estimation, sensors, models, output_root=root / "estimation")
    sources = {p: _digests(p) for p in (sensors, models, a, b)}
    project = EvaluationProject()
    out = root / "evaluation"
    first = run_evaluation(project, a, sensors, models, output_root=out)
    second = run_evaluation(project, a, sensors, models, output_root=out)
    paired = run_evaluation(project, b, sensors, models, output_root=out)
    for name in PRODUCTS:
        if (first / name).read_bytes() != (second / name).read_bytes():
            raise SystemExit(f"FAILED: {name} differs between two evaluations of one run")
    for name in METRICS:
        if (first / name).read_bytes() != (paired / name).read_bytes():
            raise SystemExit(f"FAILED: {name} differs between the paired estimation runs")
    for path, digests in sources.items():
        if _digests(path) != digests:
            raise SystemExit(f"FAILED: evaluation changed the source bundle {path}")
    summary = json.loads((first / "summary.json").read_text(encoding="utf-8"))
    return dict(
        sensors=str(sensors),
        models=str(models),
        estimation=[str(a), str(b)],
        evaluations=[str(first), str(second), str(paired)],
        identical_same_run=list(PRODUCTS),
        identical_paired_runs=list(METRICS),
        checks=[check(first), check(second), check(paired)],
        metric_rows=summary["metric_rows"],
        error_rows=summary["error_rows"],
        event_rows=summary["event_rows"],
        estimators=summary["estimators"],
        segments=summary["segments"],
        transitions=summary["transitions"],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--duration", default="full", help="seconds, or 'full' for the whole route")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data/thesisim/replay/m7")
    args = parser.parse_args(argv)
    duration = None if args.duration == "full" else float(args.duration)
    record = run(duration, args.output_root.resolve())
    print(json.dumps(record, indent=2, sort_keys=True))
    print("PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
