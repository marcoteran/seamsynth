"""Paired replay of the M6 default estimation roster, end to end (E0 engineering).

The script generates a default-suite sensor bundle of the requested duration, runs the
section 7 default models (four dummies) once, then runs the default estimation roster twice
and requires:

- byte-identical ``estimator_outputs.parquet``, ``detector_outputs.parquet``,
  ``observability_diagnostics.parquet``, ``particle_cloud.parquet`` (when present),
  ``estimator_specs.json`` and ``summary.json``;
- verified manifest artifact hashes and E0/synthetic manifests in both output bundles;
- every ``[ORACLE]`` arm flagged in the manifest and in every one of its output rows, and
  no other row flagged.

``estimator_timing.json`` is wall-clock time and is deliberately not compared. Outputs go to
``data/thesisim/replay/m6`` (ignored). This is a determinism check, not evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "04_codebase/scripts"))

import thesisim_paired_replay as replay  # noqa: E402

COMPARED = (
    "estimator_outputs.parquet",
    "detector_outputs.parquet",
    "observability_diagnostics.parquet",
    "particle_cloud.parquet",
    "estimator_specs.json",
    "summary.json",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(path: Path) -> dict[str, object]:
    """Verify hashes, E0/synthetic statements and oracle flags of one estimation bundle."""
    manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["artifact_hashes"].items():
        if _sha(path / name) != digest:
            raise SystemExit(f"FAILED: {path / name} hash mismatch")
    if manifest["evidence_label"] != "E0" or manifest["synthetic"] is not True:
        raise SystemExit(f"FAILED: {path} is not an E0 synthetic bundle")
    arms = set(manifest["oracle_arms"])
    rows = pq.read_table(
        path / "estimator_outputs.parquet", columns=["estimator", "oracle"]
    ).to_pylist()
    for row in rows:
        if row["oracle"] != (row["estimator"] in arms) or (
            row["oracle"] and not row["estimator"].endswith("[ORACLE]")
        ):
            raise SystemExit(f"FAILED: oracle flag mismatch for {row['estimator']}")
    return dict(
        rows=len(rows), artifacts=len(manifest["artifact_hashes"]), oracle_arms=sorted(arms)
    )


def run(duration: float | None, root: Path) -> dict[str, object]:
    """Generate inputs once, run the default roster twice and compare."""
    from thesisim.estimation.runner import default_estimation_project, run_estimation
    from thesisim.models.runner import default_model_run, run_models
    from thesisim.sensors.generate import write_inertial
    from thesisim.sensors.suite import default_sensor_suite

    sensors = write_inertial(
        replay.with_duration(default_sensor_suite(), duration), output_root=root / "sensors"
    )
    models = run_models(default_model_run(), sensors, base_dir=root, output_root=root / "models")
    project = default_estimation_project()
    first = run_estimation(project, sensors, models, output_root=root / "estimation")
    second = run_estimation(project, sensors, models, output_root=root / "estimation")
    compared = [n for n in COMPARED if (first / n).exists()]
    for name in compared:
        if (first / name).read_bytes() != (second / name).read_bytes():
            raise SystemExit(f"FAILED: {name} differs between the paired runs")
    summary = json.loads((first / "summary.json").read_text(encoding="utf-8"))
    return dict(
        sensors=str(sensors),
        models=str(models),
        runs=[str(first), str(second)],
        identical=compared,
        checks=[check(first), check(second)],
        rows=summary["rows"],
        estimators=len(summary["estimators"]),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--duration", default="full", help="seconds, or 'full' for the whole route")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data/thesisim/replay/m6")
    args = parser.parse_args(argv)
    duration = None if args.duration == "full" else float(args.duration)
    record = run(duration, args.output_root.resolve())
    print(json.dumps(record, indent=2, sort_keys=True))
    print("PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
