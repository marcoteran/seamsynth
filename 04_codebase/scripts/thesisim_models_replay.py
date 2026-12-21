"""Paired replay of the M5 default model set on a default-suite sensor run (E0 engineering).

The script generates a default-suite sensor bundle of the requested duration and a radio
map from the default survey seed, which differs from the run seed. It then runs the
section 7 default models (four dummies and the kNN matcher) twice and requires:

- byte-identical ``model_outputs.parquet``, model cards, error-model tables, leakage
  reports and summaries;
- verified manifest artifact hashes in both output bundles;
- E0/synthetic manifests, and the DUMMY label on every dummy output.

``model_timing.json`` is wall-clock time and is deliberately not compared. Outputs go to
``data/thesisim/replay/m5`` (ignored). This is a determinism check, not evidence.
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

# data_card.yaml and run_manifest.json carry the run ID, commit and timing hashes.
COMPARED = ("model_outputs.parquet", "leakage_report.json", "summary.json")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coarse_map(output_root: Path, points: int) -> Path:
    """Radio map of the default project with a reduced random survey."""
    from thesisim.radiomap.design import SurveyDesign
    from thesisim.radiomap.generate import write_radiomap
    from thesisim.radiomap.project import CollectionConfig, RadioMapProject, load_radiomap_project

    base = load_radiomap_project()
    survey = SurveyDesign(
        **(base.survey.model_dump() | {"method": "random", "random_count": points})
    )
    collection = CollectionConfig(
        **(
            base.collection.model_dump()
            | {"samples_per_point": 1, "headings": base.collection.headings[:1]}
        )
    )
    return write_radiomap(
        RadioMapProject(**(base.model_dump() | {"survey": survey, "collection": collection})),
        output_root=output_root,
    )


def check(path: Path) -> dict[str, int]:
    """Verify every manifest hash and the E0/synthetic statements of one output bundle."""
    manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["artifact_hashes"].items():
        if _sha(path / name) != digest:
            raise SystemExit(f"FAILED: {path / name} hash mismatch")
    if manifest["evidence_label"] != "E0" or manifest["synthetic"] is not True:
        raise SystemExit(f"FAILED: {path} is not an E0 synthetic bundle")
    rows = pq.read_table(path / "model_outputs.parquet").to_pylist()
    for row in rows:
        if (
            row["model"] in manifest["dummy_models"]
            and row["label"] != "DUMMY (oracle-error-model)"
        ):
            raise SystemExit(f"FAILED: unlabelled dummy output {row['model']}")
    return dict(rows=len(rows), artifacts=len(manifest["artifact_hashes"]))


def run(duration: float | None, root: Path, points: int) -> dict[str, object]:
    """Generate inputs once, run the default models twice and compare."""
    from thesisim.models.runner import default_model_run, run_models
    from thesisim.sensors.generate import write_inertial
    from thesisim.sensors.suite import default_sensor_suite

    sensors = write_inertial(
        replay.with_duration(default_sensor_suite(), duration), output_root=root / "sensors"
    )
    radio_map = coarse_map(root / "maps", points)
    project = default_model_run(str(radio_map))
    first = run_models(project, sensors, base_dir=root, output_root=root / "models")
    second = run_models(project, sensors, base_dir=root, output_root=root / "models")
    names = list(COMPARED) + sorted(
        p.relative_to(first).as_posix() for p in (first / "models").rglob("*") if p.is_file()
    )
    for name in names:
        if (first / name).read_bytes() != (second / name).read_bytes():
            raise SystemExit(f"FAILED: {name} differs between the paired runs")
    summary = json.loads((first / "summary.json").read_text(encoding="utf-8"))
    return dict(
        sensors=str(sensors),
        radio_map=str(radio_map),
        runs=[str(first), str(second)],
        identical=len(names),
        checks=[check(first), check(second)],
        models=summary["models"],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--duration", default="full", help="seconds, or 'full' for the whole route")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data/thesisim/replay/m5")
    parser.add_argument("--map-points", type=int, default=60)
    args = parser.parse_args(argv)
    duration = None if args.duration == "full" else float(args.duration)
    record = run(duration, args.output_root.resolve(), args.map_points)
    print(json.dumps(record, indent=2, sort_keys=True))
    print("PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
