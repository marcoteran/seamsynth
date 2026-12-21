"""Paired short/full deterministic replay of thesisim sensor bundles (E0 engineering check).

Each selected scenario is generated twice per duration from the same saved project.
The check fails unless both runs have byte-identical Parquet products and exports,
every manifest artifact hash and recorded source hash verifies, and sensor-log rows
are ordered by (report time, sensor, index). Outputs stay under ignored
``data/thesisim``; nothing here is scientific evidence or a registered experiment.

Usage from the repository root::

    .venv/Scripts/python.exe 04_codebase/scripts/thesisim_paired_replay.py \
        --scenario all --durations 20 full
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pyarrow.parquet as pq

from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.registry import Registry
from thesisim.io.export import ExportConfig, write_exports
from thesisim.sensors.derived import DerivedOutputConfig, default_derived_output
from thesisim.sensors.faults import FaultRule
from thesisim.sensors.generate import write_inertial
from thesisim.sensors.optional_config import OptionalSensorsConfig, default_optional_sensors
from thesisim.sensors.pdr import PdrConfig
from thesisim.sensors.plugins import SensorPlugin
from thesisim.sensors.project import InertialProject
from thesisim.sensors.radio import RadioSensorConfig, default_radio_readout_noise
from thesisim.sensors.steps import StepDetectorConfig
from thesisim.sensors.suite import default_sensor_suite
from thesisim.sensors.vector import with_vector_extensions

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = ("default_suite", "f2_transport", "vector_extensions")
EXAMPLE = ROOT / "04_codebase/examples/thesisim/constant_level.py"


def _q(value: float, unit: str) -> PhysicalParameter:
    return PhysicalParameter(
        value=value,
        unit=unit,
        provenance=Provenance(
            kind="declared_assumption",
            note="Replay-check transport/fault setting; engineering fixture, not calibration.",
        ),
    )


def _example() -> ModuleType:
    spec = importlib.util.spec_from_file_location("thesisim_replay_level", EXAMPLE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {EXAMPLE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _output(kind: str, clock: dict[str, Any], instrument: dict[str, Any]) -> DerivedOutputConfig:
    raw = default_derived_output(kind).model_dump()  # type: ignore[arg-type]
    raw["clock"].update(clock)
    raw["instrument"].update(instrument)
    return DerivedOutputConfig(**raw)


def scenario_project(name: str) -> tuple[InertialProject, Registry[SensorPlugin] | None]:
    """Return the saved project and the explicit registry its replay requires.

    ``default_suite`` is the section 7 sensor set with shipped presets.
    ``f2_transport`` adds every ADR-044 control (step/PDR delivery clocks with
    latency, jitter, dropout, noise and quantization; separable radio readout
    noise with zone ``degrade``), all optional sensors and the documented
    constant-level plugin, so that every schema-7 product is exercised.
    ``vector_extensions`` is the default suite with the ADR-047 Gauss-Markov
    instability (and gyroscope g-sensitivity) preset on every enabled vector instrument.
    """
    suite = default_sensor_suite()
    if name == "default_suite":
        return suite, None
    if name == "vector_extensions":
        instruments = tuple(
            with_vector_extensions(i) if i.clock.enabled else i for i in suite.instruments
        )
        return InertialProject(**(suite.model_dump() | {"instruments": instruments})), None
    if name != "f2_transport":
        raise ValueError(f"Unknown scenario {name!r}; choose from {SCENARIOS}")
    assert suite.steps is not None and suite.pdr is not None and suite.radio is not None
    steps = StepDetectorConfig(
        **(
            suite.steps.model_dump()
            | {
                "output": _output(
                    "step_detector",
                    {
                        "latency": _q(0.05, "s"),
                        "timestamp_jitter": _q(0.01, "s"),
                        "dropout_probability": _q(0.1, "1"),
                    },
                    {"sigma": _q(0.05, "m/s2"), "quantum": _q(0.01, "m/s2")},
                )
            }
        )
    )
    pdr = PdrConfig(
        **(
            suite.pdr.model_dump()
            | {
                "output": _output(
                    "pdr",
                    {"latency": _q(0.02, "s"), "dropout_probability": _q(0.05, "1")},
                    {"sigma": _q(0.01, "m"), "quantum": _q(0.001, "m")},
                )
            }
        )
    )
    radio = RadioSensorConfig(
        **(suite.radio.model_dump() | {"receiver_white_sigma": default_radio_readout_noise()})
    )
    optional = default_optional_sensors().model_dump()
    for kind in ("barometer", "vio", "uwb", "context"):
        optional[kind]["clock"]["enabled"] = True
    faults = tuple(
        FaultRule(id=f"replay-{sensor}", sensor_id=sensor, mode="degrade", **extra)
        for sensor, extra in (
            ("wifi", {"zones": ("canyon",), "parameter": _q(3.0, "1")}),
            ("ble", {"zones": ("canyon",), "parameter": _q(2.0, "1")}),
            ("pdr", {"zones": ("canyon",), "parameter": _q(2.0, "1")}),
            (
                "step_detector",
                {"start": _q(30.0, "s"), "end": _q(60.0, "s"), "parameter": _q(2.0, "1")},
            ),
        )
    )
    example = _example()
    project = InertialProject(
        **(
            suite.model_dump()
            | {
                "steps": steps,
                "pdr": pdr,
                "radio": radio,
                "optional_sensors": OptionalSensorsConfig(**optional),
                "plugin_sensors": (example.selection(),),
                "faults": faults,
            }
        )
    )
    return project, example.registry()


def with_duration(project: InertialProject, duration_s: float | None) -> InertialProject:
    """Saved acquisition prefix; ``None`` means the whole planned trajectory."""
    raw = project.model_dump()
    raw["acquisition_duration"] = None if duration_s is None else _q(duration_s, "s")
    return InertialProject(**raw)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_bundle(path: Path, root: Path = ROOT) -> dict[str, int]:
    """Check manifest artifact hashes, recorded source hashes and receipt ordering."""
    manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
    sources = json.loads((path / "source_hashes.json").read_text(encoding="utf-8"))
    for name, digest in manifest["artifact_hashes"].items():
        if _sha256(path / name) != digest:
            raise AssertionError(f"{path / name}: artifact hash mismatch")
    for name, digest in sources.items():
        if _sha256(root / name) != digest:
            raise AssertionError(f"{name}: source changed since {path.name} was generated")
    if manifest["evidence_label"] != "E0" or manifest["synthetic"] is not True:
        raise AssertionError(f"{path}: manifest must stay synthetic E0")
    rows = pq.read_table(
        path / "sensor_log.parquet", columns=["report_time_s", "sensor", "index"]
    ).to_pylist()
    keys = [(r["report_time_s"], r["sensor"], r["index"]) for r in rows]
    if keys != sorted(keys):
        raise AssertionError(f"{path}: sensor log is not in receipt order")
    return {
        "artifact_hashes": len(manifest["artifact_hashes"]),
        "source_hashes": len(sources),
        "observations": len(rows),
    }


def compare_files(first: Path, second: Path, pattern: str) -> int:
    """Byte-compare every matching file of two runs; their names must agree."""
    left = sorted(p.relative_to(first).as_posix() for p in first.rglob(pattern))
    right = sorted(p.relative_to(second).as_posix() for p in second.rglob(pattern))
    if left != right or not left:
        raise AssertionError(f"Different or empty {pattern} sets: {left} vs {right}")
    for name in left:
        if (first / name).read_bytes() != (second / name).read_bytes():
            raise AssertionError(f"{name} differs between {first.name} and {second.name}")
    return len(left)


def replay(
    name: str,
    duration_s: float | None,
    output_root: Path,
    export_root: Path,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Generate and export one scenario twice; return the verified pair record."""
    base, registry = scenario_project(name)
    project = with_duration(base, duration_s)
    runs: list[dict[str, Any]] = []
    for _ in range(2):
        start = time.perf_counter()
        bundle = write_inertial(project, output_root=output_root, registry=registry)
        generated = time.perf_counter() - start
        record = verify_bundle(bundle, root)
        exported = write_exports(bundle, ExportConfig(include_truth=True), output_root=export_root)
        record |= {
            "path": bundle.as_posix(),
            "export_path": exported.as_posix(),
            "export_hashes": verify_bundle_exports(exported),
            "elapsed_s": round(generated, 2),
            "summary": json.loads((bundle / "summary.json").read_text(encoding="utf-8")),
        }
        runs.append(record)
    first, second = Path(runs[0]["path"]), Path(runs[1]["path"])
    first_export, second_export = Path(runs[0]["export_path"]), Path(runs[1]["export_path"])
    return {
        "scenario": name,
        "duration_s": duration_s,
        "config_hash": project.computation_hash(),
        "identical_parquet": compare_files(first, second, "*.parquet"),
        "identical_exports": compare_files(first_export, second_export, "*.txt")
        + compare_files(first_export, second_export, "*.csv")
        + compare_files(first_export, second_export, "*.parquet"),
        "runs": runs,
    }


def verify_bundle_exports(path: Path) -> int:
    """Check an export directory's own manifest hashes; return their count."""
    manifest = json.loads((path / "export_manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["artifact_hashes"].items():
        if _sha256(path / name) != digest:
            raise AssertionError(f"{path / name}: export hash mismatch")
    return len(manifest["artifact_hashes"])


def _duration(token: str) -> float | None:
    return None if token == "full" else float(token)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested pairs and write a JSON result record; 1 on any mismatch."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="all")
    parser.add_argument("--durations", nargs="+", default=["20", "full"], type=str)
    parser.add_argument("--output-root", type=Path, default=ROOT / "data/thesisim/replay")
    parser.add_argument("--results", type=Path)
    args = parser.parse_args(argv)
    names = SCENARIOS if args.scenario == "all" else (args.scenario,)
    output_root = args.output_root.resolve()
    results = []
    try:
        for name in names:
            for token in args.durations:
                record = replay(name, _duration(token), output_root, output_root / "exports")
                results.append(record)
                print(
                    json.dumps(
                        {
                            k: record[k]
                            for k in ("scenario", "duration_s", "config_hash", "identical_parquet")
                        }
                        | {"identical_exports": record["identical_exports"]}
                        | {
                            "observations": record["runs"][0]["observations"],
                            "elapsed_s": [r["elapsed_s"] for r in record["runs"]],
                        }
                    ),
                    flush=True,
                )
    except AssertionError as exc:
        print(f"REPLAY FAILED: {exc}", file=sys.stderr)
        return 1
    target = args.results or output_root / "paired_replay_results.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"PAIRED REPLAY PASSED ({len(results)} pairs; E0): {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
