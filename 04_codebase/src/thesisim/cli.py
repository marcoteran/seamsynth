"""Headless configuration, world previews, route geometry and centerline timing."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from thesisim import __version__
from thesisim.core.config import ProjectConfig, load_project
from thesisim.core.errors import ThesisimError


def main(argv: Sequence[str] | None = None) -> int:
    """Run CLI arguments; return 0 on success, 2 for invalid user input.

    Args:
        argv: Command arguments without executable name, or process arguments.

    Returns:
        Process exit status; motion diagnostics do not write a complete truth log.
    """
    parser = argparse.ArgumentParser(
        prog="thesisim",
        description="SYNTHETIC SIMULATION — thesisim engineering simulator (evidence label E0)",
    )
    parser.add_argument("--version", action="version", version=f"thesisim {__version__}")
    commands = parser.add_subparsers(dest="command")
    sensors = commands.add_parser(
        "sensors",
        help="S3 sensor synthesis (IMU, magnetometer, GNSS, radio, steps, PDR, optional sensors)",
    )
    sensor_operations = sensors.add_subparsers(dest="operation", required=True)
    sensor_operations.add_parser("schema", help="Print the inertial project schema")
    sensor_generate = sensor_operations.add_parser(
        "generate", help="Generate separate sensor, truth and audit logs"
    )
    sensor_generate.add_argument("path", nargs="?", type=Path)
    sensor_generate.add_argument("--output-root", type=Path)
    sensor_generate.add_argument("--run-id")
    sensor_generate.add_argument("--max-attempts", type=int, default=2_000_000)
    for kind in ("barometer", "vio", "uwb", "context"):
        sensor_generate.add_argument(
            f"--{kind}", action="store_true", help=f"Enable optional {kind} E0 surrogate"
        )
    sensor_generate.add_argument(
        "--steps", action="store_true", help="Enable causal accelerometer step detection"
    )
    sensor_generate.add_argument(
        "--pdr", action="store_true", help="Enable measured-step PDR and its step detector"
    )
    sensor_generate.add_argument(
        "--gnss",
        action="store_true",
        help="Enable declared GNSS defaults when absent from the saved project",
    )
    sensor_generate.add_argument(
        "--radio",
        action="store_true",
        help="Enable declared Wi-Fi/BLE scanner defaults when absent from the saved project",
    )
    sensor_generate.add_argument(
        "--default-suite",
        action="store_true",
        help="Enable the section 7 default suite (GNSS, Wi-Fi/BLE, steps, PDR) when absent",
    )
    sensor_export = sensor_operations.add_parser(
        "export",
        help="Export a published sensor bundle to IPIN-style, CSV, NMEA-like and wide Parquet files",
    )
    sensor_export.add_argument("bundle", type=Path)
    sensor_export.add_argument("--output-root", type=Path)
    sensor_export.add_argument("--export-id")
    sensor_export.add_argument(
        "--formats",
        nargs="+",
        choices=("ipin", "csv", "nmea", "wide"),
        default=["ipin", "csv", "nmea", "wide"],
    )
    sensor_export.add_argument(
        "--truth",
        action="store_true",
        help="Also write the separate truth-bearing IPIN-style logfile with POSI records",
    )
    sensor_export.add_argument(
        "--utc-epoch", help="Synthetic UTC instant of simulation time zero (ISO 8601, Z)"
    )
    config = commands.add_parser(
        "config", help="Inspect the project envelope and configuration schema"
    )
    operations = config.add_subparsers(dest="operation", required=True)
    validate = operations.add_parser("validate", help="Validate a YAML project envelope")
    validate.add_argument("path", type=Path)
    operations.add_parser("schema", help="Print its JSON Schema to stdout")
    rf = commands.add_parser(
        "rf", help="Inspect synthetic radio configuration and mean propagation"
    )
    rf_operations = rf.add_subparsers(dest="operation", required=True)
    rf_operations.add_parser("schema", help="Print the RF project schema")
    rf_validate = rf_operations.add_parser("validate", help="Validate and place configured radios")
    rf_validate.add_argument("path", nargs="?", type=Path)
    rf_point = rf_operations.add_parser(
        "point", help="Print deterministic mean RSS at one ENU point"
    )
    rf_point.add_argument("path", nargs="?", type=Path)
    for coordinate in ("east", "north", "up"):
        rf_point.add_argument("--" + coordinate, type=float, required=True)
    radiomap = commands.add_parser(
        "radiomap", help="Generate synthetic static fingerprints with a separate survey seed"
    )
    map_operations = radiomap.add_subparsers(dest="operation", required=True)
    map_operations.add_parser("schema", help="Print the S2 radio-map schema")
    generate = map_operations.add_parser("generate", help="Write an E0 static survey bundle")
    generate.add_argument("path", nargs="?", type=Path)
    generate.add_argument("--output-root", type=Path)
    generate.add_argument("--run-id")
    generate.add_argument(
        "--walk",
        action="store_true",
        help="Explicitly select a seeded continuous walk with default motion bounds",
    )
    generate.add_argument("--max-rows", type=int, default=2_000_000)
    models = commands.add_parser("models", help="S4 position models on a published sensor log")
    model_operations = models.add_subparsers(dest="operation", required=True)
    model_operations.add_parser("schema", help="Print the model-run project schema")
    model_operations.add_parser("card-schema", help="Print the model-card schema")
    model_card = model_operations.add_parser("card", help="Validate a model package card")
    model_card.add_argument("package", type=Path)
    model_run = model_operations.add_parser("run", help="Run models causally; write E0 outputs")
    model_run.add_argument("sensor_bundle", type=Path)
    model_run.add_argument("path", type=Path, help="Model-run YAML; paths relative to it")
    model_run.add_argument("--output-root", type=Path)
    model_run.add_argument("--run-id")
    estimate = commands.add_parser("estimate", help="S4 estimators on a published sensor log")
    estimate_operations = estimate.add_subparsers(dest="operation", required=True)
    estimate_operations.add_parser("schema", help="Print the estimation-run project schema")
    estimate_default = estimate_operations.add_parser(
        "default-project", help="Write the default estimation-run YAML"
    )
    estimate_default.add_argument("path", type=Path)
    estimate_run = estimate_operations.add_parser(
        "run", help="Run every estimator causally; write E0 outputs"
    )
    estimate_run.add_argument("sensor_bundle", type=Path)
    estimate_run.add_argument("--models", type=Path, help="M5 model-output bundle (same log)")
    estimate_run.add_argument("--project", type=Path, help="Estimation YAML (default roster)")
    estimate_run.add_argument("--output-root", type=Path)
    estimate_run.add_argument("--run-id")
    evaluate = commands.add_parser("evaluate", help="S5 single-run scoring and report")
    evaluate_operations = evaluate.add_subparsers(dest="operation", required=True)
    evaluate_operations.add_parser("schema", help="Print the evaluation project schema")
    evaluate_default = evaluate_operations.add_parser(
        "default-project", help="Write the default evaluation project YAML"
    )
    evaluate_default.add_argument("path", type=Path)
    evaluate_run = evaluate_operations.add_parser(
        "run", help="Score an estimation bundle against its truth; write report.md/report.html"
    )
    evaluate_run.add_argument("estimation_bundle", type=Path)
    evaluate_run.add_argument(
        "--sensors", type=Path, required=True, help="Sensor bundle whose log was consumed"
    )
    evaluate_run.add_argument("--models", type=Path, help="Model bundle, if models were used")
    evaluate_run.add_argument("--project", type=Path, help="Evaluation YAML (defaults)")
    evaluate_run.add_argument("--output-root", type=Path)
    evaluate_run.add_argument("--run-id")
    batch = commands.add_parser("batch", help="Monte Carlo batches and parameter sweeps (M10)")
    batch_operations = batch.add_subparsers(dest="operation", required=True)
    batch_operations.add_parser("schema", help="Print the sweep definition schema")
    batch_operations.add_parser("aliases", help="List the named factor aliases")
    batch_plan = batch_operations.add_parser(
        "plan", help="Validate a sweep and print its design points (nothing runs)"
    )
    batch_plan.add_argument("sweep", type=Path)
    batch_plan.add_argument("--n-runs", type=int, default=1, help="Replicates per design point")
    batch_run = batch_operations.add_parser(
        "run", help="Run (or resume) a sweep; completed runs are skipped unless --force"
    )
    batch_run.add_argument("sweep", type=Path)
    batch_run.add_argument(
        "--n-runs", type=int, required=True, help="Replicates (seeds) per design point"
    )
    batch_run.add_argument("--workers", type=int, default=1, help="Worker processes (spawn)")
    batch_run.add_argument(
        "--output", type=Path, help="Batch directory (default data/thesisim/batch/<sweep name>)"
    )
    batch_run.add_argument(
        "--force", action="store_true", help="Discard this directory's runs and start over"
    )
    batch_run.add_argument(
        "--no-aggregate", action="store_true", help="Skip the aggregation after the runs"
    )
    batch_run.add_argument("--n-resamples", type=int, default=10_000)
    batch_status = batch_operations.add_parser("status", help="Summarise a batch directory")
    batch_status.add_argument("directory", type=Path)
    batch_aggregate = batch_operations.add_parser(
        "aggregate", help="Aggregate completed runs: CIs, paired tests, report.md/report.html"
    )
    batch_aggregate.add_argument("directory", type=Path)
    batch_aggregate.add_argument("--level", type=float, default=0.95)
    batch_aggregate.add_argument("--n-resamples", type=int, default=10_000)
    batch_aggregate.add_argument("--seed", type=int, help="Aggregation master seed")
    batch_aggregate.add_argument(
        "--paired-scopes",
        nargs="+",
        choices=("overall", "context", "segment"),
        default=["overall"],
        help="Scope kinds compared pairwise",
    )
    figures = commands.add_parser(
        "figures", help="Publication figures of a run or batch directory (M11)"
    )
    figures.add_argument(
        "directory", nargs="?", type=Path, help="run_single root, runs/<run_id> or batch dir"
    )
    figures.add_argument("--preset", choices=("paper", "screen"), default="paper")
    figures.add_argument(
        "--out", type=Path, help="Output directory (default <dir>/figures/<preset>)"
    )
    figures.add_argument("--only", help="Comma-separated figure numbers or ids, e.g. 2,3")
    figures.add_argument("--include-oracle", action="store_true", help="Draw [ORACLE] arms")
    figures.add_argument("--force", action="store_true", help="Replace existing figure files")
    figures.add_argument("--n-resamples", type=int, default=2_000, help="Bootstrap resamples")
    figures.add_argument("--level", type=float, default=0.95, help="Confidence level")
    figures.add_argument(
        "--estimators",
        help="Comma-separated estimator names to draw (quote names with spaces); default: "
        "all, or a readable one-per-group subset in line/map figures",
    )
    figures.add_argument(
        "--list", action="store_true", help="List the figures (and, with a directory, status)"
    )
    gui = commands.add_parser("gui", help="Desktop GUI: project, Run & Playback (PySide6)")
    gui.add_argument("--run", type=Path, help="Open a finished run directory on start")
    gui.add_argument("--data-root", type=Path, help="Where new runs are written")
    video = commands.add_parser(
        "video", help="Deterministic offscreen MP4 (H.264) or GIF video of a finished run (M11)"
    )
    video.add_argument("run_dir", type=Path, help="A run_single directory (newest bundles)")
    video.add_argument("--out", type=Path, required=True, help="Destination .mp4 or .gif")
    video.add_argument("--start", type=float, help="First frame time [s] (default: run start)")
    video.add_argument("--end", type=float, help="End time [s], exclusive (default: run end)")
    video.add_argument("--rate", type=float, default=1.0, help="Playback rate (0.1-16x)")
    video.add_argument("--fps", type=int, default=30, help="Frames per second")
    video.add_argument("--resolution", choices=("720p", "1080p", "4K"), default="720p")
    video.add_argument("--codec", choices=("mp4", "gif"), help="Default: from the --out suffix")
    video.add_argument("--layers", nargs="+", help="Layers to draw (default: as the canvas)")
    video.add_argument("--panels", nargs="*", choices=("error", "nees"), default=["error"])
    video.add_argument("--no-truth", action="store_true", help="Hide the truth path and avatar")
    video.add_argument("--no-legend", action="store_true")
    video.add_argument("--no-time", action="store_true", help="Hide the time/segment overlay")
    video.add_argument("--overwrite", action="store_true", help="Replace an existing video")
    magnetic = commands.add_parser("magnetic", help="Inspect IGRF and synthetic magnetic anomalies")
    magnetic_operations = magnetic.add_subparsers(dest="operation", required=True)
    magnetic_operations.add_parser("schema", help="Print magnetic project JSON schema")
    magnetic_reference = magnetic_operations.add_parser(
        "reference", help="Compute the anchor main field"
    )
    magnetic_reference.add_argument("path", nargs="?", type=Path)
    magnetic_point = magnetic_operations.add_parser(
        "point", help="Evaluate synthetic ENU microtesla"
    )
    magnetic_point.add_argument("path", nargs="?", type=Path)
    for coordinate in ("east", "north", "up"):
        magnetic_point.add_argument("--" + coordinate, type=float, required=True)
    magnetic_point.add_argument("--time", type=float, default=0.0)
    magnetic_compare = magnetic_operations.add_parser(
        "compare", help="Compare the synthetic grid with a checksum-verified UJI archive"
    )
    magnetic_compare.add_argument("archive", type=Path)
    magnetic_compare.add_argument("--project", type=Path)
    magnetic_compare.add_argument("--output-root", type=Path)
    magnetic_compare.add_argument("--run-id")
    world = commands.add_parser("world", help="Validate or render the world (no simulation)")
    world_operations = world.add_subparsers(dest="operation", required=True)
    world_operations.add_parser("schema", help="Print the complete world-project JSON Schema")
    route = commands.add_parser(
        "route", help="Plan and inspect route geometry or centerline timing"
    )
    route_operations = route.add_subparsers(dest="operation", required=True)
    route_operations.add_parser("schema", help="Print the explicit route-project JSON Schema")
    route_operations.add_parser("smooth-schema", help="Print the smoothing-project JSON Schema")
    route_operations.add_parser("motion-schema", help="Print the centerline-motion project schema")
    route_operations.add_parser("doors-schema", help="Print the door-aware motion project schema")
    route_operations.add_parser("posture-schema", help="Print the chair-supported posture schema")
    route_operations.add_parser("gait-schema", help="Print the idealized body-gait project schema")
    route_operations.add_parser("device-schema", help="Print the carrying-orientation schema")
    route_device = route_operations.add_parser(
        "device", help="Compose carrying modes and timed device orientation transitions"
    )
    route_device.add_argument("path", nargs="?", type=Path, help="Default: handheld texting tour")
    route_truth = route_operations.add_parser(
        "truth", help="Export synthetic trajectory and exact events"
    )
    route_truth.add_argument("path", nargs="?", type=Path, help="Default: seated handheld tour")
    route_truth.add_argument("--output-root", type=Path)
    route_truth.add_argument("--run-id")
    route_truth.add_argument("--max-samples", type=int, default=10_000_000)
    route_operations.add_parser("run-schema", help="Print the integrated pedestrian project schema")
    route_run = route_operations.add_parser(
        "run", help="Run the pedestrian with saved speed controls and truth export"
    )
    route_run.add_argument("path", nargs="?", type=Path)
    route_run.add_argument("--output-root", type=Path)
    route_run.add_argument("--run-id")
    route_run.add_argument("--max-samples", type=int, default=10_000_000)
    route_gait = route_operations.add_parser(
        "gait", help="Schedule idealized steps, vertical body motion and heading sway"
    )
    route_gait.add_argument("path", nargs="?", type=Path, help="Default: seated tour with gait")
    route_posture = route_operations.add_parser(
        "posture", help="Schedule seated starts, chair transfers and sitting/standing"
    )
    route_posture.add_argument(
        "path", nargs="?", type=Path, help="Default: seated workstation tour"
    )
    route_doors = route_operations.add_parser(
        "doors", help="Center door passages and schedule bounded slowdown"
    )
    route_doors.add_argument("path", nargs="?", type=Path, help="Default: shipped door-aware tour")
    route_motion = route_operations.add_parser(
        "motion", help="Schedule bounded centerline kinematics (no gait or complete truth log)"
    )
    route_motion.add_argument(
        "path", nargs="?", type=Path, help="Default: shipped motion assumptions"
    )
    route_smooth = route_operations.add_parser(
        "smooth", help="Certify bounded-curvature geometry, not motion"
    )
    route_smooth.add_argument(
        "path", nargs="?", type=Path, help="Default: shipped smoothing assumptions"
    )
    route_validate = route_operations.add_parser("validate", help="Validate and plan all POI legs")
    route_validate.add_argument(
        "path", nargs="?", type=Path, help="Default: derive shipped office tour"
    )
    for name in ("validate", "render"):
        operation = world_operations.add_parser(name)
        operation.add_argument("path", nargs="?", type=Path, help="Default: shipped world project")
        operation.add_argument("--geojson", type=Path, help="Use an edited thesisim GeoJSON scene")
        if name == "render":
            operation.add_argument("--output-root", type=Path)
            operation.add_argument("--run-id")
            operation.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        if args.command == "sensors":
            from thesisim.sensors.project import InertialProject, load_inertial_project
            from thesisim.sensors.generate import write_inertial

            if args.operation == "schema":
                print(json.dumps(InertialProject.model_json_schema(), indent=2, sort_keys=True))
            elif args.operation == "export":
                from pydantic import ValidationError

                from thesisim.core.errors import ConfigError
                from thesisim.io.export import ExportConfig, write_exports

                try:
                    export_config = ExportConfig(
                        formats=tuple(args.formats),
                        include_truth=args.truth,
                        **({"utc_epoch": args.utc_epoch} if args.utc_epoch else {}),
                    )
                except ValidationError as exc:
                    raise ConfigError(f"Invalid export settings: {exc}") from exc
                destination = write_exports(
                    args.bundle,
                    export_config,
                    output_root=args.output_root,
                    export_id=args.export_id,
                )
                print(f"SYNTHETIC sensor-bundle exports (E0): {destination}")
            else:
                sensor_project = load_inertial_project(args.path)
                if args.default_suite:
                    from thesisim.sensors.suite import default_sensor_suite

                    sensor_project = default_sensor_suite(sensor_project)
                if args.gnss and sensor_project.gnss is None:
                    from thesisim.gnss.receiver import default_gnss

                    sensor_project = InertialProject(
                        **(sensor_project.model_dump() | {"gnss": default_gnss()})
                    )
                if args.radio and sensor_project.radio is None:
                    from thesisim.sensors.radio import default_radio_sensors

                    sensor_project = InertialProject(
                        **(sensor_project.model_dump() | {"radio": default_radio_sensors()})
                    )
                if (args.steps or args.pdr) and sensor_project.steps is None:
                    from thesisim.sensors.steps import default_steps

                    sensor_project = InertialProject(
                        **(sensor_project.model_dump() | {"steps": default_steps()})
                    )
                if args.pdr and sensor_project.pdr is None:
                    from thesisim.sensors.pdr import default_pdr

                    sensor_project = InertialProject(
                        **(sensor_project.model_dump() | {"pdr": default_pdr()})
                    )
                selected = [k for k in ("barometer", "vio", "uwb", "context") if getattr(args, k)]
                if selected:
                    from thesisim.sensors.optional_config import (
                        OptionalSensorsConfig,
                        default_optional_sensors,
                    )

                    raw_optional = (
                        sensor_project.optional_sensors or default_optional_sensors()
                    ).model_dump()
                    for kind in selected:
                        raw_optional[kind]["clock"]["enabled"] = True
                    sensor_project = InertialProject(
                        **(
                            sensor_project.model_dump()
                            | {
                                "optional_sensors": OptionalSensorsConfig(**raw_optional),
                            }
                        )
                    )
                generated = sensor_project
                destination = _logged_stage(
                    "sensors",
                    args.output_root,
                    generated,
                    lambda: write_inertial(
                        generated,
                        output_root=args.output_root,
                        run_id=args.run_id,
                        max_attempts=args.max_attempts,
                    ),
                )
                print(f"SYNTHETIC partial S3 vector sensors (E0): {destination}")
            return 0
        if args.command == "radiomap":
            from thesisim.radiomap.generate import write_radiomap
            from thesisim.radiomap.project import (
                RadioMapProject,
                as_walk_project,
                load_radiomap_project,
            )

            if args.operation == "schema":
                print(json.dumps(RadioMapProject.model_json_schema(), indent=2, sort_keys=True))
            else:
                survey_project = load_radiomap_project(args.path)
                if args.walk:
                    survey_project = as_walk_project(survey_project)
                survey = survey_project
                destination = _logged_stage(
                    "radiomap",
                    args.output_root,
                    survey,
                    lambda: write_radiomap(
                        survey,
                        output_root=args.output_root,
                        run_id=args.run_id,
                        max_rows=args.max_rows,
                    ),
                )
                print(f"SYNTHETIC radio map (E0): {destination}")
            return 0
        if args.command == "gui":
            from thesisim.gui.app import main as gui_main

            return gui_main(args.data_root, args.run)
        if args.command == "video":
            return _video_command(args)
        if args.command == "models":
            return _models_command(args)
        if args.command == "estimate":
            return _estimate_command(args)
        if args.command == "evaluate":
            return _evaluate_command(args)
        if args.command == "batch":
            return _batch_command(args)
        if args.command == "figures":
            return _figures_command(args)
        if args.command == "rf":
            return _rf_command(args)
        if args.command == "magnetic":
            return _magnetic_command(args)
        if args.command == "world":
            return _world_command(args, argv)
        if args.command == "route":
            return _route_command(args)
        if args.operation == "schema":
            print(json.dumps(ProjectConfig.model_json_schema(), indent=2, sort_keys=True))
        else:
            project = load_project(args.path)
            print(f"Valid M0 envelope: {project.project_name} ({project.computation_hash()})")
        return 0
    except ThesisimError as exc:
        print(f"thesisim: {exc}", file=sys.stderr)
        return 2


def _magnetic_command(args: argparse.Namespace) -> int:
    import numpy as np
    from shapely import Point

    from thesisim.core.rng import RandomStreams
    from thesisim.magnetic.field import MagneticField, reference_field
    from thesisim.magnetic.project import MagneticProject, load_magnetic_project
    from thesisim.world.composition import compose_world

    if args.operation == "schema":
        print(json.dumps(MagneticProject.model_json_schema(), indent=2, sort_keys=True))
        return 0
    if args.operation == "compare":
        from thesisim.magnetic.comparison import compare_magnetic_archive

        path = compare_magnetic_archive(
            load_magnetic_project(args.project),
            args.archive,
            output_root=args.output_root,
            run_id=args.run_id,
        )
        print(f"Descriptive E0 magnetic comparison: {path}")
        return 0
    project = load_magnetic_project(args.path)
    reference = reference_field(
        project.world.geodesy.anchor.position(), project.magnetic.simulation_date
    )
    output: dict[str, object] = {
        "synthetic": True,
        "evidence_label": "E0",
        "reference": reference.model_dump(mode="json"),
    }
    if args.operation == "point":
        world = compose_world(project.world)
        field = MagneticField(world, project.magnetic, RandomStreams(project.run_seed))
        weight = float(
            any(b.footprint.shape().covers(Point(args.east, args.north)) for b in world.buildings)
        )
        output["enu_ut"] = field.at(
            np.array([[args.east, args.north, args.up]]), args.time, np.array([weight])
        )[0].tolist()
        output["source_count"] = len(field.sources)
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
    return 0


def _rf_command(args: argparse.Namespace) -> int:
    import numpy as np

    from thesisim.rf.placement import place_transmitters
    from thesisim.rf.project import RFProject, load_rf_project
    from thesisim.rf.propagation import make_propagation
    from thesisim.world.composition import compose_world

    if args.operation == "schema":
        print(json.dumps(RFProject.model_json_schema(), indent=2, sort_keys=True))
        return 0
    project = load_rf_project(args.path)
    world = compose_world(project.world)
    model = make_propagation(project.propagation)
    radios = place_transmitters(world, project.radios, model)
    output: dict[str, object] = {
        "synthetic": True,
        "evidence_label": "E0",
        "transmitter_count": len(radios),
        "propagation": model.describe(),
        "transmitters": [r.model_dump(mode="json") for r in radios],
    }
    if args.operation == "point":
        points = np.array([[args.east, args.north, args.up]])
        output["mean_rss_dbm"] = {
            radio.id: float(model.mean_rss_dbm(radio, points, world, radio.band)[0])
            for radio in radios
        }
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
    return 0


def _world_command(args: argparse.Namespace, argv: Sequence[str] | None) -> int:
    from thesisim.core.errors import ConfigError
    from thesisim.io.geojson import import_geojson
    from thesisim.io.preview import write_world_preview
    from thesisim.world.composition import WorldProject, compose_world, validate_world
    from thesisim.world.project import load_world_project

    if args.operation == "schema":
        print(json.dumps(WorldProject.model_json_schema(), indent=2, sort_keys=True))
        return 0
    try:
        project = load_world_project(args.path)
        if args.geojson:
            if args.path:
                raise ConfigError("Choose a project YAML or --geojson, not both")
            scene = import_geojson(json.loads(args.geojson.read_text(encoding="utf-8")))
            project = WorldProject(world=scene.config)
        else:
            scene = compose_world(project.world)
        report = validate_world(scene)
        report.require_valid()
        if args.operation == "validate":
            print(
                f"Valid synthetic world: {len(scene.buildings)} buildings; {report.free_area_m2:.2f} m² free space"
            )
        else:
            path = write_world_preview(
                project,
                scene,
                output_root=args.output_root,
                run_id=args.run_id,
                dpi=args.dpi,
                command="thesisim " + " ".join(argv if argv is not None else sys.argv[1:]),
            )
            print(f"SYNTHETIC configuration preview (E0): {path}")
        return 0
    except (OSError, ValueError) as exc:
        raise ConfigError(f"World input/output failed: {exc}") from exc


def _route_command(args: argparse.Namespace) -> int:
    from thesisim.pedestrian.route import RouteProject, load_route_project, plan_route
    from thesisim.world.composition import compose_world

    if args.operation in ("run", "run-schema"):
        from thesisim.io.trajectory import write_trajectory
        from thesisim.pedestrian.project import PedestrianProject, load_pedestrian_project

        if args.operation == "run-schema":
            print(json.dumps(PedestrianProject.model_json_schema(), indent=2, sort_keys=True))
        else:
            destination = write_trajectory(
                load_pedestrian_project(args.path),
                output_root=args.output_root,
                run_id=args.run_id,
                max_samples=args.max_samples,
                command="thesisim route run (resolved config stored in bundle)",
            )
            print(f"SYNTHETIC pedestrian run (E0): {destination}")
        return 0
    if args.operation == "truth":
        from thesisim.io.trajectory import write_trajectory
        from thesisim.pedestrian.device import load_device_project

        destination = write_trajectory(
            load_device_project(args.path),
            output_root=args.output_root,
            run_id=args.run_id,
            max_samples=args.max_samples,
            command="thesisim route truth (resolved config stored in bundle)",
        )
        print(f"SYNTHETIC trajectory truth (E0): {destination}")
        return 0
    if args.operation in ("device", "device-schema"):
        from thesisim.pedestrian.device import (
            DeviceProject,
            load_device_project,
            plan_device_motion,
        )

        if args.operation == "device-schema":
            print(json.dumps(DeviceProject.model_json_schema(), indent=2, sort_keys=True))
        else:
            device_project = load_device_project(args.path)
            device = plan_device_motion(compose_world(device_project.world), device_project)
            print(
                f"SYNTHETIC device orientation (E0; no phone translation/sensors/full truth log): "
                f"{device.duration_s:.3f} s; initial mode {device.config.initial_mode}; "
                f"{len(device.config.events)} timed mode changes; "
                f"{device.gait.posture.motion.config.sample_rate.value:g} Hz sampling"
            )
        return 0
    if args.operation in ("gait", "gait-schema"):
        from thesisim.pedestrian.gait import GaitProject, load_gait_project, plan_gait_motion

        if args.operation == "gait-schema":
            print(json.dumps(GaitProject.model_json_schema(), indent=2, sort_keys=True))
        else:
            gait_project = load_gait_project(args.path)
            gait = plan_gait_motion(compose_world(gait_project.world), gait_project)
            print(
                f"SYNTHETIC idealized body gait (E0; no phone/sensors/full truth log): "
                f"{gait.posture.motion.path.length_m:.2f} m walking route; "
                f"{gait.duration_s:.3f} s; {len(gait.steps)} planned steps; "
                f"{gait.posture.motion.config.sample_rate.value:g} Hz sampling"
            )
        return 0
    if args.operation in ("posture", "posture-schema"):
        from thesisim.pedestrian.posture import (
            PostureProject,
            load_posture_project,
            plan_posture_motion,
        )

        if args.operation == "posture-schema":
            print(json.dumps(PostureProject.model_json_schema(), indent=2, sort_keys=True))
        else:
            posture_project = load_posture_project(args.path)
            posture = plan_posture_motion(compose_world(posture_project.world), posture_project)
            print(
                f"SYNTHETIC chair-supported motion (E0; no gait/device/full truth log): "
                f"{posture.motion.path.length_m:.2f} m walking route; "
                f"{posture.duration_s:.3f} s; {len(posture.config.visits)} seat visits; "
                f"{posture.motion.config.sample_rate.value:g} Hz sampling"
            )
        return 0
    if args.operation in ("doors", "doors-schema"):
        from thesisim.pedestrian.doors import DoorMotionProject, load_door_project, plan_door_motion

        if args.operation == "doors-schema":
            print(json.dumps(DoorMotionProject.model_json_schema(), indent=2, sort_keys=True))
        else:
            door_project = load_door_project(args.path)
            route, motion = plan_door_motion(compose_world(door_project.world), door_project)
            print(
                f"SYNTHETIC door-aware centerline motion (E0; no gait/full truth log): "
                f"{route.path.length_m:.2f} m; {motion.duration_s:.3f} s; "
                f"{sum(len(c) for c in route.contacts_by_leg)} geometric door contacts; "
                f"door speed ceiling {door_project.doors.speed_limit.value:g} m/s"
            )
        return 0
    if args.operation in ("motion", "motion-schema"):
        from thesisim.pedestrian.motion import MotionProject, load_motion_project, schedule_motion
        from thesisim.pedestrian.smoothing import plan_smooth_route

        if args.operation == "motion-schema":
            print(json.dumps(MotionProject.model_json_schema(), indent=2, sort_keys=True))
        else:
            motion_project = load_motion_project(args.path)
            world = compose_world(motion_project.world)
            path = plan_smooth_route(world, motion_project.route, motion_project.smoothing)
            motion = schedule_motion(path, world.free_space(), motion_project.motion)
            print(
                f"SYNTHETIC centerline motion (E0; no gait/full truth log): "
                f"{path.length_m:.2f} m; {motion.duration_s:.3f} s; "
                f"{motion.phase_count} phases; {motion.config.sample_rate.value:g} Hz sampling"
            )
        return 0
    if args.operation in ("smooth", "smooth-schema"):
        from thesisim.pedestrian.smoothing import (
            SmoothRouteProject,
            load_smooth_project,
            plan_smooth_route,
        )

        if args.operation == "smooth-schema":
            print(json.dumps(SmoothRouteProject.model_json_schema(), indent=2, sort_keys=True))
        else:
            smooth_project = load_smooth_project(args.path)
            smooth = plan_smooth_route(
                compose_world(smooth_project.world), smooth_project.route, smooth_project.smoothing
            )
            print(
                f"SYNTHETIC smooth geometry (E0; not motion/truth): {len(smooth.legs)} legs; "
                f"{smooth.length_m:.2f} m; {len(smooth.stationary_turns())} POI turns need temporal scheduling"
            )
        return 0
    if args.operation == "schema":
        print(json.dumps(RouteProject.model_json_schema(), indent=2, sort_keys=True))
        return 0
    project = load_route_project(args.path)
    planned = plan_route(compose_world(project.world), project.route)
    print(
        f"SYNTHETIC route polyline (E0; not motion/truth): {len(planned.legs)} legs; "
        f"{planned.length_m:.2f} m; configured dwell {planned.dwell_s:.2f} s; "
        f"{planned.triangle_count} triangles"
    )
    return 0


def _models_command(args: argparse.Namespace) -> int:
    from thesisim.models.card import ModelCard, load_model_card
    from thesisim.models.runner import ModelRunProject, load_model_run, run_models

    if args.operation == "schema":
        print(json.dumps(ModelRunProject.model_json_schema(), indent=2, sort_keys=True))
    elif args.operation == "card-schema":
        print(json.dumps(ModelCard.model_json_schema(), indent=2, sort_keys=True))
    elif args.operation == "card":
        card, digest = load_model_card(args.package)
        print(f"Model card {card.name} {card.version} ({card.framework}); sha256 {digest}")
    else:
        project = load_model_run(args.path)
        destination = _logged_stage(
            "models",
            args.output_root,
            project,
            lambda: run_models(
                project,
                args.sensor_bundle,
                base_dir=args.path.resolve().parent,
                output_root=args.output_root,
                run_id=args.run_id,
                command="thesisim models run (resolved config stored in bundle)",
            ),
        )
        print(f"SYNTHETIC S4 model outputs (E0): {destination}")
    return 0


def _estimate_command(args: argparse.Namespace) -> int:
    from thesisim.core.config import save_project
    from thesisim.estimation.runner import (
        EstimationProject,
        default_estimation_project,
        load_estimation_project,
        run_estimation,
    )

    if args.operation == "schema":
        print(json.dumps(EstimationProject.model_json_schema(), indent=2, sort_keys=True))
    elif args.operation == "default-project":
        save_project(default_estimation_project(), args.path)
        print(f"Default estimation project written: {args.path}")
    else:
        project = (
            load_estimation_project(args.project)
            if args.project is not None
            else default_estimation_project()
        )
        destination = _logged_stage(
            "estimation",
            args.output_root,
            project,
            lambda: run_estimation(
                project,
                args.sensor_bundle,
                args.models,
                output_root=args.output_root,
                run_id=args.run_id,
                command="thesisim estimate run (resolved config stored in bundle)",
            ),
        )
        print(f"SYNTHETIC S4 estimator outputs (E0): {destination}")
    return 0


def _evaluate_command(args: argparse.Namespace) -> int:
    from thesisim.core.config import save_project
    from thesisim.evaluation.runner import (
        EvaluationProject,
        load_evaluation_project,
        run_evaluation,
    )

    if args.operation == "schema":
        print(json.dumps(EvaluationProject.model_json_schema(), indent=2, sort_keys=True))
    elif args.operation == "default-project":
        save_project(EvaluationProject(), args.path)
        print(f"Default evaluation project written: {args.path}")
    else:
        project = (
            load_evaluation_project(args.project)
            if args.project is not None
            else EvaluationProject()
        )
        destination = _logged_stage(
            "evaluation",
            args.output_root,
            project,
            lambda: run_evaluation(
                project,
                args.estimation_bundle,
                args.sensors,
                args.models,
                output_root=args.output_root,
                run_id=args.run_id,
                command="thesisim evaluate run (resolved config stored in bundle)",
            ),
        )
        print(f"SYNTHETIC S5 evaluation report (E0): {destination / 'report.md'}")
    return 0


def _batch_command(args: argparse.Namespace) -> int:
    from thesisim.batch.sweep import (
        SweepDefinition,
        describe_aliases,
        load_sweep,
        prepare,
        levels_json,
    )

    if args.operation == "schema":
        print(json.dumps(SweepDefinition.model_json_schema(), indent=2, sort_keys=True))
        return 0
    if args.operation == "aliases":
        for name, text in describe_aliases().items():
            print(f"{name}: {text}")
        return 0
    if args.operation == "plan":
        plan = prepare(load_sweep(args.sweep), args.n_runs)
        print(
            f"Valid sweep {plan.sweep.name} ({plan.sweep_hash[:12]}): {plan.sweep.design.kind}, "
            f"{len(plan.points)} design point(s) x {plan.n_runs} replicate(s) = "
            f"{len(plan.runs)} runs; batch master seed {plan.master_seed}"
        )
        for i, point in enumerate(plan.points):
            print(f"  dp{i:03d}: {json.dumps(levels_json(point), sort_keys=True)}")
        return 0
    from thesisim.batch.aggregate import aggregate_batch
    from thesisim.batch.executor import BatchProgress, batch_status, run_batch

    if args.operation == "status":
        status = batch_status(args.directory)
        counts = ", ".join(f"{k} {v}" for k, v in status.counts.items())
        print(
            f"SYNTHETIC batch (E0) {status.sweep_name} ({status.sweep_hash[:12]}): "
            f"{status.total} runs ({status.n_design_points} design point(s) x "
            f"{status.n_runs_per_point}); {counts}"
        )
        for entry in status.runs:
            if entry["status"] == "failed":
                print(f"  failed {entry['run_id']}: {entry.get('error')}")
        return 0
    if args.operation == "aggregate":
        path = aggregate_batch(
            args.directory,
            level=args.level,
            n_resamples=args.n_resamples,
            seed=args.seed,
            paired_scope_kinds=tuple(args.paired_scopes),
        )
        print(f"SYNTHETIC batch aggregate (E0): {path / 'report.md'}")
        return 0
    sweep = load_sweep(args.sweep)
    if args.output is not None:
        output = args.output
    else:
        from thesisim.io.preview import repository_root

        output = repository_root() / "data" / "thesisim" / "batch" / sweep.name

    def show(p: BatchProgress) -> None:
        eta = "" if p.eta_s is None else f"; ETA {p.eta_s:.0f} s"
        last = "" if p.last_run_id is None else f"; {p.last_run_id} {p.last_status}"
        print(
            f"[batch] {p.done}/{p.total} done, {p.failed} failed, {p.running} running, "
            f"{p.pending} pending{last}{eta}",
            flush=True,
        )

    try:
        result = run_batch(
            sweep,
            output,
            n_runs=args.n_runs,
            workers=args.workers,
            force=args.force,
            progress=show,
        )
    except KeyboardInterrupt:
        print(
            "thesisim: batch interrupted; run the same command again to resume",
            file=sys.stderr,
        )
        return 130
    print(
        f"SYNTHETIC batch (E0): {result.output_dir}: {result.done}/{result.total} done, "
        f"{result.failed} failed, {result.pending} pending, {result.skipped} skipped, "
        f"{result.executed} executed in {result.wall_s:.1f} s"
    )
    if result.done and not args.no_aggregate:
        path = aggregate_batch(result.output_dir, n_resamples=args.n_resamples)
        print(f"SYNTHETIC batch aggregate (E0): {path / 'report.md'}")
    return 0 if result.failed == 0 else 1


def _figure_estimators(directory: Path, text: str | None) -> tuple[str, ...] | None:
    """Parse ``--estimators`` and check every name against the sources (``None``: all)."""
    from thesisim.core.errors import ConfigError
    from thesisim.figures.sources import load_sources

    if text is None:
        return None
    names = tuple(dict.fromkeys(n.strip() for n in text.split(",") if n.strip()))
    if not names:
        raise ConfigError("--estimators needs at least one estimator name")
    known = {e.name for e in load_sources(directory).estimators}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ConfigError(f"Unknown estimator(s) {unknown}; known: " + ", ".join(sorted(known)))
    return names


def _figures_command(args: argparse.Namespace) -> int:
    from thesisim.core.errors import ConfigError
    from thesisim.figures.registry import FigureOptions, describe_figures, generate_figures

    if args.list:
        for row in describe_figures(args.directory):
            status = f"  [{row['status']}]" if "status" in row else ""
            requires = f" requires {','.join(row['requires'])}" if row["requires"] else ""
            print(
                f"{row['number']:>2}  {row['id']:<24} {row['applies_to']:<5}{requires}  "
                f"{row['title']}{status}"
            )
        return 0
    if args.directory is None:
        raise ConfigError("thesisim figures needs a run or batch directory (or --list)")
    only = [s for s in args.only.split(",") if s.strip()] if args.only else None
    estimators = _figure_estimators(args.directory, args.estimators)
    report = generate_figures(
        args.directory,
        preset=args.preset,
        out_dir=args.out,
        only=only,
        include_oracle=args.include_oracle,
        force=args.force,
        options=FigureOptions(
            include_oracle=args.include_oracle,
            estimators=estimators,
            ci_level=args.level,
            n_resamples=args.n_resamples,
        ),
    )
    for item in report.generated:
        print(f"SYNTHETIC figure (E0): {item.files.png.with_suffix('')}.{{pdf,svg,png,json,txt}}")
    for skip in report.skipped:
        print(f"{skip.status}: figure {skip.number} ({skip.spec_id}): {skip.reason}")
    print(
        f"SYNTHETIC figure set (E0): {len(report.generated)} written, "
        f"{len(report.skipped)} skipped; index {report.index_path}"
    )
    return 0 if not report.failed else 1


def _video_command(args: argparse.Namespace) -> int:
    from pydantic import ValidationError

    from thesisim.batch.single_run import latest_run
    from thesisim.core.errors import ConfigError
    from thesisim.render.scene import load_scene
    from thesisim.render.video import VideoSpec, export_video

    codec = args.codec or args.out.suffix.lower().lstrip(".")
    try:
        spec = VideoSpec(
            start_s=args.start,
            end_s=args.end,
            rate=args.rate,
            fps=args.fps,
            resolution=args.resolution,
            layers=tuple(args.layers) if args.layers else None,
            truth=not args.no_truth,
            panels=tuple(args.panels),
            legend=not args.no_legend,
            time_overlay=not args.no_time,
            codec=codec,
        )
    except ValidationError as exc:
        raise ConfigError(f"Invalid video settings: {exc}") from exc
    bundles = latest_run(args.run_dir)
    scene = load_scene(
        bundles.sensors, bundles.estimation, bundles.evaluation, bundles.models, signals=False
    )

    def show(done: int, total: int) -> None:
        if done == total or done % 50 == 0:
            print(f"frame {done}/{total}", file=sys.stderr)

    result = export_video(scene, spec, args.out, overwrite=args.overwrite, progress=show)
    print(
        f"SYNTHETIC video (E0): {result.path} ({result.frames} frames, "
        f"{result.size_bytes} bytes); sidecar {result.sidecar}"
    )
    return 0


def _stage_log_root(output_root: Path | None, project: ProjectConfig) -> Path | None:
    """Root whose ``run_log.jsonl`` a stage command appends to (REQ-ARC-006).

    The same root the stage's bundle is published under (``--output-root``, else
    ``data/thesisim/<project_name>``), or ``None`` when the bundle writer would refuse it
    (a protected repository area, or no repository): then no log file is created there and
    the stage reports its own error.
    """
    from thesisim.io.preview import repository_root

    try:
        repo = repository_root()
    except ThesisimError:
        return None
    root = (output_root or repo / "data/thesisim" / project.project_name).resolve()
    if (
        root.is_relative_to(repo) and not root.is_relative_to(repo / "data/thesisim")
    ) or repo.is_relative_to(root):
        return None
    return root


def _logged_stage(
    stage: str, output_root: Path | None, project: ProjectConfig, call: Callable[[], Path]
) -> Path:
    """Run one stage command inside the run log of its output root; return the bundle.

    The log (``thesisim.io.runlog``) sits next to the published bundles, never inside one,
    so no bundle byte changes; it records the stage's start, end or error, the published
    bundle's key fields (effective seeds and config hash from its manifest) and its
    warnings, exactly as ``run_single`` does for each stage. Each call is one log session.
    The records are staged in a temporary file and appended by :func:`_keep_stage_log`.
    """
    root = _stage_log_root(output_root, project)
    if root is None:
        return call()
    import tempfile

    from thesisim.batch.single_run import _log_bundle
    from thesisim.io.runlog import RUN_LOG, open_run_log

    target = root / RUN_LOG
    before = set(root.iterdir()) if root.is_dir() else set()
    with tempfile.TemporaryDirectory(prefix="thesisim-runlog-") as scratch:
        staged = Path(scratch) / RUN_LOG
        try:
            with open_run_log(staged) as log:
                with log.stage_scope(
                    stage,
                    entry="stage command",
                    output_root=root,
                    project_name=project.project_name,
                ):
                    destination = call()
                _log_bundle(log, stage, destination)
        finally:
            _keep_stage_log(staged, target, before)
    return destination


def _keep_stage_log(staged: Path, target: Path, before: set[Path]) -> None:
    """Append the staged records to ``target`` when the stage wrote into its root.

    A stage refused before writing anything leaves its output root untouched (no log file
    is created there); once the root has a run log, every later call is appended to it,
    refusals included. Appending is best effort: it never masks the stage's own outcome.
    """
    root = target.parent
    after = set(root.iterdir()) if root.is_dir() else set()
    if not staged.is_file() or not (target.is_file() or after - before - {target}):
        return
    try:
        with target.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(staged.read_text(encoding="utf-8"))
    except OSError:
        return
