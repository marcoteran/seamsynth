"""Deterministic, bounded-memory Parquet truth and non-overwriting E0 run bundles."""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
import platform
import re
import tempfile
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import yaml

from thesisim import __version__
from thesisim.core.config import save_project
from thesisim.core.errors import ConfigError, OutputExistsError
from thesisim.io.preview import CROSSING_LIMIT, SYNTHETIC, _git, _json, repository_root
from thesisim.io.publish import publish_directory
from thesisim.pedestrian.device import DeviceProject
from thesisim.pedestrian.controls import ControlledPlan
from thesisim.pedestrian.trajectory import plan_trajectory
from thesisim.truth.trajectory import TrajectorySample
from thesisim.world.composition import compose_world

_ROW_GROUP = 4096


def _yaml(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(value, handle, sort_keys=True, allow_unicode=True)


def _schema(fields: list[tuple[str, Any]], product: str) -> Any:
    return pa.schema(
        fields,
        metadata={
            b"thesisim.schema_version": b"1",
            b"thesisim.synthetic": b"true",
            b"thesisim.evidence_label": b"E0",
            b"thesisim.product": product.encode(),
            b"thesisim.units": b"ENU meters; seconds; radians; SI derivatives",
        },
    )


def truth_schema() -> Any:
    """Return the explicit Arrow schema; body coordinates never imply phone position."""
    vector = pa.list_(pa.float64(), 3)
    matrix = pa.list_(pa.float64(), 9)
    return _schema(
        [
            ("sample_index", pa.int64()),
            ("time_s", pa.float64()),
            ("body_position_enu_m", vector),
            ("body_velocity_enu_mps", vector),
            ("body_acceleration_enu_mps2", vector),
            ("horizontal_speed_mps", pa.float64()),
            ("route_distance_m", pa.float64()),
            ("body_heading_rad", pa.float64()),
            ("centerline_heading_rad", pa.float64()),
            ("body_yaw_rate_radps", pa.float64()),
            ("device_attitude_enu_rpy_rad", vector),
            ("rotation_device_to_enu", matrix),
            ("rotation_device_to_body", matrix),
            ("angular_velocity_device_radps", vector),
            ("carrying_mode", pa.string()),
            ("transition_from", pa.string()),
            ("transition_fraction", pa.float64()),
            ("posture", pa.string()),
            ("motion_phase", pa.string()),
            ("dwell", pa.bool_()),
            ("waypoint_id", pa.string()),
            ("support_building_id", pa.string()),
            ("support_chair_id", pa.string()),
            ("building_id", pa.string()),
            ("room_id", pa.string()),
            ("zone_ids", pa.list_(pa.string())),
            ("segment_label", pa.string()),
            ("activity_label", pa.string()),
            ("step_phase", pa.float64()),
            ("step_length_m", pa.float64()),
            ("cadence_hz", pa.float64()),
            ("leg_index", pa.int64()),
        ],
        "body and carrying-orientation truth",
    )


def _row(index: int, sample: TrajectorySample) -> dict[str, Any]:
    device, body = sample.device, sample.device.body
    return {
        "sample_index": index,
        "time_s": body.time_s,
        "body_position_enu_m": body.position_enu_m,
        "body_velocity_enu_mps": body.velocity_enu_mps,
        "body_acceleration_enu_mps2": body.acceleration_enu_mps2,
        "horizontal_speed_mps": sample.horizontal_speed_mps,
        "route_distance_m": body.route_distance_m,
        "body_heading_rad": body.heading_rad,
        "centerline_heading_rad": body.centerline_heading_rad,
        "body_yaw_rate_radps": body.yaw_rate_radps,
        "device_attitude_enu_rpy_rad": device.attitude_enu_rpy_rad,
        "rotation_device_to_enu": [v for row in device.rotation_device_to_enu for v in row],
        "rotation_device_to_body": [v for row in device.rotation_device_to_body for v in row],
        "angular_velocity_device_radps": device.angular_velocity_device_radps,
        "carrying_mode": device.carrying_mode,
        "transition_from": device.transition_from,
        "transition_fraction": device.transition_fraction,
        "posture": body.posture,
        "motion_phase": body.motion_phase,
        "dwell": body.dwell,
        "waypoint_id": body.waypoint_id,
        "support_building_id": body.support_building_id,
        "support_chair_id": body.support_chair_id,
        "building_id": sample.building_id,
        "room_id": sample.room_id,
        "zone_ids": sample.zone_ids,
        "segment_label": sample.segment_label,
        "activity_label": sample.activity_label,
        "step_phase": body.step_phase,
        "step_length_m": body.step_length_m,
        "cadence_hz": body.cadence_hz,
        "leg_index": body.leg_index,
    }


def _write_table(path: Path, schema: Any, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    buffer = []
    with (
        path.open("xb") as stream,
        pq.ParquetWriter(
            stream,
            schema,
            version="2.6",
            compression="NONE",
            use_dictionary=False,
            write_statistics=True,
            data_page_version="1.0",
            store_schema=True,
        ) as writer,
    ):
        for row in rows:
            buffer.append(row)
            if len(buffer) == _ROW_GROUP:
                writer.write_table(
                    pa.Table.from_pylist(buffer, schema=schema), row_group_size=_ROW_GROUP
                )
                count += len(buffer)
                buffer.clear()
        if buffer:
            writer.write_table(
                pa.Table.from_pylist(buffer, schema=schema), row_group_size=_ROW_GROUP
            )
            count += len(buffer)
    return count


def write_trajectory(
    project: DeviceProject,
    *,
    output_root: Path | None = None,
    run_id: str | None = None,
    command: str = "Python API: write_trajectory",
    max_samples: int = 10_000_000,
) -> Path:
    """Plan and export E0 truth, exact events, config and complete run provenance.

    Reject existing paths and protected repository areas before planning. Streams
    fixed 4096-row groups; max_samples is a resource guard. Failed partial bundles
    remain .incomplete-*; only successful bundles are renamed to their final ID.
    Byte determinism is local to the pinned Arrow/numerical stack; creation times
    and run IDs occur only in provenance, never in numerical Parquet content.
    """
    if type(max_samples) is not int or max_samples <= 0:
        raise ConfigError("max_samples must be a positive integer")
    repo = repository_root()
    root = (output_root or repo / "data/thesisim" / project.project_name).resolve()
    allowed = repo / "data/thesisim"
    if (root.is_relative_to(repo) and not root.is_relative_to(allowed)) or repo.is_relative_to(
        root
    ):
        raise ConfigError("Repository outputs are restricted to data/thesisim")
    config_hash = project.computation_hash()
    identifier = (
        run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_") + config_hash[:10]
    )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", identifier):
        raise ConfigError("run_id must contain 1–96 letters, digits, underscores or hyphens")
    destination = root / identifier
    if destination.exists():
        raise OutputExistsError(f"{destination} exists; choose another run ID")
    world = compose_world(project.world)
    plan = plan_trajectory(world, project)
    ticks = plan.duration_s * project.motion.sample_rate.value
    if not math.isfinite(ticks) or ticks >= max_samples:
        raise ConfigError("Truth output exceeds max_samples; reduce duration or sampling rate")
    commit = _git(repo, "rev-parse", "HEAD")
    dirty = bool(_git(repo, "status", "--porcelain"))
    source_paths = sorted((repo / "04_codebase/src/thesisim").rglob("*.py"))
    source_paths += sorted((repo / "04_codebase/src/thesisim/presets").glob("*.yaml"))
    source_paths += [repo / "pyproject.toml"]
    sources = {
        p.relative_to(repo).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source_paths
    }
    root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".incomplete-{identifier}-", dir=root))
    try:
        save_project(project, temporary / "project.thesisim.yaml")
        _json(temporary / "scene.json", world.model_dump(mode="json"))
        _json(temporary / "source_hashes.json", sources)
        _json(
            temporary / "environment.json",
            {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "packages": sorted(
                    f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()
                ),
            },
        )
        sample_count = _write_table(
            temporary / "truth.parquet",
            truth_schema(),
            (_row(i, state) for i, state in enumerate(plan.samples())),
        )
        steps = _write_table(
            temporary / "steps.parquet",
            _schema(
                [
                    ("index", pa.int64()),
                    ("leg_index", pa.int64()),
                    ("time_s", pa.float64()),
                    ("route_distance_m", pa.float64()),
                    ("step_length_m", pa.float64()),
                    ("position_enu_m", pa.list_(pa.float64(), 2)),
                ],
                "planned step completions",
            ),
            (e.model_dump() for e in plan.device.gait.steps),
        )
        crossings = _write_table(
            temporary / "crossings.parquet",
            _schema(
                [
                    ("index", pa.int64()),
                    ("time_s", pa.float64()),
                    ("departure_time_s", pa.float64()),
                    ("building_id", pa.string()),
                    ("door_id", pa.string()),
                    ("direction", pa.int8()),
                    ("route_distance_m", pa.float64()),
                    ("position_enu_m", pa.list_(pa.float64(), 2)),
                ],
                "two-sided door crossings",
            ),
            (e.model_dump() for e in plan.crossings),
        )
        mode_changes = _write_table(
            temporary / "carrying_events.parquet",
            _schema(
                [
                    ("time_s", pa.float64()),
                    ("duration_s", pa.float64()),
                    ("source_mode", pa.string()),
                    ("target_mode", pa.string()),
                ],
                "carrying mode transitions",
            ),
            (
                {
                    "time_s": e.time.value,
                    "duration_s": e.duration.value,
                    "source_mode": project.device.initial_mode
                    if i == 0
                    else project.device.events[i - 1].mode,
                    "target_mode": e.mode,
                }
                for i, e in enumerate(project.device.events)
            ),
        )
        _json(
            temporary / "summary.json",
            {
                "duration_s": plan.duration_s,
                "sample_count": sample_count,
                "step_count": steps,
                "crossing_count": crossings,
                "carrying_event_count": mode_changes,
                "synthetic": True,
                "evidence_label": "E0",
                "position_reference": "body",
            },
        )
        controlled = plan.device.gait
        control_rows = (
            (
                {
                    "time_s": e.time_s,
                    "requested_speed_mps": e.requested_speed_mps,
                    "effective_speed_mps": e.effective_speed_mps,
                    "origin": e.origin,
                }
                for e in controlled.controls
            )
            if isinstance(controlled, ControlledPlan)
            else iter(())
        )
        _write_table(
            temporary / "controls.parquet",
            _schema(
                [
                    ("time_s", pa.float64()),
                    ("requested_speed_mps", pa.float64()),
                    ("effective_speed_mps", pa.float64()),
                    ("origin", pa.string()),
                ],
                "saved and generated speed commands",
            ),
            control_rows,
        )
        _yaml(
            temporary / "data_card.yaml",
            {
                "dataset_id": identifier,
                "generator_version": __version__,
                "product": "synthetic body and carrying-orientation truth; no sensor observations",
                "statements": [SYNTHETIC, CROSSING_LIMIT],
                "config_hash": config_hash,
                "parameter_provenance": "Embedded in project config; unverified defaults are assumptions",
                "limitations": "Body-reference trajectory; phone lever-arm translation and sensor synthesis pending",
                "numerical_determinism": "Fixed schemas/order/4096-row groups on the pinned local stack",
            },
        )
        hashes = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(temporary.iterdir())
        }
        _json(
            temporary / "run_manifest.json",
            {
                "experiment_id": "",
                "research_question": "",
                "dataset": {
                    "name": "thesisim synthetic trajectory",
                    "version": __version__,
                    "sha256": hashes["truth.parquet"],
                    "path": "truth.parquet",
                },
                "seed": project.run_seed,
                "config_path": "project.thesisim.yaml",
                "command": command,
                "env_lockfile": "environment.json",
                "git_commit": commit,
                "metrics_path": "summary.json",
                "figures": [],
                "evidence_label": "E0",
                "evidence_target": "E0",
                "verified": False,
                "limitations": f"{SYNTHETIC}; {CROSSING_LIMIT}; engineering truth, not positioning metrics",
                "synthetic": True,
                "registered_experiment": False,
                "dirty_worktree": dirty,
                "config_hash": config_hash,
                "source_hashes_path": "source_hashes.json",
                "artifact_sha256": hashes,
            },
        )
        if destination.exists():
            raise OutputExistsError(f"{destination} appeared during export; refusing replacement")
        publish_directory(temporary, destination)
    except Exception as exc:
        raise ConfigError(
            f"Truth export failed; incomplete files preserved at {temporary}: {exc}"
        ) from exc
    return destination
