"""One headless end-to-end run (S3 sensors → S4 models and estimators → S5 scoring); no Qt.

This is the executor behind the GUI's *Run* action and the walking-speed control
(REQ-GUI-038, decision 4b). It only chains the published stage runners with their own
default projects; it adds no numerics. Every bundle it writes is the usual synthetic E0
bundle with its manifest, under ``output_root/<stage>/``.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.errors import ConfigError
from thesisim.io.runlog import RUN_LOG, RunLog, open_run_log
from thesisim.pedestrian.controls import ControlConfig, ControlEvent
from thesisim.sensors.project import InertialProject

if TYPE_CHECKING:
    from thesisim.estimation.runner import EstimationProject
    from thesisim.models.runner import ModelRunProject

STAGES = ("sensors", "models", "estimation", "evaluation")
"""Stage names in execution order; also the sub-directories of ``output_root``."""

Progress = Callable[[str, int, int], None]
Cancelled = Callable[[], bool]


class RunCancelled(ConfigError):
    """The caller asked to stop between two stages; finished bundles stay on disk."""


@dataclass(frozen=True)
class RunBundles:
    """Published bundle directories of one end-to-end run."""

    root: Path
    sensors: Path
    models: Path
    estimation: Path
    evaluation: Path


def _gui_quantity(value: float, unit: str, note: str) -> PhysicalParameter:
    return PhysicalParameter(
        value=value,
        unit=unit,
        provenance=Provenance(kind="declared_assumption", note=note),
    )


def with_duration(project: InertialProject, duration_s: float | None) -> InertialProject:
    """Return a copy that simulates only the first ``duration_s`` seconds (``None``: all).

    Args:
        project: Saved inertial project.
        duration_s: Acquisition prefix in s; positive, or ``None`` for the whole route.
    """
    if duration_s is not None and not duration_s > 0:
        raise ConfigError("The run duration must be positive seconds, or None for the full route")
    raw = project.model_dump()
    raw["acquisition_duration"] = (
        None
        if duration_s is None
        else _gui_quantity(duration_s, "s", "User-selected acquisition prefix (GUI or API).")
    )
    return InertialProject(**raw)


def with_speed_command(
    project: InertialProject, time_s: float, speed_mps: float
) -> InertialProject:
    """Append a nominal walking-speed command that applies from ``time_s`` (decision 4b).

    Earlier commands are never edited; replanning keeps the trajectory before ``time_s``
    unchanged (``thesisim.pedestrian.project.append_speed_control`` semantics).

    Args:
        project: Saved inertial project.
        time_s: Absolute elapsed time of the command [s]; after the last saved command.
        speed_mps: New nominal walking speed [m/s], within the GUI range 0.5–2.0 m/s.

    Raises:
        ConfigError: if the speed is outside 0.5–2.0 m/s or the time is not later than the
            last saved command.
    """
    if not 0.5 <= speed_mps <= 2.0:
        raise ConfigError("Walking speed must lie in 0.5–2.0 m/s (REQ-GUI-038)")
    events = project.controls.events
    if time_s < 0 or (events and time_s <= events[-1].time.value):
        raise ConfigError("A speed change must come after t = 0 and after the last saved command")
    event = ControlEvent(
        time=_gui_quantity(time_s, "s", "Walking-speed change requested in the GUI."),
        speed=_gui_quantity(speed_mps, "m/s", "Walking-speed change requested in the GUI."),
    )
    controls = ControlConfig(**{**project.controls.model_dump(), "events": (*events, event)})
    return InertialProject(**{**project.model_dump(), "controls": controls})


def speed_commands(project: InertialProject) -> list[tuple[float, float]]:
    """Saved ``(time_s, speed_mps)`` commands, in time order, for timeline markers."""
    return [(e.time.value, e.speed.value) for e in project.controls.events]


def run_single(
    project: InertialProject | None,
    output_root: Path,
    *,
    progress: Progress | None = None,
    cancelled: Cancelled | None = None,
    models: ModelRunProject | None = None,
    estimation: EstimationProject | None = None,
    log: bool = True,
) -> RunBundles:
    """Run the chain once and return the four published bundles.

    The sensor project is ``project`` or the default suite; the model run and the estimation
    roster are the edited documents of the Models and Estimators tabs, or the section 7
    defaults when ``None`` (ADR-065; with both ``None`` the run is byte-for-byte the earlier
    default chain). The evaluation project is the default. Cancellation is honoured between
    stages only (a stage is never interrupted half-written).

    Args:
        project: Inertial project; ``None`` selects ``default_sensor_suite()``.
        output_root: Directory receiving ``sensors/``, ``models/``, ``estimation/`` and
            ``evaluation/`` bundles (created when missing; existing bundles are never
            overwritten because bundle IDs are timestamped).
        progress: Optional callback ``(stage, index, total)`` called before each stage.
        cancelled: Optional predicate polled before each stage.
        models: Model-run document; ``None`` selects ``default_model_run()``. Relative
            package and radio-map paths resolve against ``output_root``.
        estimation: Estimation document; ``None`` selects ``default_estimation_project()``.
        log: Append the structured run log ``output_root/run_log.jsonl``
            (``thesisim.io.runlog``; REQ-ARC-006). It lies outside every bundle, so it never
            changes a bundle byte or hash; its wall-clock times make it non-deterministic.

    Raises:
        RunCancelled: when ``cancelled()`` turned true between two stages.
    """
    from thesisim.estimation.runner import default_estimation_project, run_estimation
    from thesisim.evaluation.runner import EvaluationProject, run_evaluation
    from thesisim.models.runner import default_model_run, run_models
    from thesisim.sensors.generate import write_inertial
    from thesisim.sensors.suite import default_sensor_suite

    def stage(index: int) -> None:
        if cancelled is not None and cancelled():
            raise RunCancelled(f"Run cancelled before stage {STAGES[index]!r}")
        if progress is not None:
            progress(STAGES[index], index, len(STAGES))

    output_root.mkdir(parents=True, exist_ok=True)
    sensor_project = project if project is not None else default_sensor_suite()
    opened: AbstractContextManager[RunLog | None] = (
        open_run_log(output_root / RUN_LOG) if log else nullcontext(None)
    )
    with opened as run_log:
        if run_log is not None:
            run_log.event(
                "run",
                "start",
                "End-to-end run started (synthetic E0)",
                output_root=output_root,
                project_name=sensor_project.project_name,
                run_seed=sensor_project.run_seed,
                survey_seed=sensor_project.survey_seed,
                batch_master_seed=sensor_project.batch_master_seed,
                config_hash=sensor_project.computation_hash(),
                models_document="edited" if models is not None else "default",
                estimation_document="edited" if estimation is not None else "default",
            )

        def scope(name: str) -> AbstractContextManager[None]:
            return run_log.stage_scope(name) if run_log is not None else nullcontext()

        try:
            stage(0)
            with scope("sensors"):
                sensors = write_inertial(sensor_project, output_root=output_root / "sensors")
            _log_bundle(run_log, "sensors", sensors)
            stage(1)
            with scope("models"):
                model_bundle = run_models(
                    models if models is not None else default_model_run(),
                    sensors,
                    base_dir=output_root,
                    output_root=output_root / "models",
                )
            _log_bundle(run_log, "models", model_bundle)
            stage(2)
            with scope("estimation"):
                estimation_bundle = run_estimation(
                    estimation if estimation is not None else default_estimation_project(),
                    sensors,
                    model_bundle,
                    output_root=output_root / "estimation",
                )
            _log_bundle(run_log, "estimation", estimation_bundle)
            stage(3)
            with scope("evaluation"):
                evaluation = run_evaluation(
                    EvaluationProject(),
                    estimation_bundle,
                    sensors,
                    model_bundle,
                    output_root=output_root / "evaluation",
                )
            _log_bundle(run_log, "evaluation", evaluation)
        except RunCancelled as exc:
            if run_log is not None:
                run_log.event(
                    "run", "cancelled", f"{exc}; finished bundles stay on disk", level="WARNING"
                )
            raise
        except BaseException as exc:
            if run_log is not None:
                run_log.event(
                    "run",
                    "error",
                    f"Run failed: {type(exc).__name__}: {exc}",
                    level="ERROR",
                    error_type=type(exc).__name__,
                )
            raise
        if run_log is not None:
            run_log.event(
                "run",
                "end",
                "End-to-end run finished",
                bundles={
                    name: f"{path.parent.name}/{path.name}"
                    for name, path in zip(
                        STAGES, (sensors, model_bundle, estimation_bundle, evaluation), strict=True
                    )
                },
            )
    if progress is not None:
        progress("done", len(STAGES), len(STAGES))
    return RunBundles(output_root, sensors, model_bundle, estimation_bundle, evaluation)


def _log_bundle(run_log: RunLog | None, stage: str, bundle: Path) -> None:
    """Record a published bundle's key fields and its published warnings in the run log.

    Reads only the bundle's own ``run_manifest.json`` and ``data_card.yaml``; an unreadable
    file is logged as a warning and never fails the run.
    """
    if run_log is None:
        return
    import json

    import yaml

    try:
        manifest = json.loads((bundle / "run_manifest.json").read_text(encoding="utf-8"))
        card = yaml.safe_load((bundle / "data_card.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, ValueError, yaml.YAMLError) as exc:
        run_log.event(
            stage, "warning", f"Bundle manifest unreadable: {exc}", level="WARNING", bundle=bundle
        )
        return
    run_log.event(
        stage,
        "bundle",
        f"Published {stage} bundle {bundle.name}",
        bundle=bundle.name,
        product=manifest.get("dataset", {}).get("name"),
        dataset_sha256=manifest.get("dataset", {}).get("sha256"),
        config_hash=card.get("config_hash"),
        seed=manifest.get("seed"),
        survey_seed=manifest.get("survey_seed"),
        artifacts=len(manifest.get("artifact_hashes", {})),
        git_commit=manifest.get("git_commit"),
        git_dirty=manifest.get("git_dirty"),
        evidence_label=manifest.get("evidence_label"),
    )
    dummies = manifest.get("dummy_models") or []
    if dummies:
        run_log.event(
            stage,
            "warning",
            "Dummy models use truth through the labelled oracle-error-model channel: "
            + ", ".join(map(str, dummies)),
            level="WARNING",
            code="dummy_models",
            models=dummies,
        )
    for finding in (manifest.get("leakage_guard") or {}).get("findings") or []:
        run_log.event(
            stage,
            "warning",
            f"Leakage guard: {finding.get('message', finding)}",
            level="WARNING",
            code=f"leakage/{finding.get('code', 'finding')}",
            model=finding.get("model"),
            severity=finding.get("severity"),
        )
    oracles = manifest.get("oracle_arms") or []
    if oracles:
        run_log.event(
            stage,
            "warning",
            "[ORACLE] arms use truth by design (upper bounds, not methods): "
            + ", ".join(map(str, oracles)),
            level="WARNING",
            code="oracle_arms",
            arms=oracles,
            oracle_truth_queries=manifest.get("oracle_truth_queries"),
        )


def latest_run(root: Path) -> RunBundles:
    """Return the newest bundle of each stage under ``root`` (a ``run_single`` directory).

    Raises:
        ConfigError: if a stage directory or its bundle is missing.
    """
    found: dict[str, Path] = {}
    for name in STAGES:
        stage_dir = root / name
        bundles = (
            sorted(p for p in stage_dir.iterdir() if (p / "run_manifest.json").is_file())
            if stage_dir.is_dir()
            else []
        )
        if not bundles:
            raise ConfigError(
                f"{stage_dir}: no published {name} bundle; run the project first "
                "(GUI: Project tab → Run; Python: `thesisim.batch.single_run.run_single`)"
            )
        found[name] = bundles[-1]
    return RunBundles(
        root, found["sensors"], found["models"], found["estimation"], found["evaluation"]
    )


def save_inertial_project(project: InertialProject, path: Path, *, overwrite: bool = False) -> None:
    """Write ``project`` as ``*.thesisim.yaml``; an existing file needs ``overwrite=True``.

    The file loads back with ``thesisim.sensors.project.load_inertial_project(path)``.

    Raises:
        OutputExistsError: the destination exists and ``overwrite`` is false.
    """
    import yaml

    from thesisim.core.errors import OutputExistsError

    content = yaml.safe_dump(project.model_dump(mode="json"), sort_keys=True, allow_unicode=True)
    try:
        with path.open("w" if overwrite else "x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    except FileExistsError as exc:
        raise OutputExistsError(f"{path} exists; choose another path or confirm overwrite") from exc
