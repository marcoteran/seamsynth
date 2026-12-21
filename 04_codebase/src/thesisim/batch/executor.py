"""Resumable, crash-safe parallel batch executor (M10, REQ-BAT-001/003/004/005); no Qt.

Layout of a batch directory::

    <output_dir>/
      sweep.thesisim.yaml      frozen sweep; its base points to base/ (self-contained resume)
      base/                    resolved base documents (sensors, models, estimation)
      batch_index.json         per-run status table, seeds, environment, sessions (atomic)
      runs/<run_id>/           one finished run: run_single bundles + run.json
      runs/<run_id>.tmp/       a run being written (or left by a crash: removed and redone)
      runs/<run_id>.failed/    what a failed run left, for inspection (removed on retry)
      aggregate/               written by ``thesisim.batch.aggregate`` (not by this module)

Every run is written into ``runs/<run_id>.tmp`` and renamed to ``runs/<run_id>`` only after
it finished, so a directory ``runs/<run_id>`` with ``run.json`` *is* a completed run; the
index is rebuilt from the file system at every start and rewritten atomically (temporary
file, then ``os.replace``) after every state change. Re-running the same sweep skips
completed runs and retries failed or interrupted ones; ``force`` discards the batch's runs
and starts over. A different sweep (content hash of the sweep and its base documents) is
refused unless ``force``.

Runs are independent processes of a ``concurrent.futures.ProcessPoolExecutor`` with the
``spawn`` start method (Windows-safe; the worker is the top-level :func:`execute_run` and
its arguments are plain picklable data). ``workers=1`` runs in the calling process
(identical code path, no pool), which is also how tests inject a failing runner. A batch
is cancelled cooperatively: no new run is submitted, running runs finish, the rest stays
pending and a later call continues it.

Everything a batch produces is synthetic engineering output (evidence label E0).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import time
import traceback
from collections import deque
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from thesisim.core.errors import ConfigError, OutputExistsError
from thesisim.io.publish import publish_directory

if TYPE_CHECKING:
    from thesisim.batch.sweep import BatchPlan, RunDocuments, RunSpec, SweepDefinition, Target

INDEX = "batch_index.json"
SWEEP_COPY = "sweep.thesisim.yaml"
BASE_DIR = "base"
RUNS_DIR = "runs"
RUN_RECORD = "run.json"
TMP_SUFFIX = ".tmp"
FAILED_SUFFIX = ".failed"
HEAVY_STAGES = ("sensors", "models", "estimation")
"""Stages whose Parquet logs ``log_level: summary`` deletes after scoring."""
BASE_FILES: dict[Target, str] = {
    "sensors": "sensors.thesisim.yaml",
    "models": "models.yaml",
    "estimation": "estimation.yaml",
}
INDEX_SCHEMA = 1
DEFAULT_MAX_TASKS_PER_CHILD = 25
"""Worker processes are replaced after this many runs, bounding memory growth over long
unattended batches (a fresh worker re-imports thesisim, a few seconds)."""
RunStatus = Literal["pending", "running", "done", "failed"]


# ---------------------------------------------------------------------------- worker side
@dataclass(frozen=True)
class RunPayload:
    """Everything one run needs, as plain picklable data.

    The three documents are canonical JSON of the design point's documents; the run seed
    is written into the inertial project by the runner.
    """

    run_id: str
    index: int
    design_point: int
    replicate: int
    seed: int
    levels: dict[str, Any]
    sensors_json: str
    models_json: str
    estimation_json: str
    log_level: str


RunFunction = Callable[[RunPayload, Path], None]
"""Produces one run's bundles under the given (empty) directory. Must be a picklable
top-level function when ``workers > 1``."""


def default_runner(payload: RunPayload, directory: Path) -> None:
    """The real run: ``run_single`` with the payload's documents and run seed."""
    from thesisim.batch.single_run import run_single
    from thesisim.estimation.runner import EstimationProject
    from thesisim.models.runner import ModelRunProject
    from thesisim.sensors.project import InertialProject

    raw = json.loads(payload.sensors_json)
    raw["run_seed"] = payload.seed
    run_single(
        InertialProject.model_validate_json(json.dumps(raw)),
        directory,
        models=ModelRunProject.model_validate_json(payload.models_json),
        estimation=EstimationProject.model_validate_json(payload.estimation_json),
    )


def _utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table_digest(path: Path) -> str:
    """SHA-256 of a Parquet table's schema and rows (data, not file encoding or metadata)."""
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    table = pq.read_table(path)
    schema = [(f.name, str(f.type)) for f in table.schema]
    payload = json.dumps([schema, table.to_pylist()], sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _bundles(directory: Path) -> dict[str, str]:
    """Newest published bundle of each stage, relative to the run directory."""
    found: dict[str, str] = {}
    for stage in (*HEAVY_STAGES, "evaluation"):
        folder = directory / stage
        if not folder.is_dir():
            continue
        bundles = sorted(p for p in folder.iterdir() if (p / "run_manifest.json").is_file())
        if bundles:
            found[stage] = bundles[-1].relative_to(directory).as_posix()
    return found


def _prune(directory: Path, bundles: dict[str, str]) -> list[dict[str, Any]]:
    """Delete the heavy Parquet logs of the non-evaluation bundles; return what went.

    Manifests, data cards, projects and every hash stay; the manifest still lists each
    deleted file's SHA-256 under ``artifact_hashes``, which is copied here too.
    """
    removed: list[dict[str, Any]] = []
    for stage in HEAVY_STAGES:
        if stage not in bundles:
            continue
        bundle = directory / bundles[stage]
        hashes = json.loads((bundle / "run_manifest.json").read_text("utf-8")).get(
            "artifact_hashes", {}
        )
        for path in sorted(bundle.rglob("*.parquet")):
            inner = path.relative_to(bundle).as_posix()
            removed.append(
                dict(
                    path=path.relative_to(directory).as_posix(),
                    bytes=path.stat().st_size,
                    sha256=hashes.get(inner),
                )
            )
            path.unlink()
    return removed


def _remove_tree(path: Path) -> None:
    for attempt in range(5):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.2 * (attempt + 1))


def _json_dump(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def execute_run(payload: RunPayload, runs_dir: str, runner: RunFunction) -> dict[str, Any]:
    """Run one batch run atomically and report its outcome (top-level, spawn-picklable).

    The run is produced in ``runs/<run_id>.tmp``; on success ``run.json`` is added, the
    heavy logs are pruned under ``log_level: summary`` and the directory is renamed to
    ``runs/<run_id>``. On failure the partial directory becomes ``runs/<run_id>.failed``
    and the outcome carries the error; nothing is raised (one failed run never stops a
    batch).

    Returns:
        ``run_id, status ("done" | "failed"), wall_s, started_utc, finished_utc, error,
        traceback, run_metrics_content_sha256``.
    """
    started, clock = _utc(), time.perf_counter()
    runs = Path(runs_dir)
    stage = runs / f"{payload.run_id}{TMP_SUFFIX}"
    final = runs / payload.run_id
    failed = runs / f"{payload.run_id}{FAILED_SUFFIX}"
    try:
        for stale in (stage, failed):
            if stale.exists():
                _remove_tree(stale)
        if final.exists():
            raise OutputExistsError(f"{final} exists; the run is already complete")
        stage.mkdir(parents=True)
        runner(payload, stage)
        bundles = _bundles(stage)
        if "evaluation" not in bundles:
            raise ConfigError("The run published no evaluation bundle")
        metrics = stage / bundles["evaluation"] / "run_metrics.parquet"
        if not metrics.is_file():
            raise ConfigError("The evaluation bundle has no run_metrics.parquet")
        pruned = _prune(stage, bundles) if payload.log_level == "summary" else []
        wall = time.perf_counter() - clock
        digest = table_digest(metrics)
        record = dict(
            run_id=payload.run_id,
            index=payload.index,
            design_point=payload.design_point,
            replicate=payload.replicate,
            seed=payload.seed,
            levels=payload.levels,
            log_level=payload.log_level,
            status="done",
            wall_s=wall,
            started_utc=started,
            finished_utc=_utc(),
            bundles=bundles,
            run_metrics=f"{bundles['evaluation']}/run_metrics.parquet",
            run_metrics_sha256=_sha256(metrics),
            run_metrics_content_sha256=digest,
            pruned_logs=pruned,
            evidence_label="E0",
            synthetic=True,
        )
        _json_dump(stage / RUN_RECORD, record)
        publish_directory(stage, final)
        return dict(
            run_id=payload.run_id,
            status="done",
            wall_s=wall,
            started_utc=started,
            finished_utc=record["finished_utc"],
            error=None,
            traceback=None,
            run_metrics_content_sha256=digest,
        )
    except Exception as exc:  # noqa: BLE001 - every failure is recorded, never fatal
        text = traceback.format_exc()
        try:
            if stage.exists():
                if failed.exists():
                    _remove_tree(failed)
                stage.rename(failed)
        except OSError:
            pass
        return dict(
            run_id=payload.run_id,
            status="failed",
            wall_s=time.perf_counter() - clock,
            started_utc=started,
            finished_utc=_utc(),
            error=f"{type(exc).__name__}: {exc}",
            traceback=text[-4000:],
            run_metrics_content_sha256=None,
        )


# ---------------------------------------------------------------------------- main side
@dataclass(frozen=True)
class BatchProgress:
    """Progress snapshot passed to the ``progress`` callback (GUI Batch tab, CLI)."""

    total: int
    done: int
    failed: int
    running: int
    pending: int
    skipped: int
    """Runs already complete when this call started."""
    elapsed_s: float
    eta_s: float | None
    """Remaining runs times the session's observed seconds per finished run; ``None``
    until a run finished in this session."""
    last_run_id: str | None
    last_status: str | None


@dataclass(frozen=True)
class BatchResult:
    """Outcome of one :func:`run_batch` call."""

    output_dir: Path
    index_path: Path
    total: int
    done: int
    failed: int
    pending: int
    skipped: int
    executed: int
    cancelled: bool
    wall_s: float


@dataclass(frozen=True)
class BatchStatus:
    """Read-only view of a batch directory (file system is the source of truth for done)."""

    output_dir: Path
    sweep_name: str
    sweep_hash: str
    total: int
    counts: dict[str, int]
    runs: tuple[dict[str, Any], ...]
    environment: dict[str, Any]
    sessions: tuple[dict[str, Any], ...]
    n_design_points: int
    n_runs_per_point: int


def write_json_atomic(path: Path, value: Any) -> None:
    """Write JSON to ``path`` through a temporary sibling and ``os.replace``.

    A brief ``PermissionError`` (Windows endpoint protection holding the target) is
    retried a few times, as in :mod:`thesisim.io.publish`.
    """
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    pause = 0.05
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(pause)
            pause = min(pause * 2, 2.0)


def read_index(output_dir: Path) -> dict[str, Any]:
    """The batch index of ``output_dir``.

    Raises:
        ConfigError: no readable ``batch_index.json``.
    """
    path = output_dir / INDEX
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{path}: not a thesisim batch index ({exc})") from exc
    if not isinstance(data, dict) or data.get("schema_version") != INDEX_SCHEMA:
        raise ConfigError(f"{path}: unsupported batch index")
    return data


def _check_location(output_dir: Path) -> None:
    """Apply the bundle rule: inside the repository only under ``data/thesisim``."""
    from thesisim.io.preview import repository_root

    repo = repository_root()
    if (
        output_dir.is_relative_to(repo) and not output_dir.is_relative_to(repo / "data/thesisim")
    ) or repo.is_relative_to(output_dir):
        raise ConfigError("Batch outputs inside the repository are restricted to data/thesisim")


def environment(workers: int, max_tasks_per_child: int | None) -> dict[str, Any]:
    """Execution environment recorded in the index (machine-dependent, not replayed)."""
    from thesisim import __version__

    return dict(
        workers=workers,
        cpu_count=os.cpu_count(),
        start_method="in-process" if workers == 1 else "spawn",
        executor="none (calling process)" if workers == 1 else "ProcessPoolExecutor",
        max_tasks_per_child=None if workers == 1 else max_tasks_per_child,
        python=platform.python_version(),
        platform=platform.platform(),
        thesisim_version=__version__,
    )


def _save_frozen(output_dir: Path, plan: BatchPlan) -> None:
    """Write ``base/`` and ``sweep.thesisim.yaml`` (its base pointing at ``base/``)."""
    import yaml

    from thesisim.batch.sweep import save_sweep

    dumper = getattr(yaml, "CSafeDumper", yaml.SafeDumper)  # same YAML, much faster
    folder = output_dir / BASE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for target, name in BASE_FILES.items():
        document = plan.base.get(target)
        content = yaml.dump(
            document.model_dump(mode="json"), Dumper=dumper, sort_keys=True, allow_unicode=True
        )
        (folder / name).write_text(content, encoding="utf-8", newline="\n")
    # The frozen documents already carry any acquisition prefix, hence duration_s = None.
    base = plan.sweep.base.model_copy(
        update={**{t: f"{BASE_DIR}/{n}" for t, n in BASE_FILES.items()}, "duration_s": None}
    )
    save_sweep(plan.sweep.model_copy(update=dict(base=base)), output_dir / SWEEP_COPY)


def _discard(output_dir: Path) -> None:
    """Remove everything a batch owns in ``output_dir`` (``force``)."""
    for name in (RUNS_DIR, BASE_DIR, "aggregate"):
        if (output_dir / name).exists():
            _remove_tree(output_dir / name)
    for name in (INDEX, SWEEP_COPY, f".{INDEX}.tmp"):
        (output_dir / name).unlink(missing_ok=True)


def _open(output_dir: Path, plan: BatchPlan, force: bool) -> dict[str, Any] | None:
    """Prepare ``output_dir`` and return the previous index (``None`` for a new batch)."""
    previous: dict[str, Any] | None = None
    if (output_dir / INDEX).exists():
        previous = read_index(output_dir)
        if previous.get("sweep_hash") != plan.sweep_hash and not force:
            raise ConfigError(
                f"{output_dir} holds a batch of another sweep (hash "
                f"{str(previous.get('sweep_hash'))[:12]}…, this one {plan.sweep_hash[:12]}…); "
                "choose another output directory or pass force to discard its runs"
            )
    elif output_dir.exists() and any(output_dir.iterdir()) and not force:
        raise OutputExistsError(
            f"{output_dir} is not empty and is not a thesisim batch; choose another directory"
        )
    if force:
        _discard(output_dir)
        previous = None
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / RUNS_DIR).mkdir(exist_ok=True)
    if previous is None or not (output_dir / SWEEP_COPY).exists():
        if (output_dir / SWEEP_COPY).exists():
            (output_dir / SWEEP_COPY).unlink()
        _save_frozen(output_dir, plan)
    return previous


def _entry(spec: RunSpec) -> dict[str, Any]:
    from thesisim.batch.sweep import levels_json

    return dict(
        run_id=spec.run_id,
        index=spec.index,
        design_point=spec.design_point,
        replicate=spec.replicate,
        seed=spec.seed,
        levels=levels_json(spec.levels),
        status="pending",
        wall_s=None,
        started_utc=None,
        finished_utc=None,
        error=None,
        traceback=None,
        run_metrics_content_sha256=None,
    )


def _refresh(entry: dict[str, Any], runs_dir: Path) -> dict[str, Any]:
    """Mark ``entry`` done when its run directory holds a run record (crash recovery)."""
    record_path = runs_dir / entry["run_id"] / RUN_RECORD
    if record_path.is_file():
        try:
            record = json.loads(record_path.read_text("utf-8"))
        except (OSError, ValueError):
            return entry
        entry.update(
            status="done",
            wall_s=record.get("wall_s"),
            started_utc=record.get("started_utc"),
            finished_utc=record.get("finished_utc"),
            error=None,
            traceback=None,
            run_metrics_content_sha256=record.get("run_metrics_content_sha256"),
        )
    elif entry["status"] in ("done", "running"):
        entry["status"] = "pending"
    return entry


def _index_document(
    plan: BatchPlan,
    entries: dict[str, dict[str, Any]],
    sessions: list[dict[str, Any]],
    env: dict[str, Any],
) -> dict[str, Any]:
    from thesisim.batch.sweep import SEED_RULE, levels_json

    counts = {s: 0 for s in ("pending", "running", "done", "failed")}
    for entry in entries.values():
        counts[entry["status"]] += 1
    return dict(
        schema_version=INDEX_SCHEMA,
        evidence_label="E0",
        synthetic=True,
        sweep_name=plan.sweep.name,
        sweep_hash=plan.sweep_hash,
        design=plan.sweep.design.model_dump(mode="json"),
        factors=[f.model_dump(mode="json") for f in plan.sweep.factors],
        design_points=[
            dict(design_point=i, levels=levels_json(p)) for i, p in enumerate(plan.points)
        ],
        n_design_points=len(plan.points),
        n_runs_per_point=plan.n_runs,
        total_runs=len(plan.runs),
        batch_master_seed=plan.master_seed,
        seed_rule=SEED_RULE,
        survey_seeds=list(plan.survey_seeds),
        log_level=plan.sweep.log_level,
        environment=env,
        sessions=sessions,
        counts=counts,
        runs=sorted(entries.values(), key=lambda e: e["index"]),
        updated_utc=_utc(),
    )


def run_batch(
    sweep: SweepDefinition,
    output_dir: Path,
    *,
    n_runs: int,
    workers: int,
    force: bool = False,
    progress: Callable[[BatchProgress], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    runner: RunFunction | None = None,
    max_tasks_per_child: int | None = DEFAULT_MAX_TASKS_PER_CHILD,
    base: RunDocuments | None = None,
) -> BatchResult:
    """Plan, validate and execute (or resume) a batch.

    Args:
        sweep: Sweep definition with absolute base paths (:func:`~thesisim.batch.sweep.load_sweep`).
        output_dir: Batch directory; inside the repository only under ``data/thesisim``.
        n_runs: Replicates per design point; the batch has ``n_points * n_runs`` runs.
            Increasing it on resume adds replicates; completed runs keep their seeds.
        workers: Parallel worker processes (``spawn``); ``1`` runs in this process.
        force: Discard the directory's runs (and a different sweep's frozen copy) first.
        progress: Called with a :class:`BatchProgress` at start and after every run.
        cancelled: Polled before every submission; once true no run is started, running
            runs finish, the rest stays pending.
        runner: Produces one run; default :func:`default_runner` (``run_single``). Must be a
            top-level function when ``workers > 1``.
        max_tasks_per_child: Runs per worker process before it is replaced (``None``: never).
        base: Base documents already in memory (e.g. the GUI's edited documents); ``None``
            loads ``sweep.base``. They are frozen into ``base/`` and enter the sweep hash.

    Returns:
        The call's counts. Failed runs are counted, never raised.

    Raises:
        ConfigError: invalid arguments, an invalid design point (before anything runs), a
            seed collision, an output inside the repository outside ``data/thesisim``, or a
            directory holding another sweep's batch without ``force``.
        OutputExistsError: ``output_dir`` is a non-empty non-batch directory.
    """
    from thesisim.batch.sweep import prepare

    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ConfigError("workers must be a positive integer")
    if max_tasks_per_child is not None and max_tasks_per_child < 1:
        raise ConfigError("max_tasks_per_child must be positive or None")
    plan = prepare(sweep, n_runs, base)
    output_dir = output_dir.resolve()
    _check_location(output_dir)
    previous = _open(output_dir, plan, force)
    runs_dir = output_dir / RUNS_DIR
    for stale in sorted(runs_dir.glob(f"*{TMP_SUFFIX}")):
        _remove_tree(stale)  # a crash left it half-written: it is redone
    old = {e["run_id"]: e for e in (previous or {}).get("runs", [])}
    entries: dict[str, dict[str, Any]] = {}
    for spec in plan.runs:
        entry = _entry(spec)
        if spec.run_id in old and old[spec.run_id].get("status") == "failed":
            entry.update(
                status="failed",
                error=old[spec.run_id].get("error"),
                traceback=old[spec.run_id].get("traceback"),
            )
        entries[spec.run_id] = _refresh(entry, runs_dir)
    env = environment(workers, max_tasks_per_child)
    session: dict[str, Any] = dict(
        started_utc=_utc(), finished_utc=None, cancelled=False, executed=0, **env
    )
    sessions = [*(previous or {}).get("sessions", []), session]
    index_path = output_dir / INDEX
    run = runner if runner is not None else default_runner

    def save() -> None:
        write_json_atomic(index_path, _index_document(plan, entries, sessions, env))

    todo = [spec for spec in plan.runs if entries[spec.run_id]["status"] != "done"]
    skipped = len(plan.runs) - len(todo)
    clock = time.perf_counter()
    finished_here = 0
    stop = False
    last: tuple[str | None, str | None] = (None, None)

    def report() -> None:
        if progress is None:
            return
        counts = {s: 0 for s in ("pending", "running", "done", "failed")}
        for entry in entries.values():
            counts[entry["status"]] += 1
        elapsed = time.perf_counter() - clock
        remaining = len(todo) - finished_here
        eta = elapsed / finished_here * remaining if finished_here else None
        progress(
            BatchProgress(
                total=len(plan.runs),
                done=counts["done"],
                failed=counts["failed"],
                running=counts["running"],
                pending=counts["pending"],
                skipped=skipped,
                elapsed_s=elapsed,
                eta_s=eta,
                last_run_id=last[0],
                last_status=last[1],
            )
        )

    payload_json: dict[int, dict[str, str]] = {}

    def payload(spec: RunSpec) -> RunPayload:
        from thesisim.batch.sweep import levels_json

        if spec.design_point not in payload_json:
            payload_json[spec.design_point] = plan.documents[spec.design_point].as_json()
        docs = payload_json[spec.design_point]
        return RunPayload(
            run_id=spec.run_id,
            index=spec.index,
            design_point=spec.design_point,
            replicate=spec.replicate,
            seed=spec.seed,
            levels=levels_json(spec.levels),
            sensors_json=docs["sensors"],
            models_json=docs["models"],
            estimation_json=docs["estimation"],
            log_level=plan.sweep.log_level,
        )

    def record(outcome: dict[str, Any]) -> None:
        nonlocal finished_here, last
        entries[outcome["run_id"]].update({k: v for k, v in outcome.items() if k != "run_id"})
        finished_here += 1
        session["executed"] = finished_here
        last = (outcome["run_id"], outcome["status"])

    def is_cancelled() -> bool:
        return cancelled is not None and bool(cancelled())

    def mark_running(spec: RunSpec) -> None:
        entries[spec.run_id].update(
            status="running", started_utc=_utc(), finished_utc=None, error=None, traceback=None
        )

    save()
    report()
    try:
        if workers == 1:
            for spec in todo:
                if is_cancelled():
                    stop = True
                    break
                mark_running(spec)
                save()
                record(execute_run(payload(spec), str(runs_dir), run))
                save()
                report()
        else:
            stop = _run_pool(
                todo,
                workers=workers,
                max_tasks_per_child=max_tasks_per_child,
                submit=lambda pool, spec: pool.submit(
                    execute_run, payload(spec), str(runs_dir), run
                ),
                mark_running=mark_running,
                record=record,
                save=save,
                report=report,
                is_cancelled=is_cancelled,
            )
    except BaseException:
        for entry in entries.values():
            if entry["status"] == "running":
                entry["status"] = "pending"
        session.update(finished_utc=_utc(), cancelled=True)
        save()
        raise
    session.update(finished_utc=_utc(), cancelled=stop)
    save()
    counts = {s: 0 for s in ("pending", "running", "done", "failed")}
    for entry in entries.values():
        counts[entry["status"]] += 1
    return BatchResult(
        output_dir=output_dir,
        index_path=index_path,
        total=len(plan.runs),
        done=counts["done"],
        failed=counts["failed"],
        pending=counts["pending"] + counts["running"],
        skipped=skipped,
        executed=finished_here,
        cancelled=stop,
        wall_s=time.perf_counter() - clock,
    )


def _run_pool(
    todo: list[RunSpec],
    *,
    workers: int,
    max_tasks_per_child: int | None,
    submit: Callable[[ProcessPoolExecutor, RunSpec], Future[dict[str, Any]]],
    mark_running: Callable[[RunSpec], None],
    record: Callable[[dict[str, Any]], None],
    save: Callable[[], None],
    report: Callable[[], None],
    is_cancelled: Callable[[], bool],
) -> bool:
    """Keep ``workers`` runs in flight until ``todo`` is exhausted or cancelled.

    A broken pool (a worker process died, e.g. out of memory) fails the runs it held and
    is replaced; the batch goes on. Returns whether the batch was cancelled.
    """
    queue = deque(todo)
    stop = False

    def new_pool() -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            max_tasks_per_child=max_tasks_per_child,
        )

    pool = new_pool()
    in_flight: dict[Future[dict[str, Any]], RunSpec] = {}
    try:
        while True:
            while queue and len(in_flight) < workers and not stop:
                if is_cancelled():
                    stop = True
                    break
                spec = queue.popleft()
                mark_running(spec)
                in_flight[submit(pool, spec)] = spec
            save()
            if not in_flight:
                break
            finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            broken = False
            for future in finished:
                spec = in_flight.pop(future)
                try:
                    outcome = future.result()
                except BrokenProcessPool as exc:
                    broken = True
                    outcome = _crashed(spec, f"worker process terminated abruptly: {exc}")
                except Exception as exc:  # noqa: BLE001 - recorded, never fatal
                    outcome = _crashed(spec, f"{type(exc).__name__}: {exc}")
                record(outcome)
            if broken:
                for future, spec in list(in_flight.items()):
                    future.cancel()
                    record(_crashed(spec, "worker pool broke while this run was in flight"))
                in_flight.clear()
                pool.shutdown(wait=True, cancel_futures=True)
                pool = new_pool()
            save()
            report()
            if not stop and is_cancelled():
                stop = True
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return stop


def _crashed(spec: RunSpec, error: str) -> dict[str, Any]:
    return dict(
        run_id=spec.run_id,
        status="failed",
        wall_s=None,
        started_utc=None,
        finished_utc=_utc(),
        error=error,
        traceback=None,
        run_metrics_content_sha256=None,
    )


def batch_status(output_dir: Path) -> BatchStatus:
    """Read a batch directory without changing it.

    Completed runs are recognised from ``runs/<run_id>/run.json`` (the file system wins
    over a stale index, e.g. after a crash between a rename and an index write).

    Raises:
        ConfigError: ``output_dir`` holds no batch index.
    """
    output_dir = output_dir.resolve()
    index = read_index(output_dir)
    runs_dir = output_dir / RUNS_DIR
    entries = tuple(_refresh(dict(e), runs_dir) for e in index.get("runs", []))
    counts = {s: 0 for s in ("pending", "running", "done", "failed")}
    for entry in entries:
        counts[entry["status"]] += 1
    return BatchStatus(
        output_dir=output_dir,
        sweep_name=str(index.get("sweep_name", "")),
        sweep_hash=str(index.get("sweep_hash", "")),
        total=len(entries),
        counts=counts,
        runs=entries,
        environment=dict(index.get("environment") or {}),
        sessions=tuple(index.get("sessions") or ()),
        n_design_points=int(index.get("n_design_points", 0)),
        n_runs_per_point=int(index.get("n_runs_per_point", 0)),
    )


def done_runs(output_dir: Path) -> list[dict[str, Any]]:
    """Run records (``run.json``) of every completed run of the index, in plan order."""
    status = batch_status(output_dir)
    out: list[dict[str, Any]] = []
    for entry in sorted(status.runs, key=lambda e: e["index"]):
        if entry["status"] == "done":
            path = status.output_dir / RUNS_DIR / entry["run_id"] / RUN_RECORD
            out.append(json.loads(path.read_text("utf-8")))
    return out
