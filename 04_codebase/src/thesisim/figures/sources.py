"""Read-only, hash-verified access to the inputs of a figure set (S6 consumer; no Qt).

:func:`load_sources` accepts either

- a **single run directory** written by ``thesisim.batch.single_run.run_single``
  (``sensors/``, ``models/``, ``estimation/``, ``evaluation/`` bundles; the newest bundle of
  each stage is used, as in ``latest_run``), or a finished batch run ``runs/<run_id>/``; or
- a **batch directory** written by ``thesisim.batch.executor.run_batch`` (M10:
  ``batch_index.json``, ``runs/<run_id>/run.json``, optional ``aggregate/``).

It reports explicit capability flags so a figure that needs data a batch pruned
(``log_level: summary`` deletes the sensor/model/estimation Parquet logs after scoring)
can be skipped with a reason instead of failing. Every artifact a figure reads goes
through :meth:`FigureSources.verified`, which checks it against its bundle's
``run_manifest.json`` with ``thesisim.models.sensor_log.verified_artifact`` and returns a
:class:`SourceFile` (path + SHA-256) for the figure's provenance sidecar. Figures are S5/S6
consumers: they may read truth bundles; nothing here feeds S4.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from thesisim.core.errors import ConfigError

if TYPE_CHECKING:
    import pyarrow as pa  # type: ignore[import-untyped]

STAGES = ("sensors", "models", "estimation", "evaluation")
HEAVY_STAGES = ("sensors", "models", "estimation")
"""Stages whose Parquet logs a ``log_level: summary`` batch deletes."""
TRUTH_LOG = "truth_log.parquet"
DUMMY_PREFIX = "source:"
"""Model source series are named ``source:<model>`` (dummy if the model is a dummy)."""
PROBE_TAG = "[probe"

Capability = Literal["truth", "full_logs", "aggregate", "multi_run", "batch"]
"""Requirement names a :class:`~thesisim.figures.registry.FigureSpec` may declare."""


@dataclass(frozen=True)
class SourceFile:
    """One verified input file of a figure.

    Attributes:
        path: Absolute path.
        relative: POSIX path relative to :attr:`FigureSources.root` (sidecar key).
        sha256: Hex SHA-256 checked against the bundle manifest.
        role: Short description, e.g. ``"error_series.parquet of run dp000_r0001"``.
    """

    path: Path
    relative: str
    sha256: str
    role: str

    def as_json(self) -> dict[str, str]:
        """Sidecar record (relative path, hash, role)."""
        return dict(path=self.relative, sha256=self.sha256, role=self.role)


@dataclass(frozen=True)
class EstimatorInfo:
    """One estimator series found in the evaluation bundles.

    Attributes:
        name: Estimator name (``run_metrics.parquet`` column ``estimator``).
        label: Display label from the evaluation bundle.
        kind: Estimator kind (``source`` for model source series).
        oracle: Oracle upper-bound arm (excluded from default figure sets, REQ-EST-056).
        dummy: Model source series of a dummy model (fixes generated from truth).
        probe: Representation-probe row (an illustration, not thesis evidence).
    """

    name: str
    label: str
    kind: str
    oracle: bool
    dummy: bool
    probe: bool


@dataclass(frozen=True)
class RunSource:
    """One completed run (a single run, or one run of a batch).

    Attributes:
        run_id: Batch run id, or ``"run"`` for a single run directory.
        directory: Run root holding the stage directories.
        bundles: Published bundle directory per stage present (absolute).
        seed: Run seed (``run.json`` or the sensor bundle manifest), if known.
        survey_seed: Survey seed of the sensor bundle manifest, if known.
        design_point: Batch design point (``0`` for a single run).
        replicate: Batch replicate (``0`` for a single run).
        levels: Factor levels of the design point (empty for a single run).
        config_hash: Simulation config hash (sensor bundle data card), if known.
        has_truth: ``truth_log.parquet`` of the sensor bundle is on disk.
        has_full_logs: Every Parquet log the heavy bundles' manifests list is on disk.
        dummy_models: Dummy model ids of the model bundle manifest.
    """

    run_id: str
    directory: Path
    bundles: Mapping[str, Path]
    seed: int | None
    survey_seed: int | None
    design_point: int
    replicate: int
    levels: Mapping[str, Any]
    config_hash: str | None
    has_truth: bool
    has_full_logs: bool
    dummy_models: tuple[str, ...]


@dataclass(frozen=True)
class DesignPoint:
    """One design point of a batch (a single run is design point 0 with no levels).

    Attributes:
        index: Design-point number.
        levels: Factor levels.
        run_ids: Completed runs of the point, in plan order.
    """

    index: int
    levels: Mapping[str, Any]
    run_ids: tuple[str, ...]

    def label(self) -> str:
        """``"dp000 (ble=4, canyon_sigma=2.0)"`` style text."""
        text = ", ".join(f"{k}={v}" for k, v in self.levels.items())
        return f"dp{self.index:03d}" + (f" ({text})" if text else "")


@dataclass(frozen=True)
class FigureSources:
    """Everything a figure set may read, with capability flags.

    Attributes:
        root: The directory given to :func:`load_sources` (resolved).
        kind: ``"run"`` or ``"batch"``.
        runs: Completed runs, in plan order.
        design_points: Design points (one for a single run).
        estimators: Every estimator series found, sorted by name (oracle arms included).
        aggregate_dir: Published ``aggregate/`` bundle of a batch, if any.
        batch_index: Parsed ``batch_index.json`` (``None`` for a single run).
        master_seed: Batch master seed, or the run seed of a single run.
        config_hash: Sweep content hash (batch) or simulation config hash (run).
        log_level: Batch ``log_level`` (``"full"`` for a single run).
    """

    root: Path
    kind: Literal["run", "batch"]
    runs: tuple[RunSource, ...]
    design_points: tuple[DesignPoint, ...]
    estimators: tuple[EstimatorInfo, ...]
    aggregate_dir: Path | None
    batch_index: Mapping[str, Any] | None
    master_seed: int | None
    config_hash: str | None
    log_level: str
    _hashes: dict[Path, str] = field(default_factory=dict, compare=False, repr=False)

    # ----------------------------------------------------------------- flags
    @property
    def is_batch(self) -> bool:
        """Whether the sources are a batch directory."""
        return self.kind == "batch"

    @property
    def n_runs(self) -> int:
        """Number of completed runs."""
        return len(self.runs)

    @property
    def has_truth(self) -> bool:
        """Every run still has its truth log."""
        return bool(self.runs) and all(r.has_truth for r in self.runs)

    @property
    def has_full_logs(self) -> bool:
        """Every run still has every heavy Parquet log (``log_level: full`` or a single run)."""
        return bool(self.runs) and all(r.has_full_logs for r in self.runs)

    @property
    def has_aggregate(self) -> bool:
        """A published ``aggregate/`` bundle exists (batch only)."""
        return self.aggregate_dir is not None

    def capabilities(self) -> frozenset[str]:
        """The :data:`Capability` names these sources satisfy."""
        flags = {
            "truth": self.has_truth,
            "full_logs": self.has_full_logs,
            "aggregate": self.has_aggregate,
            "multi_run": self.n_runs >= 2,
            "batch": self.is_batch,
        }
        return frozenset(name for name, ok in flags.items() if ok)

    def missing_reason(self, requirement: str) -> str:
        """Human-readable reason why ``requirement`` is not met (for skip records)."""
        pruned = sum(1 for r in self.runs if not r.has_full_logs)
        reasons = {
            "truth": "not applicable: needs the truth log (log_level full or a single run); "
            f"{sum(1 for r in self.runs if not r.has_truth)} of {self.n_runs} run(s) have none",
            "full_logs": "not applicable: needs log_level full (heavy per-step logs were "
            f"pruned in {pruned} of {self.n_runs} run(s))",
            "aggregate": "not applicable: needs a batch aggregate (run `thesisim batch "
            "aggregate <batch>` first)",
            "multi_run": f"not applicable: needs at least 2 runs (found {self.n_runs})",
            "batch": "not applicable: needs a batch directory",
        }
        return reasons.get(requirement, f"not applicable: needs {requirement}")

    def runs_of(self, design_point: int) -> tuple[RunSource, ...]:
        """Completed runs of one design point, in plan order."""
        return tuple(r for r in self.runs if r.design_point == design_point)

    # ----------------------------------------------------------------- reading
    def relative(self, path: Path) -> str:
        """POSIX path of ``path`` relative to :attr:`root` (absolute if outside it)."""
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except ValueError:
            return path.resolve().as_posix()

    def verified(self, run: RunSource, stage: str, name: str) -> SourceFile:
        """Return an artifact of ``run``'s ``stage`` bundle after checking its manifest hash.

        Args:
            run: The run.
            stage: ``sensors``, ``models``, ``estimation`` or ``evaluation``.
            name: Artifact path inside the bundle, e.g. ``"error_series.parquet"``.

        Raises:
            ConfigError: the stage bundle is absent, the artifact is missing (for example
                pruned) or its SHA-256 does not match the manifest.
        """
        if stage not in run.bundles:
            raise ConfigError(f"Run {run.run_id}: no {stage} bundle")
        return self._verified_file(run.bundles[stage], name, f"{stage}/{name} of run {run.run_id}")

    def aggregate_file(self, name: str) -> SourceFile:
        """A verified artifact of the batch ``aggregate/`` bundle (e.g. ``summary_ci.csv``).

        Raises:
            ConfigError: no aggregate bundle, or the artifact fails verification.
        """
        if self.aggregate_dir is None:
            raise ConfigError(self.missing_reason("aggregate"))
        return self._verified_file(self.aggregate_dir, name, f"aggregate/{name}")

    def _verified_file(self, bundle: Path, name: str, role: str) -> SourceFile:
        from thesisim.models.sensor_log import verified_artifact

        path = (bundle / name).resolve()
        digest = self._hashes.get(path)
        if digest is None or not path.is_file():
            path, digest = verified_artifact(bundle, name)
            path = path.resolve()
            self._hashes[path] = digest
        return SourceFile(path, self.relative(path), digest, role)

    def read_parquet(
        self,
        run: RunSource,
        stage: str,
        name: str,
        columns: Sequence[str] | None = None,
    ) -> tuple[pa.Table, SourceFile]:
        """Read a verified Parquet artifact of a run (``columns`` subset if given)."""
        import pyarrow.parquet as pq  # type: ignore[import-untyped]

        source = self.verified(run, stage, name)
        return pq.read_table(source.path, columns=list(columns) if columns else None), source

    def batch_file(self, name: str) -> SourceFile:
        """A batch-level file (``batch_index.json``, ``sweep.thesisim.yaml``) with its hash.

        These files are not bundle artifacts, so they are hashed, not manifest-verified.
        """
        from thesisim.models.sensor_log import sha256_file

        path = (self.root / name).resolve()
        if not path.is_file():
            raise ConfigError(f"{path} is missing")
        return SourceFile(path, self.relative(path), sha256_file(path), name)


# --------------------------------------------------------------------------- discovery
def _newest_bundle(stage_dir: Path) -> Path | None:
    if not stage_dir.is_dir():
        return None
    bundles = sorted(p for p in stage_dir.iterdir() if (p / "run_manifest.json").is_file())
    return bundles[-1].resolve() if bundles else None


def _manifest(bundle: Path) -> dict[str, Any]:
    try:
        data = json.loads((bundle / "run_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{bundle}: unreadable run_manifest.json ({exc})") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{bundle}: run_manifest.json is not an object")
    return data


def _config_hash(bundle: Path | None) -> str | None:
    if bundle is None or not (bundle / "data_card.yaml").is_file():
        return None
    import yaml

    try:
        card = yaml.safe_load((bundle / "data_card.yaml").read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    value = card.get("config_hash") if isinstance(card, dict) else None
    return str(value) if value else None


def _logs_complete(bundle: Path, manifest: Mapping[str, Any]) -> bool:
    hashes = manifest.get("artifact_hashes") or {}
    return all((bundle / name).is_file() for name in hashes if str(name).endswith(".parquet"))


def _int_or_none(value: Any) -> int | None:
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def _run_source(
    directory: Path,
    run_id: str,
    record: Mapping[str, Any] | None,
) -> RunSource:
    """Describe one run directory (``record``: its batch ``run.json``, if any)."""
    bundles: dict[str, Path] = {}
    if record is not None and isinstance(record.get("bundles"), dict):
        for stage, relative in record["bundles"].items():
            path = (directory / str(relative)).resolve()
            if (path / "run_manifest.json").is_file():
                bundles[str(stage)] = path
    else:
        for stage in STAGES:
            found = _newest_bundle(directory / stage)
            if found is not None:
                bundles[stage] = found
    if "evaluation" not in bundles:
        raise ConfigError(
            f"{directory}: no published evaluation bundle; figures need a scored run "
            "(run the project first, or pass a batch directory)"
        )
    manifests = {stage: _manifest(path) for stage, path in bundles.items()}
    full = all(
        stage in bundles and _logs_complete(bundles[stage], manifests[stage])
        for stage in HEAVY_STAGES
    )
    sensors = bundles.get("sensors")
    truth = (
        sensors is not None
        and TRUTH_LOG in (manifests["sensors"].get("artifact_hashes") or {})
        and (sensors / TRUTH_LOG).is_file()
    )
    sensor_manifest = manifests.get("sensors", {})
    seed = _int_or_none((record or {}).get("seed"))
    if seed is None:
        seed = _int_or_none(sensor_manifest.get("seed"))
    if seed is None:
        seed = _int_or_none(manifests["evaluation"].get("seed"))
    dummies = manifests.get("models", {}).get("dummy_models") or ()
    return RunSource(
        run_id=run_id,
        directory=directory.resolve(),
        bundles=bundles,
        seed=seed,
        survey_seed=_int_or_none(sensor_manifest.get("survey_seed")),
        design_point=int((record or {}).get("design_point", 0)),
        replicate=int((record or {}).get("replicate", 0)),
        levels=dict((record or {}).get("levels") or {}),
        config_hash=_config_hash(sensors),
        has_truth=bool(truth),
        has_full_logs=full,
        dummy_models=tuple(sorted(str(d) for d in dummies)),
    )


def _estimators(runs: Sequence[RunSource]) -> tuple[EstimatorInfo, ...]:
    """Union of the estimator rows of the first run of every design point."""
    import pyarrow.parquet as pq

    from thesisim.models.sensor_log import verified_artifact

    first: dict[int, RunSource] = {}
    for run in runs:
        first.setdefault(run.design_point, run)
    found: dict[str, EstimatorInfo] = {}
    for run in first.values():
        path, _ = verified_artifact(run.bundles["evaluation"], "run_metrics.parquet")
        table = pq.read_table(path, columns=["estimator", "label", "kind", "oracle", "scope_kind"])
        dummies = set(run.dummy_models)
        for row in table.to_pylist():
            if row["scope_kind"] != "overall" or row["estimator"] in found:
                continue
            name = str(row["estimator"])
            model = name[len(DUMMY_PREFIX) :] if name.startswith(DUMMY_PREFIX) else None
            found[name] = EstimatorInfo(
                name=name,
                label=str(row["label"]),
                kind=str(row["kind"]),
                oracle=bool(row["oracle"]),
                dummy=model is not None and model in dummies,
                probe=PROBE_TAG in name,
            )
    return tuple(found[n] for n in sorted(found))


def _single_run(path: Path) -> FigureSources:
    record: dict[str, Any] | None = None
    run_json = path / "run.json"
    if run_json.is_file():
        try:
            record = json.loads(run_json.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"{run_json}: unreadable run record ({exc})") from exc
    run_id = str(record["run_id"]) if record and record.get("run_id") else "run"
    run = _run_source(path, run_id, record)
    run = dataclasses.replace(run, design_point=0, replicate=0)
    return FigureSources(
        root=path,
        kind="run",
        runs=(run,),
        design_points=(DesignPoint(0, dict(run.levels), (run.run_id,)),),
        estimators=_estimators((run,)),
        aggregate_dir=None,
        batch_index=None,
        master_seed=run.seed,
        config_hash=run.config_hash,
        log_level="full" if run.has_full_logs else "summary",
    )


def _batch(path: Path) -> FigureSources:
    from thesisim.batch.executor import RUNS_DIR, done_runs, read_index

    index = read_index(path)
    records = done_runs(path)
    if not records:
        raise ConfigError(f"{path}: the batch has no completed run; nothing to plot")
    runs = tuple(
        _run_source(path / RUNS_DIR / str(r["run_id"]), str(r["run_id"]), r) for r in records
    )
    points = []
    for point in index.get("design_points", []):
        number = int(point["design_point"])
        ids = tuple(r.run_id for r in runs if r.design_point == number)
        if ids:
            points.append(DesignPoint(number, dict(point.get("levels") or {}), ids))
    aggregate = path / "aggregate"
    return FigureSources(
        root=path,
        kind="batch",
        runs=runs,
        design_points=tuple(points),
        estimators=_estimators(runs),
        aggregate_dir=aggregate.resolve() if (aggregate / "run_manifest.json").is_file() else None,
        batch_index=index,
        master_seed=_int_or_none(index.get("batch_master_seed")),
        config_hash=str(index.get("sweep_hash")) if index.get("sweep_hash") else None,
        log_level=str(index.get("log_level", "summary")),
    )


def load_sources(path: Path) -> FigureSources:
    """Describe a single run directory or a batch directory for figure generation.

    Args:
        path: A ``run_single`` output root, a batch run ``runs/<run_id>/``, or a batch
            directory (``batch_index.json``).

    Returns:
        The sources with capability flags; nothing is plotted or written.

    Raises:
        ConfigError: the path is neither, has no scored (evaluation) bundle, or the batch
            has no completed run.
    """
    path = Path(path).resolve()
    if not path.is_dir():
        raise ConfigError(f"{path}: not a directory")
    if (path / "batch_index.json").is_file():
        return _batch(path)
    return _single_run(path)
