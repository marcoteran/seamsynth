"""Shared non-overwriting engineering bundle transaction for later simulator stages."""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import yaml

from thesisim import __version__
from thesisim.core.config import ProjectConfig, save_project
from thesisim.core.errors import ConfigError, OutputExistsError
from thesisim.io.preview import CROSSING_LIMIT, SYNTHETIC, _git, _json, repository_root
from thesisim.io.publish import publish_directory


class EngineeringBundle:
    """Write config/source/environment provenance before a producer writes artifacts.

    Call finish only after all products succeed. Any exception leaves a visible
    .incomplete directory. Existing outputs and protected repository areas are
    rejected. Producers supply relative product paths and explicit source types.
    """

    def __init__(
        self,
        project: ProjectConfig,
        product: str,
        *,
        output_root: Path | None = None,
        run_id: str | None = None,
        command: str,
        extra_sources: tuple[Path, ...] = (),
    ) -> None:
        repo = repository_root()
        root = (output_root or repo / "data/thesisim" / project.project_name).resolve()
        if (
            root.is_relative_to(repo) and not root.is_relative_to(repo / "data/thesisim")
        ) or repo.is_relative_to(root):
            raise ConfigError("Repository outputs are restricted to data/thesisim")
        self.config_hash = project.computation_hash()
        self.identifier = (
            run_id
            or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_") + self.config_hash[:10]
        )
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", self.identifier):
            raise ConfigError("run_id must contain 1..96 letters, digits, underscores or hyphens")
        self.destination = root / self.identifier
        if self.destination.exists():
            raise OutputExistsError(f"{self.destination} exists; choose another run ID")
        self.commit = _git(repo, "rev-parse", "HEAD")
        self.dirty = bool(_git(repo, "status", "--porcelain"))
        sources = (
            sorted((repo / "04_codebase/src/thesisim").rglob("*.py"))
            + sorted((repo / "04_codebase/src/thesisim/presets").glob("*.yaml"))
            + [repo / "pyproject.toml"]
            + list(extra_sources)
        )
        hashes = {
            p.resolve().relative_to(repo).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        }
        try:
            root.mkdir(parents=True, exist_ok=True)
            self.path = Path(tempfile.mkdtemp(prefix=f".incomplete-{self.identifier}-", dir=root))
            save_project(project, self.path / "project.thesisim.yaml")
            _json(self.path / "source_hashes.json", hashes)
            _json(
                self.path / "environment.json",
                dict(
                    python=platform.python_version(),
                    platform=platform.platform(),
                    packages=sorted(
                        f"{d.metadata['Name']}=={d.version}"
                        for d in importlib.metadata.distributions()
                    ),
                ),
            )
        except OSError as exc:
            raise ConfigError(f"Cannot create engineering bundle: {exc}") from exc
        self.project, self.product, self.command = project, product, command
        self.finished = False

    def finish(
        self,
        *,
        summary: str,
        dataset: str,
        card: dict[str, object],
        manifest_extra: dict[str, object] | None = None,
    ) -> Path:
        """Hash every artifact and publish an explicitly unverified E0 manifest.

        ``manifest_extra`` adds producer-specific records (for example the S4 leakage
        guard). It cannot replace a standard manifest key; when omitted, the manifest is
        byte-identical to earlier producers'.
        """
        if self.finished:
            raise OutputExistsError("Bundle already published")
        for relative in (summary, dataset):
            path = (self.path / relative).resolve()
            if not path.is_relative_to(self.path.resolve()) or not path.is_file():
                raise ConfigError("Bundle summary and dataset must name existing internal files")
        payload = {
            **card,
            "dataset_id": self.identifier,
            "generator_version": __version__,
            "product": self.product,
            "config_hash": self.config_hash,
            "config_path": "project.thesisim.yaml",
            "git_commit": self.commit,
            "evidence_label": "E0",
            "statements": [SYNTHETIC, CROSSING_LIMIT],
        }
        with (self.path / "data_card.yaml").open("x", encoding="utf-8", newline="\n") as handle:
            yaml.safe_dump(payload, handle, sort_keys=True, allow_unicode=True)
        hashes = {
            p.relative_to(self.path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(self.path.rglob("*"))
            if p.is_file()
        }
        manifest: dict[str, object] = {
            "experiment_id": "",
            "research_question": "",
            "dataset": {
                "name": self.product,
                "version": __version__,
                "sha256": hashes[dataset],
                "path": dataset,
            },
            "seed": self.project.run_seed,
            "survey_seed": self.project.survey_seed,
            "config_path": "project.thesisim.yaml",
            "command": self.command,
            "env_lockfile": "environment.json",
            "git_commit": self.commit,
            "git_dirty": self.dirty,
            "metrics_path": summary,
            "figures": [p for p in hashes if p.endswith((".png", ".svg", ".pdf"))],
            "evidence_label": "E0",
            "evidence_target": "E0",
            "verified": False,
            "synthetic": True,
            "registered_experiment": False,
            "limitations": "Uncalibrated engineering output; no scientific evidence promotion; "
            + CROSSING_LIMIT,
            "artifact_hashes": hashes,
        }
        if manifest_extra:
            clash = sorted(set(manifest_extra) & set(manifest))
            if clash:
                raise ConfigError(f"manifest_extra cannot replace standard keys {clash}")
            manifest = {**manifest, **manifest_extra}
        _json(self.path / "run_manifest.json", manifest)
        if self.destination.exists():
            raise OutputExistsError("Destination appeared during bundle generation")
        try:
            publish_directory(self.path, self.destination)
        except OSError as exc:
            raise ConfigError(
                f"Cannot publish bundle; incomplete artifacts retained: {exc}"
            ) from exc
        self.finished = True
        return self.destination
