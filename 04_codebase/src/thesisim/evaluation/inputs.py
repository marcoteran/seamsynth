"""Hash-verified S5 inputs: one estimation bundle, its sensor bundle and its model bundle.

Every artifact is read only after its SHA-256 matches its own bundle manifest, and the
bundles must belong together: the estimation manifest names the SHA-256 of the sensor log
and (when models were used) of the model outputs it consumed. S5 is the stage that may read
truth; it reads ``truth_log.parquet`` of the same sensor bundle and nothing else hidden.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import yaml

from thesisim.core.errors import ConfigError
from thesisim.evaluation.metrics import Truth
from thesisim.models.sensor_log import verified_artifact
from thesisim.sensors.faults import FaultRule


@dataclass(frozen=True, slots=True)
class SourceBundle:
    """Identity of one source bundle: name, manifest and data card."""

    path: Path
    manifest: dict[str, Any]
    card: dict[str, Any]

    @property
    def name(self) -> str:
        return self.path.name


@dataclass(frozen=True, slots=True)
class EvaluationInputs:
    """Everything S5 scores, with the hashes that tie it to its sources."""

    estimation: SourceBundle
    sensors: SourceBundle
    models: SourceBundle | None
    outputs: dict[str, list[Any]]
    specs: dict[str, Any]
    detectors: dict[str, list[Any]]
    timing: dict[str, Any]
    truth: Truth
    sensor_project: dict[str, Any]
    hashes: dict[str, str]


def _bundle(path: Path) -> SourceBundle:
    path = path.resolve()
    try:
        manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(
            f"{path}: not a published bundle (no readable run_manifest.json)"
        ) from exc
    if manifest.get("evidence_label") != "E0" or manifest.get("synthetic") is not True:
        raise ConfigError(f"{path}: S5 scores only E0 synthetic thesisim bundles")
    card_path, _ = verified_artifact(path, "data_card.yaml")
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    return SourceBundle(path, manifest, card if isinstance(card, dict) else {})


def _json(bundle: Path, name: str) -> tuple[Any, str]:
    path, digest = verified_artifact(bundle, name)
    return json.loads(path.read_text(encoding="utf-8")), digest


def load_truth(sensor_bundle: Path) -> tuple[Truth, str]:
    """Horizontal body position, segment label and route distance from the truth log."""
    path, digest = verified_artifact(sensor_bundle, "truth_log.parquet")
    table = pq.read_table(
        path, columns=["time_s", "body_position_enu_m", "segment_label", "route_distance_m"]
    )
    position = np.asarray(table.column("body_position_enu_m").to_pylist(), dtype=np.float64)
    labels = table.column("segment_label").to_pylist()
    if any(s is None for s in labels):
        raise ConfigError(f"{path}: every truth sample needs a segment label")
    truth = Truth(
        time_s=table.column("time_s").to_numpy().astype(np.float64),
        xy=position[:, :2].copy(),
        segment=tuple(str(s) for s in labels),
        route_m=table.column("route_distance_m").to_numpy().astype(np.float64),
    )
    return truth, digest


def scripted_dropouts(project: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Time-windowed ``hard``/``intermittent`` fault rules as dropout events.

    Returns the events (``thesisloc`` dropout-event dictionaries) and the IDs of rules that
    cannot become a time window (zone-only rules), which reports list as not scored.
    """
    events: list[dict[str, Any]] = []
    zone_only: list[str] = []
    for raw in project.get("faults") or ():
        rule = FaultRule.model_validate_json(json.dumps(raw))
        if rule.mode not in ("hard", "intermittent"):
            continue
        if rule.start is None or rule.end is None:
            zone_only.append(rule.id)
            continue
        channel = rule.sensor_id + (f"/{rule.channel_id}" if rule.channel_id else "")
        events.append(
            dict(
                channel=f"{rule.id} ({channel})",
                mode=rule.mode,
                onset_s=rule.start.value,
                duration_s=rule.end.value - rule.start.value,
            )
        )
    events.sort(key=lambda e: (e["onset_s"], e["channel"]))
    return events, sorted(zone_only)


def provenance_counts(value: Any) -> dict[str, int]:
    """Count declared provenance records and how many are unverified, by kind."""
    counts: dict[str, int] = {}

    def walk(item: Any) -> None:
        if isinstance(item, dict):
            prov = item.get("provenance")
            if isinstance(prov, dict) and "kind" in prov:
                counts["parameters"] = counts.get("parameters", 0) + 1
                if not prov.get("verified", False):
                    counts["unverified"] = counts.get("unverified", 0) + 1
                    key = f"unverified_{prov['kind']}"
                    counts[key] = counts.get(key, 0) + 1
            for v in item.values():
                walk(v)
        elif isinstance(item, list):
            for v in item:
                walk(v)

    walk(value)
    return dict(sorted(counts.items()))


def load_inputs(
    estimation_bundle: Path, sensor_bundle: Path, model_bundle: Path | None = None
) -> EvaluationInputs:
    """Verify and load one run's S4 outputs, its truth and the provenance of both."""
    est = _bundle(estimation_bundle)
    sen = _bundle(sensor_bundle)
    _, sensor_log_sha = verified_artifact(sen.path, "sensor_log.parquet")
    expected = est.manifest.get("source_sensor_log_sha256")
    if expected != sensor_log_sha:
        raise ConfigError(
            f"{sen.path}: its sensor log ({sensor_log_sha}) is not the one the estimation "
            f"bundle consumed ({expected})"
        )
    hashes = {"sensor_log.parquet": sensor_log_sha}
    mod: SourceBundle | None = None
    model_sha = est.manifest.get("source_model_outputs_sha256")
    if model_sha is not None:
        if model_bundle is None:
            raise ConfigError(
                f"{est.path} consumed model outputs {model_sha}; pass that model bundle"
            )
        mod = _bundle(model_bundle)
        _, digest = verified_artifact(mod.path, "model_outputs.parquet")
        if digest != model_sha:
            raise ConfigError(f"{mod.path}: model outputs {digest} differ from {model_sha}")
        hashes["model_outputs.parquet"] = digest
    elif model_bundle is not None:
        raise ConfigError(f"{est.path} consumed no model outputs; do not pass a model bundle")
    out_path, hashes["estimator_outputs.parquet"] = verified_artifact(
        est.path, "estimator_outputs.parquet"
    )
    outputs = pq.read_table(out_path).to_pydict()
    det_path, hashes["detector_outputs.parquet"] = verified_artifact(
        est.path, "detector_outputs.parquet"
    )
    detectors = pq.read_table(
        det_path, columns=["detector", "kind", "time_s", "label", "posterior_kind"]
    ).to_pydict()
    specs, hashes["estimator_specs.json"] = _json(est.path, "estimator_specs.json")
    timing, hashes["estimator_timing.json"] = _json(est.path, "estimator_timing.json")
    truth, hashes["truth_log.parquet"] = load_truth(sen.path)
    project_path, hashes["sensor project.thesisim.yaml"] = verified_artifact(
        sen.path, "project.thesisim.yaml"
    )
    sensor_project = yaml.safe_load(project_path.read_text(encoding="utf-8"))
    oracle = set(est.manifest.get("oracle_arms") or ())
    for name, flag in zip(outputs["estimator"], outputs["oracle"], strict=True):
        if flag != (name in oracle):
            raise ConfigError(f"{est.path}: oracle flag of {name!r} disagrees with the manifest")
    return EvaluationInputs(
        estimation=est,
        sensors=sen,
        models=mod,
        outputs=outputs,
        specs=specs,
        detectors=detectors,
        timing=timing,
        truth=truth,
        sensor_project=sensor_project if isinstance(sensor_project, dict) else {},
        hashes=dict(sorted(hashes.items())),
    )
