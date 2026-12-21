"""Read-only external-data descriptive comparison; no fitting or equivalence test."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from shapely import Point
from thesisloc.data.public_datasets import parse_magnetic_trajectory

from thesisim.core.errors import ConfigError
from thesisim.core.rng import RandomStreams
from thesisim.io.bundle import EngineeringBundle
from thesisim.io.preview import _json, repository_root
from thesisim.magnetic.field import MagneticField
from thesisim.magnetic.project import MagneticProject
from thesisim.rf.propagation import FloatArray
from thesisim.world.composition import compose_world
from thesisim.world.geometry import free_space


def magnetic_components(sensor: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return magnitude, horizontal and signed-up proxies from UJI's ten fields.

    First result uses the Android getOrientation convention for pitch and roll:
    up dot device vector=(-sin(roll)cos(pitch),-sin(pitch),cos(roll)cos(pitch)).
    It is a convention-conditional tilt estimate, not measured gravity. Second
    result preserves the historical thesis feature formula for explicit comparison.
    No canonical preprocessing or frozen scientific artifact is modified.
    """
    values = np.asarray(sensor, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 10 or not np.isfinite(values).all():
        raise ConfigError("Magnetic captures need ten finite timestamp/sensor fields")
    magnetic = values[:, 1:4]
    pitch, roll = np.deg2rad(values[:, 8]), np.deg2rad(values[:, 9])
    magnitude = np.linalg.norm(magnetic, axis=1)
    android_up = (
        -magnetic[:, 0] * np.sin(roll) * np.cos(pitch)
        - magnetic[:, 1] * np.sin(pitch)
        + magnetic[:, 2] * np.cos(roll) * np.cos(pitch)
    )
    legacy_up = (
        -magnetic[:, 0] * np.sin(pitch)
        + magnetic[:, 1] * np.sin(roll) * np.cos(pitch)
        + magnetic[:, 2] * np.cos(roll) * np.cos(pitch)
    )

    def components(vertical: FloatArray) -> FloatArray:
        return np.column_stack(
            (
                magnitude,
                np.sqrt(np.maximum(magnitude * magnitude - vertical * vertical, 0)),
                vertical,
            )
        )

    return components(android_up), components(legacy_up)


def distribution_summary(
    values: FloatArray, source: str, evidence_label: str
) -> list[dict[str, object]]:
    """Describe row-weighted distributions without treating captures as independent trials."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not len(values) or not np.isfinite(values).all():
        raise ConfigError("Distribution summary needs a nonempty finite N x 3 matrix")
    rows = []
    for i, name in enumerate(("magnitude", "horizontal", "vertical_up")):
        column = values[:, i]
        quantiles = np.quantile(column, [0, 0.05, 0.5, 0.95, 1])
        rows.append(
            {
                "source": source,
                "evidence_label": evidence_label,
                "component": name,
                "unit": "uT",
                "sample_count": len(values),
                "mean": float(column.mean()),
                "std_population": float(column.std()),
                "minimum": float(quantiles[0]),
                "p05": float(quantiles[1]),
                "median": float(quantiles[2]),
                "p95": float(quantiles[3]),
                "maximum": float(quantiles[4]),
            }
        )
    return rows


def compare_magnetic_archive(
    project: MagneticProject,
    archive: Path,
    *,
    output_root: Path | None = None,
    run_id: str | None = None,
) -> Path:
    """Verify canonical archive checksum and publish a separate E0 engineering report.

    Published real observations are reference-only E1 in this non-canonical
    comparison; no evidence label in the thesis registry is changed. Sensor data
    are never mixed into a synthetic raw table, nor used to tune any parameter.
    """
    repo = repository_root()
    manifest_path = repo / "08_evidence/manifests/ujiindoorloc_mag.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    try:
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    except OSError as exc:
        raise ConfigError(f"Cannot read UJI archive: {exc}") from exc
    if digest != manifest["sha256"]:
        raise ConfigError("UJI archive checksum differs from canonical manifest")
    world = compose_world(project.world)
    spacing = project.magnetic.comparison_spacing.value
    points = []
    for building in world.buildings:
        space = free_space(building, world.config.office.body_radius.value)
        xmin, ymin, xmax, ymax = space.bounds
        nx, ny = math.ceil((xmax - xmin) / spacing), math.ceil((ymax - ymin) / spacing)
        if nx * ny > 100000:
            raise ConfigError("Magnetic comparison grid exceeds 100000-point guard")
        for y in np.arange(ymin + spacing / 2, ymax, spacing):
            for x in np.arange(xmin + spacing / 2, xmax, spacing):
                if space.covers(Point(x, y)):
                    points.append((x, y, project.magnetic.comparison_height.value))
    if not points:
        raise ConfigError("Magnetic comparison grid has no walkable points")
    field = MagneticField(world, project.magnetic, RandomStreams(project.run_seed))
    synthetic = field.at(np.array(points), 0.0, np.ones(len(points)))
    synthetic_components = np.column_stack(
        (
            np.linalg.norm(synthetic, axis=1),
            np.linalg.norm(synthetic[:, :2], axis=1),
            synthetic[:, 2],
        )
    )
    bundle = EngineeringBundle(
        project,
        "magnetic descriptive domain comparison",
        output_root=output_root,
        run_id=run_id,
        command=f"thesisim magnetic compare {archive}",
        extra_sources=(repo / "04_codebase/src/thesisloc/data/public_datasets.py", manifest_path),
    )
    parsed: dict[str, list[FloatArray]] = {"train": [], "test": []}
    counts = {"train": 0, "test": 0}
    with (
        zipfile.ZipFile(archive) as z,
        tempfile.TemporaryDirectory(prefix="parse-", dir=bundle.path) as temporary,
    ):
        for i, name in enumerate(sorted(n for n in z.namelist() if n.endswith(".txt"))):
            # Never extract archive paths. Each file gets a fresh generated local name.
            path = Path(temporary) / f"capture_{i}.txt"
            with path.open("xb") as handle:
                handle.write(z.read(name))
            values, _ = parse_magnetic_trajectory(path)
            split = "test" if "/tests/" in name else "train"
            parsed[split].append(np.asarray(values, dtype=np.float64))
            counts[split] += 1
    if counts != {"train": 270, "test": 11}:
        raise ConfigError("UJI archive trajectory counts differ from canonical manifest")
    rows = distribution_summary(synthetic_components, "synthetic_world_grid", "E0")
    plot_values = {"synthetic": synthetic_components}
    disagreements = {}
    for split in ("train", "test"):
        captures = np.vstack(parsed[split])
        android, legacy = magnetic_components(captures)
        rows += distribution_summary(android, f"UJI_{split}_android_tilt_proxy", "E1")
        rows += distribution_summary(legacy, f"UJI_{split}_legacy_feature_proxy", "E1")
        plot_values[f"UJI {split} (tilt proxy)"] = android
        disagreements[split] = float(np.max(abs(android[:, 2] - legacy[:, 2])))
    _json(
        bundle.path / "summary.json",
        {
            "rows": rows,
            "reference_archive_sha256": digest,
            "reference_source": manifest["source_record"],
            "reference_license": manifest["license"],
            "reference_trajectory_counts": counts,
            "synthetic_reference": field.reference.model_dump(mode="json"),
            "max_absolute_vertical_proxy_difference_ut": disagreements,
            "fitted_parameters": [],
            "interpretation": "Descriptive domain mismatch only; no equivalence, accuracy, causal or confirmatory inference",
        },
    )
    np.savez(
        bundle.path / "synthetic_grid.npz", position_enu_m=np.array(points), field_enu_ut=synthetic
    )
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 4))
    FigureCanvasAgg(figure)
    for i, title in enumerate(
        ("Magnitude", "Horizontal (tilt proxy for UJI)", "Vertical up (tilt proxy for UJI)")
    ):
        axis = figure.add_subplot(1, 3, i + 1)
        for name, values in plot_values.items():
            axis.hist(values[:, i], bins=50, density=True, histtype="step", label=name)
        axis.set(title=title, xlabel="microtesla", ylabel="Density")
    figure.axes[-1].legend(fontsize=7)
    figure.suptitle(
        "Synthetic E0 vs published UJI reference: descriptive only, no fitted parameters"
    )
    figure.tight_layout()
    figure.savefig(bundle.path / "distributions.png", dpi=150)
    report = [
        "# Magnetic descriptive comparison",
        "",
        "Synthetic engineering QA only. No equivalence or field-calibration claim.",
        "",
        "UJI reference captures retain their published provenance. Counts are row-weighted, not independent inference units.",
        "",
        "Android tilt reconstruction and the legacy thesis feature formula differ; both are reported. Neither is measured gravity.",
        "",
        "Different countries, dates, devices, spaces and sample designs prevent a like-for-like accuracy comparison.",
        "",
        "| Source | Component | n | Median (uT) | p05-p95 (uT) | Label |",
        "|---|---|---:|---:|---:|---|",
    ]
    report.extend(
        f"| {r['source']} | {r['component']} | {r['sample_count']} | {r['median']:.3f} | {r['p05']:.3f}-{r['p95']:.3f} | {r['evidence_label']} |"
        for r in rows
    )
    report += [
        "",
        "See summary.json for full statistics and provenance. No raw real observations are copied into synthetic_grid.npz.",
    ]
    (bundle.path / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return bundle.finish(
        summary="summary.json",
        dataset="synthetic_grid.npz",
        card={
            "reference_dataset": {
                "name": manifest["name"],
                "sha256": digest,
                "license": manifest["license"],
                "source": manifest["source_record"],
            },
            "reference_data_status": "Published real data; E1 external reference in this non-canonical comparison, no canonical label change",
            "synthetic_data_status": "E0 uncalibrated world grid",
            "units": "microtesla",
            "limitations": "Tilt components are convention-dependent proxies; domains/sampling differ; no fitting or statistical equivalence test",
        },
    )
