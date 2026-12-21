"""Static survey geometry and leakage-aware group splits, independent of RF draws."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Literal, Self

import numpy as np
from pydantic import Field, model_validator
from shapely import Point, contains_xy

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.rng import RandomStreams
from thesisim.world.composition import World
from thesisim.world.geometry import Identifier
from thesisim.world.materials import quantity


class SurveyPoint(ConfigModel):
    """Stable synthetic reference location, ENU meters; no implicit geographic CRS."""

    id: Identifier
    position_enu_m: tuple[float, float, float]
    provenance: Provenance


class SurveyDesign(ConfigModel):
    """Static grid/random/custom survey; continuous walks use a separate scheduler."""

    method: Literal["grid", "random", "custom", "walk_survey"] = "grid"
    spacing: PhysicalParameter
    height: PhysicalParameter
    random_count: int = Field(default=100, ge=1, le=10000)
    custom: tuple[SurveyPoint, ...] = Field(default=(), max_length=10000)

    @model_validator(mode="after")
    def validate_parameters(self) -> Self:
        """Require supported units, bounded grids and an unambiguous custom source."""
        if not 0.25 <= quantity(self.spacing, "m", positive=True) <= 5:
            raise ValueError("Survey spacing must be in [0.25, 5] m")
        quantity(self.height, "m", positive=True)
        if (self.method == "custom") != bool(self.custom):
            raise ValueError("Provide custom points if and only if method is custom")
        if len({p.id for p in self.custom}) != len(self.custom):
            raise ValueError("Custom reference IDs must be unique")
        if len({p.position_enu_m for p in self.custom}) != len(self.custom):
            raise ValueError("Duplicate reference coordinates are not independent points")
        if any(p.position_enu_m[2] <= 0 for p in self.custom):
            raise ValueError("Survey reference heights must be positive")
        return self


class SplitConfig(ConfigModel):
    """Split complete groups, with an explicit generalization target and no row shuffling."""

    method: Literal["spatial_block", "reference_point", "device", "session"] = "spatial_block"
    block_size: PhysicalParameter
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)

    @model_validator(mode="after")
    def validate_parameters(self) -> Self:
        """At least one group is required for every positive split fraction."""
        quantity(self.block_size, "m", positive=True)
        if any(f < 0 or f > 1 for f in self.fractions) or not math.isclose(
            sum(self.fractions), 1, abs_tol=1e-12
        ):
            raise ValueError("Train/validation/test fractions must be nonnegative and sum to one")
        return self


def reference_points(
    world: World, design: SurveyDesign, streams: RandomStreams
) -> tuple[SurveyPoint, ...]:
    """Generate body-clear static points; reject invalid imports and excessive resources.

    Grid origin is the global ENU origin, not a geometry-dependent corner.
    Random rejection sampling is uniform over the exact body-clear polygon union.
    The deterministic draw cap errors rather than filling with biased centroids.
    """
    if design.method == "walk_survey":
        raise ConfigError("walk_survey requires the continuous motion planner")
    space = world.free_space()
    if space.is_empty:
        raise ConfigError("Survey has no walkable reference space")
    if design.method == "custom":
        if any(not space.covers(Point(p.position_enu_m[:2])) for p in design.custom):
            raise ConfigError("Custom reference point is outside body-clear walkable space")
        return design.custom
    xmin, ymin, xmax, ymax = space.bounds
    if design.method == "grid":
        spacing = design.spacing.value
        nx = math.floor(xmax / spacing) - math.ceil(xmin / spacing) + 1
        ny = math.floor(ymax / spacing) - math.ceil(ymin / spacing) + 1
        if nx * ny > 1_000_000:
            raise ConfigError("Survey grid exceeds one million candidates; increase spacing")
        xx, yy = np.meshgrid(
            np.arange(math.ceil(xmin / spacing), math.floor(xmax / spacing) + 1) * spacing,
            np.arange(math.ceil(ymin / spacing), math.floor(ymax / spacing) + 1) * spacing,
        )
        xy = np.column_stack((xx.ravel(), yy.ravel()))
        xy = xy[contains_xy(space, xy[:, 0], xy[:, 1])]
    else:
        rng = streams.generator("survey/reference_points")
        accepted: list[tuple[float, float]] = []
        for _ in range(1000):
            trial = rng.uniform((xmin, ymin), (xmax, ymax), size=(1024, 2))
            accepted.extend(
                map(tuple, trial[contains_xy(space, trial[:, 0], trial[:, 1])].tolist())
            )
            if len(accepted) >= design.random_count:
                break
        if len(accepted) < design.random_count:
            raise ConfigError("Uniform survey rejection sampler exhausted its draw budget")
        xy = np.asarray(accepted[: design.random_count])
    if not 1 <= len(xy) <= 10000:
        raise ConfigError("Survey must contain 1..10000 reference points; revise spacing")
    provenance = Provenance(
        kind="declared_assumption",
        note=f"Synthetic {design.method} body-clear survey; ENU meters, not acquisition",
    )
    return tuple(
        SurveyPoint(
            id=f"rp_{i:05d}",
            position_enu_m=(float(x), float(y), design.height.value),
            provenance=provenance,
        )
        for i, (x, y) in enumerate(xy)
    )


def group_key(point: SurveyPoint, config: SplitConfig, device_id: str, session_id: str) -> str:
    """Define the inference holdout unit; spatial blocks are anchored at ENU zero."""
    if config.method == "spatial_block":
        return "block_{}_{}".format(
            *(math.floor(v / config.block_size.value) for v in point.position_enu_m[:2])
        )
    if config.method == "reference_point":
        return point.id
    return device_id if config.method == "device" else session_id


def split_groups(
    groups: tuple[str, ...], config: SplitConfig, streams: RandomStreams
) -> dict[str, str]:
    """Seeded group assignment with largest-remainder counts and nonempty active splits.

    All observations sharing a group stay together. Spatial blocking does not
    promise a guard distance across neighboring block edges; correlated fields
    can still cross those edges. Device/session holdout reuses physical locations.
    """
    unique = sorted(set(groups))
    active = [i for i, fraction in enumerate(config.fractions) if fraction > 0]
    if len(unique) < len(active):
        raise ConfigError("Too few independent groups for the requested nonempty splits")
    counts = np.zeros(3, dtype=int)
    counts[active] = 1
    remaining = len(unique) - len(active)
    target = remaining * np.asarray(config.fractions)
    counts += np.floor(target).astype(int)
    for i in sorted(active, key=lambda j: (-(target[j] - math.floor(target[j])), j))[
        : len(unique) - int(counts.sum())
    ]:
        counts[i] += 1
    order = streams.generator("survey/splits").permutation(len(unique))
    labels = np.repeat(["train", "validation", "test"], counts)
    return {unique[int(index)]: str(label) for index, label in zip(order, labels, strict=True)}


def import_points(path: Path) -> tuple[SurveyPoint, ...]:
    """Read CSV id/east_m/north_m/up_m or explicitly local-ENU GeoJSON Points.

    GeoJSON must declare thesisim_frame='ENU_m'; RFC geographic coordinates are
    rejected rather than silently interpreted as meters. Imported contents are
    embedded in saved config and source SHA-256 is retained in provenance.
    """
    try:
        raw = path.read_bytes()
        if len(raw) > 10_000_000:
            raise ConfigError("Reference import exceeds 10 MB")
        source = Provenance(
            kind="declared_assumption",
            reference=str(path),
            note=f"Imported local ENU point design; sha256={hashlib.sha256(raw).hexdigest()}; not verified acquisition",
        )
        if path.suffix.lower() == ".csv":
            rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
            result = tuple(
                SurveyPoint(
                    id=row["id"],
                    position_enu_m=(
                        float(row["east_m"]),
                        float(row["north_m"]),
                        float(row["up_m"]),
                    ),
                    provenance=source,
                )
                for row in rows
            )
        else:
            data = json.loads(raw)
            if data.get("type") != "FeatureCollection" or data.get("thesisim_frame") != "ENU_m":
                raise ConfigError("GeoJSON survey must explicitly declare thesisim_frame=ENU_m")
            result_list = []
            for feature in data["features"]:
                if feature["geometry"]["type"] != "Point":
                    raise ConfigError("Survey GeoJSON only accepts Point geometry")
                result_list.append(
                    SurveyPoint(
                        id=feature["properties"]["id"],
                        position_enu_m=tuple(feature["geometry"]["coordinates"]),
                        provenance=source,
                    )
                )
            result = tuple(result_list)
        if not 1 <= len(result) <= 10000:
            raise ConfigError("Reference import requires 1..10000 points")
        return result
    except (OSError, UnicodeError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ConfigError(f"Invalid reference-point import {path}: {exc}") from exc
