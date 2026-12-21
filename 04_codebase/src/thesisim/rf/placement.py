"""Deterministic radio placement over finite, explicitly sampled candidate sets."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from importlib.resources import files
from typing import Literal, Self

import numpy as np
import yaml
from pydantic import Field, model_validator
from shapely import Point

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter
from thesisim.rf.config import Band, Transmitter, signed_quantity
from thesisim.rf.propagation import FloatArray, PropagationModel, receiver_points
from thesisim.world.composition import World
from thesisim.world.geometry import Identifier, free_space
from thesisim.world.materials import quantity


class PlacementConfig(ConfigModel):
    """Per-building layout and synthetic radio defaults; counts are per technology."""

    strategy: Literal["corners", "uniform_grid", "max_coverage", "min_gdop", "manual"]
    ble_count: int = Field(ge=0, le=128)
    wifi_count: int = Field(ge=0, le=128)
    wifi_band: Band
    height: PhysicalParameter
    receiver_height: PhysicalParameter
    spacing: PhysicalParameter
    reference_rss: PhysicalParameter
    transmit_power: PhysicalParameter
    ble_interval: PhysicalParameter
    wifi_interval: PhysicalParameter
    sensitivity: PhysicalParameter
    coverage_k: int = Field(ge=1, le=128)
    antenna_heading: PhysicalParameter
    antenna_exponent: PhysicalParameter
    antenna_back_loss: PhysicalParameter
    manual: tuple[Transmitter, ...] = ()

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Reject invalid units and unrepresentable placement counts before geometry."""
        for parameter in (self.height, self.receiver_height, self.spacing):
            quantity(parameter, "m", positive=True)
        for parameter in (self.reference_rss, self.transmit_power, self.sensitivity):
            signed_quantity(parameter, "dBm")
        for parameter in (self.ble_interval, self.wifi_interval):
            quantity(parameter, "s", positive=True)
        signed_quantity(self.antenna_heading, "rad")
        quantity(self.antenna_exponent, "1")
        quantity(self.antenna_back_loss, "dB")
        if self.strategy != "manual" and self.manual:
            raise ValueError("Manual radios require strategy=manual")
        return self


class BuildingPlacement(ConfigModel):
    """Optional layout override for one named building."""

    building_id: Identifier
    placement: PlacementConfig


class RadioLayout(ConfigModel):
    """Shared defaults, per-building overrides and explicit external ambient radios."""

    default: PlacementConfig
    overrides: tuple[BuildingPlacement, ...] = ()
    ambient: tuple[Transmitter, ...] = ()

    @model_validator(mode="after")
    def unique_overrides(self) -> Self:
        """Require unique building overrides and genuinely external ambient metadata."""
        ids = [entry.building_id for entry in self.overrides]
        if len(ids) != len(set(ids)):
            raise ValueError("Building placement overrides must be unique")
        if any(tx.building_id is not None or tx.mounting != "ambient" for tx in self.ambient):
            raise ValueError("Ambient radios need null building_id and ambient mounting")
        return self


def default_layout() -> RadioLayout:
    """Load four BLE plus four Wi-Fi radios per building and zero ambient radios."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("radios.yaml").read_text("utf-8"))
    return RadioLayout.model_validate_json(json.dumps(raw))


def geometric_dop(tx_points: FloatArray, rx_points: FloatArray) -> FloatArray:
    """Return horizontal range GDOP sqrt(trace((H.T H)^-1)), unitless.

    Height is known; there is no clock-bias state. All ranges have equal unit
    variance. This is geometry-only, not RSS positioning uncertainty. Singular
    or coincident-only geometries return infinity, without a hidden ridge.
    """
    transmitters, receivers = receiver_points(tx_points), receiver_points(rx_points)
    delta = transmitters[None, :, :] - receivers[:, None, :]
    distance = np.linalg.norm(delta, axis=2)
    h = np.zeros((*distance.shape, 2))
    np.divide(delta[:, :, :2], distance[:, :, None], out=h, where=distance[:, :, None] > 0)
    gram = np.einsum("nki,nkj->nij", h, h)
    eigen = np.linalg.eigvalsh(gram)
    valid = eigen[:, 0] > 1e-12 * np.maximum(eigen[:, 1], 1.0)
    result = np.full(len(receivers), np.inf)
    result[valid] = np.sqrt(np.sum(1 / eigen[valid], axis=1))
    return result


def _radio(
    config: PlacementConfig,
    building: str,
    tech: Literal["ble", "wifi"],
    index: int,
    xy: tuple[float, float],
) -> Transmitter:
    name = f"{building}_{tech}_{index:03d}"
    digest = hashlib.sha256(name.encode()).digest()
    mac = ":".join(f"{v:02x}" for v in bytes([2]) + digest[:5])
    return Transmitter(
        id=name,
        building_id=building,
        technology=tech,
        position_enu_m=(*xy, config.height.value),
        position_provenance=config.height.provenance,
        band="2.4GHz" if tech == "ble" else config.wifi_band,
        channels=(37, 38, 39) if tech == "ble" else (1,) if config.wifi_band == "2.4GHz" else (36,),
        reference_rss=config.reference_rss,
        transmit_power=config.transmit_power,
        interval=config.ble_interval if tech == "ble" else config.wifi_interval,
        mounting="ceiling",
        uuid=str(uuid.uuid5(uuid.NAMESPACE_URL, "thesisim/synthetic/" + name))
        if tech == "ble"
        else None,
        major=0 if tech == "ble" else None,
        minor=index if tech == "ble" else None,
        bssid=mac if tech == "wifi" else None,
        ssid="thesisim_SYNTHETIC_" + building if tech == "wifi" else None,
        antenna_heading=config.antenna_heading,
        antenna_exponent=config.antenna_exponent,
        antenna_back_loss=config.antenna_back_loss,
    )


def _select(
    config: PlacementConfig,
    candidates: FloatArray,
    receivers: FloatArray,
    building: str,
    tech: Literal["ble", "wifi"],
    count: int,
    model: PropagationModel,
    world: World,
) -> list[int]:
    if count > len(candidates):
        raise ConfigError(
            f"{building}: {count} radios exceed {len(candidates)} placement candidates"
        )
    if count == 0:
        return []
    lo, hi = candidates[:, :2].min(axis=0), candidates[:, :2].max(axis=0)
    selected: list[int] = []
    if config.strategy in ("corners", "uniform_grid"):
        if config.strategy == "corners":
            corners = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
            # Four radios reproduce corner placement; other counts sample the perimeter.
            targets = []
            for i in range(count):
                side, fraction = divmod(4 * i / count, 1)
                a, b = corners[int(side)], corners[(int(side) + 1) % 4]
                targets.append(a + (b - a) * fraction)
        else:
            cols = math.ceil(
                math.sqrt(count * max(hi[0] - lo[0], 1e-12) / max(hi[1] - lo[1], 1e-12))
            )
            cols = min(cols, count)
            rows = math.ceil(count / cols)
            targets = [
                lo + (hi - lo) * np.array([(i + 0.5) / cols, (j + 0.5) / rows])
                for j in range(rows)
                for i in range(cols)
            ][:count]
        for target in targets:
            order = np.argsort(np.sum((candidates[:, :2] - target) ** 2, axis=1), kind="stable")
            selected.append(next(int(i) for i in order if i not in selected))
        return selected
    coverage = []
    if config.strategy == "max_coverage":
        for i, point in enumerate(candidates):
            radio = _radio(config, building, tech, i, (float(point[0]), float(point[1])))
            coverage.append(
                model.mean_rss_dbm(radio, receivers, world, radio.band) >= config.sensitivity.value
            )
    for _ in range(count):
        best: tuple[float, ...] | None = None
        chosen = -1
        for i in range(len(candidates)):
            if i in selected:
                continue
            ids = selected + [i]
            score: tuple[float, ...]
            if config.strategy == "max_coverage":
                counts = np.sum(np.array(coverage)[ids], axis=0)
                score = (
                    float(np.sum(counts >= config.coverage_k)),
                    float(np.minimum(counts, config.coverage_k).sum()),
                )
            else:
                gdop = geometric_dop(candidates[ids], receivers)
                finite = np.isfinite(gdop)
                # Prefer estimability, then actual mean GDOP; first anchor uses spread.
                score = (
                    float(finite.sum()),
                    -float(gdop[finite].sum()),
                    float(np.linalg.norm(candidates[i, :2] - receivers[:, :2].mean(axis=0))),
                )
            if best is None or score > best:
                best, chosen = score, i
        selected.append(chosen)
    return selected


def place_transmitters(
    world: World, layout: RadioLayout, model: PropagationModel
) -> tuple[Transmitter, ...]:
    """Generate deterministic ceiling radios, or validate explicit manual placements.

    Optimization is greedy over a finite grid, not a global optimum. Candidate
    and QA receiver grids share XY coordinates in body-clear free space. Radio
    heights differ from receiver heights. Resource caps reject excessive grids.
    """
    overrides = {entry.building_id: entry.placement for entry in layout.overrides}
    buildings = {building.id: building for building in world.buildings}
    if overrides.keys() - buildings.keys():
        raise ConfigError("Unknown building placement override")
    result: list[Transmitter] = []
    for building in world.buildings:
        config = overrides.get(building.id, layout.default)
        if config.strategy == "manual":
            if (
                sum(t.technology == "ble" for t in config.manual) != config.ble_count
                or sum(t.technology == "wifi" for t in config.manual) != config.wifi_count
            ):
                raise ConfigError("Manual radio counts do not match configured BLE/Wi-Fi counts")
            for radio in config.manual:
                if radio.building_id != building.id or not building.footprint.shape().covers(
                    Point(radio.position_enu_m[:2])
                ):
                    raise ConfigError("Manual radio must belong to and lie inside its building")
            result.extend(config.manual)
            continue
        space = free_space(building, world.config.office.body_radius.value)
        if space.is_empty:
            raise ConfigError("No free space for transmitter placement")
        xmin, ymin, xmax, ymax = space.bounds
        spacing = config.spacing.value
        nx, ny = (
            max(1, math.ceil((xmax - xmin) / spacing)),
            max(1, math.ceil((ymax - ymin) / spacing)),
        )
        if nx * ny > 4096:
            raise ConfigError("Placement grid exceeds 4096 candidate guard; increase spacing")
        xy = [
            (float(x), float(y))
            for y in np.linspace(ymin, ymax, ny + 2)[1:-1]
            for x in np.linspace(xmin, xmax, nx + 2)[1:-1]
            if space.covers(Point(x, y))
        ]
        if not xy:
            raise ConfigError("Placement grid has no free points; reduce spacing")
        candidates = np.array([(*p, config.height.value) for p in xy])
        receivers = np.array([(*p, config.receiver_height.value) for p in xy])
        for tech, count in (("ble", config.ble_count), ("wifi", config.wifi_count)):
            technology: Literal["ble", "wifi"] = "ble" if tech == "ble" else "wifi"
            indices = _select(
                config, candidates, receivers, building.id, technology, count, model, world
            )
            result.extend(
                _radio(config, building.id, technology, i, xy[index])
                for i, index in enumerate(indices)
            )
    for radio in layout.ambient:
        if any(
            b.footprint.shape().covers(Point(radio.position_enu_m[:2])) for b in world.buildings
        ):
            raise ConfigError("Ambient transmitters must lie outside building footprints")
    result.extend(layout.ambient)
    ids = [t.id for t in result]
    wifi_ids = [t.bssid.lower() for t in result if t.bssid is not None]
    ble_ids = [
        (t.uuid.lower() if t.uuid else None, t.major, t.minor)
        for t in result
        if t.technology == "ble"
    ]
    if (
        len(set(ids)) != len(ids)
        or len(set(wifi_ids)) != len(wifi_ids)
        or len(set(ble_ids)) != len(ble_ids)
    ):
        raise ConfigError("Transmitter IDs and technology identities must be unique")
    return tuple(result)
