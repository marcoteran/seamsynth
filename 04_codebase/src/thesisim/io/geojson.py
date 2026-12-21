"""Editable scene exchange: local ENU extension or WGS84 GeoJSON geometry.

The thesisim template preserves typed properties/provenance. Every geometric
slot has exactly one feature; imported feature coordinates replace the template
coordinates before structural and whole-world validation. No arbitrary JSON path
is accepted. Local ENU coordinates are explicitly NOT RFC 7946 coordinates.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from typing import Any, Literal

from pydantic import ValidationError

from thesisim.core.errors import GeometryError
from thesisim.world.composition import World, validate_world
from thesisim.world.geodesy import GeodeticPosition, LocalFrame

Frame = Literal["local_enu", "wgs84"]


def _slots(node: Any, path: str = "") -> dict[str, tuple[dict[str, Any], str]]:
    slots: dict[str, tuple[dict[str, Any], str]] = {}
    if isinstance(node, dict):
        if "exterior" in node and "holes" in node:
            slots[path] = (node, "Polygon")
        elif "start" in node and "end" in node:
            slots[path] = (node, "LineString")
        elif "center" in node:
            slots[path] = (node, "center")
        elif "position" in node and isinstance(node["position"], list):
            slots[path] = (node, "position")
        for key, value in node.items():
            slots.update(_slots(value, f"{path}/{key}"))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            slots.update(_slots(value, f"{path}/{index}"))
    return slots


def _frame(world: World) -> LocalFrame:
    return LocalFrame(
        anchor=world.config.geodesy.anchor.position(),
        ellipsoid=world.config.geodesy.ellipsoid,
        anchor_provenance=world.config.geodesy.anchor.latitude.provenance,
    )


def export_geojson(world: World, *, frame: Frame = "local_enu") -> dict[str, Any]:
    """Return a FeatureCollection with editable geometry and required thesisim metadata.

    Local coordinates are [east, north] meters. WGS84 coordinates are [longitude,
    latitude, ellipsoidal height] in degrees/degrees/meters, per RFC 7946.
    """
    validate_world(world).require_valid()
    if frame not in ("local_enu", "wgs84"):
        raise GeometryError(f"Unsupported GeoJSON frame: {frame}")
    local = _frame(world)

    def coordinate(point: list[float]) -> list[float]:
        if frame == "local_enu":
            return point
        p = local.to_geodetic((point[0], point[1], 0.0))
        return [math.degrees(p.longitude_rad), math.degrees(p.latitude_rad), p.height_m]

    template = world.model_dump(mode="json")
    features = []
    for path, (node, kind) in _slots(template).items():
        coordinates: Any
        if kind == "Polygon":
            coordinates = []
            for ring in [node["exterior"], *node["holes"]]:
                closed = ring if ring[0] == ring[-1] else [*ring, ring[0]]
                coordinates.append([coordinate(p) for p in closed])
        elif kind == "LineString":
            coordinates = [coordinate(node["start"]), coordinate(node["end"])]
        else:
            coordinates = coordinate(node[kind])
        features.append(
            {
                "type": "Feature",
                "id": path,
                "properties": {"element_id": node.get("id", path), "slot": kind},
                "geometry": {
                    "type": kind if kind in ("Polygon", "LineString") else "Point",
                    "coordinates": coordinates,
                },
            }
        )
    return {
        "type": "FeatureCollection",
        "thesisim": {"schema_version": 1, "frame": frame, "template": template},
        "features": features,
    }


def import_geojson(document: dict[str, Any]) -> World:
    """Import a thesisim FeatureCollection, apply all edited coordinates and validate.

    WGS84 import snaps recovered ENU coordinates to a micrometer, preventing
    floating ECEF inversion noise from creating false shared-boundary overlaps.
    Generic GIS files without a typed thesisim template are rejected explicitly.
    """
    try:
        metadata = document["thesisim"]
        if document["type"] != "FeatureCollection" or type(metadata["schema_version"]) is not int:
            raise ValueError("Expected a thesisim schema-1 FeatureCollection")
        if metadata["schema_version"] != 1 or metadata["frame"] not in ("local_enu", "wgs84"):
            raise ValueError("Unsupported scene schema or coordinate frame")
        template = deepcopy(metadata["template"])
        original = World.model_validate_json(json.dumps(template, allow_nan=False))
        local = _frame(original)
        slots = _slots(template)
        seen: set[str] = set()

        def coordinate(point: Any) -> list[float]:
            expected = 2 if metadata["frame"] == "local_enu" else 3
            if not isinstance(point, list) or len(point) != expected:
                raise ValueError(f"Expected {expected} coordinate components")
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in point):
                raise ValueError("Coordinate components must be finite numbers")
            if expected == 2:
                return [float(v) for v in point]
            enu = local.to_enu(
                GeodeticPosition(
                    longitude_rad=math.radians(point[0]),
                    latitude_rad=math.radians(point[1]),
                    height_m=float(point[2]),
                )
            )
            if abs(enu[2]) > 1e-4:
                raise ValueError("GeoJSON geometry must lie on the local 2D ENU plane")
            return [round(enu[0], 6), round(enu[1], 6)]

        for feature in document["features"]:
            path = feature["id"]
            if path not in slots or path in seen or feature["type"] != "Feature":
                raise ValueError(f"Unknown, duplicate or invalid feature {path!r}")
            seen.add(path)
            node, kind = slots[path]
            geometry = feature["geometry"]
            expected_type = kind if kind in ("Polygon", "LineString") else "Point"
            if geometry["type"] != expected_type:
                raise ValueError(f"{path}: expected {expected_type}")
            coords = geometry["coordinates"]
            if kind == "Polygon":
                rings = [[coordinate(p) for p in ring] for ring in coords]
                if not rings or any(len(r) < 4 or r[0] != r[-1] for r in rings):
                    raise ValueError(f"{path}: polygon rings must be closed with at least 4 points")
                node["exterior"], node["holes"] = rings[0][:-1], [r[:-1] for r in rings[1:]]
            elif kind == "LineString":
                if len(coords) != 2:
                    raise ValueError(f"{path}: a wall requires two endpoints")
                node["start"], node["end"] = (coordinate(p) for p in coords)
            else:
                node[kind] = coordinate(coords)
        if seen != set(slots):
            raise ValueError(f"Missing geometry features: {sorted(set(slots) - seen)}")
        result = World.model_validate_json(json.dumps(template, allow_nan=False))
        validate_world(result).require_valid()
        return result
    except (KeyError, TypeError, ValueError, ValidationError) as exc:
        raise GeometryError(f"Invalid thesisim GeoJSON: {exc}") from exc
