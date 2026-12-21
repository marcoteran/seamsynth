"""Arclength-parametrized circular fillets with conservative whole-curve certificates.

This is geometry, not time-based pedestrian truth. Arc control triangles and
straight segments must lie in the original body-center free space. No numerical
sampling is used to decide collision safety. All coordinates are local ENU meters.
"""

from __future__ import annotations

import json
import math
from importlib.resources import files
from pathlib import Path
from typing import Self

import yaml
from pydantic import model_validator
from shapely import LineString, MultiPoint, Point
from shapely.geometry.base import BaseGeometry

from thesisim.core.config import ConfigModel, load_config
from thesisim.core.errors import PlanningError
from thesisim.core.provenance import PhysicalParameter
from thesisim.pedestrian.navigation import NavigationMesh
from thesisim.pedestrian.route import RouteConfig, RouteProject, load_route_project
from thesisim.world.composition import World, validate_world
from thesisim.world.geometry import Coordinate
from thesisim.world.materials import quantity


def _turn(a: Coordinate, b: Coordinate, c: Coordinate) -> float:
    u, v = (b[0] - a[0], b[1] - a[1]), (c[0] - b[0], c[1] - b[1])
    return math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])


class SmoothingConfig(ConfigModel):
    """Meter-valued, provenance-bearing geometric settings (not physiological bounds)."""

    clearance: PhysicalParameter
    minimum_radius: PhysicalParameter
    preferred_radius: PhysicalParameter

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Require positive meters and preferred radius no smaller than the minimum."""
        for value in (self.clearance, self.minimum_radius, self.preferred_radius):
            quantity(value, "m", positive=True)
        if self.preferred_radius.value < self.minimum_radius.value:
            raise ValueError("preferred_radius must be >= minimum_radius")
        return self


def default_smoothing() -> SmoothingConfig:
    """Load explicitly unverified geometric assumptions from presets/smoothing.yaml."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("smoothing.yaml").read_text("utf-8"))
    return SmoothingConfig.model_validate_json(json.dumps(raw))


class CurveSample(ConfigModel):
    """ENU position, tangent yaw radians and signed curvature in inverse meters.

    A stationary point has yaw None: geometry cannot invent its body heading.
    """

    position: Coordinate
    yaw_rad: float | None
    curvature_per_m: float


class CurvePiece(ConfigModel):
    """Straight segment or tangent circular arc, represented by its corner triangle.

    start/end/corner use ENU meters. corner=None means line. For an arc, distances
    from corner to its tangent endpoints must agree within 1e-9 m relative scale.
    The signed turn must be strictly between -pi and pi and nonzero.
    """

    start: Coordinate
    end: Coordinate
    corner: Coordinate | None = None

    @model_validator(mode="after")
    def valid_geometry(self) -> Self:
        """Reject collapsed lines, asymmetric tangent distances and reversing arcs."""
        if self.start == self.end:
            raise ValueError("CurvePiece needs distinct endpoints; use a stationary leg")
        if not math.isfinite(math.dist(self.start, self.end)):
            raise ValueError("Curve coordinates exceed finite distance arithmetic")
        if self.corner is not None:
            d1, d2 = math.dist(self.start, self.corner), math.dist(self.end, self.corner)
            angle = abs(_turn(self.start, self.corner, self.end))
            if (
                not math.isfinite(d1 + d2)
                or d1 == 0
                or not math.isclose(d1, d2, rel_tol=1e-9, abs_tol=1e-9)
            ):
                raise ValueError("Arc tangent distances must be equal and positive")
            if angle < 1e-10 or angle > math.pi - 1e-10:
                raise ValueError("Arc turn must be nonzero and less than pi; split a reversing leg")
            radius = self.radius_m
            if radius is None or not math.isfinite(radius) or radius <= 0:
                raise ValueError("Arc radius must remain finite and positive")
        return self

    @property
    def turn_rad(self) -> float:
        """Signed ENU tangent change in radians (zero for a line)."""
        return 0.0 if self.corner is None else _turn(self.start, self.corner, self.end)

    @property
    def radius_m(self) -> float | None:
        """Positive arc radius in meters; None for a line."""
        if self.corner is None:
            return None
        return math.dist(self.start, self.corner) / math.tan(abs(self.turn_rad) / 2)

    @property
    def length_m(self) -> float:
        """Exact analytic centerline length in meters (within floating-point arithmetic)."""
        radius = self.radius_m
        return math.dist(self.start, self.end) if radius is None else radius * abs(self.turn_rad)

    def certificate(self) -> BaseGeometry:
        """Return a conservatively padded line or triangle containing the whole piece.

        Padding is 1e-9 times the largest coordinate, radius or one meter.
        It expands the certificate, never free space; not an interval-arithmetic proof.
        """
        if self.corner is None:
            hull: BaseGeometry = LineString((self.start, self.end))
        else:
            hull = MultiPoint((self.start, self.corner, self.end)).convex_hull
        scale = max(1.0, *(abs(v) for v in (*self.start, *self.end)), self.radius_m or 0.0)
        return hull.buffer(1e-9 * scale)

    def at(self, distance_m: float) -> CurveSample:
        """Evaluate by arclength in [0, length_m]; reject nonfinite/out-of-range input."""
        if not math.isfinite(distance_m) or not 0 <= distance_m <= self.length_m:
            raise PlanningError(f"Arclength {distance_m} must be in [0, {self.length_m}] meters")
        fraction = distance_m / self.length_m
        target = self.end if self.corner is None else self.corner
        yaw = math.atan2(target[1] - self.start[1], target[0] - self.start[0])
        radius = self.radius_m
        if radius is None:
            position = (
                self.start[0] + fraction * (self.end[0] - self.start[0]),
                self.start[1] + fraction * (self.end[1] - self.start[1]),
            )
            curvature = 0.0
        else:
            sign = math.copysign(1.0, self.turn_rad)
            center = (
                self.start[0] - sign * radius * math.sin(yaw),
                self.start[1] + sign * radius * math.cos(yaw),
            )
            angle = fraction * self.turn_rad
            dx, dy = self.start[0] - center[0], self.start[1] - center[1]
            position = (
                center[0] + dx * math.cos(angle) - dy * math.sin(angle),
                center[1] + dx * math.sin(angle) + dy * math.cos(angle),
            )
            yaw += angle
            curvature = sign / radius
        if distance_m == 0:
            position = self.start
        elif distance_m == self.length_m:
            position = self.end
        return CurveSample(
            position=position,
            yaw_rad=math.atan2(math.sin(yaw), math.cos(yaw)),
            curvature_per_m=curvature,
        )


class SmoothLeg(ConfigModel):
    """One POI leg with tangent-continuous pieces; no timestamps or speed profile."""

    start: Coordinate
    end: Coordinate
    pieces: tuple[CurvePiece, ...]

    @model_validator(mode="after")
    def connected(self) -> Self:
        """Require exact position joins and tangent agreement within 1e-7 radians."""
        if not self.pieces:
            if self.start != self.end:
                raise ValueError("A nonstationary leg requires curve pieces")
            return self
        if self.pieces[0].start != self.start or self.pieces[-1].end != self.end:
            raise ValueError("Curve pieces must preserve leg endpoints")
        for left, right in zip(self.pieces, self.pieces[1:]):
            if left.end != right.start:
                raise ValueError("Curve pieces must connect exactly")
            a, b = left.at(left.length_m).yaw_rad, right.at(0.0).yaw_rad
            assert a is not None and b is not None
            if abs(math.atan2(math.sin(a - b), math.cos(a - b))) > 1e-7:
                raise ValueError("Curve pieces are not tangent-continuous")
        return self

    @property
    def length_m(self) -> float:
        """Total analytic arclength in meters."""
        return sum(piece.length_m for piece in self.pieces)

    def at(self, distance_m: float) -> CurveSample:
        """Evaluate ENU geometry by arclength, choosing the left piece at an exact join."""
        if not math.isfinite(distance_m) or not 0 <= distance_m <= self.length_m:
            raise PlanningError(f"Leg arclength must be in [0, {self.length_m}] meters")
        if not self.pieces:
            return CurveSample(position=self.start, yaw_rad=None, curvature_per_m=0.0)
        if distance_m == self.length_m:
            return self.pieces[-1].at(self.pieces[-1].length_m)
        remaining = distance_m
        for piece in self.pieces:
            if remaining <= piece.length_m:
                return piece.at(remaining)
            remaining -= piece.length_m
        return self.pieces[-1].at(self.pieces[-1].length_m)  # summation roundoff at end


def _shortcut(points: tuple[Coordinate, ...], domain: BaseGeometry) -> tuple[Coordinate, ...]:
    result = [points[0]]
    index = 0
    while index < len(points) - 1:
        reachable = next(
            (
                j
                for j in range(len(points) - 1, index, -1)
                if domain.covers(LineString((points[index], points[j])))
            ),
            None,
        )
        if reachable is None:
            raise PlanningError(f"No certified shortcut from {points[index]}; inspect free space")
        result.append(points[reachable])
        index = reachable
    return tuple(result)


def smooth_polyline(
    points: tuple[Coordinate, ...], free_space: BaseGeometry, config: SmoothingConfig
) -> SmoothLeg:
    """Fit tangent fillets with full hull/line coverage, never silently weakening radius.

    Args:
        points: Planned polyline in ENU meters; consecutive duplicates are removed.
        free_space: Original validated body-center polygon, not an expanded domain.
        config: Explicit geometric radius constraints with provenance.
    """
    if not points:
        raise PlanningError("Smoothing requires at least one point")
    clean = tuple(p for i, p in enumerate(points) if i == 0 or p != points[i - 1])
    if any(not all(math.isfinite(v) for v in p) or not free_space.covers(Point(p)) for p in clean):
        raise PlanningError("Polyline points must be finite and inside body-center free space")
    if len(clean) == 1:
        return SmoothLeg(start=clean[0], end=clean[0], pieces=())
    turns = [0.0] + [_turn(a, b, c) for a, b, c in zip(clean, clean[1:], clean[2:])] + [0.0]
    if any(abs(t) > math.pi - 1e-10 for t in turns):
        raise PlanningError("Reversing polyline requires an explicit POI/stationary turn")
    tangents = [math.tan(abs(t) / 2) if abs(t) >= 1e-10 else 0.0 for t in turns]
    radius = config.preferred_radius.value
    for a, b, u, v in zip(clean, clean[1:], tangents, tangents[1:]):
        if u + v > 0:
            radius = min(radius, 0.9 * math.dist(a, b) / (u + v))
    if radius < config.minimum_radius.value:
        raise PlanningError(
            f"Available radius {radius:.6g} m is below minimum_radius; edit the route"
        )
    while True:
        pieces: list[CurvePiece] = []
        last = clean[0]
        for index in range(1, len(clean) - 1):
            a, b, c = clean[index - 1 : index + 2]
            if tangents[index] == 0:
                continue
            d = radius * tangents[index]
            incoming, outgoing = math.dist(a, b), math.dist(b, c)
            start = (b[0] - d * (b[0] - a[0]) / incoming, b[1] - d * (b[1] - a[1]) / incoming)
            end = (b[0] + d * (c[0] - b[0]) / outgoing, b[1] + d * (c[1] - b[1]) / outgoing)
            if last != start:
                pieces.append(CurvePiece(start=last, end=start))
            pieces.append(CurvePiece(start=start, end=end, corner=b))
            last = end
        if last != clean[-1]:
            pieces.append(CurvePiece(start=last, end=clean[-1]))
        if all(free_space.covers(piece.certificate()) for piece in pieces):
            return SmoothLeg(start=clean[0], end=clean[-1], pieces=tuple(pieces))
        if radius <= config.minimum_radius.value:
            raise PlanningError(
                "Curve certificate leaves free space at minimum_radius; increase clearance or edit route"
            )
        radius = max(config.minimum_radius.value, radius / 2)


class SmoothRouteProject(RouteProject):
    """S1 route project with an explicit smoothing block; no motion/sensor config."""

    smoothing: SmoothingConfig


class SmoothRoute(ConfigModel):
    """Ordered smooth legs; POI turns remain explicit temporal-engine requirements."""

    route: RouteConfig
    smoothing: SmoothingConfig
    legs: tuple[SmoothLeg, ...]

    @model_validator(mode="after")
    def preserves_route(self) -> Self:
        """Check leg/POI alignment and radius bounds; world coverage needs the planner."""
        if len(self.legs) != len(self.route.waypoints) - 1:
            raise ValueError("Smooth route needs one leg per consecutive POI pair")
        for index, leg in enumerate(self.legs):
            if (
                leg.start != self.route.waypoints[index].position
                or leg.end != self.route.waypoints[index + 1].position
            ):
                raise ValueError("Smooth route must preserve every original POI")
            if any(
                p.radius_m is not None and p.radius_m < self.smoothing.minimum_radius.value - 1e-9
                for p in leg.pieces
            ):
                raise ValueError("Smooth route violates minimum_radius")
        return self

    @property
    def length_m(self) -> float:
        """Total analytic path length in ENU meters."""
        return sum(leg.length_m for leg in self.legs)

    def stationary_turns(self) -> tuple[tuple[str, float], ...]:
        """Return interior POI IDs and signed heading changes requiring a temporal turn.

        Radians use ENU yaw; zero-length legs preserve the prior moving tangent.
        This does not simulate the turn or assign its duration.
        """
        result: list[tuple[str, float]] = []
        previous: float | None = None
        for index, leg in enumerate(self.legs):
            if not leg.pieces:
                continue
            incoming = leg.at(0.0).yaw_rad
            assert incoming is not None
            if previous is not None:
                angle = math.atan2(math.sin(incoming - previous), math.cos(incoming - previous))
                if abs(angle) > 1e-7:
                    result.append((self.route.waypoints[index].id, angle))
            previous = leg.at(leg.length_m).yaw_rad
        return tuple(result)


def plan_smooth_route(world: World, route: RouteConfig, config: SmoothingConfig) -> SmoothRoute:
    """Plan in extra clearance, shortcut in half-clearance, certify in original free space."""
    validate_world(world).require_valid()
    free = world.free_space()
    mesh = NavigationMesh.build(free.buffer(-config.clearance.value))
    shortcut_domain = free.buffer(-config.clearance.value / 2)
    legs: list[SmoothLeg] = []
    for start, end in zip(route.waypoints, route.waypoints[1:]):
        try:
            points = _shortcut(mesh.path(start.position, end.position), shortcut_domain)
            legs.append(smooth_polyline(points, free, config))
        except (PlanningError, ValueError) as exc:
            raise PlanningError(f"Smooth leg {start.id} → {end.id}: {exc}") from exc
    return SmoothRoute(route=route, smoothing=config, legs=tuple(legs))


def load_smooth_project(path: Path | None = None) -> SmoothRouteProject:
    """Load explicit S1 YAML or derive the default project with smoothing assumptions."""
    if path is not None:
        return load_config(path, SmoothRouteProject)
    return SmoothRouteProject(**load_route_project().model_dump(), smoothing=default_smoothing())
