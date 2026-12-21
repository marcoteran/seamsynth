"""Deterministic constrained mesh routing in already-inflated ENU free space.

No truth, sensor, Qt or mutable global state. A* selects a shortest centroid
graph corridor; the funnel is shortest within that corridor, not necessarily
among all possible homotopy classes. Every returned segment is certified.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from shapely import (
    LineString,
    MultiPolygon,
    Point,
    Polygon,
    STRtree,
    constrained_delaunay_triangles,
    union_all,
)
from shapely.errors import GEOSException, UnsupportedGEOSVersionError
from shapely.geometry.base import BaseGeometry

from thesisim.core.errors import PlanningError
from thesisim.world.geometry import Coordinate

Portal = tuple[Coordinate, Coordinate]


def _cross(a: Coordinate, b: Coordinate, c: Coordinate) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _point(value: Coordinate) -> Point:
    if len(value) != 2 or not all(math.isfinite(v) for v in value):
        raise PlanningError(f"Expected finite (east, north) meters, got {value!r}")
    return Point(value)


def _funnel(
    start: Coordinate, end: Coordinate, portals: tuple[Portal, ...]
) -> tuple[Coordinate, ...]:
    """Pull an apex through ordered (left, right) portals in a simple corridor."""
    gates = ((start, start), *portals, (end, end))
    result = [start]
    apex = left = right = start
    left_index = right_index = 0
    index = 1
    while index < len(gates):
        new_left, new_right = gates[index]
        if _cross(apex, right, new_right) >= 0:
            if apex == right or _cross(apex, left, new_right) <= 0:
                right, right_index = new_right, index
            else:
                result.append(left)
                apex = left
                index = left_index + 1
                left = right = apex
                right_index = left_index
                continue
        if _cross(apex, left, new_left) <= 0:
            if apex == left or _cross(apex, right, new_left) >= 0:
                left, left_index = new_left, index
            else:
                result.append(right)
                apex = right
                index = right_index + 1
                left = right = apex
                left_index = right_index
                continue
        index += 1
    if result[-1] != end:
        result.append(end)
    return tuple(result)


@dataclass(frozen=True)
class NavigationMesh:
    """Instance-owned mesh over body-center free space in ENU meters.

    Construct with :meth:`build`; triangles, centers and neighbors use matching
    zero-based indices. Portal endpoints are ordered lexically in storage.
    The caller must first validate world geometry and inflate obstacles once.
    """

    free_space: BaseGeometry
    triangles: tuple[Polygon, ...]
    centers: tuple[Coordinate, ...]
    neighbors: tuple[tuple[tuple[int, Portal], ...], ...]
    _index: STRtree

    @classmethod
    def build(cls, free_space: BaseGeometry) -> NavigationMesh:
        """Triangulate valid 2D Polygon/MultiPolygon, retaining holes exactly.

        Args:
            free_space: Already-inflated body-center domain in ENU meters.

        Raises:
            PlanningError: Invalid/empty/non-2D input, unsupported GEOS, or a
                triangulation that does not cover exactly the supplied domain.
        """
        if (
            not isinstance(free_space, (Polygon, MultiPolygon))
            or free_space.is_empty
            or not free_space.is_valid
            or free_space.has_z
            or not all(math.isfinite(v) for v in free_space.bounds)
        ):
            raise PlanningError(
                "Navigation needs valid nonempty 2D polygon free space in ENU meters"
            )
        try:
            generated = constrained_delaunay_triangles(free_space)
        except (GEOSException, UnsupportedGEOSVersionError) as exc:
            raise PlanningError(
                f"Constrained triangulation failed; check GEOS >= 3.10: {exc}"
            ) from exc
        polygons: list[Polygon] = []
        for part in generated.geoms:
            if not isinstance(part, Polygon) or len(part.exterior.coords) != 4:
                raise PlanningError("Triangulation returned a non-triangle; inspect geometry")
            polygons.append(part)
        triangles = tuple(sorted(polygons, key=lambda p: p.normalize().wkb))
        if not triangles or not union_all(triangles).equals(free_space):
            raise PlanningError("Triangulation does not exactly cover free space; inspect geometry")
        edge_owners: dict[Portal, list[int]] = {}
        for index, triangle in enumerate(triangles):
            vertices = tuple((float(x), float(y)) for x, y in triangle.exterior.coords)
            for a, b in zip(vertices, vertices[1:]):
                edge = (a, b) if a < b else (b, a)
                edge_owners.setdefault(edge, []).append(index)
        neighbors: list[list[tuple[int, Portal]]] = [[] for _ in triangles]
        for edge, owners in sorted(edge_owners.items()):
            if len(owners) > 2:
                raise PlanningError(f"Nonmanifold mesh edge {edge}; inspect geometry")
            if len(owners) == 2:
                owner_a, owner_b = owners
                neighbors[owner_a].append((owner_b, edge))
                neighbors[owner_b].append((owner_a, edge))
        return cls(
            free_space=free_space,
            triangles=triangles,
            centers=tuple((p.centroid.x, p.centroid.y) for p in triangles),
            neighbors=tuple(tuple(sorted(row)) for row in neighbors),
            _index=STRtree(triangles),
        )

    def locate(self, position: Coordinate) -> int:
        """Return lowest covering triangle index, including portal-boundary points.

        Position is (east, north) in meters; deterministic ties choose lowest ID.
        """
        point = _point(position)
        candidates = sorted(int(i) for i in self._index.query(point))
        for index in candidates:
            if self.triangles[index].covers(point):
                return index
        raise PlanningError(
            f"Waypoint {position} is outside body-center free space; move it off obstacles/road"
        )

    def corridor(self, start: Coordinate, end: Coordinate) -> tuple[int, ...]:
        """Return shortest centroid-graph corridor via deterministic A*.

        Graph cost and Euclidean heuristic are in meters. This is not a global
        Euclidean shortest-path guarantee over every triangulation corridor.
        """
        first, last = self.locate(start), self.locate(end)
        costs = {first: 0.0}
        parent: dict[int, int] = {}
        queue = [(math.dist(self.centers[first], self.centers[last]), 0.0, first)]
        while queue:
            _, cost, current = heapq.heappop(queue)
            if cost != costs[current]:
                continue
            if current == last:
                result = [last]
                while result[-1] != first:
                    result.append(parent[result[-1]])
                return tuple(reversed(result))
            for neighbor, _ in self.neighbors[current]:
                candidate = cost + math.dist(self.centers[current], self.centers[neighbor])
                if candidate < costs.get(neighbor, math.inf):
                    costs[neighbor] = candidate
                    parent[neighbor] = current
                    heuristic = math.dist(self.centers[neighbor], self.centers[last])
                    heapq.heappush(queue, (candidate + heuristic, candidate, neighbor))
        raise PlanningError(
            f"Unreachable waypoint {end} from {start}; connect the walkable regions"
        )

    def path(self, start: Coordinate, end: Coordinate) -> tuple[Coordinate, ...]:
        """Return certified funnel polyline, with endpoints preserved in ENU meters.

        A stationary leg returns one point. No smoothing or time parameterization
        is performed. Invalid endpoints fail even if they coincide.
        """
        self.locate(start)
        self.locate(end)
        if start == end:
            return (start,)
        if self.free_space.covers(LineString((start, end))):
            return start, end
        corridor = self.corridor(start, end)
        portals: list[Portal] = []
        for a, b in zip(corridor, corridor[1:]):
            edge = next(edge for neighbor, edge in self.neighbors[a] if neighbor == b)
            p, q = edge
            # Shared endpoints lie on opposite sides of the center-to-center ray.
            portals.append((p, q) if _cross(self.centers[a], self.centers[b], p) > 0 else (q, p))
        result = _funnel(start, end, tuple(portals))
        self.certify(result)
        return result

    def certify(self, points: tuple[Coordinate, ...]) -> None:
        """Reject any nonfinite point or complete segment outside free space.

        Coordinates are ENU meters. Boundary contact is permitted at the already
        conservative body-radius clearance, never at the physical obstacle edge.
        """
        if not points:
            raise PlanningError("A path requires at least one point")
        for position in points:
            if not self.free_space.covers(_point(position)):
                raise PlanningError(f"Path point {position} is outside body-center free space")
        for index, (a, b) in enumerate(zip(points, points[1:])):
            if a != b and not self.free_space.covers(LineString((a, b))):
                raise PlanningError(
                    f"Path segment {index} from {a} to {b} leaves free space; no path returned"
                )
