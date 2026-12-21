"""Analytic, adversarial and property tests for collision-certified mesh routing."""

import math

import networkx as nx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from shapely import GeometryCollection, LineString, MultiPolygon, Point, Polygon, box, union_all
from shapely.errors import UnsupportedGEOSVersionError

from thesisim.core.errors import PlanningError
from thesisim.pedestrian.navigation import NavigationMesh

from test_geometry import divided_floor


def test_straight_and_stationary_paths_preserve_endpoints() -> None:
    mesh = NavigationMesh.build(box(0, 0, 10, 10))
    assert mesh.path((1.0, 1.0), (9.0, 9.0)) == ((1.0, 1.0), (9.0, 9.0))
    assert mesh.path((1.0, 1.0), (1.0, 1.0)) == ((1.0, 1.0),)
    assert mesh.path((0.0, 0.0), (10.0, 10.0)) == ((0.0, 0.0), (10.0, 10.0))


def test_l_corridor_funnel_matches_analytic_shortest_path() -> None:
    free = union_all([box(0, 0, 6, 2), box(4, 0, 6, 6)])
    mesh = NavigationMesh.build(free)
    path = mesh.path((1.0, 1.0), (5.0, 5.0))
    assert path == ((1.0, 1.0), (4.0, 2.0), (5.0, 5.0))
    assert LineString(path).length == pytest.approx(2 * math.sqrt(10))
    assert free.covers(LineString(path))


def test_holes_are_preserved_and_astar_matches_dijkstra() -> None:
    free = box(0, 0, 12, 10).difference(box(4, 3, 8, 7))
    mesh = NavigationMesh.build(free)
    assert union_all(mesh.triangles).equals(free)
    start, end = (1.0, 5.0), (11.0, 5.0)
    path = mesh.path(start, end)
    assert free.covers(LineString(path))
    assert len(path) == 4
    assert LineString(path).length == pytest.approx(4 + 2 * math.sqrt(13))
    corridor = mesh.corridor(start, end)
    graph = nx.Graph()
    for index, neighbors in enumerate(mesh.neighbors):
        for neighbor, _ in neighbors:
            graph.add_edge(
                index, neighbor, weight=math.dist(mesh.centers[index], mesh.centers[neighbor])
            )
    actual = sum(
        math.dist(mesh.centers[a], mesh.centers[b]) for a, b in zip(corridor, corridor[1:])
    )
    assert actual == pytest.approx(nx.dijkstra_path_length(graph, corridor[0], corridor[-1]))
    assert mesh.path(start, end) == NavigationMesh.build(free).path(start, end)


@pytest.mark.parametrize(
    "free",
    [
        Polygon(),
        Point(1, 2),
        Polygon([(0, 0), (2, 2), (0, 2), (2, 0)]),
        Polygon([(0, 0, 1), (1, 0, 1), (0, 1, 1)]),
    ],
)
def test_invalid_free_space_is_not_repaired(free: Polygon | Point) -> None:
    with pytest.raises(PlanningError, match="valid nonempty 2D"):
        NavigationMesh.build(free)


def test_invalid_disconnected_and_uncertified_paths_fail() -> None:
    free = MultiPolygon([box(0, 0, 2, 2), box(4, 0, 6, 2)])
    mesh = NavigationMesh.build(free)
    with pytest.raises(PlanningError, match="Unreachable waypoint"):
        mesh.path((1.0, 1.0), (5.0, 1.0))
    for point in ((3.0, 1.0), (math.nan, 1.0), (math.inf, 1.0)):
        with pytest.raises(PlanningError):
            mesh.path(point, point)
    with pytest.raises(PlanningError, match="segment 0"):
        mesh.certify(((1.0, 1.0), (5.0, 1.0)))
    with pytest.raises(PlanningError, match="outside"):
        mesh.certify(((3.0, 1.0),))
    with pytest.raises(PlanningError, match="at least one"):
        mesh.certify(())


@settings(max_examples=40, deadline=None)
@given(y1=st.floats(0.1, 9.9, allow_nan=False), y2=st.floats(0.1, 9.9, allow_nan=False))
def test_paths_never_cross_rectangular_or_rounded_obstacle(y1: float, y2: float) -> None:
    free = box(0, 0, 12, 10).difference(box(4, 3, 8, 7).buffer(0.25))
    mesh = NavigationMesh.build(free)
    start, end = (1.0, y1), (11.0, y2)
    points = mesh.path(start, end)
    assert points[0] == start and points[-1] == end
    assert free.covers(LineString(points))


@pytest.mark.parametrize("kind,state", [("door", "closed"), ("door", "locked"), ("window", None)])
def test_closed_locked_doors_and_windows_never_become_portals(kind: str, state: str | None) -> None:
    from thesisim.world.geometry import free_space

    floor = divided_floor()
    aperture = floor.apertures[0].model_copy(update={"kind": kind, "state": state})
    floor = floor.model_copy(update={"apertures": (aperture,)})
    mesh = NavigationMesh.build(free_space(floor, 0.25))
    with pytest.raises(PlanningError, match="Unreachable"):
        mesh.path((2.0, 5.0), (8.0, 5.0))


def test_unavailable_or_invalid_triangulation_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    import thesisim.pedestrian.navigation as navigation

    def unavailable(free: Polygon) -> GeometryCollection:
        raise UnsupportedGEOSVersionError("fixture: unsupported GEOS")

    monkeypatch.setattr(navigation, "constrained_delaunay_triangles", unavailable)
    with pytest.raises(PlanningError, match="GEOS >= 3.10"):
        NavigationMesh.build(box(0, 0, 10, 10))
    monkeypatch.setattr(
        navigation, "constrained_delaunay_triangles", lambda free: GeometryCollection()
    )
    with pytest.raises(PlanningError, match="exactly cover"):
        NavigationMesh.build(box(0, 0, 10, 10))
    monkeypatch.setattr(
        navigation, "constrained_delaunay_triangles", lambda free: GeometryCollection([free])
    )
    with pytest.raises(PlanningError, match="non-triangle"):
        NavigationMesh.build(box(0, 0, 10, 10))
