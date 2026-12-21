"""Default POI tour, immutable YAML and route collision checks over generated worlds."""

from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from shapely import LineString, Point

from thesisim.cli import main
from thesisim.core.config import save_project
from thesisim.core.errors import PlanningError
from thesisim.core.provenance import Provenance
from thesisim.pedestrian.route import (
    RouteConfig,
    RouteProject,
    Waypoint,
    default_route,
    load_route_project,
    plan_route,
)
from thesisim.world.composition import World, compose_world
from thesisim.world.project import load_world_project

from test_geometry import scalar


@pytest.fixture(scope="module")
def route_world() -> World:
    return compose_world(load_world_project().world)


def test_default_tour_and_all_segments_are_collision_free(route_world: World) -> None:
    route = default_route(route_world)
    planned = plan_route(route_world, route)
    assert len(route.waypoints) == 18
    assert len(planned.legs) == 17
    assert planned.dwell_s == 115
    free = route_world.free_space()
    for leg in planned.legs:
        assert free.covers(LineString(leg.points))
    names = [p.id for p in route.waypoints]
    assert names.index("A-meeting-visit") < names.index("A-kitchenette-visit")
    assert names.index("tour-urban_canyon") < names.index("tour-crosswalk")
    assert names[-1] == "B-meeting-visit"
    outdoor_start, outdoor_end = names.index("A-entrance"), names.index("B-entrance")
    outdoor_length = sum(leg.length_m for leg in planned.legs[outdoor_start:outdoor_end])
    assert 60 < outdoor_length < 100
    assert planned.model_dump_json() == plan_route(route_world, route).model_dump_json()


def test_project_roundtrip_and_presentation_does_not_change_plan(
    tmp_path: Path, route_world: World
) -> None:
    base = load_world_project()
    project = RouteProject(**base.model_dump(), route=default_route(route_world))
    path = tmp_path / "tour.thesisim.yaml"
    save_project(project, path)
    assert load_route_project(path) == project
    assert load_route_project() == project
    display = project.model_copy(
        update={"presentation": project.presentation.model_copy(update={"playback_rate": 16.0})}
    )
    assert display.computation_hash() == project.computation_hash()
    assert plan_route(route_world, display.route) == plan_route(route_world, project.route)


def test_waypoint_units_finite_ids_and_return_visits(route_world: World) -> None:
    route = default_route(route_world)
    first = route.waypoints[0]
    with pytest.raises(ValidationError, match="unique"):
        RouteConfig(waypoints=(first, first))
    for update in (
        {"position": (float("nan"), 1.0)},
        {"dwell": scalar(-1, "s")},
        {"dwell": scalar(1, "m")},
        {"dwell_heading": scalar(4, "rad")},
        {"dwell_heading": scalar(1, "deg")},
    ):
        with pytest.raises(ValidationError):
            Waypoint(**{**first.model_dump(), **update})
    with pytest.raises(ValidationError, match="requires a positive dwell"):
        Waypoint(**{**first.model_dump(), "dwell": None, "dwell_heading": scalar(1, "rad")})
    heading = Waypoint(**{**first.model_dump(), "dwell_heading": scalar(-1, "rad")})
    assert heading.dwell_heading is not None
    same = first.model_copy(update={"id": "same-place"})
    planned = plan_route(route_world, RouteConfig(waypoints=(first, same)))
    assert planned.length_m == 0 and planned.legs[0].points == (first.position,)


@pytest.mark.parametrize("position", [(30.0, -8.0), (-100.0, 0.0), (0.0, 5.0)])
def test_invalid_waypoint_reports_id_and_position(
    route_world: World, position: tuple[float, float]
) -> None:
    original = default_route(route_world)
    invalid = original.waypoints[-1].model_copy(update={"position": position})
    with pytest.raises(PlanningError, match="B-meeting-visit.*outside body-center"):
        plan_route(route_world, RouteConfig(waypoints=(original.waypoints[0], invalid)))


@settings(max_examples=6, deadline=None)
@given(seed=st.integers(0, 100000), layout=st.sampled_from(["clusters", "rows", "benching"]))
def test_generated_default_tours_never_cross_obstacles(seed: int, layout: str) -> None:
    base = load_world_project().world
    config = base.model_copy(
        update={
            "layout_seed_a": seed,
            "layout_seed_b": seed + 1,
            "office": base.office.model_copy(update={"desk_layout": layout}),
        }
    )
    world = compose_world(config)
    plan = plan_route(world, default_route(world))
    free = world.free_space()
    for leg in plan.legs:
        assert free.covers(LineString(leg.points) if len(leg.points) > 1 else Point(leg.points[0]))


def test_explicit_route_requires_no_default_named_rooms(route_world: World) -> None:
    provenance = Provenance(kind="declared_assumption", note="User-chosen test positions")
    route = RouteConfig(
        waypoints=(
            Waypoint(id="one", position=(30.0, -1.5), provenance=provenance),
            Waypoint(id="two", position=(35.0, -1.5), provenance=provenance),
        )
    )
    planned = plan_route(route_world, route)
    assert planned.length_m == 5.0


def test_route_cli_and_invalid_project(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import json

    assert main(["route", "schema"]) == 0
    assert json.loads(capsys.readouterr().out) == RouteProject.model_json_schema()
    assert main(["route", "validate"]) == 0
    assert "not motion/truth" in capsys.readouterr().out
    missing = tmp_path / "missing.yaml"
    assert main(["route", "validate", str(missing)]) == 2
    assert "missing.yaml" in capsys.readouterr().err


def test_default_route_missing_semantics_requires_explicit_route(route_world: World) -> None:
    # Removing semantic metadata leaves physical geometry unchanged and valid.
    a, b = route_world.buildings
    changed_a = a.model_copy(update={"rooms": tuple(r for r in a.rooms if r.kind != "meeting")})
    changed = route_world.model_copy(update={"buildings": (changed_a, b)})
    with pytest.raises(PlanningError, match="needs a meeting room"):
        default_route(changed)
