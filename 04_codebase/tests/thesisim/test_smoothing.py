"""Analytic fillets, full-curve certificates and deterministic default-world smoothing."""

import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from shapely import Point, box, union_all

from thesisim.core.config import save_project
from thesisim.cli import main
from thesisim.core.errors import PlanningError
from thesisim.pedestrian.smoothing import (
    CurvePiece,
    SmoothLeg,
    SmoothRoute,
    SmoothRouteProject,
    SmoothingConfig,
    default_smoothing,
    load_smooth_project,
    plan_smooth_route,
    smooth_polyline,
)
from thesisim.world.composition import compose_world

from test_geometry import scalar


def test_quarter_circle_analytic_geometry_and_signed_curvature() -> None:
    arc = CurvePiece(start=(0.0, 0.0), corner=(1.0, 0.0), end=(1.0, 1.0))
    assert arc.radius_m == pytest.approx(1.0)
    assert arc.length_m == pytest.approx(math.pi / 2)
    middle = arc.at(arc.length_m / 2)
    assert middle.position == pytest.approx((math.sqrt(0.5), 1 - math.sqrt(0.5)))
    assert middle.yaw_rad == pytest.approx(math.pi / 4)
    assert middle.curvature_per_m == pytest.approx(1.0)
    reverse = CurvePiece(start=arc.end, end=arc.start, corner=arc.corner)
    assert reverse.at(reverse.length_m / 2).curvature_per_m == pytest.approx(-1.0)
    assert arc.at(0.0).position == arc.start
    assert arc.at(arc.length_m).position == arc.end


def test_straight_stationary_and_tangent_continuity() -> None:
    config = default_smoothing()
    leg = smooth_polyline(((0.0, 0.0), (2.0, 0.0), (2.0, 2.0)), box(-1, -1, 3, 3), config)
    assert len(leg.pieces) == 3
    assert leg.length_m == pytest.approx(4 - 0.6 + 0.3 * math.pi / 2)
    for a, b in zip(leg.pieces, leg.pieces[1:]):
        assert a.at(a.length_m).yaw_rad == pytest.approx(b.at(0.0).yaw_rad)
        assert a.end == b.start
    assert leg.at(leg.length_m).position == leg.end
    fixed = smooth_polyline(((0.0, 0.0), (0.0, 0.0)), box(-1, -1, 1, 1), config)
    assert fixed.length_m == 0 and fixed.at(0.0).yaw_rad is None


def test_collision_and_radius_constraints_fail_closed() -> None:
    config = default_smoothing()
    free = union_all([box(0, 0, 4, 1), box(3, 0, 4, 4)])
    with pytest.raises(PlanningError, match="certificate"):
        smooth_polyline(((0.5, 0.5), (3.0, 1.0), (3.5, 3.0)), free, config)
    with pytest.raises(PlanningError, match="below minimum_radius"):
        smooth_polyline(((0.0, 0.0), (0.01, 0.0), (0.01, 0.01)), box(-1, -1, 1, 1), config)
    with pytest.raises(PlanningError, match="Reversing"):
        smooth_polyline(((0.0, 0.0), (1.0, 0.0), (0.0, 0.0)), box(-1, -1, 2, 2), config)


@pytest.mark.parametrize("distance", [-1.0, float("nan"), float("inf"), 100.0])
def test_arclength_rejects_bad_input(distance: float) -> None:
    line = CurvePiece(start=(0.0, 0.0), end=(1.0, 0.0))
    with pytest.raises(PlanningError):
        line.at(distance)
    with pytest.raises(PlanningError):
        SmoothLeg(start=line.start, end=line.end, pieces=(line,)).at(distance)


def test_config_units_and_curve_construction_are_strict() -> None:
    raw = default_smoothing().model_dump()
    for field, value in (
        ("clearance", scalar(0.0)),
        ("minimum_radius", scalar(1.0, "rad")),
        ("preferred_radius", scalar(0.01)),
    ):
        with pytest.raises(ValidationError):
            SmoothingConfig(**{**raw, field: value})
    with pytest.raises(ValidationError):
        CurvePiece(start=(0.0, 0.0), end=(0.0, 0.0))
    with pytest.raises(ValidationError):
        CurvePiece(start=(0.0, 0.0), corner=(1.0, 0.0), end=(1.0, 2.0))
    with pytest.raises(ValidationError):
        CurvePiece(start=(0.0, 0.0), corner=(1.0, 0.0), end=(2.0, 0.0))
    with pytest.raises(ValidationError):
        SmoothLeg(start=(0.0, 0.0), end=(1.0, 0.0), pieces=())
    for points in ((), ((float("nan"), 0.0),), ((50.0, 0.0),)):
        with pytest.raises(PlanningError):
            smooth_polyline(points, box(-1, -1, 1, 1), default_smoothing())


def test_default_route_certificates_and_replay(tmp_path: Path) -> None:
    project = load_smooth_project()
    world = compose_world(project.world)
    path = plan_smooth_route(world, project.route, project.smoothing)
    assert len(path.legs) == 17
    free = world.free_space()
    for index, leg in enumerate(path.legs):
        assert leg.start == project.route.waypoints[index].position
        assert leg.end == project.route.waypoints[index + 1].position
        assert leg.at(leg.length_m).position == leg.end
        for piece in leg.pieces:
            assert free.covers(piece.certificate())
            assert (
                piece.radius_m is None
                or piece.radius_m >= project.smoothing.minimum_radius.value - 1e-9
            )
        for distance in np.linspace(0, leg.length_m, 40):
            assert free.covers(Point(leg.at(float(distance)).position))
    assert path.stationary_turns()
    assert (
        path.model_dump_json()
        == plan_smooth_route(world, project.route, project.smoothing).model_dump_json()
    )
    config_file = tmp_path / "smooth.thesisim.yaml"
    save_project(project, config_file)
    assert load_smooth_project(config_file) == project
    display = project.model_copy(
        update={"presentation": project.presentation.model_copy(update={"playback_rate": 16.0})}
    )
    assert display.computation_hash() == project.computation_hash()
    with pytest.raises(ValidationError, match="one leg per"):
        SmoothRoute(route=project.route, smoothing=project.smoothing, legs=())


@settings(max_examples=20, deadline=None)
@given(turn=st.floats(0.1, 2.5, allow_nan=False), radius=st.floats(0.2, 2.0, allow_nan=False))
def test_arc_samples_are_inside_the_complete_certificate(turn: float, radius: float) -> None:
    d = radius * math.tan(turn / 2)
    arc = CurvePiece(
        start=(-d, 0.0), corner=(0.0, 0.0), end=(d * math.cos(turn), d * math.sin(turn))
    )
    hull = arc.certificate()
    for fraction in np.linspace(0.01, 0.99, 30):
        sample = arc.at(float(fraction) * arc.length_m)
        assert hull.covers(Point(sample.position))
        assert sample.curvature_per_m == pytest.approx(1 / radius)


def test_smoothing_cli_schema_and_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    assert main(["route", "smooth-schema"]) == 0
    assert json.loads(capsys.readouterr().out) == SmoothRouteProject.model_json_schema()
    assert main(["route", "smooth"]) == 0
    assert "not motion/truth" in capsys.readouterr().out
    assert main(["route", "smooth", str(tmp_path / "missing.yaml")]) == 2
    assert "missing.yaml" in capsys.readouterr().err


@settings(max_examples=4, deadline=None)
@given(seed=st.integers(0, 9999))
def test_generated_world_curves_preserve_free_space(seed: int) -> None:
    from thesisim.pedestrian.route import default_route

    project = load_smooth_project()
    config = project.world.model_copy(update={"layout_seed_a": seed, "layout_seed_b": seed + 1})
    world = compose_world(config)
    path = plan_smooth_route(world, default_route(world), project.smoothing)
    free = world.free_space()
    assert all(free.covers(piece.certificate()) for leg in path.legs for piece in leg.pieces)


def test_excess_clearance_has_actionable_leg_failure() -> None:
    project = load_smooth_project()
    config = project.smoothing.model_copy(update={"clearance": scalar(0.05)})
    with pytest.raises(PlanningError, match="Smooth leg.*meeting.*Unreachable"):
        plan_smooth_route(compose_world(project.world), project.route, config)


def test_bad_piece_connections_are_not_accepted() -> None:
    a = CurvePiece(start=(0.0, 0.0), end=(1.0, 0.0))
    b = CurvePiece(start=(1.0, 0.0), end=(1.0, 1.0))
    with pytest.raises(ValidationError, match="tangent"):
        SmoothLeg(start=a.start, end=b.end, pieces=(a, b))
    with pytest.raises(ValidationError, match="endpoints"):
        SmoothLeg(start=a.start, end=b.end, pieces=(a,))
    c = CurvePiece(start=(2.0, 0.0), end=(3.0, 0.0))
    with pytest.raises(ValidationError, match="connect exactly"):
        SmoothLeg(start=a.start, end=c.end, pieces=(a, c))
