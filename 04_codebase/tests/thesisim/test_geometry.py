"""Physical geometry and material contracts, independent of any estimator."""

from __future__ import annotations

import pytest
from hypothesis import given, settings, strategies as st
from pydantic import ValidationError
from shapely import GeometryCollection, Point

from thesisim.core.errors import ConfigError, GeometryError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.world.geometry import (
    Aperture,
    FloorPlan,
    Polygon2,
    Wall,
    contains_position,
    free_space,
    obstacles,
    polygon_components,
)
from thesisim.world.materials import MaterialCatalog, default_materials, quantity


def assumption() -> Provenance:
    return Provenance(kind="declared_assumption", note="Synthetic unit-test geometry only")


def scalar(value: float, unit: str = "m") -> PhysicalParameter:
    return PhysicalParameter(value=value, unit=unit, provenance=assumption())


def rectangle(x: float, y: float, width: float, height: float) -> Polygon2:
    return Polygon2(
        exterior=((x, y), (x + width, y), (x + width, y + height), (x, y + height)),
        provenance=assumption(),
    )


def divided_floor(kind: str = "door", state: str | None = "open") -> FloorPlan:
    return FloorPlan(
        id="fixture",
        footprint=rectangle(0, 0, 10, 10),
        walls=(
            Wall(
                id="divider",
                start=(5.0, 0.0),
                end=(5.0, 10.0),
                thickness=scalar(0.2),
                material="drywall",
            ),
        ),
        apertures=(
            Aperture.model_validate(
                dict(
                    id="passage",
                    wall_id="divider",
                    kind=kind,
                    center=(5.0, 5.0),
                    width=scalar(1.0),
                    material="wood",
                    state=state,
                )
            ),
        ),
    )


def test_material_catalog_is_assumed_immutable_and_nonnegative() -> None:
    catalog = default_materials()
    assert len(catalog.materials) == 8
    assert catalog.get("metal").magnetic_relevant
    for material in catalog.materials:
        assert not material.loss_24.provenance.verified
        assert material.loss_24.provenance.kind == "declared_assumption"
    assert MaterialCatalog.model_validate_json(catalog.model_dump_json()) == catalog
    with pytest.raises(ConfigError, match="Unknown material"):
        catalog.get("invented")
    with pytest.raises(ValidationError, match="unique"):
        MaterialCatalog(materials=(catalog.materials[0], catalog.materials[0]))
    with pytest.raises(ValidationError, match="unit"):
        type(catalog.materials[0]).model_validate(
            {**catalog.materials[0].model_dump(), "loss_24": scalar(1.0)}
        )
    with pytest.raises(ValueError, match="positive"):
        quantity(scalar(0.0), "m", positive=True)


@pytest.mark.parametrize("ring", [((0, 0), (1, 1), (1, 0), (0, 1)), ((0, 0), (1, 0), (2, 0))])
def test_invalid_polygons_are_not_silently_repaired(ring: tuple) -> None:
    with pytest.raises(ValidationError, match="Invalid ENU polygon"):
        Polygon2(exterior=ring, provenance=assumption())


def test_finite_coordinates_and_walls() -> None:
    with pytest.raises(ValidationError, match="finite"):
        rectangle(float("nan"), 0, 1, 1)
    with pytest.raises(ValidationError, match="differ"):
        Wall(id="bad", start=(0.0, 0.0), end=(0.0, 0.0), thickness=scalar(0.2), material="wood")
    with pytest.raises(ValidationError, match="positive"):
        Wall(id="bad", start=(0.0, 0.0), end=(1.0, 0.0), thickness=scalar(0), material="wood")


@pytest.mark.parametrize(
    "kind,state,n",
    [
        ("door", "open", 1),
        ("door", "closed", 2),
        ("door", "locked", 2),
        ("window", None, 2),
        ("opening", None, 1),
    ],
)
def test_door_state_windows_and_openings_change_connectivity(
    kind: str, state: str | None, n: int
) -> None:
    floor = divided_floor(kind, state)
    free = free_space(floor, 0.25)
    assert len(polygon_components(free)) == n
    assert contains_position(free, (5.0, 5.0)) == (n == 1)
    assert not contains_position(free, (5.0, 3.0))
    assert FloorPlan.model_validate_json(floor.model_dump_json()) == floor


def test_bad_aperture_state_unknown_wall_and_radius() -> None:
    aperture = divided_floor().apertures[0]
    with pytest.raises(ValidationError, match="Only doors"):
        Aperture.model_validate({**aperture.model_dump(), "state": None})
    invalid = divided_floor().model_copy(update={"walls": ()})
    with pytest.raises(GeometryError, match="unknown wall"):
        obstacles(invalid)
    for radius in [-1, float("inf"), float("nan")]:
        with pytest.raises(GeometryError, match="body_radius"):
            free_space(divided_floor(), radius)


@given(
    st.floats(min_value=0.01, max_value=0.8, allow_nan=False),
    st.floats(min_value=0, max_value=10, allow_nan=False),
    st.floats(min_value=0, max_value=10, allow_nan=False),
)
@settings(max_examples=100, database=None, derandomize=True)
def test_free_space_points_clear_every_obstacle(radius: float, x: float, y: float) -> None:
    floor = divided_floor()
    point = Point(x, y)
    free = free_space(floor, radius)
    if free.covers(point):
        assert point.distance(floor.footprint.shape().boundary) >= radius - 1e-10
        assert all(point.distance(shape) >= radius - 1e-10 for shape in obstacles(floor).values())


def test_polygon_holes_buffer_boundaries_and_empty_components() -> None:
    floor = divided_floor().model_copy(update={"walls": (), "apertures": ()})
    with_hole = Polygon2(
        exterior=floor.footprint.exterior,
        holes=(((3.0, 3.0), (7.0, 3.0), (7.0, 7.0), (3.0, 7.0)),),
        provenance=assumption(),
    )
    floor = floor.model_copy(update={"footprint": with_hole})
    free = free_space(floor, 0.25)
    assert not contains_position(free, (5.0, 5.0))
    for component in polygon_components(free):
        for ring in (component.exterior, *component.interiors):
            for fraction in range(101):
                point = ring.interpolate(fraction / 100, normalized=True)
                assert point.distance(with_hole.shape().boundary) >= 0.25 - 1e-9
    assert polygon_components(free_space(floor, 100)) == ()
    with pytest.raises(GeometryError, match="polygonal"):
        polygon_components(GeometryCollection([Point(0, 0)]))
    with pytest.raises(ValidationError, match="three vertices"):
        Polygon2(exterior=floor.footprint.exterior, holes=(((0.0, 0.0),),), provenance=assumption())


def test_material_reflection_bounds() -> None:
    material = default_materials().materials[0]
    with pytest.raises(ValidationError, match=r"\[0, 1\]"):
        type(material).model_validate(
            {**material.model_dump(), "reflection_magnitude": scalar(1.1, "1")}
        )
