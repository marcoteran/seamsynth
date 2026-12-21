"""Seeded office generation and fit-or-fail guarantees."""

import pytest
from hypothesis import given, settings, strategies as st
from pydantic import ValidationError

from thesisim.core.errors import GeometryError
from thesisim.world.materials import default_materials
from thesisim.world.office_generator import default_office_config, generate_office
from thesisim.world.validation import validate_floorplan


def test_default_office_program_workstations_and_determinism() -> None:
    config, materials = default_office_config(), default_materials()
    floor = generate_office(config, 1, "A", materials)
    assert validate_floorplan(floor, materials, config.body_radius.value).valid
    assert len([p for p in floor.access_points if p.kind == "workstation"]) == 12
    assert len([r for r in floor.rooms if r.kind == "restroom"]) == 2
    assert len([s for s in floor.solids if s.id.startswith("A-meeting-chair")]) == 6
    assert floor.model_dump_json() == generate_office(config, 1, "A", materials).model_dump_json()
    assert floor.model_dump_json() != generate_office(config, 2, "A", materials).model_dump_json()


@pytest.mark.parametrize("layout", ["clusters", "rows", "benching"])
def test_three_layouts(layout: str) -> None:
    config = default_office_config().model_copy(update={"desk_layout": layout})
    assert generate_office(config, 4, "A", default_materials()).id == "A"


@given(st.integers(0, 10000), st.integers(1, 30))
@settings(max_examples=25, database=None, derandomize=True, deadline=None)
def test_office_returns_valid_geometry_or_explicit_fit_error(seed: int, count: int) -> None:
    config = default_office_config().model_copy(update={"occupants": count})
    try:
        floor = generate_office(config, seed, "A", default_materials())
    except GeometryError as exc:
        assert str(exc)
    else:
        assert validate_floorplan(floor, default_materials(), config.body_radius.value).valid


def test_impossible_footprint_never_returns_overlapping_office() -> None:
    config = default_office_config()
    tiny = config.model_copy(update={"width": config.width.model_copy(update={"value": 5.0})})
    with pytest.raises(GeometryError, match="cannot fit"):
        generate_office(tiny, 0, "A", default_materials())


def test_furniture_selection_and_room_width_adjustment() -> None:
    config = default_office_config()
    selected = config.model_copy(update={"furniture_set": ("desk", "chair")})
    assert {s.kind for s in generate_office(selected, 1, "A", default_materials()).solids} <= {
        "desk",
        "chair",
        "column",
    }
    # Over-request every room width: the generator scales the row to 18 m.
    rooms = tuple(
        room.model_copy(
            update={"width": room.width.model_copy(update={"value": room.width.value * 1.3})}
        )
        for room in config.room_program
    )
    scaled = generate_office(
        config.model_copy(update={"room_program": rooms}), 1, "A", default_materials()
    )
    assert max(room.footprint.shape().bounds[2] for room in scaled.rooms) <= 18.0
    raw = config.model_dump(mode="json")
    raw["furniture_set"] = ["chair"]
    import json

    with pytest.raises(ValidationError, match="desk and chair"):
        type(config).model_validate_json(json.dumps(raw))


@given(
    st.sampled_from(["clusters", "rows", "benching"]),
    st.floats(10, 30, allow_nan=False),
    st.floats(8, 18, allow_nan=False),
)
@settings(max_examples=20, database=None, derandomize=True, deadline=None)
def test_varied_dimensions_fit_or_fail(layout: str, width: float, depth: float) -> None:
    c = default_office_config()
    c = c.model_copy(
        update={
            "desk_layout": layout,
            "width": c.width.model_copy(update={"value": width}),
            "depth": c.depth.model_copy(update={"value": depth}),
        }
    )
    try:
        plan = generate_office(c, 3, "A", default_materials())
    except GeometryError:
        return
    assert validate_floorplan(plan, default_materials(), c.body_radius.value).valid
