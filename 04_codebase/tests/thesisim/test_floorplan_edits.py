"""M9 block 5: optional floor-plan override (M9-FP, ADR-067) and its headless edits.

Covers the schema compatibility promise (no override: identical dump, hash and world),
the metamorphic identity of a copied generated plan, the exact A/B frames, every drawing
and editing function (immutability, provenance, rejections) and save/load round trips.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from thesisim.batch import floorplan_edits as fp
from thesisim.batch import project_edits as edits
from thesisim.batch.single_run import save_inertial_project
from thesisim.core.errors import ConfigError, GeometryError
from thesisim.sensors.project import InertialProject, load_inertial_project
from thesisim.sensors.suite import default_sensor_suite
from thesisim.world.composition import (
    FloorPlanOverrides,
    WorldConfig,
    building_frame,
    compose_world,
)


@pytest.fixture(scope="module")
def base() -> InertialProject:
    return default_sensor_suite()


@pytest.fixture(scope="module")
def drawn_b(base: InertialProject) -> InertialProject:
    return fp.start_free_form(base, "B")


def _round_trip(project: InertialProject, tmp_path: Path, name: str) -> InertialProject:
    path = tmp_path / f"{name}.thesisim.yaml"
    save_inertial_project(project, path)
    loaded = load_inertial_project(path)
    assert loaded == project
    return loaded


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------------- schema
def test_unset_override_leaves_dump_hash_and_saved_file_unchanged(
    base: InertialProject, tmp_path: Path
) -> None:
    assert base.world.floor_plans is None
    assert "floor_plans" not in base.model_dump()["world"]
    assert "floor_plans" not in json.loads(base.model_dump_json())["world"]
    path = tmp_path / "plain.thesisim.yaml"
    save_inertial_project(base, path)
    assert "floor_plans" not in path.read_text(encoding="utf-8")
    # The composed world (what the leakage guard hashes) has no trace of the section.
    assert "floor_plans" not in compose_world(base.world).model_dump_json()


def test_copied_generated_plan_composes_the_identical_world(
    base: InertialProject, drawn_b: InertialProject, tmp_path: Path
) -> None:
    both = fp.start_free_form(drawn_b, "A")
    assert fp.is_free_form(both, "A") and fp.is_free_form(both, "B")
    plain, drawn = compose_world(base.world), compose_world(both.world)
    assert drawn.buildings == plain.buildings
    assert drawn.transition_zones == plain.transition_zones
    assert drawn.config.floor_plans is not None
    assert both.computation_hash() != base.computation_hash()  # the project records it
    loaded = _round_trip(both, tmp_path, "both")
    assert compose_world(loaded.world).buildings == plain.buildings
    # JSON boundary used by run bundles, exports and the leakage guard.
    config = WorldConfig.model_validate_json(json.dumps(both.model_dump(mode="json")["world"]))
    assert config == both.world
    # Back to the generator: the original project, byte for byte.
    restored = fp.use_generator(fp.use_generator(both, "A"), "B")
    assert restored == base and restored.computation_hash() == base.computation_hash()


def test_override_schema_rejects_empty_and_mislabelled_plans(drawn_b: InertialProject) -> None:
    plan = drawn_b.world.floor_plans.b  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="needs a plan"):
        FloorPlanOverrides()
    with pytest.raises(ValueError, match="must have id 'A'"):
        FloorPlanOverrides(a=plan)


def test_frames_are_exact_inverses_and_match_composition(base: InertialProject) -> None:
    for building in fp.BUILDINGS:
        to_w, to_l = building_frame(base.world, building)
        for point in ((0.0, 0.0), (3.25, -7.5), (18.0, 12.0)):
            assert to_l(to_w(point)) == pytest.approx(point)
        assert (
            fp.world_plan(base, building)
            == compose_world(base.world).buildings[fp.BUILDINGS.index(building)]
        )


def test_missing_entrance_is_a_readable_geometry_error(drawn_b: InertialProject) -> None:
    project = fp.remove_element(drawn_b, "B", "B-entrance")
    with pytest.raises(GeometryError, match="needs an entrance door"):
        compose_world(project.world)
    check = edits.world_check(project)
    assert check.world is None and "entrance" in check.message


# ---------------------------------------------------------------------- state switches
def test_free_form_switches_reject_repeats_and_unknown_buildings(
    base: InertialProject, drawn_b: InertialProject
) -> None:
    with pytest.raises(ConfigError, match="already uses a drawn"):
        fp.start_free_form(drawn_b, "B")
    with pytest.raises(ConfigError, match="already uses the office generator"):
        fp.use_generator(base, "A")
    with pytest.raises(ConfigError, match="Unknown building"):
        fp.start_free_form(base, "C")
    with pytest.raises(ConfigError, match="free-form drawing first"):
        fp.add_wall(base, "A", (1, 1), (2, 1), thickness_m=0.1, material="drywall")


# ---------------------------------------------------------------------- drawing
def test_add_wall_in_world_frame_is_stored_in_the_local_frame(
    drawn_b: InertialProject, tmp_path: Path
) -> None:
    before = drawn_b.model_dump()
    start, end = (64.0, -20.0), (70.0, -20.0)
    edited = fp.add_wall(drawn_b, "B", start, end, thickness_m=0.15, material="brick")
    assert drawn_b.model_dump() == before  # immutable input
    wall = edited.world.floor_plans.b.walls[-1]  # type: ignore[union-attr]
    assert wall.id == "B-wall-1" and wall.material == "brick"
    assert wall.thickness.value == 0.15 and wall.thickness.provenance.kind == "declared_assumption"
    assert (wall.start, wall.end) == (
        fp.to_local(edited, "B", start),
        fp.to_local(edited, "B", end),
    )
    placed = next(w for w in fp.world_plan(edited, "B").walls if w.id == wall.id)
    assert placed.start == pytest.approx(start) and placed.end == pytest.approx(end)
    _round_trip(edited, tmp_path, "wall")
    again = fp.add_wall(edited, "B", start, (64.0, -24.0), thickness_m=0.1, material="drywall")
    assert again.world.floor_plans.b.walls[-1].id == "B-wall-2"  # type: ignore[union-attr]
    with pytest.raises(ConfigError, match="two different end points"):
        fp.add_wall(drawn_b, "B", start, start, thickness_m=0.1, material="drywall")
    with pytest.raises(ConfigError, match="Unknown material"):
        fp.add_wall(drawn_b, "B", start, end, thickness_m=0.1, material="unobtainium")
    with pytest.raises(ConfigError, match="Wall thickness"):
        fp.add_wall(drawn_b, "B", start, end, thickness_m=0.0, material="drywall")
    with pytest.raises(ConfigError, match="finite"):
        fp.add_wall(drawn_b, "B", start, (math.inf, 0.0), thickness_m=0.1, material="drywall")


def test_add_aperture_projects_onto_the_nearest_wall(base: InertialProject) -> None:
    project = fp.start_free_form(base, "A")
    project = fp.add_wall(
        project, "A", (4.0, 3.0), (10.0, 3.0), thickness_m=0.1, material="drywall"
    )
    door = fp.add_aperture(project, "A", "door", (7.0, 3.3), width_m=1.0, material="wood")
    a = door.world.floor_plans.a.apertures[-1]  # type: ignore[union-attr]
    assert (a.kind, a.state, a.wall_id) == ("door", "open", "A-wall-1")
    assert a.center == pytest.approx((7.0, 3.0))
    window = fp.add_aperture(
        project, "A", "window", (5.0, 2.9), width_m=0.8, material="glass", state="locked"
    )
    assert window.world.floor_plans.a.apertures[-1].state is None  # type: ignore[union-attr]
    with pytest.raises(ConfigError, match="runs past an end"):
        fp.add_aperture(project, "A", "door", (4.1, 3.0), width_m=1.0, material="wood")
    with pytest.raises(ConfigError, match="Click within"):
        fp.add_aperture(project, "A", "door", (6.0, 5.5), width_m=0.9, material="wood")
    with pytest.raises(ConfigError, match="Aperture kind"):
        fp.add_aperture(project, "A", "hatch", (7.0, 3.0), width_m=0.9, material="wood")
    with pytest.raises(ConfigError, match="Door state"):
        fp.add_aperture(
            project, "A", "door", (7.0, 3.0), width_m=0.9, material="wood", state="ajar"
        )


def test_add_solid_rectangle_and_validation_overlay(base: InertialProject) -> None:
    project = fp.start_free_form(base, "A")
    edited = fp.add_solid(
        project,
        "A",
        "cabinet",
        (9.0, 4.0),
        width_m=1.2,
        depth_m=0.5,
        material="metal",
        magnetic_moment_a_m2=0.4,
    )
    solid = edited.world.floor_plans.a.solids[-1]  # type: ignore[union-attr]
    assert solid.id == "A-cabinet-1" and solid.magnetic_moment.value == 0.4
    assert solid.footprint.shape().area == pytest.approx(0.6)
    assert solid.footprint.provenance.kind == "declared_assumption"
    # A cabinet dropped across the entrance is accepted as an edit but flagged by the check.
    entrance = next(a for a in project.world.floor_plans.a.apertures if a.id == "A-entrance")  # type: ignore[union-attr]
    blocked = fp.add_solid(
        project, "A", "server_rack", entrance.center, width_m=3.0, depth_m=1.0, material="metal"
    )
    assert not edits.world_check(blocked).valid
    with pytest.raises(ConfigError, match="Furniture kind"):
        fp.add_solid(project, "A", "piano", (9.0, 4.0), width_m=1, depth_m=1, material="wood")
    with pytest.raises(ConfigError, match="Magnetic moment"):
        fp.add_solid(
            project,
            "A",
            "desk",
            (9.0, 4.0),
            width_m=1,
            depth_m=1,
            material="wood",
            magnetic_moment_a_m2=-1.0,
        )


# ---------------------------------------------------------------------- editing
def test_dragging_a_wall_carries_its_apertures(drawn_b: InertialProject) -> None:
    plan = fp.world_plan(drawn_b, "B")
    wall_id = next(a.wall_id for a in plan.apertures if a.id == "B-meeting-door")
    carried = {a.id: a.center for a in plan.apertures if a.wall_id == wall_id}
    moved = fp.move_element(drawn_b, "B", wall_id, (0.0, 0.5))
    after = fp.world_plan(moved, "B")
    old = next(w for w in plan.walls if w.id == wall_id)
    new = next(w for w in after.walls if w.id == wall_id)
    assert new.start == pytest.approx((old.start[0], old.start[1] + 0.5))
    for a in after.apertures:
        if a.id in carried:
            assert a.center == pytest.approx((carried[a.id][0], carried[a.id][1] + 0.5))
    assert fp.move_element(drawn_b, "B", wall_id, (0.0, 0.0)) is drawn_b


def test_dragging_an_aperture_slides_it_along_its_wall(drawn_b: InertialProject) -> None:
    plan = fp.world_plan(drawn_b, "B")
    door = next(a for a in plan.apertures if a.id == "B-meeting-door")
    wall = next(w for w in plan.walls if w.id == door.wall_id)
    moved = fp.move_element(drawn_b, "B", door.id, (0.3, 2.0))
    new = next(a for a in fp.world_plan(moved, "B").apertures if a.id == door.id)
    assert wall.line().distance(__import__("shapely").Point(new.center)) < 1e-9


def test_drag_furniture_remove_material_and_door_state(drawn_b: InertialProject) -> None:
    plan = fp.world_plan(drawn_b, "B")
    solid = plan.solids[0]
    moved = fp.move_element(drawn_b, "B", solid.id, (0.2, -0.1))
    shifted = next(s for s in fp.world_plan(moved, "B").solids if s.id == solid.id)
    assert shifted.footprint.shape().centroid.x == pytest.approx(
        solid.footprint.shape().centroid.x + 0.2
    )
    wall = plan.walls[5]
    removed = fp.remove_element(drawn_b, "B", wall.id)
    after = fp.world_plan(removed, "B")
    assert wall.id not in {w.id for w in after.walls}
    assert all(a.wall_id != wall.id for a in after.apertures)
    concrete = fp.set_element_material(drawn_b, "B", wall.id, "concrete")
    assert next(w for w in fp.world_plan(concrete, "B").walls if w.id == wall.id).material == (
        "concrete"
    )
    locked = fp.set_door_state(drawn_b, "B", "B-meeting-door", "locked")
    assert (
        next(a for a in fp.world_plan(locked, "B").apertures if a.id == "B-meeting-door").state
        == "locked"
    )
    with pytest.raises(ConfigError, match="not a door"):
        fp.set_door_state(drawn_b, "B", wall.id, "open")
    with pytest.raises(ConfigError, match="has no material"):
        fp.set_element_material(drawn_b, "B", "B-entry-access", "wood")
    with pytest.raises(ConfigError, match="No element"):
        fp.remove_element(drawn_b, "B", "B-nothing")


# ---------------------------------------------------------------------- picking and snapping
def test_element_at_prefers_apertures_and_respects_tolerance(drawn_b: InertialProject) -> None:
    plan = fp.world_plan(drawn_b, "B")
    door = next(a for a in plan.apertures if a.id == "B-meeting-door")
    assert fp.element_at(drawn_b, "B", door.center) == door.id
    solid = plan.solids[0]
    c = solid.footprint.shape().centroid
    assert fp.element_at(drawn_b, "B", (c.x, c.y)) == solid.id
    assert fp.element_at(drawn_b, "B", (-500.0, -500.0)) is None


def test_snapping_to_wall_ends_and_to_the_local_grid(drawn_b: InertialProject) -> None:
    corner = fp.world_plan(drawn_b, "B").walls[0].start
    near = (corner[0] + 0.1, corner[1] - 0.1)
    assert fp.snap_point(drawn_b, "B", near, vertex_tolerance_m=0.3) == corner
    snapped = fp.snap_point(drawn_b, "B", (63.37, -19.12), grid_m=0.5)
    local = fp.to_local(drawn_b, "B", snapped)
    assert local[0] / 0.5 == pytest.approx(round(local[0] / 0.5))
    assert local[1] / 0.5 == pytest.approx(round(local[1] / 0.5))
    assert fp.snap_point(drawn_b, "B", (63.37, -19.12)) == (63.37, -19.12)


def test_element_list_and_materials_table_paths(base: InertialProject) -> None:
    plan = fp.world_plan(base, "A")
    elements = fp.element_list(plan)
    kinds = {e.kind for e in elements}
    assert kinds == {"wall", "aperture", "solid", "access_point", "room"}
    assert len(elements) == sum(
        len(x) for x in (plan.walls, plan.apertures, plan.solids, plan.access_points, plan.rooms)
    )
    path = fp.material_path(base, "brick", "loss_24")
    edited = edits.set_parameter(base, path, 9.5)
    assert edited.world.materials.get("brick").loss_24.value == 9.5
    assert edited.world.materials.get("brick").loss_24.provenance.kind == "declared_assumption"
    with pytest.raises(ConfigError, match="reflection_magnitude must lie"):
        edits.set_parameter(base, fp.material_path(base, "brick", "reflection_magnitude"), 1.5)
    with pytest.raises(ConfigError, match="not an editable material column"):
        fp.material_path(base, "brick", "magnetic_relevant")
    with pytest.raises(ConfigError, match="No material"):
        fp.material_path(base, "adamantium", "loss_24")


def test_drawn_plan_hash_feeds_the_world_hash(drawn_b: InertialProject) -> None:
    edited = fp.add_wall(
        drawn_b, "B", (64.0, -20.0), (70.0, -20.0), thickness_m=0.1, material="wood"
    )
    before = _sha(compose_world(drawn_b.world).model_dump_json())
    after = _sha(compose_world(edited.world, validate=False).model_dump_json())
    assert before != after
    with pytest.raises(GeometryError):  # the new wall cuts through desks: runs refuse it
        compose_world(edited.world)
    check = edits.world_check(edited)  # the editor still sees the geometry and the issues
    assert check.world is not None and not check.valid
    assert any("B-wall-1" in issue.element_ids for issue in check.issues)


def test_published_world_schema_matches_the_model() -> None:
    from thesisim.world.composition import WorldProject

    path = Path(__file__).resolve().parents[2] / "docs/thesisim/assets/world.schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    assert schema == WorldProject.model_json_schema()
    assert "floor_plans" in schema["$defs"]["WorldConfig"]["properties"]
    assert "floor_plans" not in schema["$defs"]["WorldConfig"].get("required", [])


def test_floorplan_edit_module_imports_no_qt() -> None:
    import subprocess
    import sys

    code = (
        "import sys; import thesisim.batch.floorplan_edits; "
        "print(any(m.startswith('PySide6') for m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
