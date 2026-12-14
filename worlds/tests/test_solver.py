"""Tests for the solver and the compiler: placements follow the plan, and every library item draws."""

import copy
import json
import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worlds.compiler.build import build_scene, render_html
from worlds.format.schema import check_plan, get_catalog, has_errors, is_water_body
from worlds.solver.solve import solve

EXAMPLES = Path(__file__).resolve().parents[1] / "format" / "examples"


def _example(name: str) -> dict:
    return json.loads((EXAMPLES / f"{name}.json").read_text())


def _by_id(world):
    return {o.id: o for o in world.objects}


@pytest.mark.parametrize("name", ["mountain_lake_cabin", "cozy_room"])
def test_solve_is_deterministic_and_inside_the_terrain(name):
    a, b = solve(_example(name)), solve(_example(name))
    assert [o.pos for o in a.objects] == [o.pos for o in b.objects] and a.scatter == b.scatter
    half = a.terrain.size / 2
    for obj in a.objects:
        assert abs(obj.pos[0]) <= half + 1e-6 and abs(obj.pos[2]) <= half + 1e-6, obj.id


def test_relations_are_honoured():
    room = _by_id(solve(_example("cozy_room")))
    mug, table, sofa = room["mug"], room["coffee_table"], room["sofa"]
    assert mug.pos[0] == table.pos[0] and mug.pos[2] == table.pos[2]
    assert math.isclose(mug.pos[1], table.pos[1] + table.size[1])
    assert table.pos[2] < sofa.pos[2]
    assert math.isclose(abs(room["window"].pos[0]), 3 - room["window"].size[2] / 2 - 0.05, abs_tol=1e-6)
    assert room["window"].pos[1] > 0.5 and room["fireplace"].pos[1] == 0


def test_water_items_float_and_scatter_stays_dry():
    world = solve(_example("mountain_lake_cabin"))
    objects = _by_id(world)
    lake = next(w for w in world.water if w.kind == "lake")
    for boat in ("canoe", "dock"):
        assert objects[boat].pos[1] == lake.level
        assert math.hypot(objects[boat].pos[0] - lake.x, objects[boat].pos[2] - lake.z) < lake.r
    pines = next(s for s in world.scatter if s["item"] == "pine")["copies"]
    assert len(pines) >= 50
    for x, _y, z, *_ in pines:
        assert world.terrain.height_at(x, z) >= lake.level and math.hypot(x - lake.x, z - lake.z) >= lake.r - 1e-6


def test_solid_objects_do_not_overlap_much():
    world = solve(_example("cozy_room"))
    solid = [o for o in world.objects if o.size[1] > 0.05 and o.id not in ("mug",)]
    for i, a in enumerate(solid):
        for b in solid[i + 1 :]:
            gap = math.hypot(a.pos[0] - b.pos[0], a.pos[2] - b.pos[2])
            assert gap > 0.5 * min(a.radius, b.radius), (a.id, b.id, gap)


def test_mutated_valid_plans_never_crash_the_solver():
    rng = random.Random(0)
    base = _example("mountain_lake_cabin")
    tried = 0
    for _ in range(300):
        plan = copy.deepcopy(base)
        obj = rng.choice(plan["objects"][1:])
        obj["scale"] = round(rng.uniform(0.25, 4), 2)
        plan["terrain"]["preset"] = rng.choice(["flat", "hills", "mountain_valley", "dunes", "beach"])
        plan["terrain"]["seed"] = rng.randrange(2**31)
        plan["terrain"]["size"] = rng.choice([30, 80, 200])
        if has_errors(check_plan(plan)):
            continue
        tried += 1
        json.dumps(build_scene(solve(plan), "x"))
    assert tried > 100


def _grid_plan(preset: str, size: float, items: list[str]) -> dict:
    objects = [{"id": "lake", "use": "lake", "at": [0, 0]}] if preset == "flat" else []
    for k, item in enumerate(items):
        objects.append(
            {"id": f"o{k}", "use": item, "at": [(k % 7) * size / 8 - size * 0.38, (k // 7) * size / 8 - size * 0.38]}
        )
    return {
        "version": "world.v1",
        "terrain": {"preset": preset, "size": size},
        "sky": {"preset": "day"},
        "objects": objects,
    }


def test_every_library_item_draws():
    catalog = get_catalog()
    outdoor = [i for i, it in catalog.items() if it["on"] in ("ground", "water", "any", "surface") and i != "lake"]
    indoor = [i for i, it in catalog.items() if it["on"] in ("floor", "wall", "any", "surface")]
    assert set(outdoor) | set(indoor) | {"lake"} == set(catalog)
    for preset, size, items in (("flat", 200, outdoor), ("room", 20, indoor)):
        for start in range(0, len(items), 35):
            plan = _grid_plan(preset, size, items[start : start + 35])
            assert not has_errors(check_plan(plan)), check_plan(plan)[:3]
            scene = build_scene(solve(plan), preset)
            assert all(o["parts"] for o in scene["objects"])
            pools = sum(is_water_body(catalog[o["use"]]) for o in plan["objects"])
            assert len(scene["objects"]) == len(plan["objects"]) - pools
            assert '"three"' in render_html(scene)


def test_dock_starts_at_the_shore_and_cabin_faces_the_lake():
    world = solve(_example("mountain_lake_cabin"))
    objects = _by_id(world)
    lake = next(w for w in world.water if w.kind == "lake")
    dock, cabin = objects["dock"], objects["cabin"]
    from_centre = math.hypot(dock.pos[0] - lake.x, dock.pos[2] - lake.z)
    assert math.isclose(from_centre + dock.size[0] / 2, lake.r + 1.0, abs_tol=1e-6)
    to_lake = math.degrees(math.atan2(lake.x - cabin.pos[0], lake.z - cabin.pos[2]))
    assert math.isclose(cabin.rot, to_lake, abs_tol=1e-6)
