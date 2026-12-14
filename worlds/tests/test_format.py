"""Tests for the world.v1 checker: examples pass, each rule fires on the plan that breaks it, nothing raises."""

import copy
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worlds.format.guide import build_format_guide
from worlds.format.schema import (
    CATALOG_PATH,
    COLOR_NAMES,
    ERROR_CODES,
    MATERIALS,
    MAX_OBJECTS,
    RELATIONS,
    SHAPES,
    SKY_PRESETS,
    TERRAIN_PRESETS,
    WARNING_CODES,
    check_plan,
    format_issues,
    get_catalog,
    has_errors,
    parse_plan,
)
from worlds.gen.design import THINKING_STEPS, build_design_guide, check_thinking

EXAMPLES = Path(__file__).resolve().parents[1] / "format" / "examples"
LAKE, ROOM = "mountain_lake_cabin.json", "cozy_room.json"


def _example(name: str) -> dict:
    return json.loads((EXAMPLES / name).read_text())


def _found(plan: object) -> set[tuple[str, str]]:
    return {(issue.path, issue.code) for issue in check_plan(plan)}


def _set(path: list, value):
    def mutate(plan):
        node = plan
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return mutate


def _delete(path: list):
    def mutate(plan):
        node = plan
        for key in path[:-1]:
            node = node[key]
        del node[path[-1]]

    return mutate


def _many(*mutations):
    def mutate(plan):
        for m in mutations:
            m(plan)

    return mutate


def _append(path: list, value):
    def mutate(plan):
        node = plan
        for key in path:
            node = node[key]
        node.append(copy.deepcopy(value))

    return mutate


CAIRN = ["objects", 5]
BROKEN = [
    ("bad_type", LAKE, _set(["terrain"], []), "terrain"),
    ("missing_field", ROOM, _delete(["sky"]), "$.sky"),
    ("unknown_field", LAKE, _set(["objects", 2, "speed"], 3), "objects[2].speed"),
    ("bad_value", ROOM, _set(["version"], "world.v2"), "version"),
    ("bad_number", LAKE, _set(["objects", 0, "scale"], float("nan")), "objects[0].scale"),
    ("out_of_range", LAKE, _set(["terrain", "size"], 5000), "terrain.size"),
    ("over_cap", LAKE, _append(["objects"], {"id": "x", "use": "rock", "at": [1, 1]}), None),
    ("too_few", LAKE, _set(["objects"], []), "objects"),
    ("unknown_item", LAKE, _set(["objects", 1, "use"], "spaceship"), "objects[1].use"),
    ("unknown_shape", LAKE, _set([*CAIRN, "parts", 0, "shape"], "pyramid"), "objects[5].parts[0].shape"),
    ("duplicate_id", LAKE, _set(["objects", 2, "id"], "cabin"), "objects[2].id"),
    ("bad_target", LAKE, _set(["objects", 3, "place", "target"], "boathouse"), "objects[3].place.target"),
    ("cycle", LAKE, _set(["objects", 0], {"id": "lake", "use": "lake", "place": {"rel": "near", "target": "canoe"}}),
     "objects"),
    ("wrong_setting", ROOM, _append(["objects"], {"id": "boat", "use": "rowboat", "at": [1, 1]}), "objects[11].use"),
    ("no_water", LAKE, _set(["objects", 0, "use"], "boulder"), "objects[3].use"),
    ("bad_relation", LAKE, _set(["objects", 3, "place"], {"rel": "on", "target": "cairn"}), "objects[3].place.rel"),
    ("too_dense", LAKE, _set(["scatter", 0, "count"], 2000), "scatter[0].count"),
    ("hidden_part", LAKE, _append([*CAIRN, "parts"], {"shape": "sphere", "size": [0.9, 0.5, 0.8], "at": [0, 0.25, 0],
     "material": "stone", "color": "grey"}), "objects[5].parts[4]"),
    ("bad_size", LAKE, _many(_set([*CAIRN, "scale"], 4), _set([*CAIRN, "parts", 0, "size"], [20, 1, 1])),
     "objects[5].parts"),
    ("off_wall", ROOM, _set(["objects", 8, "at"], [0, 0.5]), "objects[8].at"),
    ("off_surface", ROOM, _many(_delete(["objects", 3, "place"]), _set(["objects", 3, "at"], [0, 0])), "objects[3]"),
]  # fmt: skip


def _broken_plan(name: str, mutate, code: str) -> dict:
    plan = _example(name)
    if code == "over_cap":
        for i in range(MAX_OBJECTS):
            mutate(plan)
            plan["objects"][-1]["id"] = f"x{i}"
    else:
        mutate(plan)
    return plan


@pytest.mark.parametrize("name", sorted(p.name for p in EXAMPLES.glob("*.json")))
def test_examples_pass_with_no_issues(name):
    assert check_plan(_example(name)) == []


@pytest.mark.parametrize(("code", "name", "mutate", "path"), BROKEN, ids=[row[0] for row in BROKEN])
def test_each_rule_fires(code, name, mutate, path):
    found = _found(_broken_plan(name, mutate, code))
    if path is None:
        assert code in {c for _, c in found}
    else:
        assert (path, code) in found, sorted(found)


def test_every_code_has_a_case():
    assert {row[0] for row in BROKEN} == set(ERROR_CODES + WARNING_CODES) - {"parse"}


def test_more_relation_and_part_rules():
    on_lake = _example(LAKE)
    on_lake["objects"][1]["place"] = {"rel": "on", "target": "lake"}
    assert ("objects[1].place.rel", "bad_relation") in _found(on_lake)
    buried = _example(LAKE)
    buried["objects"][5]["parts"][0]["at"] = [0, -1, 0]
    assert ("objects[5].parts[0]", "hidden_part") in _found(buried)
    boxed = _example(ROOM)
    boxed["objects"][10]["parts"] = [
        {"shape": "box", "size": [1, 1, 1], "at": [0, 0.5, 0]},
        {"shape": "box", "size": [0.2, 0.2, 0.2], "at": [0, 0.5, 0]},
    ]
    assert ("objects[10].parts[1]", "hidden_part") in _found(boxed)
    shore = _example(LAKE)
    shore["objects"][0]["use"] = "boulder"
    assert ("scatter[1].area", "no_water") in _found(shore)


def test_warnings_do_not_gate():
    plan = _example(ROOM)
    plan["objects"][8]["at"] = [0, 0.5]
    issues = check_plan(plan)
    assert [i.code for i in issues] == ["off_wall"] and not has_errors(issues)
    assert "try [0, 3.0]" in issues[0].message


@pytest.mark.parametrize("bad", [[], None, "x", 3, True])
def test_non_dict_plan(bad):
    assert _found(bad) == {("$", "bad_type")}


def test_odd_types_never_raise():
    plan = _example(LAKE)
    plan["objects"][1]["place"]["target"] = ["lake"]
    plan["scatter"][0]["around"] = {"id": "lake"}
    plan["terrain"]["size"] = 10**400
    plan["terrain"]["seed"] = True
    plan["scatter"][1]["count"] = 2.5
    found = _found(plan)
    assert {
        ("objects[1].place.target", "bad_target"),
        ("scatter[0].around", "bad_target"),
        ("terrain.size", "bad_number"),
        ("terrain.seed", "bad_value"),
        ("scatter[1].count", "bad_number"),
    } <= found


def test_regex_anchors():
    plan = _example(LAKE)
    plan["objects"][4]["id"] = "campfire\n"
    plan["objects"][3]["color"] = "#ff0000\n"
    assert {("objects[4].id", "bad_value"), ("objects[3].color", "bad_value")} <= _found(plan)


def test_messages_suggest_fix_and_stay_short():
    plan = _example(LAKE)
    plan["objects"][3]["use"] = "rowboats"
    plan["objects"][2]["place"]["target"] = "cabn"
    plan["objects"][1]["use"] = "x" * 10_000
    by_path = {i.path: i.message for i in check_plan(plan)}
    assert "rowboat" in by_path["objects[3].use"]
    assert "'cabin'" in by_path["objects[2].place.target"]
    assert "parts" in by_path["objects[1].use"]
    assert all(len(m) <= 200 for m in by_path.values())


def test_order_independent():
    for name in (LAKE, ROOM):
        plan = _example(name)
        random.Random(1).shuffle(plan["objects"])
        assert check_plan(plan) == []


def test_over_cap_work_is_bounded():
    plan = _example(LAKE)
    plan["objects"] = [{"id": "a", "use": "nope"}] * 200_000
    plan["scatter"] = [{"item": "nope"}] * 200_000
    assert len(check_plan(plan)) < 300


def test_format_issues_lists_errors_first():
    plan = _example(ROOM)
    plan["objects"][8]["at"] = [0, 0.5]
    plan["version"] = "v0"
    text = format_issues(check_plan(plan))
    assert text.splitlines()[0].startswith("error: version") and "warning: objects[8].at" in text


def test_parse_picks_plan_after_thinking():
    plan = json.dumps(_example(LAKE))
    for text in (
        f"I put {{cabin}} near {{lake}}.\n{plan}",
        f"```json\n{plan}\n```",
        f"{plan}\nThat is all }}",
        f'{{"version": "old"}} first try, then the fix: {plan}',
    ):
        found, issues = parse_plan(text)
        assert issues == [] and found == _example(LAKE), text[:60]


@pytest.mark.parametrize(
    "text",
    [
        '{"version": "world.v1", "version": "world.v1"}',
        '{"version": ' + "9" * 5000 + "}",
        '{"a":' * 20_000 + "1" + "}" * 20_000,
        "x" * 70_000,
        "no json here",
        None,
    ],
    ids=["duplicate_keys", "huge_int", "deep_nesting", "too_long", "no_json", "not_text"],
)
def test_parse_refuses(text):
    plan, issues = parse_plan(text)
    assert plan is None and [i.code for i in issues] == ["parse"]


def test_catalog_is_consistent():
    data = json.loads(CATALOG_PATH.read_text())
    ids = [item["id"] for item in data["items"]]
    assert len(ids) == len(set(ids)) and len(ids) >= 100
    known = set(data["train_types"]) | set(data["held_out_types"])
    for item in data["items"]:
        assert set(item["types"]) <= known, item["id"]
        assert set(item["types"]) & set(data["train_types"]), f"{item['id']} only appears in held-out types"
        assert 0 <= item["h"][0] <= item["h"][1] and 0 < item["w"][0] <= item["w"][1], item["id"]
        assert item["on"] in ("ground", "water", "floor", "wall", "surface", "any"), item["id"]


def test_any_items_work_both_ways():
    room = _example(ROOM)
    room["objects"].append({"id": "table", "use": "table", "at": [1, -1]})
    outdoor = _example(LAKE)
    outdoor["objects"].append({"id": "table", "use": "table", "at": [10, 10]})
    assert check_plan(room) == [] and check_plan(outdoor) == []


def test_guide_covers_the_format():
    guide, sized = build_format_guide("ids"), build_format_guide("sizes")
    for value in (*TERRAIN_PRESETS, *SKY_PRESETS, *RELATIONS, *SHAPES, *MATERIALS, *COLOR_NAMES, *get_catalog()):
        assert value in guide, value
    assert len(guide) <= 4000 and len(sized) > len(guide)
    example, issues = parse_plan(guide.split("Example:\n", 1)[1])
    assert issues == [] and check_plan(example) == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_thinking_shape_is_checked():
    good = "\n".join(f"{step}: something" for step in THINKING_STEPS)
    assert check_thinking(good) == []
    assert check_thinking("Scene: x\nFocus: y") == list(THINKING_STEPS[2:])
    assert check_thinking(good + "\n" + "\n".join(["extra"] * 5)) == ["short"]
    assert all(step in build_design_guide() for step in THINKING_STEPS)
