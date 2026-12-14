"""Tests for the item.v1 checker and voxelizer: shapes land where the format says, each rule fires, nothing raises."""

import copy
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worlds.format.schema import has_errors
from worlds.items.format import (
    AXES,
    BLOCKS,
    ERROR_CODES,
    MAX_COMMANDS,
    SHAPES,
    WARNING_CODES,
    WEDGE_LOW_SIDES,
    check_item,
    parse_item,
)
from worlds.items.guide import GUIDE_EXAMPLE, build_item_guide
from worlds.items.voxels import AXIS_INDEX, SHAPE_CELLS, WEDGE_SLOPES, find_bodies, voxelize

EXAMPLES = Path(__file__).resolve().parents[1] / "items" / "examples"
AIRBORNE = {"bird_in_flight"}
POOL = [None, True, -1, 10**400, float("nan"), "", "x" * 10_000, [], {}, [[]], "air", 0.5, 99, [1, 2, 3], "+x"]


def _example(name: str) -> dict:
    return json.loads((EXAMPLES / f"{name}.json").read_text())


def _minimal() -> dict:
    """A valid 16-grid slab: 10 x 4 x 5 blocks in two colours."""
    return {
        "version": "item.v1",
        "grid": 16,
        "commands": [
            {"part": "slab", "box": [0, 0, 0, 9, 2, 4], "block": "oak"},
            {"part": "top", "box": [0, 3, 0, 9, 3, 4], "block": "red"},
        ],
    }


def _cells(command: dict, grid: int = 16) -> dict:
    return voxelize({"grid": grid, "commands": [command]}).cells


def _codes(item: object, airborne: bool | None = None) -> set[str]:
    return {issue.code for issue in check_item(item, airborne)}


def test_examples_pass_clean():
    names = sorted(path.stem for path in EXAMPLES.glob("*.json"))
    assert len(names) == 12
    for name in names:
        issues = check_item(_example(name), airborne=name in AIRBORNE)
        assert issues == [], (name, issues)


def test_shape_maps_cover_the_format():
    assert tuple(SHAPE_CELLS) == SHAPES
    assert tuple(WEDGE_SLOPES) == WEDGE_LOW_SIDES
    assert tuple(AXIS_INDEX) == AXES


def test_radius_3_is_7_wide():
    sphere = _cells({"sphere": {"center": [8, 8, 8], "radius": 3}, "block": "red"})
    cylinder = _cells({"cylinder": {"axis": "y", "center": [8, 8], "radius": 3, "from": 0, "to": 4}, "block": "red"})
    for cells in (sphere, cylinder):
        for axis in (0, 2):
            values = {cell[axis] for cell in cells}
            assert (min(values), max(values)) == (5, 11)
    assert {cell[1] for cell in sphere} == set(range(5, 12))
    even = _cells({"sphere": {"center": [7.5, 7.5, 7.5], "radius": 3.5}, "block": "red"})
    assert {cell[0] for cell in even} == set(range(4, 12))


@pytest.mark.parametrize("center", [[8, 8], [8.5, 8.5], [8.5, 8]])
@pytest.mark.parametrize("ends", [(2, 9), (9, 2)])
def test_cone_tip_at_to(center, ends):
    start, end = ends
    cells = _cells({"cone": {"axis": "y", "center": center, "radius": 3, "from": start, "to": end}, "block": "red"})
    layers = {cell[1] for cell in cells}
    assert layers == set(range(min(ends), max(ends) + 1))
    tip = {(x, z) for x, y, z in cells if y == end}
    base = {(x, z) for x, y, z in cells if y == start}
    assert 1 <= len(tip) <= 4 and len(base) > 20
    assert all(abs(x - center[0]) < 1 and abs(z - center[1]) < 1 for x, z in tip)


def test_wedge_heights():
    cells = _cells({"wedge": {"box": [0, 0, 0, 4, 4, 0], "low": "+x"}, "block": "oak"})
    assert [max(y for x, y, _ in cells if x == column) + 1 for column in range(5)] == [5, 4, 3, 2, 1]
    flipped = _cells({"wedge": {"box": [4, 4, 2, 0, 0, 6], "low": "-z"}, "block": "oak"})
    assert [max(y for _, y, z in flipped if z == row) + 1 for row in range(2, 7)] == [1, 2, 3, 4, 5]
    assert all(min(y for x, y, z in flipped if z == row) == 0 for row in range(2, 7))


def test_line_fills_exactly_from_its_start_to_its_end():
    command = {"line": {"from": [7, 0, 7], "to": [7, 6, 7], "radius": 1}, "block": "oak"}
    cells = _cells(command)
    assert {y for _, y, _ in cells} == set(range(7)) and {(x, z) for x, _, z in cells} == {
        (x, z) for x in (6, 7, 8) for z in (6, 7, 8)
    }
    item = _minimal()
    item["commands"].append(command)
    assert not has_errors(check_item(item))
    diagonal = _cells({"line": {"from": [4, 4, 8], "to": [10, 10, 8], "radius": 2}, "block": "oak"})
    along = [((x - 4) + (y - 4)) / 2**0.5 for x, y, _ in diagonal]
    assert min(along) > -0.5 and max(along) < 6 * 2**0.5 + 0.5 and {(4, 4, 8), (10, 10, 8)} <= set(diagonal)


def test_line_endpoints_filled():
    cells = _cells({"line": {"from": [2, 1, 3], "to": [12, 9, 7], "radius": 0.5}, "block": "oak"})
    assert (2, 1, 3) in cells and (12, 9, 7) in cells
    assert len(find_bodies(cells)) == 1
    thick = _cells({"line": {"from": [8, 2, 8], "to": [8, 10, 8], "radius": 1}, "block": "oak"})
    assert {(x, z) for x, _, z in thick} == {(x, z) for x in (7, 8, 9) for z in (7, 8, 9)}


def test_air_carves_and_later_commands_overwrite():
    item = {
        "grid": 16,
        "commands": [
            {"box": [0, 0, 0, 4, 4, 4], "block": "oak"},
            {"box": [1, 1, 1, 3, 3, 3], "block": "air"},
            {"box": [0, 0, 0, 0, 0, 0], "block": "red"},
        ],
    }
    voxels = voxelize(item)
    assert (2, 2, 2) not in voxels.cells and (0, 2, 2) in voxels.cells
    assert len(voxels.cells) == 125 - 27
    assert voxels.cells[(0, 0, 0)] == "red"
    assert [stats.written for stats in voxels.stats] == [125, 27, 1]
    assert [stats.surviving for stats in voxels.stats] == [124 - 27, 27, 1]


def test_hollow_shells():
    sphere = _cells({"sphere": {"center": [8, 8, 8], "radius": 4}, "block": "red", "hollow": True})
    assert (8, 8, 8) not in sphere and (12, 8, 8) in sphere
    tube = _cells(
        {"cylinder": {"axis": "y", "center": [8, 8], "radius": 3, "from": 0, "to": 5}, "block": "red", "hollow": True}
    )
    assert (8, 0, 8) not in tube and (8, 5, 8) not in tube and (11, 0, 8) in tube
    box = _cells({"box": [0, 0, 0, 4, 4, 4], "block": "red", "hollow": True})
    assert len(box) == 125 - 27


def test_bird_is_one_airborne_body():
    voxels = voxelize(_example("bird_in_flight"))
    bodies = find_bodies(voxels.cells)
    assert len(bodies) == 1 and min(y for _, y, _ in voxels.cells) > 0
    assert "not_grounded" in _codes(_example("bird_in_flight"), airborne=False)
    assert check_item(_example("bird_in_flight")) == []


def test_floating_chimney():
    house = _example("tall_house")
    house["commands"].append({"part": "chimney pot", "box": [10, 29, 10, 11, 31, 11], "block": "stone"})
    issues = [issue for issue in check_item(house, airborne=False) if issue.code == "floating_part"]
    assert len(issues) == 1
    assert issues[0].path == f"commands[{len(house['commands']) - 1}]" and "chimney pot" in issues[0].message


def test_find_bodies_merges_the_ground():
    cells = {(0, 0, 0): "oak", (5, 0, 5): "oak", (5, 4, 5): "oak", (5, 5, 6): "oak"}
    bodies = find_bodies(cells)
    assert bodies[0] == {(0, 0, 0), (5, 0, 5)} and bodies[1] == {(5, 4, 5), (5, 5, 6)}


def _set(path: list, value):
    def mutate(item):
        node = item
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return mutate


def _add_command(command: dict):
    return lambda item: item["commands"].append(command)


ERROR_CASES = [
    ("bad_type", _set(["commands"], "boxes")),
    ("bad_type", _set(["commands", 0], [0, 0, 0])),
    ("missing_field", lambda item: item["commands"][0].pop("block")),
    ("missing_field", lambda item: item.pop("commands")),
    ("unknown_field", _set(["colour"], "red")),
    ("unknown_field", _set(["commands", 0, "size"], 3)),
    ("bad_value", _set(["version"], "item.v2")),
    ("bad_value", _set(["grid"], 20)),
    ("bad_value", _set(["name"], "x" * 41)),
    ("bad_value", _set(["commands", 0, "part"], "")),
    ("bad_value", _add_command({"cone": {"axis": "y", "center": [4, 4], "radius": 2, "from": 4, "to": 4}, "block": "red"})),
    ("bad_value", _add_command({"wedge": {"box": [0, 0, 0, 3, 3, 3], "low": "up"}, "block": "red"})),
    ("bad_value", _add_command({"line": {"from": [0, 0, 0], "to": [3, 3, 3], "radius": 5}, "block": "red"})),
    ("bad_value", _add_command({"sphere": {"center": [4, 4, 4], "radius": 0.25}, "block": "red"})),
    ("bad_value", _add_command({"line": {"from": [0, 0, 0], "to": [3, 3, 3], "radius": 1}, "block": "red", "hollow": True})),
    ("bad_number", _set(["commands", 0, "box", 0], 1.5)),
    ("bad_number", _set(["commands", 0, "box", 0], True)),
    ("bad_number", _add_command({"sphere": {"center": [4, 4, 4], "radius": 0}, "block": "red"})),
    ("bad_number", _add_command({"cylinder": {"axis": "y", "center": [4, 4], "radius": 2, "from": 0.5, "to": 3}, "block": "red"})),
    ("bad_shape", _set(["commands", 0, "sphere"], {"center": [4, 4, 4], "radius": 2})),
    ("bad_shape", lambda item: item["commands"][0].pop("box")),
    ("unknown_block", _set(["commands", 0, "block"], "wood")),
    ("unknown_block", _set(["commands", 0, "block"], "dark_grey")),
    ("too_many_commands", lambda item: item["commands"].extend([item["commands"][0]] * MAX_COMMANDS)),
    ("out_of_grid", _set(["commands", 0, "box", 3], 16)),
    ("out_of_grid", _add_command({"sphere": {"center": [4, 4, 1], "radius": 3}, "block": "red"})),
    ("out_of_grid", _add_command({"line": {"from": [0, 0, 0], "to": [0, 20, 0], "radius": 1}, "block": "red"})),
    ("empty_item", _set(["commands"], [])),
    ("empty_item", _add_command({"box": [0, 0, 0, 15, 15, 15], "block": "air"})),
    ("too_small", _set(["commands"], [{"box": [0, 0, 0, 2, 2, 2], "block": "oak"}, {"box": [0, 3, 0, 0, 3, 0], "block": "red"}])),
    ("floating_part", _add_command({"box": [12, 10, 12, 13, 11, 13], "block": "red"})),
]  # fmt: skip


@pytest.mark.parametrize(("code", "mutate"), ERROR_CASES)
def test_each_error_fires(code, mutate):
    item = _minimal()
    mutate(item)
    issues = check_item(item)
    assert code in {issue.code for issue in issues if issue.severity == "error"}, issues


def test_every_error_code_is_tested():
    assert {code for code, _ in ERROR_CASES} | {"parse", "wrong_grid"} == set(ERROR_CODES)


def test_wrong_grid_only_when_a_grid_is_asked_for():
    item = _minimal()
    assert check_item(item, grid=16) == [] and check_item(item) == []
    issues = check_item(item, grid=24)
    assert [(issue.path, issue.code) for issue in issues] == [("grid", "wrong_grid")] and has_errors(issues)
    assert "grid 24" in issues[0].message


def test_parse_finds_the_item():
    item, issues = parse_item("Parts: slab, top.\n" + json.dumps(_minimal()))
    assert issues == [] and item == _minimal()
    assert parse_item("no json here")[1][0].code == "parse"


def test_an_item_cut_off_mid_commands_is_a_parse_issue():
    text = "Parts: slab, top.\n" + json.dumps(_minimal())
    cut = text[: text.index('{"part": "top"') + len('{"part": "top", "box": [0, 3, 0, 9, 3, 4], "block": "red"}')]
    item, issues = parse_item(cut)
    assert item is None and [issue.code for issue in issues] == ["parse"]
    no_version = {key: value for key, value in _minimal().items() if key != "version"}
    assert parse_item(json.dumps(no_version)) == (no_version, [])


def test_hints():
    item = _minimal()
    item["commands"][0]["block"] = "wood"
    assert "tan or oak" in check_item(item)[0].message
    item["commands"][0]["block"] = "dark_grey"
    assert "dark_gray" in check_item(item)[0].message
    item = _minimal()
    item["commands"][0]["sphre"] = item["commands"][0].pop("box")
    assert any("'sphere'" in issue.message for issue in check_item(item))


def test_warnings():
    assert check_item(_minimal(), airborne=False) == []
    lifted = _minimal()
    for command in lifted["commands"]:
        command["box"][1] += 1
        command["box"][4] += 1
    assert _codes(lifted, airborne=False) == {"not_grounded"}
    assert _codes(lifted) == set() and _codes(lifted, airborne=True) == set()
    small = _minimal()
    small["grid"] = 32
    small["commands"][0]["box"] = [0, 0, 0, 14, 4, 4]
    small["commands"][1]["box"] = [0, 5, 0, 14, 5, 4]
    assert _codes(small) == {"small_for_grid"}
    repeated = _minimal()
    repeated["commands"].append(dict(repeated["commands"][0]))
    assert [issue.path for issue in check_item(repeated)] == ["commands[2]"]
    assert _codes(repeated) == {"no_effect"}
    plain = _minimal()
    plain["commands"][1]["block"] = "oak"
    assert _codes(plain) == {"one_colour"}
    wordy = _minimal()
    wordy["commands"][0]["part"] = "the long low wooden slab at the bottom"
    assert [(issue.path, issue.code) for issue in check_item(wordy)] == [("commands[0].part", "long_part_label")]
    assert all(not has_errors(check_item(item)) for item in (lifted, small, repeated, plain, wordy))


def test_guide_lists_the_format():
    guide = build_item_guide()
    for word in (*SHAPES, *BLOCKS, *WEDGE_LOW_SIDES, str(MAX_COMMANDS), "hollow", "air"):
        assert word in guide
    assert len(guide) < 4500
    example, issues = parse_item(guide)
    assert issues == [] and example == json.loads((EXAMPLES / GUIDE_EXAMPLE).read_text())
    assert check_item(example) == []


def _nodes(value, path=()):
    yield path
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _nodes(child, (*path, key))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from _nodes(child, (*path, i))


def _mutate(item: dict, rng: random.Random) -> dict:
    item = copy.deepcopy(item)
    path = rng.choice(list(_nodes(item))[1:])
    parent = item
    for key in path[:-1]:
        parent = parent[key]
    action = rng.random()
    if action < 0.5:
        parent[path[-1]] = copy.deepcopy(rng.choice(POOL))
    elif action < 0.7 and isinstance(parent[path[-1]], int | float) and not isinstance(parent[path[-1]], bool):
        parent[path[-1]] += rng.choice([-3, -1, 1, 3, 0.5])
    elif action < 0.85:
        del parent[path[-1]]
    elif isinstance(parent, list):
        parent.append(copy.deepcopy(parent[path[-1]]))
    else:
        parent[f"{path[-1]}_copy"] = copy.deepcopy(parent[path[-1]])
    return item


def test_mutations_never_raise():
    rng = random.Random(0)
    known = set(ERROR_CODES + WARNING_CODES)
    examples = [json.loads(path.read_text()) for path in sorted(EXAMPLES.glob("*.json"))]
    for _ in range(600):
        item = examples[rng.randrange(len(examples))]
        for _ in range(rng.randint(1, 3)):
            item = _mutate(item, rng)
        issues = check_item(item, airborne=rng.choice([None, True, False]))
        voxels = voxelize(item)
        for issue in issues:
            assert issue.code in known and len(issue.message) <= 200
        if not has_errors(issues):
            assert all(stats.clipped == 0 for stats in voxels.stats)


def test_voxelize_never_raises_on_junk():
    for junk in (None, [], {"grid": 10**9}, {"grid": 16, "commands": [None, {"box": "x", "block": 3}]}):
        assert voxelize(junk).cells == {}
    huge = {
        "grid": 16,
        "commands": [
            {"cylinder": {"axis": "y", "center": [8, 8], "radius": 1e9, "from": 0, "to": 10**12}, "block": "oak"}
        ],
    }
    assert len(voxelize(huge).cells) == 16**3
