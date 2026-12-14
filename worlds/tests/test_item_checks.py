"""Tests for the item structure scores and grade: each score moves the way the prompt says it should."""

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worlds.gen.item_prompts import MATERIALS
from worlds.items.checks import (
    SCORE_NAMES,
    WARNING_FLOOR,
    grade_item,
    score_colour,
    score_proportion,
    score_symmetry,
)
from worlds.items.voxels import voxelize

EXAMPLES = Path(__file__).resolve().parents[1] / "items" / "examples"
CAR_PROMPT = {"text": "a red car", "noun": "car", "category": "vehicles", "shape": "long", "colour_family": "red"}


def _example(name: str) -> dict:
    return json.loads((EXAMPLES / f"{name}.json").read_text())


def _item(commands: list, grid: int = 24) -> dict:
    return {"version": "item.v1", "grid": grid, "commands": commands}


def test_mirrored_item_symmetry_is_1():
    half = [
        {"box": [2, 0, 2, 20, 3, 10], "block": "oak"},
        {"box": [4, 4, 4, 8, 9, 6], "block": "red"},
        {"sphere": {"center": [15, 6, 7], "radius": 2}, "block": "blue"},
    ]
    mirrored = []
    for command in half:
        image = copy.deepcopy(command)
        if "box" in image:
            x0, y0, z0, x1, y1, z1 = image["box"]
            image["box"] = [x0, y0, 22 - z1, x1, y1, 22 - z0]
        else:
            image["sphere"]["center"][2] = 22 - image["sphere"]["center"][2]
        mirrored.append(image)
    cells = voxelize(_item(half + mirrored)).cells
    assert score_symmetry(cells) == 1.0
    lopsided = voxelize(_item([*half, {"box": [2, 0, 11, 6, 2, 20], "block": "oak"}])).cells
    assert score_symmetry(lopsided) < 0.5


def test_symmetry_is_colour_aware():
    same = voxelize(_item([{"box": [0, 0, 0, 9, 4, 9], "block": "oak"}])).cells
    split = voxelize(
        _item([{"box": [0, 0, 0, 9, 4, 9], "block": "oak"}, {"box": [0, 0, 0, 4, 4, 4], "block": "red"}])
    ).cells
    assert score_symmetry(same) == 1.0 and score_symmetry(split) < score_symmetry(same)


def test_one_stray_block_past_the_side_keeps_the_mirror():
    car = _example("sports_car")
    car["commands"].append({"part": "mirror", "box": [20, 8, 23, 20, 8, 23], "block": "red"})
    assert score_symmetry(voxelize(car).cells) >= 0.95


def test_dark_wood_counts_as_wooden():
    chair = _example("wooden_chair")
    for command in chair["commands"]:
        if command["block"] == "oak":
            command["block"] = "dark_wood"
    prompt = {"text": "a wooden chair", "shape": "tall", "colour_family": MATERIALS["wooden"]}
    assert grade_item(json.dumps(chair), json.loads(json.dumps(prompt)))["scores"]["colour"] >= 0.8


def test_the_prompt_grid_gates_the_item():
    car = json.dumps(_example("sports_car"))
    assert grade_item(car, {**CAR_PROMPT, "grid": 32})["gate"]
    wrong = grade_item(car, {**CAR_PROMPT, "grid": 24})
    assert not wrong["gate"] and [issue["code"] for issue in wrong["issues"]] == ["wrong_grid"]


def test_a_cut_off_item_grades_as_a_parse_error():
    text = json.dumps(_example("sports_car"))
    grade = grade_item(text[: len(text) // 2], CAR_PROMPT)
    assert not grade["gate"] and [issue["code"] for issue in grade["issues"]] == ["parse"]


def test_red_car_beats_blue_car_on_colour():
    red = _example("sports_car")
    blue = copy.deepcopy(red)
    for command in blue["commands"]:
        if command["block"] == "red":
            command["block"] = "blue"
    red_grade, blue_grade = grade_item(json.dumps(red), CAR_PROMPT), grade_item(json.dumps(blue), CAR_PROMPT)
    assert red_grade["scores"]["colour"] == 1.0 and blue_grade["scores"]["colour"] < 0.3
    assert red_grade["structure"] > blue_grade["structure"]
    assert score_colour(voxelize(red).cells, set()) is None


def test_tower_wider_than_tall_fails_proportion():
    slab = voxelize(_item([{"box": [0, 0, 0, 20, 5, 20], "block": "stone"}])).cells
    tower = voxelize(_item([{"box": [8, 0, 8, 13, 22, 13], "block": "stone"}])).cells
    assert score_proportion(slab, "tall") == 0.0 and score_proportion(tower, "tall") == 1.0
    wall = voxelize(_item([{"box": [0, 0, 8, 20, 12, 10], "block": "stone"}])).cells
    assert score_proportion(wall, "tall") == 0.5
    assert score_proportion(slab, "flat") == 1.0 and score_proportion(tower, "round") == 0.0
    assert score_proportion(slab, None) is None


def test_long_means_along_x():
    along_x = voxelize(_item([{"box": [0, 0, 8, 20, 4, 12], "block": "red"}])).cells
    along_z = voxelize(_item([{"box": [8, 0, 0, 12, 4, 20], "block": "red"}])).cells
    assert score_proportion(along_x, "long") == 1.0 and score_proportion(along_z, "long") == 0.5


@pytest.mark.parametrize("text", ["not an item", "", None, '{"version": "item.v1", "grid": 24, "commands": []}', 42])
def test_invalid_text_scores_0(text):
    grade = grade_item(text, CAR_PROMPT)
    assert grade["gate"] is False and grade["issues"]
    assert grade["structure"] == 0 and grade["composite_structure"] == 0 and grade["composite"] is None
    assert grade["scores"] == dict.fromkeys(SCORE_NAMES, 0.0)
    assert grade_item(text, CAR_PROMPT, visual=0.9)["composite"] == 0.0


def test_composite_and_warning_penalty():
    car = _example("sports_car")
    grade = grade_item(json.dumps(car), CAR_PROMPT, visual=0.5)
    assert grade["gate"] and grade["warnings"] == 0
    assert grade["composite"] == pytest.approx(0.6 * 0.5 + 0.4 * grade["structure"])
    assert grade["composite_structure"] == pytest.approx(grade["structure"])
    for _ in range(6):
        car["commands"].append(copy.deepcopy(car["commands"][-1]))
    warned = grade_item(json.dumps(car), CAR_PROMPT)
    assert warned["warnings"] == 6
    assert warned["composite_structure"] == pytest.approx(WARNING_FLOOR * warned["structure"])


def test_prompt_keys_are_optional():
    grade = grade_item(json.dumps(_example("dog")), {})
    assert grade["gate"] and grade["scores"]["colour"] is None and grade["scores"]["proportion"] is None
    assert 0 < grade["structure"] <= 1
    bird = json.dumps(_example("bird_in_flight"))
    assert grade_item(bird, {"airborne": False})["warnings"] == 1
    assert grade_item(bird, {"airborne": True})["warnings"] == 0


def test_examples_score_well():
    for path in sorted(EXAMPLES.glob("*.json")):
        grade = grade_item(path.read_text(), {"airborne": path.stem == "bird_in_flight"})
        assert grade["gate"] and grade["scores"]["detail"] > 0.5 and grade["scores"]["fill"] > 0.5, path.stem
