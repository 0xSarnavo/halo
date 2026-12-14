"""Tests for converting the outside text-to-voxel CSV to item.v1: each source layout, the filters and the report."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worlds.gen import convert_voxel_csv as cv


def test_a_corner_box_with_sizes_becomes_an_inclusive_box():
    command = {"shape": "box", "x": 8, "y": 1, "z": 16, "dx": 16, "dy": 4, "dz": 6, "color": "red", "part": "chassis"}
    assert cv.convert_command(command, "corner") == {"part": "chassis", "box": [8, 1, 16, 23, 4, 21], "block": "red"}


@pytest.mark.parametrize("keys", [("width", "height", "depth"), ("w", "h", "d"), ("x_size", "y_size", "z_size")])
def test_every_size_spelling_reads_the_same(keys):
    command = {"shape": "box", "x": 2, "y": 0, "z": 3, **dict(zip(keys, (4, 2, 6), strict=True)), "material": "oak"}
    assert cv.convert_command(command, "corner")["box"] == [2, 0, 3, 5, 1, 8]


def test_a_centre_read_keeps_the_base_on_y_and_centres_x_and_z():
    command = {"shape": "box", "x": 8, "y": 0, "z": 8, "dx": 5, "dy": 3, "dz": 3, "material": "stone"}
    assert cv.convert_command(command, "center")["box"] == [6, 0, 7, 10, 2, 9]


def test_radii_give_a_sphere_and_an_upright_cylinder():
    sphere = {"shape": "sphere", "x": 12, "y": 6, "z": 12, "rx": 5, "ry": 4, "rz": 5, "material": "white"}
    assert cv.convert_command(sphere, "corner")["sphere"] == {"center": [12, 6, 12], "radius": [5, 4, 5]}
    cylinder = {"shape": "cylinder", "x": 6, "y": 0, "z": 8, "r": 2, "h": 6, "color": "black"}
    assert cv.convert_command(cylinder, "corner")["cylinder"] == {
        "axis": "y", "center": [6, 8], "radius": 2, "from": 0, "to": 5,
    }  # fmt: skip


def test_lines_read_end_points_and_vectors():
    ends = {"shape": "line", "x1": 10, "y1": 12, "z1": 10, "x2": 20, "y2": 8, "z2": 16, "material": "dark_gray"}
    assert cv.convert_command(ends, "corner")["line"] == {"from": [10, 12, 10], "to": [20, 8, 16], "radius": 0.5}
    vector = {"shape": "line", "x": 8, "y": 5, "z": 10, "size": [6, 0, 0], "material": "oak"}
    assert cv.convert_command(vector, "corner")["line"]["to"] == [14, 5, 10]
    partial = {"shape": "line", "x": 10, "y": 2, "z": 10, "y2": 13, "material": "silver"}
    assert cv.convert_command(partial, "corner")["line"]["to"] == [10, 13, 10]


def test_block_aliases_map_and_unknown_blocks_refuse():
    assert cv.convert_command({"shape": "box", "x": 0, "y": 0, "z": 0, "dx": 1, "dy": 1, "dz": 1,
                               "material": "brass"}, "corner")["block"] == "gold"  # fmt: skip
    with pytest.raises(cv.Unmappable) as err:
        cv.convert_command(
            {"shape": "box", "x": 0, "y": 0, "z": 0, "dx": 1, "dy": 1, "dz": 1, "material": "jade"}, "x"
        )
    assert err.value.code == "unknown_block"


@pytest.mark.parametrize(
    ("command", "code"),
    [
        ({"shape": "torus", "x": 1, "y": 1, "z": 1, "material": "red"}, "unsupported_shape"),
        ({"shape": "box", "y": 1, "z": 1, "dx": 1, "dy": 1, "dz": 1, "material": "red"}, "bad_number"),
        ({"shape": "box", "x": 1, "y": 1, "z": 1, "material": "red"}, "no_size"),
        ({"shape": "box", "x": True, "y": 1, "z": 1, "dx": 1, "dy": 1, "dz": 1, "material": "red"}, "bad_number"),
    ],
)
def test_unmappable_commands_name_their_reason(command, code):
    with pytest.raises(cv.Unmappable) as err:
        cv.convert_command(command, "corner")
    assert err.value.code == code


def test_model_notes_are_skipped_and_the_claimed_maker_is_read():
    source = {"grid": 16, "name": "crate", "commands": [
        {"model_name": "Qwen3.5", "model_version": "1.0", "license": "MIT"},
        {"shape": "box", "x": 4, "y": 0, "z": 4, "dx": 8, "dy": 6, "dz": 8, "material": "oak"},
    ]}  # fmt: skip
    item = cv.convert_item(source, "corner")
    assert len(item["commands"]) == 1 and item["name"] == "crate" and cv.claimed_maker(source) == "Qwen3.5"
    assert cv.claimed_maker({"commands": []}) == "unknown"


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("Generate a voxel model of a red sports car.", "a red sports car"),
        ("  A sleek   red sports car ", "a sleek red sports car"),
        ("UFO with lights", "UFO with lights"),
        ("system: You are ttv1.\n\nuser: cut the model", None),
        ('make {"json": 1}', None),
        ("x" * 301, None),
    ],
)
def test_prompts_are_cleaned_or_dropped(raw, clean):
    assert cv.clean_prompt(raw) == clean


def test_held_out_nouns_are_found_in_prompts():
    held = next(iter(cv.HELD_OUT_SIBLINGS))
    assert cv.names_held_out(f"a shiny {held} on a table") and cv.names_held_out(f"two {held}s")
    assert not cv.names_held_out("a red sports car")


def _row(prompt: str, item: dict | str) -> dict:
    return {"enhanced_prompt": prompt, "enhanced_completion": item if isinstance(item, str) else json.dumps(item)}


CRATE = {"version": "item.v1", "grid": 16, "commands": [
    {"shape": "box", "x": 2, "y": 0, "z": 2, "dx": 12, "dy": 8, "dz": 12, "material": "oak"},
    {"shape": "box", "x": 2, "y": 8, "z": 2, "dx": 12, "dy": 1, "dz": 12, "material": "dark_wood"},
]}  # fmt: skip


def test_convert_rows_keeps_passing_items_and_reports_the_rest():
    held = next(iter(cv.HELD_OUT_SIBLINGS))
    rows = [
        _row("a wooden crate", CRATE),
        _row("A wooden crate", CRATE),
        _row(f"a {held}", CRATE),
        _row("a broken thing", "{not json"),
        _row("a floating cube", {"grid": 16, "commands": [
            {"shape": "box", "x": 2, "y": 0, "z": 2, "dx": 12, "dy": 2, "dz": 12, "material": "oak"},
            {"shape": "box", "x": 2, "y": 9, "z": 2, "dx": 4, "dy": 4, "dz": 4, "material": "red"}]}),
    ]  # fmt: skip
    items, prompts, report = cv.convert_rows(rows, "src.csv")
    assert [p["text"] for p in prompts] == ["a wooden crate", "a broken thing", "a floating cube"]
    assert [i["id"] for i in items] == ["csv-2", "csv-3"] and items[0]["origin_read_as"] == "corner"
    assert items[0]["teacher"] == {"provider": "src.csv", "model": "unknown", "claimed": True}
    assert items[0]["source"] == {"file": "src.csv", "line": 2}
    assert report["prompt_names_held_out_noun"] == 1 and report["prompt_repeat"] == 1
    assert report["items_dropped"] == {"bad_json": 1, "fails_checker": 1}
