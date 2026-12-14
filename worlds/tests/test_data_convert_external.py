"""Tests for converting public voxel exports without a Parquet dependency."""

import json

import pytest

from worlds.data.convert_external import convert_dataset, convert_voxels, read_rows
from worlds.items.voxels import voxelize


def test_voxel_grid_round_trip():
    """A small colored grid is covered exactly by item commands."""
    grid = [[[None for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for x in range(2):
        for y in range(2):
            for z in range(2):
                grid[x][y][z] = "stone"
    items = convert_voxels({"voxel": grid})
    assert len(items) == 1
    assert voxelize(items[0][0]).cells == {
        (x, y, z): "stone" for x in range(2) for y in range(2) for z in range(2)
    }


def test_unapproved_license_is_refused(tmp_path):
    """A noncommercial license cannot enter conversion."""
    with pytest.raises(ValueError, match="unapproved license"):
        convert_dataset({"id": "fixture", "license": "CC-BY-NC-4.0", "verdict": "allowed"}, tmp_path)


def test_held_out_prompt_is_dropped(tmp_path):
    """Held-out prompts are never emitted as training rows."""
    (tmp_path / "rows.jsonl").write_text(json.dumps({
        "id": "one", "prompt": "A crown", "voxels": [[0, 0, 0, "stone"]]
    }) + "\n")
    rows, report = convert_dataset({
        "id": "fixture", "license": "MIT", "verdict": "allowed", "text_model": "fixture-model"
    }, tmp_path)
    assert rows == []
    assert report["held_out_prompt"] == 1


def test_boolean_voxel_label_is_reported_unsupported(tmp_path):
    """A scene label alone never creates invented voxel geometry."""
    (tmp_path / "rows.jsonl").write_text(json.dumps({
        "id": "one", "prompt": "A table", "voxel": True, "messages": [{"role": "assistant", "content": "<html></html>"}]
    }) + "\n")
    rows, report = convert_dataset({
        "id": "fixture", "license": "MIT", "verdict": "allowed", "text_model": "fixture-model"
    }, tmp_path)
    assert rows == []
    assert report["unsupported_html_rows"] == 1


def test_full_jsonl_takes_precedence_over_preview(tmp_path):
    """A downloaded sample does not duplicate rows in the full file."""
    (tmp_path / "samples.jsonl").write_text(json.dumps({"row_preview": {"id": "sample"}}) + "\n")
    (tmp_path / "data").mkdir()
    (tmp_path / "data/full.jsonl").write_text(json.dumps({"id": "full"}) + "\n")
    assert [row["id"] for _, row in read_rows(tmp_path)] == ["full"]


def test_missing_source_ids_stay_unique_and_keep_geometry_metadata(tmp_path):
    cells = [[x, y, z, "oak"] for x in range(6) for y in range(6) for z in range(6)]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps({
        "prompt": "a wooden block", "voxels": cells,
    }) + "\n" for _ in range(2)))
    rows, report = convert_dataset({
        "id": "fixture", "license": "MIT", "verdict": "allowed", "text_model": "fixture-model",
    }, tmp_path)
    assert report["converted"] == 2
    assert [row["id"] for row in rows] == ["fixture:0:0", "fixture:1:0"]
    assert all(row["grid"] == 16 and row["airborne"] is False for row in rows)
