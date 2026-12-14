import hashlib
import json

import pytest

from pipeline import build_run_b
from pipeline.trellis_short import convert
from worlds.items.voxels import voxelize


def test_short_trellis_preserves_shape_colour_and_source():
    cells = [[x, y, z, "red" if x < 4 else "blue"]
             for x in range(1, 8) for y in range(0, 3) for z in range(2, 5)]
    original = {"id": "source-1", "grid": 16, "cells": cells,
                "prompt": {"id": "source-1", "text": "striped cube", "grid": 16, "airborne": False},
                "teacher": {"provider": "modal", "model": "microsoft/TRELLIS-text-xlarge"}}
    source = ("org/source", "revision-1", "unused", "rows.jsonl", "unused", json.dumps(original))
    row, reason = convert(source)
    assert reason == "candidate"
    assert row["source_row_id"] == "source-1"
    assert row["source_revision"] == "revision-1"
    assert len(row["item"]["commands"]) <= 60
    assert row["shape_iou"] == row["colour_match"] == 1
    assert voxelize(row["item"]).cells == {tuple(cell[:3]): cell[3] for cell in cells}


def test_run_b_preserves_run_a_and_keeps_judge_prose_out(tmp_path, monkeypatch):
    run_a = tmp_path / "run-a"
    run_a.mkdir()
    train_a = "".join(
        json.dumps({"row_id": f"run-a:{index}", "reasoning_effort": "none"}) + "\n"
        for index in range(1503)
    ).encode()
    test_a = b'{"row_id":"run-a:0","reasoning_effort":"none"}\n'
    (run_a / "sft-train.jsonl").write_bytes(train_a)
    (run_a / "sft-test.jsonl").write_bytes(test_a)
    rows = [
        {
            "source_row_id": f"source-{index}",
            "grid": 16,
            "prompt": {"text": "striped cube"},
            "teacher": {"provider": "modal", "model": "microsoft/TRELLIS-text-xlarge"},
            "judge_score": 4,
            "judge_comment": "Visible uneven edges.",
            "item": {
                "version": "item.v1",
                "grid": 16,
                "commands": [{"box": [2, 0, 2, 6, 4, 6], "block": "red"}],
            },
        }
        for index in range(78)
    ]
    snapshot = "".join(json.dumps(row) + "\n" for row in rows).encode()
    source = tmp_path / "qualifying.jsonl"
    source.write_bytes(snapshot)
    out = tmp_path / "run-b"
    with pytest.raises(ValueError, match="pinned TRELLIS revision"):
        build_run_b.build(run_a, source, out)
    assert not out.exists()

    monkeypatch.setattr(build_run_b, "TRELLIS_BLOB", hashlib.sha1(f"blob {len(snapshot)}\0".encode() + snapshot).hexdigest())
    build_run_b.build(run_a, source, out)
    actual = (out / "sft-train.jsonl").read_bytes()
    assert actual.startswith(train_a)
    assert (out / "sft-test.jsonl").read_bytes() == test_a
    added = [json.loads(line) for line in actual[len(train_a):].splitlines()]
    assert len(added) == 78
    assert added[0]["row_id"] == "trellis-short:source-0"
    assert added[0]["reasoning_effort"] == "none"
    assert added[0]["prompt"][-1]["reasoning_content"] == ""
    assert json.loads(added[0]["prompt"][-1]["content"]) == rows[0]["item"]
    assert b"Visible uneven edges." not in actual
