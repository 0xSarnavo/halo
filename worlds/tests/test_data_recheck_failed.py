"""Failed-try regrading tests."""

import json

from worlds.data.recheck_failed import recheck


def test_bad_number_empty_cut_and_saved_code(tmp_path):
    item = {"version": "item.v1", "grid": 16, "commands": [{"box": [0, 0, 0, 15.5, 4, 4], "block": "red"}]}
    rows = [
        {"id": "p", "prompt": {"id": "p", "text": "a car", "grid": 16},
         "rounds": [{"reply": json.dumps(item)}, {"reply": ""}, {"reply": "x" * 2000},
                    {"reply": "broken", "fail_code": "saved_failure"}]}
    ]
    path = tmp_path / "failed.jsonl"
    path.write_text(json.dumps(rows[0]) + "\n")
    output, counts = recheck([path])
    assert [row["fail_code"] for row in output] == ["bad_number", "saved_failure"]
    assert counts["empty"] == 1 and counts["cut"] == 1
