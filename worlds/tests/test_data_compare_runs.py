"""Paired eval comparison tests."""

import json

from worlds.eval.compare_runs import compare


def write_run(path, fixed=0):
    path.mkdir()
    rows = []
    for index in range(100):
        valid = index < 70 + fixed
        grade = {"gate": valid, "composite": None, "composite_structure": 0.8 if valid else 0}
        rows.append({"id": f"p{index}", "grade": grade, "output_tokens": 100,
                     "failure": None if valid else "parse", "category": "objects"})
    (path / "items.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (path / "summary.json").write_text(json.dumps({"max_new_tokens": 1000, "seconds": 5}))


def test_identical_runs_keep_a(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write_run(a)
    write_run(b)
    result = compare(a, b)
    assert result["decision"] == "KEEP a"
    assert result["b_minus_a"]["composite_ci95"] == [0, 0]


def test_fix_thirty_failures_keeps_b(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write_run(a)
    write_run(b, 30)
    result = compare(a, b)
    assert result["b_minus_a"]["composite_ci95"][0] > 0
    assert result["decision"] == "KEEP b"
