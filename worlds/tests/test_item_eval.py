"""Tests for the item eval (invalid output scores 0, summary maths) and the world eval it shares code with."""

import json
import statistics
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worlds.eval import generate, run_eval
from worlds.eval.run_item_eval import (
    build_item_messages,
    count_commands,
    resolve_composite,
    resolve_structure_scores,
    summarise,
)
from worlds.gen.item_prompts import build_item_prompt
from worlds.gen.item_teach import build_messages
from worlds.gen.prompts import build_prompt
from worlds.items.checks import grade_item, resolve_failure

WORLD_EXAMPLES = Path(__file__).resolve().parents[1] / "format" / "examples"
PROMPT = asdict(build_item_prompt(0, 0, "held_out"))


def _row(category: str, split: str, grade: dict, tokens: int, commands: int) -> dict:
    return {"category": category, "split": split, "grade": grade, "output_tokens": tokens, "commands": commands}


def test_invalid_output_scores_zero():
    for text in ("", "no json here", '{"version": "item.v1", "grid": 16, "commands": []}', '{"grid": 99}'):
        grade = grade_item(text, PROMPT)
        assert not grade["gate"] and resolve_composite(grade) == 0.0, (text, grade)
        assert resolve_structure_scores(grade) == {}


def test_count_commands():
    item = {"version": "item.v1", "grid": 16, "commands": [{"box": [0, 0, 0, 3, 3, 3], "block": "red"}] * 3}
    assert count_commands("Parts: body.\n" + json.dumps(item)) == 3
    assert count_commands("nothing") == 0


def test_item_chat_is_guide_then_prompt():
    system, user = build_item_messages("a small red sports car", 24)
    assert system["role"] == "system" and "item.v1" in system["content"]
    assert user == {
        "role": "user",
        "content": "Prompt: a small red sports car\nUse grid 24. Write the item as one JSON object.",
    }
    teacher_ask = build_messages({"text": "a small red sports car", "grid": 24}, [], 0)[1]["content"]
    assert teacher_ask.startswith(user["content"] + "\n")


def test_composite_prefers_the_visual_one():
    assert resolve_composite({"composite": 0.6, "composite_structure": 0.9}) == 0.6
    assert resolve_composite({"composite": None, "composite_structure": 0.9}) == 0.9
    assert resolve_structure_scores({"gate": True, "scores": {"colour": None, "fill": 0.5}}) == {"fill": 0.5}
    assert resolve_structure_scores({"gate": False, "scores": {"colour": 0.0, "fill": 0.0}}) == {}


def test_summary_maths_on_hand_made_items():
    zero = {"colour": 0.0, "proportion": 0.0, "symmetry": 0.0, "detail": 0.0, "fill": 0.0}
    car = {"colour": 1.0, "proportion": 0.5, "symmetry": None, "detail": None, "fill": 1.0}
    van = {"colour": None, "proportion": 1.0, "symmetry": None, "detail": None, "fill": 0.5}
    rows = [
        _row("vehicles", "held_out", {"gate": True, "composite": None, "composite_structure": 0.8, "scores": car},
             100, 10),
        _row("vehicles", "held_out", {"gate": True, "composite": None, "composite_structure": 0.4, "scores": van},
             300, 20),
        _row("animals", "train", {"gate": False, "composite": None, "composite_structure": 0.0, "scores": zero},
             50, 0),
    ]  # fmt: skip
    summary = summarise(rows, seed=0)
    a = summary["all"]
    assert a["n"] == 3 and a["valid_rate"] == round(2 / 3, 4)
    assert a["composite"] == 0.4 and a["composite_ci95"][0] <= 0.4 <= a["composite_ci95"][1]
    assert a["scores"] == {"colour": 1.0, "proportion": 0.75, "fill": 0.75}
    assert a["output_tokens_mean"] == 150.0 and a["commands_mean"] == 15.0
    assert set(summary["by_category"]) == {"animals", "vehicles"} and set(summary["by_split"]) == {"held_out", "train"}
    vehicles, animals = summary["by_category"]["vehicles"], summary["by_category"]["animals"]
    assert vehicles["composite"] == 0.6 and vehicles["valid_rate"] == 1.0
    assert animals == {"n": 1, "valid_rate": 0.0, "composite": 0.0, "composite_ci95": [0.0, 0.0], "scores": {},
                       "output_tokens_mean": 50.0, "commands_mean": 0.0, "failures": {}}  # fmt: skip
    assert summary["by_split"]["held_out"] == vehicles


def test_failures_are_counted_by_checker_code():
    half = {"version": "item.v1", "grid": PROMPT["grid"], "name": "pole", "commands": [{"line": {"from": [8, 0, 8], "to": [8, 5.5, 8], "radius": 1}, "block": "red"}]}
    grade = grade_item(json.dumps(half), PROMPT)
    assert resolve_failure(grade, json.dumps(half)) == "bad_number"
    assert resolve_failure(grade_item("", PROMPT), "") == "empty"
    assert resolve_failure(grade_item('{"version": "item.v1"', PROMPT), '{"version": "item.v1"') == "parse"
    assert resolve_failure({"gate": True}, "x") is None
    rows = [{**_row("a", "train", {"gate": False, "composite_structure": 0.0, "scores": {}}, 1, 0), "failure": f}
            for f in ("bad_number", "bad_number", "empty")]  # fmt: skip
    assert summarise(rows, seed=0)["all"]["failures"] == {"bad_number": 2, "empty": 1}


def test_bootstrap_ci_brackets_the_mean_and_is_seeded():
    values = [0.0, 0.2, 0.4, 0.9, 1.0, 0.3]
    low, high = generate.bootstrap_ci(values, 7)
    assert low < statistics.fmean(values) < high
    assert generate.bootstrap_ci(values, 7) == (low, high)
    assert generate.bootstrap_ci([], 0) == (0.0, 0.0) and generate.bootstrap_ci([0.5] * 4, 0) == (0.5, 0.5)


def test_world_eval_uses_the_shared_helpers_and_still_grades():
    assert run_eval.bootstrap_ci is generate.bootstrap_ci
    assert run_eval.generate_transformers is generate.generate_transformers
    prompt = asdict(build_prompt(0, 0, "mountain_lake"))
    assert run_eval.grade("not a plan", prompt) == {
        "valid": False,
        "issues": ["parse"],
        "checks": {},
        "composite": 0.0,
    }
    graded = run_eval.grade((WORLD_EXAMPLES / "mountain_lake_cabin.json").read_text(), prompt)
    assert graded["valid"] and graded["checks"] and 0.0 <= graded["composite"] <= 1.0
    assert graded["composite"] == round(statistics.fmean(graded["checks"].values()), 4)


def test_world_summary_unchanged():
    rows = [
        {"world_type": "forest", "valid": True, "composite": 0.5, "output_tokens": 100},
        {"world_type": "forest", "valid": False, "composite": 0.0, "output_tokens": 300},
        {"world_type": "beach", "valid": True, "composite": 1.0, "output_tokens": 200},
    ]
    summary = run_eval.summarise(rows, 0)
    assert summary["all"]["composite"] == 0.5 and summary["all"]["valid_rate"] == round(2 / 3, 4)
    assert summary["all"]["output_tokens_mean"] == 200.0
    assert summary["all"]["composite_ci95"] == [round(x, 4) for x in generate.bootstrap_ci([0.5, 0.0, 1.0], 0)]
    assert summary["by_world_type"]["beach"] == {"n": 1, "valid_rate": 1.0, "composite": 1.0,
                                                 "composite_ci95": [1.0, 1.0], "output_tokens_mean": 200.0}  # fmt: skip
