"""Fixed row-selection rule tests."""

from copy import deepcopy

import pytest

from worlds.data.select_rows import select


def row(identifier="r", **changes):
    result = {"row_id": identifier, "set": "probe", "prompt_id": identifier, "prompt_text": f"a bed {identifier}",
              "grid": 32, "noun": "bed", "category": "furniture", "prompt_style": "generator",
              "item": {"version": "item.v1", "grid": 32, "commands": [{"part": "frame", "box": [1, 0, 1, 10, 5, 10], "block": "oak"}]},
              "teacher_model": "maker-a", "critic_model": None, "comparison_only": False,
              "valid": True, "held_out_hit": [], "example_copy": 0, "tok_prompt": 100,
              "tok_thinking": 100, "tok_answer": 100, "judge_score": 4, "structure": 0.8,
              "split": None, "use": None, "exclude_reason": None}
    result.update(changes)
    return result


@pytest.mark.parametrize("changes,reason", [
    ({"comparison_only": True}, "comparison_only"),
    ({"valid": False}, "invalid"),
    ({"prompt_text": "tree crown"}, "held_out:crown"),
    ({"item": {"version": "item.v1", "grid": 32, "commands": [{"part": "crown", "box": [1, 0, 1, 10, 5, 10], "block": "oak"}]}}, "held_out:crown"),
    ({"example_copy": 0.8}, "example_copy"),
    ({"prompt_style": "terrain"}, "terrain"),
    ({"tok_answer": 2501}, "over_token_cap"),
    ({"judge_score": None}, "unjudged"),
    ({"judge_score": 3}, "score_below_4"),
])
def test_first_stage_rules(changes, reason):
    rows, _ = select([row(**deepcopy(changes))])
    assert rows[0]["exclude_reason"].startswith(reason)


def test_held_out_first_even_with_best_score():
    rows, _ = select([row("a", prompt_text="tree crown", judge_score=5), row("b", judge_score=4)])
    assert rows[0]["split"] == "excluded" and rows[1]["split"] == "train"


def test_prompt_cap_prefers_second_maker():
    rows = [row(f"r{i}", prompt_text="a toy bed", teacher_model=model,
                item={"version": "item.v1", "grid": 32, "commands": [{"part": "frame", "box": [i, 0, 1, i + 3, 5, 5], "block": "oak"}]})
            for i, model in enumerate(("maker-a", "maker-a", "maker-b"))]
    result, _ = select(rows)
    assert {r["teacher_model"] for r in result if r["split"] == "train"} == {"maker-a", "maker-b"}


def test_maker_cap_keeps_only_row_for_prompt():
    rows, report = select([row("only", teacher_model="maker-a")])
    assert rows[0]["split"] == "train"
    assert report["by_maker"] == {"maker-a": 1}
    assert len(report["by_noun"]) >= 240
    assert report["by_noun"]["bed"] == 1


def test_claude_critic_exit_two():
    with pytest.raises(SystemExit) as err:
        select([row(critic_model="claude-opus-5-5")])
    assert err.value.code == 2


def test_voxel_duplicate_drops_lower_score():
    rows, _ = select([row("best", prompt_text="a toy bed", judge_score=5),
                      row("other", prompt_text="a toy bed", teacher_model="maker-b")])
    assert rows[0]["split"] == "train"
    assert rows[1]["exclude_reason"].startswith("duplicate_of:")


def test_noun_cap_keeps_fifteen():
    rows, _ = select([row(f"r{i}") for i in range(16)])
    assert sum(r["split"] == "train" for r in rows) == 15
    assert sum(r["exclude_reason"] == "noun_cap" for r in rows) == 1


def test_csv_long_style_cap():
    rows = [row(f"c{i}", prompt_style="csv_long", noun=None) for i in range(4)]
    rows += [row(f"g{i}", noun=f"thing{i}") for i in range(8)]
    selected, _ = select(rows)
    kept = [r for r in selected if r["split"] == "train"]
    assert sum(r["prompt_style"] == "csv_long" for r in kept) / len(kept) <= 0.33
    assert any(r["exclude_reason"] == "style_cap" for r in selected)


def test_short_csv_mode_keeps_six_words_without_share_cap():
    six_words = row("six", prompt_style="csv_long", prompt_text="one two three four five six")
    seven_words = row("seven", prompt_style="csv_long", prompt_text="one two three four five six seven")
    generator = row("generator", prompt_text="one two three four five six eight")
    selected, report = select([six_words, seven_words, generator], short_csv_only=True)
    assert [(r["row_id"], r["prompt_style"]) for r in selected if r["split"] == "train"] == [
        ("six", "csv_short"),
        ("generator", "generator"),
    ]
    assert report["by_reason"] == {"csv_prompt_length": 1}
    assert report["by_style"] == {"csv_short": 1, "generator": 1}


def test_short_csv_mode_keeps_contamination_and_token_caps():
    held_out = row("held", prompt_style="csv_long", prompt_text="a tree crown")
    over_cap = row("cap", prompt_style="csv_long", tok_answer=2501)
    selected, _ = select([held_out, over_cap], short_csv_only=True)
    assert selected[0]["exclude_reason"].startswith("held_out:crown")
    assert selected[1]["exclude_reason"] == "over_token_cap"


def test_external_share_cap():
    rows = [row(f"e{i}", set="ext", noun=f"external{i}") for i in range(3)]
    rows += [row(f"g{i}", noun=f"thing{i}") for i in range(10)]
    selected, _ = select(rows)
    kept = [r for r in selected if r["split"] == "train"]
    assert sum(r["set"] == "ext" for r in kept) / len(kept) <= 0.2
    assert any(r["exclude_reason"] == "ext_cap" for r in selected)


def test_claude_maker_can_train():
    rows, _ = select([row(teacher_model="claude-opus-5-5")])
    assert rows[0]["split"] == "train"
    assert rows[0]["teacher_model"] == "claude-opus-5-5"
