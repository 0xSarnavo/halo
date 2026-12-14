"""Halo row layout and training-file checks."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from worlds.data.build_files import assistant, build_pairs, build_sft, checked, lay_out
from worlds.items.voxels import voxelize


def item(name="bed"):
    return json.loads((Path(__file__).resolve().parents[1] / "items/examples" / f"{name}.json").read_text())


def selected_row(set_name="probe"):
    return {"row_id": "probe:p:maker", "set": set_name, "prompt_id": "p", "prompt_text": "a bed",
            "grid": item()["grid"], "item": item(), "parts_line": "Parts: mattress, frame",
            "maker_thinking": "I will make a bed.", "teacher_model": "mistral-large-4-0",
            "teacher_route": "api", "prompt_style": "generator", "noun": "bed", "judge_score": 4,
            "split": "train", "use": "sft", "critic_model": None}


def test_layout_all_examples_and_half_radius():
    folder = Path(__file__).resolve().parents[1] / "items/examples"
    for path in folder.glob("*.json"):
        original = json.loads(path.read_text())
        parsed = json.loads(lay_out(original))
        assert voxelize(parsed).cells == voxelize(original).cells
    half = item("sports_car")
    half["commands"].append({"part": "detail", "sphere": {"center": [4, 4, 4], "radius": 0.5}, "block": "red"})
    assert "0.5" in lay_out(half)


def test_p_and_m_messages():
    row = selected_row("mini")
    assert assistant(row, "P")["reasoning_content"] == "Parts: mattress, frame"
    assert assistant(row, "M")["reasoning_content"] == "I will make a bed."
    assert assistant(row, "M")["content"].startswith("Parts: mattress, frame\n")


def test_sft_and_held_out_part(tmp_path):
    row = selected_row()
    source = tmp_path / "selected.jsonl"
    source.write_text(json.dumps(row) + "\n")
    args = SimpleNamespace(selected=source, style="P", replay=None, only_prompts=None,
                           mini_max_tokens=5000, limit=None, assistant_only_reasoning=False,
                           reasoning_effort=None, out=tmp_path / "out")
    build_sft(args)
    output = json.loads((args.out / "sft-train.jsonl").read_text())
    assert output["prompt"][1]["content"].startswith("Prompt: a bed")
    assert output["prompt"][2]["reasoning_content"].startswith("Parts:")
    row["item"]["commands"][0]["part"] = "crown"
    with pytest.raises(ValueError, match="held-out"):
        checked({"row_id": "x", "prompt": [assistant(row, "P")]})


def test_claude_maker_keeps_exact_model_in_sft(tmp_path):
    row = selected_row()
    row["teacher_model"] = "claude-opus-5-5"
    row["teacher_provider"] = "claude"
    source = tmp_path / "selected.jsonl"
    source.write_text(json.dumps(row) + "\n")
    args = SimpleNamespace(selected=source, style="P", replay=None, only_prompts=None,
                           mini_max_tokens=5000, limit=None, assistant_only_reasoning=False,
                           reasoning_effort="none", out=tmp_path / "out")
    build_sft(args)
    for split in ("train", "test"):
        output = json.loads((args.out / f"sft-{split}.jsonl").read_text())
        assert output["teacher_model"] == "claude-opus-5-5"
        assert output["teacher_provider"] == "claude"
        assert output["reasoning_effort"] == "none"


def test_pair_spacing(tmp_path):
    row = selected_row()
    selected = tmp_path / "selected.jsonl"
    selected.write_text(json.dumps(row) + "\n")
    bad = item()
    bad["commands"][0]["box"][0] = 15.5
    failed = tmp_path / "failed.jsonl"
    failed.write_text(json.dumps({"id": "p", "reply_text": "Parts: frame\n" + json.dumps(bad),
                                  "fail_code": "bad_number", "run": "one-shot-1", "round": 0}) + "\n")
    args = SimpleNamespace(selected=selected, failed=failed, limit=None, assistant_only_reasoning=False,
                           out=tmp_path / "pairs")
    build_pairs(args)
    pair = json.loads((args.out / "pairs-train.jsonl").read_text())
    assert pair["chosen"][0]["content"].startswith('{"version"')
    assert pair["rejected"][0]["content"].startswith('{"version"')
    assert '"commands": [' in pair["chosen"][0]["content"]
    assert '"commands": [' in pair["rejected"][0]["content"]
