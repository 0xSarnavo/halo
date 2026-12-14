"""Seed guard and looks-log tests for the eval wrapper."""

import json
import sys

import pytest

from worlds.eval import quick_eval


def test_report_seed_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(quick_eval, "DATA", tmp_path)
    monkeypatch.setattr(sys, "argv", ["quick", "--gen_seed", "2", "--model", "item",
                                  "--max_tokens", "100", "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit):
        quick_eval.main()


def test_seed_zero_logs_once(monkeypatch, tmp_path):
    monkeypatch.setattr(quick_eval, "DATA", tmp_path)
    out = tmp_path / "out"

    def fake_official():
        out.mkdir()
        (out / "summary.json").write_text(json.dumps({"all": {"valid_rate": 0.5, "composite": 0.4}, "n": 3}))

    monkeypatch.setattr(quick_eval.run_item_eval, "main", fake_official)
    monkeypatch.setattr(sys, "argv", ["quick", "--gen_seed", "0", "--n", "3", "--model", "item",
                                  "--max_tokens", "100", "--out", str(out)])
    quick_eval.main()
    lines = (tmp_path / "training-data-plan/data/seed0-looks.md").read_text().splitlines()
    assert len(lines) == 1 and "item" in lines[0]


def test_three_prompts_use_official_summary(monkeypatch, tmp_path):
    """A faked engine still runs the official generation and grading path."""
    monkeypatch.setattr(quick_eval, "DATA", tmp_path)
    monkeypatch.setattr(quick_eval.run_item_eval, "generate_vllm",
                        lambda url, model, chats, budget, temperature, seed, workers, effort:
                        ([("", 0) for _ in chats], len(chats)))
    out = tmp_path / "three"
    monkeypatch.setattr(sys, "argv", ["quick", "--gen_seed", "0", "--n", "3", "--model", "item",
                                  "--max_tokens", "100", "--url", "http://fake", "--env-file",
                                  str(tmp_path / "missing.env"), "--out", str(out)])
    quick_eval.main()
    assert json.loads((out / "summary.json").read_text())["n"] == 3
    assert len((out / "items.jsonl").read_text().splitlines()) == 3
