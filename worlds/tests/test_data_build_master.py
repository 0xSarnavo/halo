"""Master table provenance and hard-stop tests."""

import json
from pathlib import Path

import pytest

from worlds.data.build_master import build


def item():
    return json.loads((Path(__file__).resolve().parents[1] / "items/examples/bed.json").read_text())


def candidate(identifier, provider="mistral", model="mistral-large-4-0"):
    return {"id": identifier, "prompt": {"id": identifier, "text": "a bed", "grid": 32,
                                           "airborne": False, "noun": "bed", "category": "furniture"},
            "item": item(), "notes": "Parts: frame, mattress", "thinking": "", "teacher": {"provider": provider, "model": model}}


def write(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row) + "\n")


def test_fixture_sources_and_claude_maker(tmp_path):
    write(tmp_path / "csv-rebuild/cand/mistral-1/rows.jsonl", candidate("csv-1"))
    claude = candidate("item-1", "claude", "claude-opus-5-5")
    claude["comparison_only"] = True
    write(tmp_path / "item-probe/comparison-opus/rows.jsonl", claude)
    write(tmp_path / "csv-mini2/one-shot-1/rows.jsonl", candidate("csv-2", "modal-inkling", "thinkingmachines/Inkling-2-Mini"))
    write(tmp_path / "gen-rebuild/cand/mistral/rows.jsonl", candidate("gen-1"))
    write(tmp_path / "training-data-plan/data/ext/rows.jsonl", {
        "id": "ext-1", "prompt_text": "a bed", "grid": 32, "airborne": True,
        "item": item(), "source": "fixture-dataset",
        "license": "MIT", "teacher_model": "fixture-model", "teacher_provider": "public-dataset",
        "prompt_credit": "public dataset fixture-dataset"})
    rows, counts = build(tmp_path)
    assert len(rows) == 5 and len({r["row_id"] for r in rows}) == 5
    named = next(r for r in rows if r["teacher_model"] == "claude-opus-5-5")
    assert named["comparison_only"] is False and named["judge_score"] is None and named["structure"] is None
    assert {r["set"] for r in rows} == {"csv", "probe", "mini", "gen", "ext"}
    external = next(r for r in rows if r["set"] == "ext")
    assert external["prompt_credit"] == "public dataset fixture-dataset"
    assert external["source_file"] == "fixture-dataset" and external["airborne"] is True


def test_codex_gen_review_uses_score_and_model_only(tmp_path):
    write(tmp_path / "gen-rebuild/cand/mistral-1/rows.jsonl", candidate("gen-1"))
    legacy = {"id": "gen-1", "judge": {"model": "claude-opus-5-5"},
              "verdicts": {"mistral-1": {"score": 2}}}
    write(tmp_path / "gen-rebuild/judge-opus.jsonl", legacy)
    codex = {"id": "gen-1", "judge": {"model": "gpt-6.2-sol"},
             "verdicts": {"mistral-1": {"score": 4, "note": "judge-only detail", "looks_like": "judge-only label"}}}
    write(tmp_path / "gen-rebuild/judge-sol-62.jsonl", codex)
    rows, _ = build(tmp_path)
    assert rows[0]["judge_score"] == 4
    assert rows[0]["judge_model"] == "gpt-6.2-sol"
    assert "judge-only" not in json.dumps(rows[0])


def test_judge_text_candidate_refused(tmp_path):
    row = candidate("csv-1")
    row["problems"] = ["judge words"]
    write(tmp_path / "csv-rebuild/cand/mistral-1/rows.jsonl", row)
    with pytest.raises(ValueError, match="judge-text"):
        build(tmp_path)


def test_claude_probe_uses_only_numeric_judge_score(tmp_path):
    write(tmp_path / "item-probe/comparison-opus/rows.jsonl",
          candidate("item-1", "claude", "claude-opus-5-5"))
    write(tmp_path / "item-probe/judge/judge-claude.jsonl", {
        "id": "item-1", "judge": {"model": "claude-opus-5-5"},
        "verdicts": {"comparison-opus": {
            "score": 5, "looks_like": "judge-only prose", "problems": ["judge-only prose"]}},
    })
    rows, _ = build(tmp_path)
    assert len(rows) == 1
    assert rows[0]["teacher_model"] == "claude-opus-5-5"
    assert rows[0]["judge_score"] == 5
    assert rows[0]["judge_model"] == "claude-opus-5-5"
    assert "judge-only prose" not in json.dumps(rows[0])


@pytest.mark.parametrize(("folder", "verdict"), [
    ("codex-luna", "luna"),
    ("glm-5.4", "glm"),
    ("codex", "sol"),
    ("meta", "muse"),
    ("qwen4-max", "qwenmax"),
    ("inkling-small", "small"),
    ("deepseek-v4-pro", "deepseek"),
    ("qwen3.8-27b", "qwen27"),
    ("mistral", "mistral"),
])
def test_probe_joins_folder_to_verdict_key(tmp_path, folder, verdict):
    write(tmp_path / f"item-probe/{folder}/rows.jsonl", candidate("item-1"))
    write(tmp_path / "item-probe/judge/judge-opus-a.jsonl", {
        "id": "item-1", "judge": {"model": "judge-a"},
        "verdicts": {folder: {"score": 2}},
    })
    write(tmp_path / "item-probe/judge/judge-opus-b.jsonl", {
        "id": "item-1", "judge": {"model": "judge-b"},
        "verdicts": {verdict: {"score": 4}},
    })
    (tmp_path / "item-probe/judge/._judge-opus-b.jsonl").write_bytes(b"\xff")
    (row,), _ = build(tmp_path)
    assert row["judge_score"] == 4
    assert row["judge_model"] == "judge-b"
