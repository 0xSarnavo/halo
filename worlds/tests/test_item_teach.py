"""Tests for the item see-and-fix loop with the teacher and critic stubbed: no network, real checker and renders."""

import base64
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worlds.gen import item_teach, subs, teach
from worlds.gen.item_teach import Teaching, build_messages, generate_item
from worlds.items.checks import grade_item
from worlds.items.guide import build_item_guide, build_item_request

PROMPT = {"id": "item-1-train-0", "text": "a wooden table", "grid": 16, "airborne": False}
ROW_KEYS = {"id", "prompt", "notes", "thinking", "item", "teacher", "comparison_only", "reference", "critic", "rounds", "best_round", "scores",
            "tokens"}  # fmt: skip
ROUND_KEYS = {"item", "issues", "critic", "scores", "tokens", "notes", "thinking"}


def _item(name: str, height: int = 4) -> dict:
    return {
        "version": "item.v1",
        "grid": 16,
        "name": name,
        "commands": [
            {"part": "top", "box": [2, height, 2, 13, height, 9], "block": "oak"},
            *(
                {"part": "leg", "box": [x, 0, z, x, height - 1, z], "block": "dark_wood"}
                for x in (2, 13)
                for z in (2, 9)
            ),
        ],
    }


def _reply(item: dict) -> str:
    return f"Parts: top, legs\n```json\n{json.dumps(item)}\n```"


class _Script:
    """Stands in for the model calls: hands out teacher replies and critic verdicts in order, recording calls."""

    def __init__(self, replies: list[str], verdicts: list[dict]):
        self.replies, self.verdicts = list(replies), list(verdicts)
        self.teacher_calls: list[list[dict]] = []
        self.critic_calls: list[tuple[bytes, str, str, str]] = []

    def chat(self, provider, model, messages, max_tokens=0, reasoning_effort=None):
        self.teacher_calls.append([dict(m) for m in messages])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return teach.Reply(reply, 100, 50)

    def critique(self, png, text, provider, model):
        self.critic_calls.append((png, text, provider, model))
        verdict = self.verdicts.pop(0)
        if isinstance(verdict, Exception):
            raise verdict
        return verdict, 10, 5


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the network")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(item_teach, "build_item_guide", lambda: "GUIDE")
    monkeypatch.setattr(
        item_teach, "grade_item", lambda text, prompt, visual=None: {"composite": None, "composite_structure": 0.5}
    )


def _run(monkeypatch, tmp_path, replies, verdicts, critiques=3) -> tuple[dict, _Script]:
    script = _Script(replies, verdicts)
    monkeypatch.setattr(item_teach, "chat_reply", script.chat)
    monkeypatch.setattr(item_teach, "critique", script.critique)
    teaching = Teaching("mistral", "teacher-x", "openrouter", "critic-y", tmp_path, critiques=critiques)
    return generate_item(dict(PROMPT), teaching, [], 0), script


def _verdict(score: int, *problems: str) -> dict:
    return {"looks_like": "a small table", "problems": list(problems), "score": score}


def test_stops_at_a_good_score(monkeypatch, tmp_path):
    row, script = _run(monkeypatch, tmp_path, [_reply(_item("table"))], [_verdict(4, "wrong colour: top too dark")])
    assert len(script.teacher_calls) == 1 and len(row["rounds"]) == 1 and row["best_round"] == 1
    assert row["item"]["name"] == "table" and row["notes"] == "Parts: top, legs"
    png, text, provider, model = script.critic_calls[0]
    assert png.startswith(b"\x89PNG") and text == PROMPT["text"] and (provider, model) == ("openrouter", "critic-y")
    assert (tmp_path / f"{PROMPT['id']}.r1.png").read_bytes() == png


def test_revises_on_a_detached_part_even_at_a_good_score(monkeypatch, tmp_path):
    replies = [_reply(_item("first")), _reply(_item("second"))]
    verdicts = [_verdict(4, "detached part: the left leg floats"), _verdict(4)]
    row, script = _run(monkeypatch, tmp_path, replies, verdicts)
    assert len(row["rounds"]) == 2
    revise = script.teacher_calls[1][-1]["content"]
    assert "detached part: the left leg floats" in revise and item_teach.REVISE_TEXT in revise
    assert script.teacher_calls[1][-2] == {"role": "assistant", "content": replies[0]}


def test_keeps_the_best_round_and_stops_after_the_critique_budget(monkeypatch, tmp_path):
    replies = [_reply(_item(name)) for name in ("good", "worse", "worst")]
    row, script = _run(monkeypatch, tmp_path, replies, [_verdict(3, "missing part: drawer"), _verdict(2), _verdict(2)])
    assert len(script.teacher_calls) == 3 and row["best_round"] == 1 and row["item"]["name"] == "good"
    assert [r["critic"]["score"] for r in row["rounds"]] == [3, 2, 2]
    assert all((tmp_path / f"{PROMPT['id']}.r{k}.png").exists() for k in (1, 2, 3))


def test_stops_after_two_rounds_without_improvement(monkeypatch, tmp_path):
    replies = [_reply(_item(str(k))) for k in range(5)]
    verdicts = [_verdict(3, "missing part: x")] * 5
    row, script = _run(monkeypatch, tmp_path, replies, verdicts, critiques=5)
    assert len(row["rounds"]) == 3 and row["best_round"] == 1


def test_ties_on_score_go_to_the_better_composite(monkeypatch, tmp_path):
    monkeypatch.setattr(
        item_teach,
        "grade_item",
        lambda text, prompt, visual=None: {"composite": None, "composite_structure": 0.9 if "tall" in text else 0.4},
    )
    replies = [_reply(_item("short")), _reply(_item("tall", height=6))]
    row, _ = _run(monkeypatch, tmp_path, replies, [_verdict(3, "missing part: x"), _verdict(3, "missing part: x")], 2)
    assert row["best_round"] == 2 and row["item"]["name"] == "tall" and row["scores"]["composite_structure"] == 0.9


def test_checker_issues_go_back_before_the_critic_sees_anything(monkeypatch, tmp_path):
    bad = _item("table")
    bad["commands"][0]["block"] = "mahogany"
    row, script = _run(monkeypatch, tmp_path, [_reply(bad), _reply(_item("table"))], [_verdict(5)])
    assert len(script.teacher_calls) == 2 and len(script.critic_calls) == 1
    assert "mahogany" in script.teacher_calls[1][-1]["content"]
    assert row["rounds"][0]["tokens"] == {"input": 200, "output": 100, "critic_input": 10, "critic_output": 5}
    assert row["tokens"] == {"input": 210, "output": 105}


def test_an_item_that_never_passes_gives_an_empty_row(monkeypatch, tmp_path):
    row, script = _run(monkeypatch, tmp_path, ["no json here"] * 3, [])
    assert len(script.teacher_calls) == 3 and not script.critic_calls
    assert row["item"] is None and row["best_round"] is None and row["rounds"][0]["issues"]
    assert row["rounds"][0]["reply"] == "no json here"


def test_row_schema_is_complete(monkeypatch, tmp_path):
    row, _ = _run(monkeypatch, tmp_path, [_reply(_item("table"))], [_verdict(5)])
    assert set(row) == ROW_KEYS and all(set(r) == ROUND_KEYS for r in row["rounds"])
    assert row["teacher"] == {"provider": "mistral", "model": "teacher-x", "reasoning_effort": None}
    assert row["comparison_only"] is False
    assert row["critic"] == {"provider": "openrouter", "model": "critic-y"}
    assert row["prompt"] == PROMPT and json.loads(json.dumps(row)) == row


def test_examples_rotate_with_the_prompt_index(monkeypatch):
    examples = [(f"thing {k}", _item(f"thing{k}")) for k in range(5)]
    system, ask = build_messages(PROMPT, examples, 3)
    shown = [k for k in range(5) if f"Prompt: thing {k}\n" in system["content"]]
    assert shown == [0, 3, 4] and system["content"].startswith("You build") and "GUIDE" in system["content"]
    assert ask["content"] == f"{build_item_request(PROMPT['text'], 16)}\n{item_teach.PARTS_TEXT}"


def test_critique_sends_the_sheet_as_an_image_part_and_reads_the_verdict(monkeypatch):
    sent = {}

    def chat(provider, model, messages, max_tokens=0, temperature=0.7, reasoning_effort=None):
        sent.update(
            provider=provider, model=model, messages=messages, temperature=temperature, effort=reasoning_effort
        )
        return '```json\n{"looks_like": "red car", "problems": ["wrong place: wheels"], "score": 4.6}\n```', 7, 3

    monkeypatch.setattr(item_teach, "chat", chat)
    verdict, tokens_in, tokens_out = item_teach.critique(b"\x89PNGfake", "a red car", "openrouter", "critic-y")
    assert verdict == {"looks_like": "red car", "problems": ["wrong place: wheels"], "score": 5} and (
        tokens_in,
        tokens_out,
    ) == (7, 3)
    assert sent["temperature"] == 0 and sent["effort"] == "low"
    text, image = sent["messages"][0]["content"]
    assert "'a red car'" in text["text"] and image["type"] == "image_url"
    assert base64.b64decode(image["image_url"]["url"].removeprefix("data:image/png;base64,")) == b"\x89PNGfake"


def test_a_critic_reply_without_a_score_is_refused():
    with pytest.raises(ValueError, match="score"):
        item_teach._read_verdict('{"looks_like": "a box", "problems": []}')
    with pytest.raises(ValueError, match="JSON"):
        item_teach._read_verdict("looks fine")


def _main(monkeypatch, prompts: Path, out: Path, script: _Script) -> _Script:
    """Runs item_teach.main on `prompts` with two workers and the model calls scripted."""
    monkeypatch.setattr(item_teach, "chat_reply", script.chat)
    monkeypatch.setattr(item_teach, "critique", script.critique)
    argv = ["item_teach", "--prompts", str(prompts), "--out", str(out), "--model", "m", "--workers", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    item_teach.main()
    return script


def test_main_skips_ids_already_written(monkeypatch, tmp_path):
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps([PROMPT, {**PROMPT, "id": "item-1-train-1"}]))
    out = tmp_path / "run"
    out.mkdir()
    (out / "rows.jsonl").write_text(json.dumps({"id": PROMPT["id"]}) + "\n")
    script = _main(monkeypatch, prompts, out, _Script([_reply(_item("table"))], [_verdict(5)] * 2))
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == [PROMPT["id"], "item-1-train-1"] and len(script.teacher_calls) == 1


def test_examples_come_from_the_folder_without_the_guides_own():
    examples = item_teach.load_examples()
    names = [item.get("name") for _, item in examples]
    assert len(examples) >= 3 and all(text and item["version"] == "item.v1" for text, item in examples)
    assert json.loads((item_teach.EXAMPLES_DIR / item_teach.GUIDE_EXAMPLE).read_text()).get("name") not in names


def test_the_real_guide_and_grader_run_inside_the_loop(monkeypatch, tmp_path):
    monkeypatch.setattr(item_teach, "build_item_guide", build_item_guide)
    monkeypatch.setattr(item_teach, "grade_item", grade_item)
    row, script = _run(monkeypatch, tmp_path, [_reply(_item("table"))], [_verdict(5)])
    assert "item.v1" in script.teacher_calls[0][0]["content"]
    assert row["scores"]["composite_structure"] > 0


class _Response(io.BytesIO):
    """A urlopen response: a readable body usable as a context manager."""


def _serve(monkeypatch, bodies: list[dict]) -> list[dict]:
    """Points urlopen at `bodies` in order (as 200 replies) and returns the list of request bodies sent."""
    sent = []

    def urlopen(request, timeout=0):
        sent.append(json.loads(request.data))
        return _Response(json.dumps(bodies.pop(0)).encode())

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    return sent


def test_chat_retries_a_reply_without_choices(monkeypatch):
    answer = {"choices": [{"message": {"content": "hello"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
    sent = _serve(monkeypatch, [{"error": {"message": "upstream overloaded", "code": 502}}, {"choices": []}, answer])
    assert teach.chat("openrouter", "m", [{"role": "user", "content": "hi"}], temperature=0) == ("hello", 3, 1)
    assert len(sent) == 3 and sent[0]["temperature"] == 0


def test_chat_raises_runtime_error_with_the_providers_message(monkeypatch):
    _serve(monkeypatch, [{"error": {"message": "upstream overloaded"}}] * teach.RETRIES)
    with pytest.raises(RuntimeError, match="upstream overloaded"):
        teach.chat("openrouter", "m", [{"role": "user", "content": "hi"}])


def test_one_failing_prompt_does_not_stop_the_batch(monkeypatch, tmp_path, capsys):
    texts = ["a wooden table", "a stone table", "a red table", "a tall table"]
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps([{**PROMPT, "id": f"p{k}", "text": t} for k, t in enumerate(texts)]))
    out = tmp_path / "run"

    class _FailFirst(_Script):
        def chat(self, provider, model, messages, max_tokens=0, reasoning_effort=None):
            if texts[0] in messages[-1]["content"]:
                raise KeyError("choices")
            return teach.Reply(_reply(_item("table")), 100, 50)

    _main(monkeypatch, prompts, out, _FailFirst([], [_verdict(5)] * 4))
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    assert sorted(r["id"] for r in rows) == ["p1", "p2", "p3"]
    assert "p0: ERROR KeyError" in capsys.readouterr().out


def test_a_failed_critic_call_keeps_the_round(monkeypatch, tmp_path):
    row, script = _run(monkeypatch, tmp_path, [_reply(_item("table"))], [RuntimeError("openrouter sent no choices")])
    assert row["item"]["name"] == "table" and row["best_round"] == 1 and len(script.teacher_calls) == 1
    assert row["rounds"][0]["critic"] == {"error": "openrouter sent no choices"}


def test_a_critic_failure_after_a_scored_round_keeps_the_best_and_stops(monkeypatch, tmp_path):
    replies = [_reply(_item(name)) for name in ("first", "second", "third")]
    verdicts = [_verdict(3, "missing part: drawer"), ValueError("the critic gave no numeric score")]
    row, script = _run(monkeypatch, tmp_path, replies, verdicts)
    assert len(script.teacher_calls) == 2 and len(row["rounds"]) == 2
    assert row["best_round"] == 1 and row["item"]["name"] == "first"
    assert row["rounds"][1]["critic"] == {"error": "the critic gave no numeric score"}


@pytest.mark.parametrize(("score", "expected"), [("4", 4), ("4/5", 4), (" 2 / 5 ", 2), (9, 5), (0, 1), ("4.6", 5)])
def test_verdict_scores_read_strings_and_clamp(score, expected):
    assert item_teach._read_verdict(json.dumps({"looks_like": "a box", "score": score}))["score"] == expected


def test_verdict_is_the_last_scored_object():
    reply = (
        'I compared it with {"looks_like": "x", "score": 1}. Final answer: '
        '{"looks_like": "a red car", "problems": [{"where": "front"}], "score": 4} done {not json}'
    )
    verdict = item_teach._read_verdict(reply)
    assert verdict["looks_like"] == "a red car" and verdict["score"] == 4


def test_a_broken_critic_aborts_before_any_prompt(monkeypatch, tmp_path):
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps([PROMPT]))
    script = _Script([_reply(_item("table"))], [RuntimeError("bad key")])
    with pytest.raises(SystemExit, match="failed on a test render: bad key"):
        _main(monkeypatch, prompts, tmp_path / "run", script)
    assert not script.teacher_calls and not (tmp_path / "run" / "rows.jsonl").exists()


def test_a_torn_last_row_is_dropped_and_redone(monkeypatch, tmp_path):
    prompts = tmp_path / "prompts.json"
    second = {**PROMPT, "id": "item-1-train-1"}
    prompts.write_text(json.dumps([PROMPT, second]))
    out = tmp_path / "run"
    out.mkdir()
    (out / "rows.jsonl").write_text(json.dumps({"id": PROMPT["id"]}) + '\n{"id": "item-1-train-1", "pro')
    script = _main(monkeypatch, prompts, out, _Script([_reply(_item("table"))], [_verdict(5)] * 2))
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == [PROMPT["id"], second["id"]] and len(script.teacher_calls) == 1


def test_the_repair_loop_fixes_a_wrong_grid(monkeypatch, tmp_path):
    wrong = {**_item("table"), "grid": 24}
    row, script = _run(monkeypatch, tmp_path, [_reply(wrong), _reply(_item("table"))], [_verdict(5)])
    assert len(script.teacher_calls) == 2 and row["item"]["grid"] == 16
    assert "the prompt asks for grid 16" in script.teacher_calls[1][-1]["content"]


def test_an_empty_reply_is_asked_again_and_never_sent_back(monkeypatch, tmp_path):
    row, script = _run(monkeypatch, tmp_path, ["", "  \n", _reply(_item("table"))], [_verdict(5)])
    assert row["item"]["name"] == "table" and len(script.teacher_calls) == 3
    assert script.teacher_calls[1] == script.teacher_calls[0] == script.teacher_calls[2]
    sent = [m for call in script.teacher_calls for m in call if m["role"] == "assistant"]
    assert not sent and row["rounds"][0]["tokens"]["input"] == 300


def test_an_item_that_stays_empty_fails_with_the_reason(monkeypatch, tmp_path):
    row, script = _run(monkeypatch, tmp_path, [""] * 3, [])
    assert row["item"] is None and len(script.teacher_calls) == 3
    assert row["rounds"][0]["issues"] == "the model returned no answer text"


def test_no_critic_mode_keeps_the_first_passing_item_without_rendering(monkeypatch, tmp_path):
    bad = _item("table")
    bad["commands"][0]["block"] = "mahogany"
    row, script = _run(monkeypatch, tmp_path, [_reply(bad), _reply(_item("table"))], [], critiques=0)
    assert len(script.teacher_calls) == 2 and not script.critic_calls and not list(tmp_path.glob("*.png"))
    assert row["item"]["name"] == "table" and row["best_round"] == 1 and len(row["rounds"]) == 1
    assert row["critic"] is None and row["rounds"][0]["critic"] is None and row["notes"] == "Parts: top, legs"
    assert row["scores"]["composite_structure"] == 0.5 and set(row) == ROW_KEYS


def test_main_with_no_critic_skips_the_critic_check(monkeypatch, tmp_path):
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps([PROMPT]))
    script = _Script([_reply(_item("table"))], [])
    monkeypatch.setattr(item_teach, "chat_reply", script.chat)
    monkeypatch.setattr(item_teach, "critique", script.critique)
    out = tmp_path / "run"
    argv = ["item_teach", "--prompts", str(prompts), "--out", str(out), "--model", "m", "--critiques", "0"]
    monkeypatch.setattr(sys, "argv", argv)
    item_teach.main()
    row = json.loads((out / "rows.jsonl").read_text())
    assert row["item"]["name"] == "table" and not script.critic_calls


def test_chat_sends_reasoning_effort_in_each_providers_field(monkeypatch):
    answer = {"choices": [{"message": {"content": "ok"}}], "usage": {}}
    sent = _serve(monkeypatch, [answer, answer])
    monkeypatch.setenv("META_API_KEY", "test-key")
    teach.chat("meta", "muse-spark-1.3", [{"role": "user", "content": "hi"}], reasoning_effort="low")
    teach.chat("openrouter", "m", [{"role": "user", "content": "hi"}], reasoning_effort="low")
    assert sent[0]["reasoning_effort"] == "low" and "reasoning" not in sent[0]
    assert sent[1]["reasoning"] == {"effort": "low"} and "reasoning_effort" not in sent[1]


def test_an_api_maker_gets_its_reasoning_effort_and_token_budget(monkeypatch, tmp_path):
    seen = {}

    def chat(provider, model, messages, max_tokens=0, reasoning_effort=None):
        seen.update(provider=provider, model=model, max_tokens=max_tokens, effort=reasoning_effort)
        return teach.Reply(_reply(_item("table")), 100, 50)

    monkeypatch.setattr(item_teach, "chat_reply", chat)
    teaching = Teaching("meta", "muse-spark-1.3", "openrouter", "c", tmp_path, critiques=0, reasoning="low",
                        max_tokens=24000)  # fmt: skip
    row = generate_item(dict(PROMPT), teaching, [], 0)
    assert seen == {"provider": "meta", "model": "muse-spark-1.3", "max_tokens": 24000, "effort": "low"}
    assert row["teacher"] == {"provider": "meta", "model": "muse-spark-1.3", "reasoning_effort": "low"}


class _Sub:
    """Stands in for a subscription CLI: hands out replies in order, recording each prompt and folder."""

    def __init__(self, tool: str, replies: list[str]):
        self.tool, self.replies, self.calls = tool, list(replies), []

    def __call__(self, prompt, model, cwd=None):
        self.calls.append(
            {"prompt": prompt, "model": model, "cwd": cwd, "cwd_files": list(cwd.iterdir()) if cwd else None}
        )
        return subs.SubResult(self.tool, model, self.replies.pop(0), 30000, 400, None, 1.0)


def test_codex_items_go_through_the_same_repairs_from_an_empty_folder(monkeypatch, tmp_path):
    bad = _item("table")
    bad["commands"][0]["block"] = "mahogany"
    fake = _Sub("codex", [_reply(bad), _reply(_item("table"))])
    monkeypatch.setitem(item_teach.SUBSCRIPTIONS, "codex", fake)
    teaching = Teaching("codex", "gpt-6-sol", "openrouter", "c", tmp_path, critiques=0)
    row = generate_item(dict(PROMPT), teaching, [], 0)
    first, second = fake.calls
    assert first["prompt"].startswith("You build") and "\n\n[user]\nPrompt: a wooden table" in first["prompt"]
    assert "[assistant]\n" + _reply(bad) in second["prompt"] and "mahogany" in second["prompt"].split("[user]")[-1]
    assert first["cwd"] is not None and first["cwd_files"] == [] and first["model"] == "gpt-6-sol"
    assert item_teach.COMPARISON_NOTE not in first["prompt"]
    assert row["item"]["name"] == "table" and row["tokens"] == {"input": 60000, "output": 800}
    assert row["teacher"]["provider"] == "codex" and row["comparison_only"] is False


def test_claude_items_are_comparison_only(monkeypatch, tmp_path):
    fake = _Sub("claude", [_reply(_item("table"))])
    monkeypatch.setitem(item_teach.SUBSCRIPTIONS, "claude", fake)
    teaching = Teaching("claude", "claude-opus-5-5", "openrouter", "c", tmp_path, critiques=0)
    row = generate_item(dict(PROMPT), teaching, [], 0)
    assert row["comparison_only"] is True and row["teacher"]["model"] == "claude-opus-5-5"
    assert fake.calls[0]["cwd"] is not None and fake.calls[0]["cwd_files"] == []
    assert fake.calls[0]["prompt"].endswith(item_teach.COMPARISON_NOTE)


def _main_args(monkeypatch, prompts: Path, out: Path, *extra: str) -> None:
    argv = ["item_teach", "--prompts", str(prompts), "--out", str(out), "--critiques", "0", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    item_teach.main()


def test_comparison_and_training_items_never_share_a_folder(monkeypatch, tmp_path):
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps([PROMPT]))
    monkeypatch.setitem(item_teach.SUBSCRIPTIONS, "claude", _Sub("claude", [_reply(_item("table"))]))
    monkeypatch.setattr(item_teach, "chat_reply", _Script([_reply(_item("table"))] * 2, []).chat)
    training, comparison = tmp_path / "train", tmp_path / "comparison"
    _main_args(monkeypatch, prompts, training, "--provider", "mistral")
    with pytest.raises(SystemExit, match="holds training items"):
        _main_args(monkeypatch, prompts, training, "--provider", "claude")
    _main_args(monkeypatch, prompts, comparison, "--provider", "claude")
    assert (comparison / item_teach.COMPARISON_MARKER).exists()
    assert json.loads((comparison / "rows.jsonl").read_text())["comparison_only"] is True
    with pytest.raises(SystemExit, match="comparison-only folder"):
        _main_args(monkeypatch, prompts, comparison, "--provider", "mistral")
    assert json.loads((training / "rows.jsonl").read_text())["teacher"]["model"] == "mistral-large-4-0"


def test_makers_default_to_their_pinned_models():
    assert item_teach.MAKER_MODELS == {
        "mistral": "mistral-large-4-0",
        "meta": "muse-spark-1.3",
        "codex": "gpt-6-sol",
        "claude": "claude-opus-5-5",
        "vibe": "mistral-large-4-0",
    }
    assert teach.PROVIDERS["meta"][:2] == ("https://api.meta.ai/v1/chat/completions", "META_API_KEY")


def test_mistral_thinking_parts_are_kept_apart_from_the_answer(monkeypatch):
    content = [
        {"type": "thinking", "thinking": [{"type": "text", "text": "391 = 17 x 23"}]},
        {"type": "text", "text": "No."},
    ]
    _serve(monkeypatch, [{"choices": [{"message": {"content": content}}], "usage": {"completion_tokens": 9}}])
    reply = teach.chat_reply("openrouter", "m", [{"role": "user", "content": "391 prime?"}])
    assert reply == teach.Reply("No.", 0, 9, "391 = 17 x 23")


def test_modal_inkling_reads_its_url_and_key_at_call_time_and_keeps_vllm_reasoning_apart(monkeypatch):
    seen = []

    def urlopen(request, timeout=0):
        seen.append((request.full_url, request.get_header("Authorization"), json.loads(request.data)["model"]))
        message = {"content": "391", "reasoning": "17 x 23 = 391", "reasoning_content": None}
        return _Response(json.dumps({"choices": [{"message": message}], "usage": {"completion_tokens": 8}}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.delenv("MODAL_INKLING_URL", raising=False)
    monkeypatch.setenv("MODAL_INKLING_KEY", "k")
    model = teach.PROVIDERS["modal-inkling"][2]
    with pytest.raises(RuntimeError, match="MODAL_INKLING_URL"):
        teach.chat_reply("modal-inkling", model, [{"role": "user", "content": "17*23?"}])
    monkeypatch.setenv("MODAL_INKLING_URL", "https://ws--app-serve.modal.run")
    reply = teach.chat_reply("modal-inkling", model, [{"role": "user", "content": "17*23?"}])
    assert reply == teach.Reply("391", 0, 8, "17 x 23 = 391")
    assert seen == [("https://ws--app-serve.modal.run/v1/chat/completions", "Bearer k", "thinkingmachines/Inkling-2-Mini")]


def test_a_modal_inkling_row_names_the_provider_and_model(monkeypatch, tmp_path):
    monkeypatch.setattr(item_teach, "chat_reply", lambda *a, **k: teach.Reply(_reply(_item("table")), 10, 5, "legs"))
    model = teach.PROVIDERS["modal-inkling"][2]
    row = generate_item(dict(PROMPT), Teaching("modal-inkling", model, "openrouter", "c", tmp_path, critiques=0), [], 0)
    assert row["teacher"] == {"provider": "modal-inkling", "model": model, "reasoning_effort": None}


def test_the_kept_rounds_thinking_is_in_the_row(monkeypatch, tmp_path):
    def chat(provider, model, messages, max_tokens=0, reasoning_effort=None):
        return teach.Reply(_reply(_item("table")), 100, 50, "four legs, one top")

    monkeypatch.setattr(item_teach, "chat_reply", chat)
    row = generate_item(dict(PROMPT), Teaching("mistral", "m", "openrouter", "c", tmp_path, critiques=0), [], 0)
    assert row["thinking"] == "four legs, one top" == row["rounds"][0]["thinking"]


def test_codex_reasoning_summaries_are_kept_and_claude_thinking_never(monkeypatch, tmp_path):
    class _Thinking(_Sub):
        def __call__(self, prompt, model, cwd=None):
            result = super().__call__(prompt, model, cwd)
            return subs.SubResult(result.tool, model, result.text, 1, 1, None, 1.0, "**Planning legs**")

    for tool, expected in (("codex", "**Planning legs**"), ("claude", "")):
        monkeypatch.setitem(item_teach.SUBSCRIPTIONS, tool, _Thinking(tool, [_reply(_item("table"))]))
        row = generate_item(dict(PROMPT), Teaching(tool, "x", "openrouter", "c", tmp_path, critiques=0), [], 0)
        assert row["thinking"] == expected


def test_retry_failed_reruns_rows_without_an_item_and_keeps_the_first_try(monkeypatch, tmp_path):
    prompts = tmp_path / "prompts.json"
    second = {**PROMPT, "id": "item-1-train-1"}
    prompts.write_text(json.dumps([PROMPT, second]))
    out = tmp_path / "run"
    out.mkdir()
    (out / "rows.jsonl").write_text(json.dumps({"id": PROMPT["id"], "item": {"x": 1}}) + "\n"
                                    + json.dumps({"id": second["id"], "item": None}) + "\n")  # fmt: skip
    script = _Script([_reply(_item("table"))], [])
    monkeypatch.setattr(item_teach, "chat_reply", script.chat)
    argv = [
        "item_teach",
        "--prompts",
        str(prompts),
        "--out",
        str(out),
        "--model",
        "m",
        "--critiques",
        "0",
        "--retry-failed",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    item_teach.main()
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == [PROMPT["id"], second["id"]] and rows[1]["item"]["name"] == "table"
    assert len(script.teacher_calls) == 1
    assert json.loads((out / "failed.jsonl").read_text()) == {"id": second["id"], "item": None}


def test_a_prompt_hint_reaches_the_maker_and_old_prompts_are_unchanged():
    examples = [(f"thing {k}", _item(f"thing{k}")) for k in range(3)]
    _, plain = build_messages(PROMPT, examples, 0)
    _, hinted = build_messages({**PROMPT, "hint": "This is a ground tile, not an object."}, examples, 0)
    assert plain["content"] == f"{build_item_request(PROMPT['text'], 16)}\n{item_teach.PARTS_TEXT}"
    request = build_item_request(PROMPT["text"], 16)
    assert hinted["content"] == f"{request}\nThis is a ground tile, not an object.\n{item_teach.PARTS_TEXT}"


def test_a_claude_critic_sees_the_render_from_an_empty_folder(monkeypatch):
    seen = {}

    def fake(prompt, model, cwd=None, images=None):
        seen.update(prompt=prompt, model=model, files=list(cwd.iterdir()), images=images)
        return subs.SubResult(
            "claude", model, '{"looks_like": "a pig", "problems": [], "score": 4}', 900, 20, None, 1.0
        )

    monkeypatch.setattr(subs, "run_claude", fake)
    verdict, tokens_in, tokens_out = item_teach.critique(b"\x89PNGfake", "a pig", "claude", "claude-opus-5-5")
    assert verdict["score"] == 4 and (tokens_in, tokens_out) == (900, 20)
    assert seen["images"] == [b"\x89PNGfake"] and seen["files"] == [] and "'a pig'" in seen["prompt"]


def test_a_reference_picture_reaches_api_makers_as_an_image_part(monkeypatch, tmp_path):
    (tmp_path / f"{PROMPT['id']}.png").write_bytes(b"\x89PNGpic")
    seen = {}

    def chat(provider, model, messages, max_tokens=0, reasoning_effort=None):
        seen["messages"] = messages
        return teach.Reply(_reply(_item("table")), 100, 50)

    monkeypatch.setattr(item_teach, "chat_reply", chat)
    teaching = Teaching("mistral", "m", "openrouter", "c", tmp_path, critiques=0, references=tmp_path)
    row = generate_item(dict(PROMPT), teaching, [], 0)
    text, image = seen["messages"][1]["content"]
    assert item_teach.REFERENCE_TEXT in text["text"] and image["image_url"]["url"].endswith(
        base64.b64encode(b"\x89PNGpic").decode()
    )
    assert row["reference"]["image"] == f"{PROMPT['id']}.png" and len(row["reference"]["sha1"]) == 40


def test_codex_gets_the_reference_picture_as_a_file_and_no_picture_means_plain_text(monkeypatch, tmp_path):
    (tmp_path / f"{PROMPT['id']}.png").write_bytes(b"\x89PNGpic")
    calls = []

    def fake(prompt, model, cwd=None, images=None):
        calls.append((prompt, images))
        return subs.SubResult("codex", model, _reply(_item("table")), 1, 1, None, 1.0)

    monkeypatch.setitem(item_teach.SUBSCRIPTIONS, "codex", fake)
    generate_item(dict(PROMPT), Teaching("codex", "x", "o", "c", tmp_path, critiques=0, references=tmp_path), [], 0)
    other = {**PROMPT, "id": "no-picture"}
    row = generate_item(other, Teaching("codex", "x", "o", "c", tmp_path, critiques=0, references=tmp_path), [], 0)
    assert calls[0][1] == [tmp_path / f"{PROMPT['id']}.png"] and item_teach.REFERENCE_TEXT in calls[0][0]
    assert calls[1][1] is None and item_teach.REFERENCE_TEXT not in calls[1][0] and row["reference"] is None


def test_vibe_gets_the_guide_as_its_system_prompt_and_rows_name_mistral(monkeypatch, tmp_path):
    calls = []

    def fake(prompt, model, cwd=None, system=""):
        calls.append((prompt, model, system))
        return subs.SubResult("vibe", model, _reply(_item("table")), 17000, 900, None, 1.0)

    monkeypatch.setitem(item_teach.SUBSCRIPTIONS, "vibe", fake)
    monkeypatch.setattr(item_teach, "build_item_guide", lambda: "GUIDE")
    row = generate_item(dict(PROMPT), Teaching("vibe", "mistral-large-4-0", "o", "c", tmp_path, critiques=0), [], 0)
    prompt, model, system = calls[0]
    assert "GUIDE" in system and "GUIDE" not in prompt and prompt.startswith("[user]")
    assert row["teacher"]["provider"] == "vibe" and row["teacher"]["model"] == "mistral-large-4-0"
    assert row["comparison_only"] is False


def test_a_codex_critic_gets_the_render_as_an_image_file(monkeypatch):
    seen = {}

    def fake(prompt, model, cwd=None, images=None):
        seen.update(model=model, data=images[0].read_bytes(), inside=images[0].parent == cwd, prompt=prompt)
        return subs.SubResult(
            "codex", model, '{"looks_like": "a pig", "problems": ["missing tail"], "score": 3}', 9, 2, None, 1.0
        )

    monkeypatch.setattr(subs, "run_codex", fake)
    verdict, tokens_in, tokens_out = item_teach.critique(b"\x89PNGsheet", "a pig", "codex", "gpt-6-sol")
    assert verdict["score"] == 3 and verdict["problems"] == ["missing tail"] and (tokens_in, tokens_out) == (9, 2)
    assert (
        seen["data"] == b"\x89PNGsheet"
        and seen["inside"]
        and seen["model"] == "gpt-6-sol"
        and "'a pig'" in seen["prompt"]
    )


def test_a_resting_critic_subscription_writes_no_row_so_the_prompt_is_retried(monkeypatch, tmp_path):
    with pytest.raises(subs.SubscriptionRefused):
        _run(monkeypatch, tmp_path, [_reply(_item("table"))], [subs.SubscriptionRefused("codex hit a usage limit")])


def test_a_resting_critic_means_no_maker_call_is_paid_for(monkeypatch, tmp_path):
    monkeypatch.setattr(subs, "find_rest", lambda tool: "codex hit a usage limit; resting until 07:00 UTC")
    script = _Script([_reply(_item("table"))], [])
    monkeypatch.setattr(item_teach, "chat_reply", script.chat)
    teaching = Teaching("mistral", "m", "codex", "gpt-6-sol", tmp_path, critiques=2)
    with pytest.raises(subs.SubscriptionRefused, match="resting"):
        generate_item(dict(PROMPT), teaching, [], 0)
    assert script.teacher_calls == []
