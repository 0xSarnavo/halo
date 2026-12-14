"""Tests for the subscription guard with the CLIs stubbed: no subprocess runs, the ledger lives in tmp_path."""

from datetime import UTC, datetime, timedelta
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worlds.gen import subs


def test_claude_input_tokens_count_cache_writes_and_reads(monkeypatch, tmp_path):
    monkeypatch.setenv("SUBS_LEDGER", str(tmp_path / "ledger.jsonl"))
    usage = {
        "input_tokens": 2,
        "cache_creation_input_tokens": 9000,
        "cache_read_input_tokens": 500,
        "output_tokens": 7,
    }
    reply = json.dumps({"result": "hi", "usage": usage, "total_cost_usd": 0.1})
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, reply, ""))
    result = subs.run_claude("hello")
    assert (result.input_tokens, result.output_tokens) == (9502, 7)
    assert subs.usage_today()["claude"]["input_tokens"] == 9502


def test_a_timed_out_call_is_logged_and_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("SUBS_LEDGER", str(tmp_path / "ledger.jsonl"))

    def hang(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", hang)
    with pytest.raises(subs.SubscriptionRefused, match="timed out after 5 s"):
        subs.run_claude("hello", timeout=5)
    assert subs.usage_today()["claude"]["calls"] == 1


def test_codex_reasoning_is_not_counted_twice():
    usage = {"input_tokens": 24362, "output_tokens": 1656, "reasoning_output_tokens": 1034}  # a real gpt-6-sol call
    events = ['{"type": "thread.started"}', json.dumps({"type": "turn.completed", "usage": usage})]
    assert subs._codex_usage(events) == (24362, 1656)


def test_codex_reasoning_items_are_collected():
    events = [
        '{"type": "item.completed", "item": {"type": "reasoning", "text": "**Planning pig geometry**"}}',
        '{"type": "item.completed", "item": {"type": "agent_message", "text": "Parts: body"}}',
        '{"type": "item.completed", "item": {"type": "reasoning", "text": "**Choosing pig colors**"}}',
    ]
    assert subs._codex_reasoning(events) == "**Planning pig geometry**\n**Choosing pig colors**"


def test_claude_with_images_sends_stream_json_and_reads_the_result_event(monkeypatch, tmp_path):
    monkeypatch.setenv("SUBS_LEDGER", str(tmp_path / "ledger.jsonl"))
    sent = {}
    events = [
        {"type": "system"},
        {"type": "result", "result": "a pig", "usage": {"input_tokens": 5, "output_tokens": 3}},
    ]

    def fake_run(cmd, input=None, **kwargs):
        sent.update(cmd=cmd, input=input)
        return subprocess.CompletedProcess(cmd, 0, "\n".join(json.dumps(e) for e in events), "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = subs.run_claude("what is it?", images=[b"png-bytes"])
    message = json.loads(sent["input"])["message"]
    assert "--input-format" in sent["cmd"] and message["content"][0]["type"] == "image"
    assert message["content"][-1] == {"type": "text", "text": "what is it?"} and result.text == "a pig"


def test_codex_never_reads_an_earlier_calls_answer(monkeypatch, tmp_path):
    monkeypatch.setenv("SUBS_LEDGER", str(tmp_path / "ledger.jsonl"))

    def answer(cmd, **kwargs):
        Path(cmd[cmd.index("-o") + 1]).write_text("first answer")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", answer)
    assert subs.run_codex("one").text == "first answer"
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(cmd, 0, "", "no answer"))
    with pytest.raises(subs.SubscriptionRefused, match="no answer"):  # wrote nothing: no stale text is returned
        subs.run_codex("two")


def test_vibe_sends_our_system_prompt_and_reads_the_last_assistant_text(monkeypatch, tmp_path):
    monkeypatch.setenv("SUBS_LEDGER", str(tmp_path / "ledger.jsonl"))
    seen = {}

    def fake_run(cmd, input=None, **kwargs):
        folder = Path(cmd[cmd.index("--output-dir") + 1])
        seen["system"] = Path(cmd[cmd.index("--system-prompt-file") + 1]).read_text()
        seen["prompt"] = Path(cmd[cmd.index("--prompt-file") + 1]).read_text()
        folder.mkdir(parents=True)
        (folder / "export.json").write_text(json.dumps({"usage": {"input_tokens": 17000, "output_tokens": 900}}))
        transcript = [
            {"type": "message", "role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "Parts: deck"}]},
        ]
        return subprocess.CompletedProcess(cmd, 0, json.dumps(transcript), "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = subs.run_vibe("Prompt: a scooter", system="GUIDE")
    assert (result.text, result.input_tokens, result.output_tokens) == ("Parts: deck", 17000, 900)
    assert seen == {"system": "GUIDE", "prompt": "Prompt: a scooter"}
    assert subs.usage_today()["vibe"]["calls"] == 1


@pytest.mark.parametrize("export", [None, {"usage": None}])
def test_vibe_keeps_the_answer_when_its_export_has_no_usage(monkeypatch, tmp_path, export):
    monkeypatch.setenv("SUBS_LEDGER", str(tmp_path / "ledger.jsonl"))

    def fake_run(cmd, input=None, **kwargs):
        folder = Path(cmd[cmd.index("--output-dir") + 1])
        folder.mkdir(parents=True)
        (folder / "export.json").write_text(json.dumps(export))
        transcript = [{"type": "message", "role": "assistant", "content": [{"type": "text", "text": "Parts: deck"}]}]
        return subprocess.CompletedProcess(cmd, 0, json.dumps(transcript), "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = subs.run_vibe("Prompt: a scooter")
    assert (result.text, result.input_tokens, result.output_tokens) == ("Parts: deck", 0, 0)


def test_find_rest_names_a_resting_tool_and_none_otherwise(monkeypatch, tmp_path):
    monkeypatch.setenv("SUBS_LEDGER", str(tmp_path / "ledger.jsonl"))
    assert subs.find_rest("codex") is None
    subs._record(None, "codex", "gpt-6-sol", "limited", "usage limit")
    assert "resting until" in subs.find_rest("codex")


def test_timeout_is_its_own_refusal():
    # item_teach skips only the timed-out prompt; other refusals (rests, caps) stop the pass
    assert issubclass(subs.SubscriptionTimeout, subs.SubscriptionRefused)


def test_rest_length_and_reset(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBS_LEDGER", str(tmp_path / "ledger.jsonl"))
    at = (datetime.now(UTC) - timedelta(minutes=20)).isoformat()
    subs._append({"tool": "codex", "at": at, "status": "limited", "model": "m"})
    assert subs.find_rest("codex")  # default rest is an hour
    monkeypatch.setenv("SUBS_LIMIT_REST_MINUTES", "15")
    assert subs.find_rest("codex") is None  # 20 min ago, 15 min rest: over
    monkeypatch.delenv("SUBS_LIMIT_REST_MINUTES")
    subs._append({"tool": "codex", "at": datetime.now(UTC).isoformat(), "status": "ok", "model": "m"})
    assert subs.find_rest("codex") is None  # a later call that went through ends the rest


def test_limit_rests_until_the_reset_time_codex_names(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBS_LEDGER", str(tmp_path / "ledger.jsonl"))
    local = datetime(2026, 12, 7, 17, 30).astimezone()
    lifts = datetime.fromisoformat(subs._reset_time("ERROR: You've hit your usage limit ... try again at 8:51 PM.", now=local))
    assert lifts.astimezone(local.tzinfo).strftime("%H:%M") == "20:51" and lifts > local
    assert subs._reset_time("no time here") is None
    soon = (datetime.now(UTC) + timedelta(minutes=90)).isoformat(timespec="minutes")
    subs._append({"tool": "codex", "at": datetime.now(UTC).isoformat(), "status": "limited", "model": "m", "until": soon})
    monkeypatch.setenv("SUBS_LIMIT_REST_MINUTES", "1")
    assert subs.find_rest("codex")  # the named reset wins over the short default rest


def test_burst_limit_rests_two_minutes(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBS_LEDGER", str(tmp_path / "ledger.jsonl"))
    soon = (datetime.now(UTC) + timedelta(minutes=2)).isoformat(timespec="minutes")
    subs._append({"tool": "codex", "at": datetime.now(UTC).isoformat(), "status": "limited", "model": "m", "until": soon})
    assert subs.find_rest("codex")  # resting for the two minutes, not the long default
