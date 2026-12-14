"""Official vLLM eval request and summary tests."""

import json
import sys

import pytest

from worlds.eval import generate, run_item_eval
from worlds.gen.item_prompts import generate_item_prompts


def test_request_body_seed_and_join(monkeypatch):
    seen = []

    def fake_request(url, body):
        seen.append((url, body))
        return "reason\nitem", 17

    monkeypatch.setattr(generate, "request_vllm", fake_request)
    chats = [run_item_eval.build_item_messages("a chair", 24)] * 3
    outputs, errors = generate.generate_vllm("http://local", "item", chats, 15000, 0.7, 2, 1)
    assert outputs == [("reason\nitem", 17)] * 3 and errors == 0
    assert [body["seed"] for _, body in seen] == [200000, 200001, 200002]
    assert seen[0][1]["messages"] == chats[0]
    assert seen[0][1]["max_tokens"] == 15000 and seen[0][1]["temperature"] == 0.7


def test_request_no_authorization_and_usage(monkeypatch):
    seen = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps({"choices": [{"message": {"reasoning_content": "thought", "content": "answer"}}],
                               "usage": {"completion_tokens": 23}}).encode()

    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.setattr(generate.urllib.request, "urlopen", lambda request, timeout: (seen.append(request) or Response()))
    assert generate.request_vllm("http://local", {"model": "item"}) == ("thought\nanswer", 23)
    assert "Authorization" not in seen[0].headers


def test_failure_count_and_summary(monkeypatch, tmp_path):
    prompts = generate_item_prompts(0, 1, "held_out")
    monkeypatch.setattr(run_item_eval, "generate_item_prompts", lambda *args: prompts)
    monkeypatch.setattr(run_item_eval, "generate_vllm", lambda *args: ([("", 0)], 1))
    monkeypatch.setenv("VLLM_SERVER_URL", "http://local")
    monkeypatch.setattr(sys, "argv", ["eval", "--engine", "vllm", "--model", "item", "--n", "1", "--out", str(tmp_path)])
    run_item_eval.main()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["request_errors"] == 1 and summary["n"] == 1 and summary["all"]["valid_rate"] == 0
    assert summary["engine"] == "vllm" and summary["cap_hit_share"] == 0


def test_adapter_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_SERVER_URL", "http://local")
    monkeypatch.setattr(sys, "argv", ["eval", "--model", "item", "--adapter", "path", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        run_item_eval.main()


def test_transformers_summary_keys(monkeypatch, tmp_path):
    prompts = generate_item_prompts(0, 1, "held_out")
    monkeypatch.setattr(run_item_eval, "generate_item_prompts", lambda *args: prompts)
    monkeypatch.setattr(run_item_eval, "generate_transformers", lambda *args: [("", 0)])
    monkeypatch.setattr(sys, "argv", ["eval", "--engine", "transformers", "--model", "item", "--n", "1", "--out", str(tmp_path)])
    run_item_eval.main()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["engine"] == "transformers" and summary["request_errors"] == 0
    assert "all" in summary and "seconds" in summary and "max_new_tokens" in summary
