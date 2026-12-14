"""Tests for the `inkling` provider's failover across its backends, with urlopen stubbed: no network."""

import io
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worlds.gen import item_teach, teach
from worlds.gen.item_teach import Teaching, generate_item

URLS = {
    "modal-inkling": ("MODAL_INKLING_URL", "https://modal.test"),
    "baseten-inkling": ("BASETEN_INKLING_URL", "https://baseten.test/environments/production/sync"),
    "hf-inkling": ("HF_INKLING_URL", "https://hf.test"),
}
KEYS = {"MODAL_INKLING_KEY": "modal-key", "BASETEN_API_KEY": "baseten-key", "HF_TOKEN": "hf-key"}
ASK = [{"role": "user", "content": "17*23?"}]


class _Response(io.BytesIO):
    """A urlopen response: a readable body usable as a context manager."""


def _ok(text: str) -> dict:
    return {"choices": [{"message": {"content": text, "reasoning": "17 x 23"}}], "usage": {"completion_tokens": 4}}


def _http(code: int, body: str = "") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(body.encode()))


class _Clock:
    """A monotonic clock that time.sleep and timed-out calls move forward."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class _Backends:
    """Stands in for urlopen: each backend host hands out its scripted outcomes in order, recording every call."""

    def __init__(self, monkeypatch, script: dict[str, list]):
        self.script = {name: list(outcomes) for name, outcomes in script.items()}
        self.calls: list[tuple[str, str, str, float]] = []  # backend, url, Authorization, timeout
        self.clock = _Clock()
        monkeypatch.setattr(urllib.request, "urlopen", self)
        monkeypatch.setattr(teach.time, "monotonic", self.clock.monotonic)
        monkeypatch.setattr(teach.time, "sleep", self.clock.sleep)

    def __call__(self, request, timeout=0):
        name = next(n for n, (_, base) in URLS.items() if request.full_url.startswith(base))
        assert json.loads(request.data)["model"] == teach.INKLING_MODEL
        self.calls.append((name, request.full_url, request.get_header("Authorization"), timeout))
        outcome = self.script[name].pop(0)
        if outcome is TimeoutError:
            self.clock.now += timeout
            raise TimeoutError("timed out")
        if isinstance(outcome, Exception):
            raise outcome
        return _Response(json.dumps(outcome).encode())

    def order(self) -> list[str]:
        return [call[0] for call in self.calls]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for var, base in URLS.values():
        monkeypatch.setenv(var, base)
    for var, value in KEYS.items():
        monkeypatch.setenv(var, value)
    for var in ("INKLING_BACKENDS", "INKLING_BACKEND_TIMEOUT", "INKLING_COOLDOWN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(teach, "_cooling", {})


def test_backends_are_tried_in_the_default_order_and_the_first_answer_wins(monkeypatch):
    backends = _Backends(monkeypatch, {"modal-inkling": [_ok("391")], "baseten-inkling": [], "hf-inkling": []})
    reply = teach.chat_reply("inkling", teach.INKLING_MODEL, ASK)
    assert reply == teach.Reply("391", 0, 4, "17 x 23", "modal-inkling")
    assert backends.calls == [("modal-inkling", "https://modal.test/v1/chat/completions", "Bearer modal-key", 600)]


def test_a_backend_without_its_url_is_skipped(monkeypatch):
    monkeypatch.delenv("MODAL_INKLING_URL")
    backends = _Backends(monkeypatch, {"baseten-inkling": [_ok("391")]})
    reply = teach.chat_reply("inkling", teach.INKLING_MODEL, ASK)
    assert reply.backend == "baseten-inkling"
    assert backends.calls[0][1:3] == (
        "https://baseten.test/environments/production/sync/v1/chat/completions",
        "Bearer baseten-key",
    )


def test_no_backend_url_at_all_is_a_loud_error(monkeypatch):
    for var, _ in URLS.values():
        monkeypatch.delenv(var)
    with pytest.raises(RuntimeError, match="no backend URL"):
        teach.chat_reply("inkling", teach.INKLING_MODEL, ASK)


def test_inkling_backends_sets_the_order_and_refuses_unknown_names(monkeypatch):
    monkeypatch.setenv("INKLING_BACKENDS", "hf-inkling, modal-inkling")
    backends = _Backends(monkeypatch, {"hf-inkling": [_http(402, "out of credits")], "modal-inkling": [_ok("391")]})
    assert teach.chat_reply("inkling", teach.INKLING_MODEL, ASK).backend == "modal-inkling"
    assert backends.order() == ["hf-inkling", "modal-inkling"]
    monkeypatch.setenv("INKLING_BACKENDS", "modal-inkling,inkling,nowhere")
    with pytest.raises(RuntimeError, match="nowhere"):
        teach.chat_reply("inkling", teach.INKLING_MODEL, ASK)


@pytest.mark.parametrize(
    "failure",
    [
        _http(402, "Payment Required"),
        _http(403, "workspace spend limit reached"),
        _http(401, '{"error": "insufficient credit balance"}'),
        _http(404, "app for invoked web endpoint is stopped"),
    ],
    ids=["402", "403-billing", "401-billing", "404-stopped"],
)
def test_a_credit_or_availability_refusal_moves_to_the_next_backend_at_once(monkeypatch, failure):
    backends = _Backends(monkeypatch, {"modal-inkling": [failure], "baseten-inkling": [_ok("391")]})
    reply = teach.chat_reply("inkling", teach.INKLING_MODEL, ASK)
    assert reply.backend == "baseten-inkling"
    assert backends.order() == ["modal-inkling", "baseten-inkling"]  # no retries on the refusing backend


@pytest.mark.parametrize(
    "outcome",
    [_http(503, "no healthy upstream"), _http(429, "rate limited"), urllib.error.URLError("connection refused")],
    ids=["503", "429", "connection"],
)
def test_a_backend_that_keeps_failing_is_left_after_its_retries(monkeypatch, outcome):
    backends = _Backends(monkeypatch, {"modal-inkling": [outcome] * teach.RETRIES, "baseten-inkling": [_ok("391")]})
    assert teach.chat_reply("inkling", teach.INKLING_MODEL, ASK).backend == "baseten-inkling"
    assert backends.order() == ["modal-inkling"] * teach.RETRIES + ["baseten-inkling"]


def test_a_transient_error_is_retried_on_the_same_backend(monkeypatch):
    backends = _Backends(monkeypatch, {"modal-inkling": [_http(503), _ok("391")], "baseten-inkling": []})
    assert teach.chat_reply("inkling", teach.INKLING_MODEL, ASK).backend == "modal-inkling"
    assert backends.order() == ["modal-inkling", "modal-inkling"]


def test_a_cold_start_past_the_time_limit_moves_to_the_next_backend(monkeypatch):
    monkeypatch.setenv("INKLING_BACKEND_TIMEOUT", "100")
    backends = _Backends(monkeypatch, {"modal-inkling": [TimeoutError], "baseten-inkling": [_ok("391")]})
    assert teach.chat_reply("inkling", teach.INKLING_MODEL, ASK).backend == "baseten-inkling"
    assert [(name, timeout) for name, _, _, timeout in backends.calls] == [
        ("modal-inkling", 100),  # the read timeout is cut to the backend's budget
        ("baseten-inkling", 100),
    ]


@pytest.mark.parametrize("failure", [_http(400, "context length exceeded"), _http(401, "invalid api key")])
def test_a_bad_request_or_a_wrong_key_is_raised_without_trying_another_backend(monkeypatch, failure):
    backends = _Backends(monkeypatch, {"modal-inkling": [failure], "baseten-inkling": [_ok("391")]})
    with pytest.raises(RuntimeError, match=str(failure.code)) as err:
        teach.chat_reply("inkling", teach.INKLING_MODEL, ASK)
    assert not isinstance(err.value, teach.BackendUnavailable)
    assert backends.order() == ["modal-inkling"]


def test_a_failed_backend_is_passed_over_until_its_cooldown_ends(monkeypatch):
    monkeypatch.setenv("INKLING_COOLDOWN", "300")
    script = {"modal-inkling": [_http(402), _ok("391")], "baseten-inkling": [_ok("a"), _ok("b")]}
    backends = _Backends(monkeypatch, script)
    assert teach.chat_reply("inkling", teach.INKLING_MODEL, ASK).backend == "baseten-inkling"
    assert teach.chat_reply("inkling", teach.INKLING_MODEL, ASK).backend == "baseten-inkling"
    backends.clock.now += 301
    assert teach.chat_reply("inkling", teach.INKLING_MODEL, ASK).backend == "modal-inkling"
    assert backends.order() == ["modal-inkling", "baseten-inkling", "baseten-inkling", "modal-inkling"]


def test_every_backend_failing_raises_with_each_failure(monkeypatch):
    script = {"modal-inkling": [_http(402, "modal broke")], "baseten-inkling": [_http(402, "baseten broke")],
              "hf-inkling": [_http(402, "hf broke")]}  # fmt: skip
    _Backends(monkeypatch, script)
    with pytest.raises(teach.BackendUnavailable, match="modal broke.*baseten broke.*hf broke"):
        teach.chat_reply("inkling", teach.INKLING_MODEL, ASK)


def test_an_inkling_row_keeps_provider_inkling_and_names_the_backend(monkeypatch, tmp_path):
    item = {"version": "item.v1", "grid": 16, "name": "cube",
            "commands": [{"part": "body", "box": [4, 0, 4, 11, 7, 11], "block": "oak"}]}  # fmt: skip
    reply = f"Parts: body\n```json\n{json.dumps(item)}\n```"
    monkeypatch.setattr(item_teach, "chat_reply", lambda *a, **k: teach.Reply(reply, 10, 5, "", "baseten-inkling"))
    prompt = {"id": "p0", "text": "a cube", "grid": 16, "airborne": False}
    teaching = Teaching("inkling", teach.INKLING_MODEL, "openrouter", "c", tmp_path, critiques=0)
    row = generate_item(prompt, teaching, [], 0)
    assert row["item"] is not None
    assert row["teacher"] == {"provider": "inkling", "model": teach.INKLING_MODEL, "reasoning_effort": None,
                              "backend": "baseten-inkling"}  # fmt: skip
