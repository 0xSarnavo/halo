"""Ask a teacher model for world plans: the prompt, the format (and optionally the design guide), then the
checker's issues back for up to `repairs` rounds. Saves the plan, the design notes before it and a meta file
with the model, rounds and tokens. Keys come from the environment (pass `--env-file` to read a .env file).

    python -m worlds.gen.teach --prompts prompts.json --out runs/x --provider mistral --guide --env-file .env
"""

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from worlds.format.guide import build_format_guide
from worlds.format.schema import check_plan, format_issues, has_errors, parse_plan
from worlds.gen.design import THINKING_STEPS, build_design_guide

INKLING_MODEL = "thinkingmachines/Inkling-2-Mini"
PROVIDERS = {
    "mistral": ("https://api.mistral.ai/v1/chat/completions", "MISTRAL_API_KEY", "mistral-large-latest"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY", None),
    "meta": ("https://api.meta.ai/v1/chat/completions", "META_API_KEY", "muse-spark-1.3"),
    "nebius": ("https://api.studio.nebius.com/v1/chat/completions", "NEBIUS_API_KEY", None),
    # Our own vLLM server on Modal (pipeline/modal_jobs/serve_inkling_mini.py); {NAME} is read from the environment
    # per call. The same server as backups (pipeline/serving/): Baseten checks its API key, HF the namespace's token.
    "modal-inkling": ("{MODAL_INKLING_URL}/v1/chat/completions", "MODAL_INKLING_KEY", INKLING_MODEL),
    "baseten-inkling": ("{BASETEN_INKLING_URL}/v1/chat/completions", "BASETEN_API_KEY", INKLING_MODEL),
    "hf-inkling": ("{HF_INKLING_URL}/v1/chat/completions", "HF_TOKEN", INKLING_MODEL),
    # The hosted base model, no adapter: a last resort, used only when named in INKLING_BACKENDS.
    "openrouter-inkling": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY", INKLING_MODEL),
    # The first of INKLING_BACKENDS that answers (see `chat_reply`); the row names the one that did.
    "inkling": ("", "", INKLING_MODEL),
}
INKLING_BACKENDS = "modal-inkling,baseten-inkling,hf-inkling"
INKLING_BACKEND_TIMEOUT = 1800  # seconds one backend may take, cold start and retries included, before the next
INKLING_COOLDOWN = 300  # seconds a backend that failed is passed over, so every call doesn't wait on it again
MAX_TOKENS = 16000
TEMPERATURE = 0.7
RETRIES = 4
READ_TIMEOUT = 600  # seconds; reasoning models on slower hosts (Nebius) can think for minutes before answering
RETRY_CODES = (408, 429, 500, 502, 503, 504, 520, 522, 524)
# 402, a missing or stopped endpoint, and a 401/403 that is about money rather than the key: the backend can't serve.
UNAVAILABLE_CODES = (402, 404, 410)
_BILLING = re.compile(r"credit|billing|payment|balance|quota|funds|spend|limit|subscription|paused|suspended", re.I)
_cooling: dict[str, float] = {}  # backend -> monotonic time it may be tried again
_cooling_lock = threading.Lock()


class BackendUnavailable(RuntimeError):
    """A backend could not serve the call (credit, quota, outage, cold start past its limit), not a bad request."""


class Reply(NamedTuple):
    """A chat reply: the visible text, its (input, output) tokens and any thinking text the provider returned."""

    text: str
    input_tokens: int
    output_tokens: int
    thinking: str = ""
    backend: str = ""  # the backend that answered, for the `inkling` failover provider


@dataclass
class Generation:
    """One prompt's result: the final plan (None if it never passed), notes, rounds used and tokens."""

    plan: dict | None
    notes: str
    rounds: int
    input_tokens: int
    output_tokens: int
    issues: str


def read_env_file(path: Path) -> None:
    """Loads KEY=value lines into the environment without printing anything."""
    for line in path.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            if value.strip():
                os.environ.setdefault(key.strip(), value.strip())


def _text(content: object) -> str:
    """The reply's visible text: a plain string, or the text parts of a list of content parts (reasoning parts dropped)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def _thinking(message: dict) -> str:
    """The thinking text a provider returns beside the answer: Mistral's `thinking` content parts, or a
    `reasoning_content` field. Providers that hide it (Meta, OpenAI) give none."""
    parts = []
    content = message.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "thinking":
                inner = part.get("thinking")
                parts.append(_text(inner) if isinstance(inner, list) else str(inner or ""))
    for field in ("reasoning_content", "reasoning"):  # vLLM and OpenRouter name it `reasoning`; some send both
        if isinstance(message.get(field), str) and message[field]:
            parts.append(message[field])
            break
    return "\n".join(p for p in parts if p)


def _error_message(data: object) -> str:
    """The provider's in-band error text from a reply body that carries no choices."""
    error = data.get("error") if isinstance(data, dict) else None
    message = error.get("message") if isinstance(error, dict) else error
    return str(message)[:300] if message else "no error message"


def chat(
    provider: str,
    model: str,
    messages: list[dict],
    max_tokens: int = MAX_TOKENS,
    temperature: float = TEMPERATURE,
    reasoning_effort: str | None = None,
) -> tuple[str, int, int]:
    """The reply text and its (input, output) tokens; see `chat_reply`."""
    return chat_reply(provider, model, messages, max_tokens, temperature, reasoning_effort)[:3]


def chat_reply(
    provider: str,
    model: str,
    messages: list[dict],
    max_tokens: int = MAX_TOKENS,
    temperature: float = TEMPERATURE,
    reasoning_effort: str | None = None,
) -> Reply:
    """The reply, with any thinking text; raises RuntimeError once RETRIES tries fail.

    `reasoning_effort` ("low", "medium", "high"; Meta also takes "none" to "max") caps how long a reasoning model
    thinks before answering. OpenRouter takes it as `reasoning.effort`, the others as `reasoning_effort`.

    HTTP 5xx/429, a dropped connection and a 200 reply with no choices (an in-band provider error) are retried.
    Provider `inkling` tries each backend in INKLING_BACKENDS in turn: see `_chat_failover`.
    """
    if provider == "inkling":
        return _chat_failover(model, messages, max_tokens, temperature, reasoning_effort)
    return _chat_one(provider, model, messages, max_tokens, temperature, reasoning_effort)


def _chat_failover(
    model: str, messages: list[dict], max_tokens: int, temperature: float, reasoning_effort: str | None
) -> Reply:
    """The first answer from the backends in INKLING_BACKENDS (comma-separated provider names), in order.

    A backend without its URL in the environment is skipped. One that raises BackendUnavailable, or takes longer
    than INKLING_BACKEND_TIMEOUT seconds, hands the call to the next and is passed over for INKLING_COOLDOWN
    seconds, unless every backend is cooling down. Any other error (a bad request) is raised at once.
    """
    names = [n.strip() for n in os.environ.get("INKLING_BACKENDS", INKLING_BACKENDS).split(",") if n.strip()]
    unknown = [n for n in names if n not in PROVIDERS or n == "inkling"]
    if unknown:
        raise RuntimeError(f"INKLING_BACKENDS names {unknown}: use providers from {sorted(PROVIDERS)}")
    ready = [n for n in names if _has_url(n)]
    if not ready:
        raise RuntimeError(f"provider inkling found no backend URL in the environment for any of {names}")
    budget = float(os.environ.get("INKLING_BACKEND_TIMEOUT", INKLING_BACKEND_TIMEOUT))
    cooldown = float(os.environ.get("INKLING_COOLDOWN", INKLING_COOLDOWN))
    now = time.monotonic()
    with _cooling_lock:
        warm = [n for n in ready if _cooling.get(n, 0) <= now]
    failures = []
    for name in warm or ready:
        try:
            reply = _chat_one(name, model, messages, max_tokens, temperature, reasoning_effort, now + budget)
        except BackendUnavailable as err:
            failures.append(str(err))
            with _cooling_lock:
                _cooling[name] = time.monotonic() + cooldown
            sys.stderr.write(f"inkling: {name} unavailable, trying the next backend: {str(err)[:200]}\n")
            now = time.monotonic()
            continue
        with _cooling_lock:
            _cooling.pop(name, None)
        return reply._replace(backend=name)
    raise BackendUnavailable("every inkling backend failed: " + " | ".join(failures))


def _has_url(provider: str) -> bool:
    try:
        PROVIDERS[provider][0].format_map(os.environ)
    except KeyError:
        return False
    return True


def _chat_one(
    provider: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    reasoning_effort: str | None,
    deadline: float | None = None,
) -> Reply:
    """One provider's reply (see `chat_reply`); with `deadline` (monotonic seconds) no try starts or runs past it.

    Raises BackendUnavailable when the provider can't serve (UNAVAILABLE_CODES, a 401/403 about billing, retries
    used up, the deadline passed) and RuntimeError for any other refusal.
    """
    url, key_name, _ = PROVIDERS[provider]
    try:
        url = url.format_map(os.environ)
    except KeyError as err:
        raise RuntimeError(f"{provider} needs {err.args[0]} in the environment (or --env-file)") from None
    request = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if reasoning_effort and provider.startswith("openrouter"):
        request["reasoning"] = {"effort": reasoning_effort}
    elif reasoning_effort:
        request["reasoning_effort"] = reasoning_effort
    body = json.dumps(request)
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ[key_name]}"}
    failure = ""
    for attempt in range(RETRIES):
        if attempt:
            time.sleep(10 * attempt)
        timeout = READ_TIMEOUT
        if deadline is not None:
            timeout = min(timeout, deadline - time.monotonic())
            if timeout <= 0:
                raise BackendUnavailable(f"{provider} gave no answer in its time limit: {failure or 'no reply'}")
        try:
            request = urllib.request.Request(url, data=body.encode(), headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as err:
            detail = err.read()[:300]
            failure = f"{provider} returned HTTP {err.code}: {detail!r}"
            billing = err.code in (401, 403) and _BILLING.search(detail.decode(errors="replace"))
            if err.code in UNAVAILABLE_CODES or billing:
                raise BackendUnavailable(failure) from err
            if err.code not in RETRY_CODES:
                raise RuntimeError(failure) from err
            continue
        except (urllib.error.URLError, TimeoutError) as err:
            failure = f"{provider} unreachable: {err}"
            continue
        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices:
            failure = f"{provider} sent no choices: {_error_message(data)}"
            continue
        usage = data.get("usage") or {}
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        message = message if isinstance(message, dict) else {}
        return Reply(
            _text(message.get("content")),
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
            _thinking(message),
        )
    raise BackendUnavailable(f"{failure} (after {RETRIES} tries)")


def build_messages(prompt: dict, with_guide: bool) -> list[dict]:
    """The system text (format, and the design guide for the prompt's world type) and the request."""
    system = "You design small 3D worlds and write them as JSON plans in the format below.\n\n" + build_format_guide(
        "sizes"
    )
    if with_guide:
        system += "\n\n" + build_design_guide(prompt["world_type"])
        ask = f"Write the design notes as the labelled lines {', '.join(THINKING_STEPS)}, then the plan as one JSON object."
    else:
        ask = "Write a few short design notes, then the plan as one JSON object."
    return [{"role": "system", "content": system}, {"role": "user", "content": f"Prompt: {prompt['text']}\n\n{ask}"}]


def generate(
    prompt: dict, provider: str, model: str, with_guide: bool, repairs: int = 2, max_tokens: int = MAX_TOKENS
) -> Generation:
    """Asks for a plan and repairs it with the checker's issues until it passes or the rounds run out."""
    messages = build_messages(prompt, with_guide)
    tokens_in = tokens_out = 0
    notes, issues_text = "", ""
    for round_no in range(1, repairs + 2):
        reply, used_in, used_out = chat(provider, model, messages, max_tokens)
        tokens_in, tokens_out = tokens_in + used_in, tokens_out + used_out
        if not reply.strip():
            issues_text = "the model returned no answer text (its reasoning used the whole token budget)"
            continue
        plan, issues = parse_plan(reply)
        issues = issues or check_plan(plan)
        if round_no == 1 or plan is not None:
            notes = (reply[: reply.find("{")] if "{" in reply else reply).strip().removesuffix("```json").strip()
        if not has_errors(issues):
            return Generation(plan, notes, round_no, tokens_in, tokens_out, format_issues(issues))
        issues_text = format_issues(issues)
        messages += [
            {"role": "assistant", "content": reply},
            {
                "role": "user",
                "content": f"The plan has these problems:\n{issues_text}\nFix them and write the whole plan again.",
            },
        ]
    return Generation(None, notes, repairs + 1, tokens_in, tokens_out, issues_text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a teacher model for world plans.")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="mistral")
    parser.add_argument("--model")
    parser.add_argument("--guide", action="store_true")
    parser.add_argument("--repairs", type=int, default=2)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    args = parser.parse_args()
    if args.env_file:
        read_env_file(args.env_file)
    model = args.model or PROVIDERS[args.provider][2]
    args.out.mkdir(parents=True, exist_ok=True)
    for prompt in json.loads(args.prompts.read_text()):
        stem = args.out / prompt["id"]
        if stem.with_suffix(".meta.json").exists():
            continue
        try:
            result = generate(prompt, args.provider, model, args.guide, args.repairs, args.max_tokens)
        except RuntimeError as err:
            sys.stdout.write(f"{prompt['id']}: ERROR {err}\n")
            continue
        if result.plan is not None:
            stem.with_suffix(".json").write_text(json.dumps(result.plan, indent=1))
        stem.with_suffix(".notes.txt").write_text(result.notes)
        meta = {"id": prompt["id"], "provider": args.provider, "model": model, "guide": args.guide,
                "passed": result.plan is not None, "rounds": result.rounds, "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens, "issues": result.issues}  # fmt: skip
        stem.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
        status = "pass" if result.plan else "FAIL"
        sys.stdout.write(
            f"{prompt['id']}: {status} in {result.rounds} round(s), "
            f"{result.input_tokens} in / {result.output_tokens} out tokens\n"
        )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
