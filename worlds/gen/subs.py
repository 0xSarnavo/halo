"""Guarded calls to the Claude and Codex subscriptions, for comparisons and plan repair (not bulk data).

Every call is logged to a ledger with its tokens and time, and refused once the day's cap for that tool
is reached or after the tool reports a usage limit (then it rests for an hour). Calls run one at a time
with a short gap. `python -m worlds.gen.subs status` prints today's use and where the ledger lives.
Caps: SUBS_CLAUDE_DAILY (default 120 calls), SUBS_CODEX_DAILY (default 80); ledger: SUBS_LEDGER.
"""

import base64
import json
import re
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

DEFAULT_CAPS = {"claude": 120, "codex": 80, "vibe": 2000}
MIN_GAP_SECONDS = 2.0
LIMIT_REST = timedelta(hours=1)
_LIMIT_WORDS = ("usage limit", "rate limit", "limit reached", "too many requests", "quota")


class SubscriptionRefused(RuntimeError):
    """A call was not made: the day's cap is reached or the tool is resting after a usage limit."""


class SubscriptionTimeout(SubscriptionRefused):
    """One call ran past its time limit: only that prompt is skipped (retried in a later pass), the tool is not resting."""


@dataclass(frozen=True)
class SubResult:
    """What one call returned and what it cost."""

    tool: str
    model: str
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    seconds: float
    thinking: str = ""


def get_ledger_path() -> Path:
    return Path(os.environ.get("SUBS_LEDGER", Path.home() / ".cache" / "worlds" / "subs-ledger.jsonl"))


def _cap(tool: str) -> int:
    return int(os.environ.get(f"SUBS_{tool.upper()}_DAILY", DEFAULT_CAPS[tool]))


def _read_ledger() -> list[dict]:
    path = get_ledger_path()
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append(entry: dict) -> None:
    path = get_ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def _limit_rest() -> timedelta:
    """How long a tool rests after a usage limit; SUBS_LIMIT_REST_MINUTES shortens it so a run probes the reset sooner."""
    minutes = os.environ.get("SUBS_LIMIT_REST_MINUTES")
    return timedelta(minutes=int(minutes)) if minutes else LIMIT_REST


def usage_today() -> dict[str, dict]:
    """Per tool: calls and tokens since midnight UTC, the cap, and whether it is resting after a limit."""
    now = datetime.now(UTC)
    today = now.date().isoformat()
    report = {tool: {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "cap": _cap(tool),
                     "resting_until": None} for tool in DEFAULT_CAPS}  # fmt: skip
    for entry in _read_ledger():
        tool = report.get(entry["tool"])
        if tool is None:
            continue
        if entry["at"].startswith(today) and entry["status"] in ("ok", "error"):
            tool["calls"] += 1
            tool["input_tokens"] += entry.get("input_tokens", 0)
            tool["output_tokens"] += entry.get("output_tokens", 0)
            tool["cost_usd"] += entry.get("cost_usd") or 0.0
        if entry["status"] == "limited":
            until = datetime.fromisoformat(entry["until"]) if entry.get("until") else datetime.fromisoformat(entry["at"]) + _limit_rest()
            if until > now:
                tool["resting_until"] = until.isoformat(timespec="minutes")
        elif entry["status"] == "ok":
            tool["resting_until"] = None  # a call that went through after a limit: the window has reset
    return report


def find_rest(tool: str) -> str | None:
    """Why `tool` would refuse a call right now (resting after a usage limit, or the day's cap reached), else None."""
    state = usage_today()[tool]
    if state["resting_until"]:
        return f"{tool} hit a usage limit; resting until {state['resting_until']} UTC"
    if state["calls"] >= state["cap"]:
        return f"{tool} used {state['calls']} of {state['cap']} calls today"
    return None


def _guard(tool: str) -> None:
    state = usage_today()[tool]
    if state["resting_until"]:
        raise SubscriptionRefused(f"{tool} hit a usage limit; resting until {state['resting_until']} UTC")
    if state["calls"] >= state["cap"]:
        raise SubscriptionRefused(
            f"{tool} used {state['calls']} of {state['cap']} calls today; raise SUBS_{tool.upper()}_DAILY"
        )
    last = [e for e in _read_ledger() if e["tool"] == tool]
    if last:
        wait = MIN_GAP_SECONDS - (datetime.now(UTC) - datetime.fromisoformat(last[-1]["at"])).total_seconds()
        if wait > 0:
            time.sleep(wait)


def _record(result: SubResult | None, tool: str, model: str, status: str, note: str = "", until: str | None = None) -> None:
    entry = {"at": datetime.now(UTC).isoformat(timespec="seconds"), "tool": tool, "model": model, "status": status}
    if until:
        entry["until"] = until
    if result:
        entry.update({k: v for k, v in asdict(result).items() if k not in ("text", "thinking", "tool", "model")})
    if note:
        entry["note"] = note[:200]
    _append(entry)


def _reset_time(text: str, now: datetime | None = None) -> str | None:
    """The UTC time a usage limit lifts, from a message like "try again at 8:51 PM" (local clock), else None."""
    match = re.search(r"try again at (\d{1,2}):(\d{2})\s*([AP]M)", text, re.I)
    if not match:
        return None
    hour, minute, half = int(match.group(1)) % 12, int(match.group(2)), match.group(3).upper()
    local = (now or datetime.now()).astimezone()
    lifts = local.replace(hour=hour + (12 if half == "PM" else 0), minute=minute, second=0, microsecond=0)
    if lifts <= local:
        lifts += timedelta(days=1)
    return lifts.astimezone(UTC).isoformat(timespec="minutes")


def _is_limit(text: str) -> bool:
    return any(word in text.lower() for word in _LIMIT_WORDS)


def _run(tool: str, model: str, cmd: list[str], prompt: str, timeout: int, cwd: Path | None = None):
    """Runs one CLI call; a call past `timeout` is logged as an error (it still used the subscription) and refused."""
    try:
        return subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except subprocess.TimeoutExpired as err:
        _record(None, tool, model, "error", f"timed out after {timeout} s")
        raise SubscriptionTimeout(f"{tool} call timed out after {timeout} s") from err


def _stream_message(prompt: str, images: list[bytes]) -> str:
    """One user turn for `--input-format stream-json`: the PNG images, then the text."""
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                            "data": base64.b64encode(png).decode()}} for png in images]  # fmt: skip
    content.append({"type": "text", "text": prompt})
    return json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"


def _last_result(stdout: str) -> dict | None:
    """The `result` event of a stream-json run."""
    for line in reversed(stdout.splitlines()):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("type") == "result":
            return event
    return None


def run_claude(
    prompt: str, model: str = "opus", timeout: int = 600, cwd: Path | None = None, images: list[bytes] | None = None
) -> SubResult:
    """One Claude call through the subscription (`claude -p`), with no tools and no saved session.

    `cwd` is the folder it starts in; Claude Code loads that folder's CLAUDE.md and memory, so give an empty one
    when the prompt carries everything. `images` (PNG bytes) go in before the text, through stream-json input.
    """
    _guard("claude")
    started = time.monotonic()
    # no MCP servers or skills: each call would otherwise start the user's plugin servers (memory, CPU) for nothing
    cmd = ["claude", "-p", "--model", model, "--tools", "", "--no-session-persistence", "--strict-mcp-config",
           "--disable-slash-commands"]
    if images:
        cmd += ["--input-format", "stream-json", "--output-format", "stream-json", "--verbose"]
        proc = _run("claude", model, cmd, _stream_message(prompt, images), timeout, cwd)
    else:
        proc = _run("claude", model, [*cmd, "--output-format", "json"], prompt, timeout, cwd)
    seconds = round(time.monotonic() - started, 1)
    try:
        data = _last_result(proc.stdout) if images else json.loads(proc.stdout)
    except json.JSONDecodeError:
        data = None
    if data is None:
        data = {"is_error": True, "result": (proc.stdout + proc.stderr)[-500:]}
    usage = data.get("usage", {})
    tokens_in = sum(
        usage.get(k, 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    )
    result = SubResult("claude", model, data.get("result", ""), tokens_in, usage.get("output_tokens", 0),
                       data.get("total_cost_usd"), seconds)  # fmt: skip
    if data.get("is_error") or proc.returncode:
        status = "limited" if _is_limit(result.text + proc.stderr) else "error"
        _record(result, "claude", model, status, result.text or proc.stderr)
        raise SubscriptionRefused(f"claude call failed ({status}): {(result.text or proc.stderr)[:200]}")
    _record(result, "claude", model, "ok")
    return result


def _codex_usage(lines: list[str]) -> tuple[int, int]:
    tokens_in = tokens_out = 0
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        info = event.get("info")
        usage = event.get("usage") or (info.get("total_token_usage") if isinstance(info, dict) else None)
        if isinstance(usage, dict):
            tokens_in = max(tokens_in, usage.get("input_tokens", 0))
            # output_tokens already includes reasoning_output_tokens (OpenAI's convention).
            tokens_out = max(tokens_out, usage.get("output_tokens", 0))
    return tokens_in, tokens_out


def _codex_reasoning(lines: list[str]) -> str:
    """The reasoning summaries Codex prints as `reasoning` items (short headings; the full thinking stays hidden)."""
    texts = []
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = event.get("item") if isinstance(event, dict) else None
        if isinstance(item, dict) and item.get("type") == "reasoning" and isinstance(item.get("text"), str):
            texts.append(item["text"])
    return "\n".join(texts)


def run_codex(
    prompt: str,
    model: str | None = None,
    timeout: int = 900,
    cwd: Path | None = None,
    images: list[Path] | None = None,
) -> SubResult:
    """One Codex call through the subscription (`codex exec`), read-only sandbox, no saved session.

    `cwd` is the folder Codex works in (and can read); give an empty one when the prompt carries everything.
    """
    _guard("codex")
    # One file per process and thread: calls at once must not read each other's (or an earlier call's) answer.
    out_file = get_ledger_path().with_name(f"codex-last-message-{os.getpid()}-{threading.get_ident()}.txt")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.unlink(missing_ok=True)
    cmd = ["codex", "exec", "--json", "--ephemeral", "--skip-git-repo-check", "-s", "read-only", "-o", str(out_file),
           "-c", "model_reasoning_summary=detailed"]  # fmt: skip
    if model:
        cmd += ["-m", model]
    for image in images or []:
        cmd += ["-i", str(image)]
    started = time.monotonic()
    proc = _run("codex", model or "default", [*cmd, "-"], prompt, timeout, cwd)
    seconds = round(time.monotonic() - started, 1)
    tokens_in, tokens_out = _codex_usage(proc.stdout.splitlines())
    text = out_file.read_text() if out_file.exists() else ""
    thinking = _codex_reasoning(proc.stdout.splitlines())
    result = SubResult("codex", model or "default", text, tokens_in, tokens_out, None, seconds, thinking)
    if proc.returncode or not text:
        status = "limited" if _is_limit(proc.stdout[-2000:] + proc.stderr) else "error"
        until = _reset_time(proc.stdout[-4000:] + proc.stderr) if status == "limited" else None
        if status == "limited" and until is None and "429" in proc.stdout[-4000:] + proc.stderr:
            until = (datetime.now(UTC) + timedelta(minutes=2)).isoformat(timespec="minutes")  # a per-minute burst limit
        with (get_ledger_path().parent / "codex-fail.log").open("a") as f:  # the full refusal, to tell a real limit from noise
            f.write(f"--- {datetime.now(UTC).isoformat(timespec='seconds')} {model} status={status} rc={proc.returncode}\n"
                    f"STDOUT TAIL:\n{proc.stdout[-3000:]}\nSTDERR TAIL:\n{proc.stderr[-3000:]}\n")
        _record(result, "codex", model or "default", status, proc.stderr or proc.stdout[-200:], until=until)
        raise SubscriptionRefused(f"codex call failed ({status}): {(proc.stderr or proc.stdout)[-200:]}")
    _record(result, "codex", model or "default", "ok")
    return result


def _vibe_text(messages: object) -> str:
    """The last assistant message's text in a `vibe --output json` transcript."""
    texts = []
    for m in messages if isinstance(messages, list) else []:
        if isinstance(m, dict) and m.get("role") == "assistant" and m.get("type") == "message":
            parts = m.get("content") or []
            texts.append("".join(p.get("text", "") for p in parts if isinstance(p, dict) and "text" in p))
    return texts[-1] if texts else ""


def run_vibe(
    prompt: str, model: str = "mistral-large-4-0", timeout: int = 900, cwd: Path | None = None, system: str = ""
) -> SubResult:
    """One Mistral Vibe call (`vibe --prompt-file`, headless, one turn) on the lead's Pro login, no saved project.

    `system` replaces Vibe's own instructions (its tool list still comes along, about 17k input tokens a call).
    """
    _guard("vibe")
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        (folder / "prompt.txt").write_text(prompt)
        cmd = ["vibe", "--prompt-file", str(folder / "prompt.txt"), "--output", "json", "--max-turns", "1",
               "--model", model, "--output-dir", str(folder / "out")]  # fmt: skip
        if system:
            (folder / "system.txt").write_text(system)
            cmd += ["--system-prompt-file", str(folder / "system.txt")]
        started = time.monotonic()
        proc = _run("vibe", model, cmd, "", timeout, cwd)
        seconds = round(time.monotonic() - started, 1)
        try:
            text = _vibe_text(json.loads(proc.stdout))
        except json.JSONDecodeError:
            text = ""
        export = folder / "out" / "export.json"
        data = json.loads(export.read_text()) if export.exists() else {}
        usage = (data.get("usage") if isinstance(data, dict) else None) or {}  # Vibe sometimes writes null
    result = SubResult("vibe", model, text, usage.get("input_tokens", 0), usage.get("output_tokens", 0), None, seconds)
    if proc.returncode or not text:
        status = "limited" if _is_limit(proc.stdout[-2000:] + proc.stderr) else "error"
        _record(result, "vibe", model, status, proc.stderr[-200:] or proc.stdout[-200:])
        raise SubscriptionRefused(f"vibe call failed ({status}): {(proc.stderr or proc.stdout)[-200:]}")
    _record(result, "vibe", model, "ok")
    return result


def main() -> None:
    if sys.argv[1:] != ["status"]:
        sys.exit("usage: python -m worlds.gen.subs status")
    sys.stdout.write(f"ledger: {get_ledger_path()}\n")
    for tool, state in usage_today().items():
        rest = f", resting until {state['resting_until']} UTC" if state["resting_until"] else ""
        cost = f", ~${state['cost_usd']:.2f} at API prices" if state["cost_usd"] else ""
        sys.stdout.write(
            f"{tool}: {state['calls']}/{state['cap']} calls today, {state['input_tokens']:,} in / "
            f"{state['output_tokens']:,} out tokens{cost}{rest}\n"
        )


if __name__ == "__main__":
    main()
