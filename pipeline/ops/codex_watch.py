"""Watches the Codex subscription's usage meters (5-hour window and weekly) and logs alerts.

Every 15 min: one tiny non-ephemeral `codex exec` call, then the `rate_limits` it recorded in its session file.
Writes $ITEMS_DATA/codex-watch.log: a STATUS line each check, an ALERT line when a threshold is crossed or a window resets.
Start detached (from the repo root): nohup python3 -m pipeline.ops.codex_watch > /dev/null 2>&1 &
"""

import json
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

from pipeline.paths import DATA

LOG = DATA / "codex-watch.log"
SESSIONS = Path.home() / ".codex" / "sessions"
EVERY = 900
PRIMARY_MARKS = (80, 90, 95, 100)
WEEKLY_MARKS = (50, 75, 90, 100)


def log(text: str) -> None:
    with LOG.open("a") as f:
        f.write(f"{datetime.now():%F %T} {text}\n")


def meters() -> dict | None:
    with tempfile.TemporaryDirectory() as work:
        proc = subprocess.run(["codex", "exec", "--json", "--skip-git-repo-check", "-s", "read-only", "-C", work, "-"],
                              input="Reply with the word ok.", capture_output=True, text=True, timeout=300)  # fmt: skip
    thread = next((json.loads(line).get("thread_id") for line in proc.stdout.splitlines() if '"thread_id"' in line), None)
    if not thread:
        return None
    files = sorted(SESSIONS.rglob(f"*{thread}*.jsonl"))
    if not files:
        return None
    limits = None
    for line in files[-1].read_text().splitlines():
        if '"rate_limits"' in line:
            found = json.loads(line)
            payload = found.get("payload", found)
            limits = (payload.get("rate_limits") or (payload.get("info") or {}).get("rate_limits")
                      or _search(found)) or limits  # fmt: skip
    return limits


def _search(node):
    """The first `rate_limits` object anywhere in a JSON event."""
    if isinstance(node, dict):
        if "rate_limits" in node and isinstance(node["rate_limits"], dict):
            return node["rate_limits"]
        for value in node.values():
            hit = _search(value)
            if hit:
                return hit
    if isinstance(node, list):
        for value in node:
            hit = _search(value)
            if hit:
                return hit
    return None


def when(ts) -> str:
    return datetime.fromtimestamp(ts).strftime("%a %H:%M") if ts else "?"


last = {"primary": None, "secondary": None}
log("WATCH START")
while True:
    try:
        m = meters()
    except Exception as err:  # a failed check must not stop the watch
        log(f"ERROR {type(err).__name__}: {str(err)[:100]}")
        m = None
    if m:
        p, s = m.get("primary") or {}, m.get("secondary") or {}
        pu, su = p.get("used_percent"), s.get("used_percent")
        log(f"STATUS 5-hour {pu}% (resets {when(p.get('resets_at'))}), weekly {su}% (resets {when(s.get('resets_at'))})")
        for name, used, marks in (("5-hour", pu, PRIMARY_MARKS), ("weekly", su, WEEKLY_MARKS)):
            key = "primary" if name == "5-hour" else "secondary"
            before = last[key]
            if used is None:
                continue
            if before is not None and used < before - 10:
                log(f"ALERT {name} window reset: {before}% -> {used}%")
            for mark in marks:
                if used >= mark and (before is None or before < mark):
                    log(f"ALERT {name} usage crossed {mark}% (now {used}%)")
            last[key] = used
    time.sleep(EVERY)
