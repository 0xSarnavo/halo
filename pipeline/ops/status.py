"""Live progress of every data job: bars, rates, Codex meters, spend, what is running.

    python3 -m pipeline.ops.status           # one snapshot (from the repo root)
    python3 -m pipeline.ops.status --watch   # refresh every 30 s (Ctrl+C to quit)
Reads local files under $ITEMS_DATA only (plus OpenRouter's usage endpoint once every few minutes). Prints no key.
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from worlds.gen.teach import read_env_file

from pipeline.paths import DATA, ENV_FILE, REPO

R = DATA
W = 28
history: dict[str, list[tuple[float, int]]] = {}
_or_cache = {"at": 0.0, "text": ""}


def count(path: Path) -> int:
    try:
        return sum(1 for line in path.open() if line.strip())
    except OSError:
        return 0


def valid(path: Path, key: str = "item") -> int:
    try:
        return sum(1 for line in path.open() if line.strip() and json.loads(line).get(key))
    except (OSError, json.JSONDecodeError):
        return 0


def bar(done: int, total: int, label: str, extra: str = "") -> str:
    frac = min(1.0, done / total) if total else 0.0
    fill = int(frac * W)
    now = time.time()
    h = history.setdefault(label, [])
    h.append((now, done))
    h[:] = [x for x in h if now - x[0] < 900]
    eta = ""
    if len(h) > 1 and h[-1][1] > h[0][1] and done < total:
        rate = (h[-1][1] - h[0][1]) / (h[-1][0] - h[0][0])  # per second
        mins = (total - done) / rate / 60
        eta = f"  {rate * 60:4.1f}/min, ~{mins / 60:.1f} h left" if mins > 90 else f"  {rate * 60:4.1f}/min, ~{mins:.0f} min left"
    tick = "✓" if done >= total and total else " "
    return f" {tick} {label:30} [{'█' * fill}{'·' * (W - fill)}] {done:5}/{total:<5} {frac * 100:5.1f}%{eta}{extra}"


def running(pattern: str) -> int:
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    return len(out)


def paused(pattern: str) -> bool:
    out = subprocess.run(["ps", "-axo", "stat=,args="], capture_output=True, text=True).stdout
    return any(line.strip().startswith("T") and pattern in line for line in out.splitlines())


def last_line(path: Path, contains: str = "") -> str:
    try:
        lines = [line for line in path.read_text().splitlines() if contains in line]
        return lines[-1] if lines else ""
    except OSError:
        return ""


def openrouter() -> str:
    if time.time() - _or_cache["at"] < 300:
        return _or_cache["text"]
    try:
        read_env_file(ENV_FILE)
        key = os.environ["OPENROUTER_API_KEY"]
        req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": "Bearer " + key})
        d = json.loads(urllib.request.urlopen(req, timeout=15).read())["data"]
        _or_cache["text"] = f"OpenRouter: ${d['usage']:.2f} used of the $15 credit (account credit used up)" if d["usage"] >= 15 else f"OpenRouter: ${d['usage']:.2f} used"
    except Exception:
        _or_cache["text"] = "OpenRouter: (no reading)"
    _or_cache["at"] = time.time()
    return _or_cache["text"]


def snapshot() -> str:
    out = [f"\033[1mHalo item data, {datetime.now():%a %d %b %H:%M:%S}\033[0m", ""]
    m2 = R / "csv-mini2"
    out.append("\033[1mInkling 2 Mini on the 2,000 CSV prompts (3 phases, Mini on Modal)\033[0m")
    for k in (1, 2):
        f = m2 / f"one-shot-{k}" / "rows.jsonl"
        out.append(bar(count(f), 2000, f"Inkling Mini one-shot {k}", f"  valid {valid(f)}"))
    out.append(bar(count(m2 / "review.jsonl"), 2000, "GPT-6 Sol review (best of 2)"))
    rb = m2 / "rebuild.jsonl"
    out.append(bar(count(rb), max(count(m2 / "review.jsonl"), 1), "Inkling Mini rebuilt after Sol", f"  valid {valid(rb, 'valid')}"))
    cost_pause = last_line(m2 / "cost.log", "PAUSED")
    retrying = running("csv-mini2/one-shot") > 0
    v1, v2 = valid(m2 / "one-shot-1" / "rows.jsonl"), valid(m2 / "one-shot-2" / "rows.jsonl")
    if v1 >= 2000 and v2 >= 2000:
        p1 = "Inkling Mini one-shots: done, 2000 + 2000 valid"
    elif retrying:
        p1 = f"Inkling Mini one-shots: retrying failed ones ({4000 - v1 - v2} still missing; failed tries kept in failed.jsonl)"
    else:
        p1 = f"Inkling Mini one-shots: PAUSED, {4000 - v1 - v2} still missing" + (f" ({cost_pause[20:80]})" if cost_pause else "")
    out.append("   " + p1)
    rv_pause = last_line(m2 / "review.out", "PAUSED")
    reviewing = running("pipeline.mini.phases review") > 0
    recent = rv_pause and (time.time() - (m2 / "review.out").stat().st_mtime) < 900
    out.append("   GPT-6 Sol review: " + ("reviewing, 12 at once" if reviewing and not recent else
                                 "waiting on the Codex limit (tries again every 15 min)" if reviewing else "not running"))
    out.append("   Inkling Mini rebuild: " + ("rebuilding" if running("pipeline.mini.phases rebuild") else
                                 "bursts on Modal after each Sol batch (when Codex hits its limit), failed rebuilds retried until valid"))
    out.append("")
    out.append("\033[1mProbe set (300 prompts)\033[0m")
    probe = R / "item-probe"
    makers = [("Claude Opus (comparison)", "comparison-opus"), ("Qwen4-Max", "qwen4-max"), ("Inkling Mini", "inkling-mini"),
              ("Inkling Small", "inkling-small")]  # fmt: skip
    for name, folder in makers:
        out.append(bar(count(probe / folder / "rows.jsonl"), 300, name))
    full = [f for f in ("mistral", "meta", "codex", "codex-luna", "glm-5.4", "deepseek-v4-pro", "qwen3.8-27b",
                        "comparison-sonnet", "comparison-haiku", "gen3d-blip3d") if count(probe / f / "rows.jsonl") >= 300]  # fmt: skip
    names = {"mistral": "Mistral Large 4", "meta": "Muse Spark 1.3", "codex": "GPT-6 Sol", "codex-luna": "GPT-6 Luna",
             "glm-5.4": "GLM-5.4", "deepseek-v4-pro": "DeepSeek-V4-Pro", "qwen3.8-27b": "Qwen3.8-27B",
             "comparison-sonnet": "Claude Sonnet (comparison)", "comparison-haiku": "Claude Haiku (comparison)",
             "gen3d-blip3d": "TRELLIS (comparison)"}  # fmt: skip
    out.append(f"   also at 300/300: {', '.join(names.get(f, f) for f in full)}")
    out.append("")
    out.append("\033[1mCSV rebuild\033[0m")
    out.append(bar(count(R / "csv-rebuild" / "final.jsonl"), 2000, "CSV rebuild kept (Opus pick)"))
    tdir = R / "csv-rebuild" / "gen3d-trellis"
    shards = [re.findall(r"\[(\d+)/(\d+)\] csv-", f.read_text(errors="ignore")) for f in sorted((tdir / "logs").glob("shard-[0-9].log"))]
    # each log line is [i/N] with N = prompts still missing on the volume when that shard (re)started
    made = 2000 - sum(int(h[-1][1]) for h in shards if h) + sum(int(h[-1][0]) for h in shards if h)
    out.append(bar(min(made, 2000), 2000, "TRELLIS (comparison, 4 GPUs)") if any(shards) else "   TRELLIS on CSV: no reading yet")
    out.append("")
    out.append("\033[1mLimits and spend\033[0m")
    status = last_line(R / "codex-watch.log", "STATUS")
    out.append("   Codex: " + (status.split("STATUS ", 1)[1] if status else "(no reading yet)"))
    alert = last_line(R / "codex-watch.log", "ALERT")
    if alert:
        out.append("   last Codex alert: " + alert)
    out.append("   " + openrouter())
    modal = last_line(R / "modal-cost.log", "STATUS")
    out.append("   Modal: " + (modal.split("STATUS ", 1)[1][:150] if modal else "(no reading yet)") + " (alerts every $5, no limit)")
    try:
        led = [json.loads(line) for line in (Path.home() / ".cache/worlds/subs-ledger.jsonl").read_text().splitlines()[-4000:]]
        today = datetime.now(UTC).date().isoformat()
        calls = {t: sum(1 for e in led if e["tool"] == t and e["at"].startswith(today) and e["status"] == "ok") for t in ("claude", "codex", "vibe")}
        out.append(f"   calls today (UTC): Claude {calls['claude']}, Codex {calls['codex']}, Vibe {calls['vibe']}")
    except OSError:
        pass
    out.append("")
    out.append("\033[1mRunning now\033[0m")
    jobs = [("Inkling Mini one-shots", "csv-mini2/one-shot"), ("GPT-6 Sol review", "pipeline.mini.phases review"), ("Inkling Mini rebuild", "pipeline.mini.phases rebuild"),
            ("Claude Opus probe fill (comparison)", "comparison-opus"), ("Gallery auto-rebuild", "gallery/autobuild.sh"),
            ("Gallery build (now)", "pipeline.gallery.build"), ("Codex watcher", "pipeline.ops.codex_watch"),
            ("TRELLIS on CSV (comparison, Modal)", "gen3d_modal.py")]  # fmt: skip
    for name, pat in jobs:
        n = running(pat)
        out.append(f"   {'●' if n else '○'} {name}{'' if n else ' (not running)'}")
    gb = last_line(R / "gallery" / "autobuild.log")
    if gb:
        out.append("   gallery: " + gb)
    return "\n".join(out)


if __name__ == "__main__":
    if "--watch" in sys.argv:
        try:
            while True:  # a fresh process each refresh, so changes to this file show without a restart
                text = subprocess.run([sys.executable, "-m", "pipeline.ops.status"], cwd=REPO, capture_output=True, text=True).stdout
                print("\033[2J\033[H" + text, flush=True)
                time.sleep(30)
        except KeyboardInterrupt:
            pass
    else:
        print(snapshot())
