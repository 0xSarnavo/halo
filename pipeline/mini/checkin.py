"""Check-in for the 3-phase Mini run. `checkin.py wait N` blocks until N prompts are through phase 1 (both one-shots
written, or phase 1 done), then prints the report; without `wait` it prints it now.

    python3 -m pipeline.mini.checkin [wait N]      (from the repo root)
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from worlds.gen.teach import read_env_file

from pipeline.paths import DATA, ENV_FILE

M = DATA / "csv-mini2"


def rows(path: Path) -> list[dict]:
    try:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError):
        return []


def through() -> int:
    a, b = ({r["id"] for r in rows(M / f"one-shot-{k}" / "rows.jsonl")} for k in (1, 2))
    return len(a | b) if (M / "phase1.done").exists() else len(a & b)


def metrics() -> str:
    try:
        read_env_file(ENV_FILE)
        text = urllib.request.urlopen(os.environ["MODAL_INKLING_URL"] + "/metrics", timeout=20).read().decode()

        def get(name: str) -> float:
            return sum(float(v) for v in re.findall(rf"^vllm:{name}\{{[^}}]*\}} ([0-9.e+-]+)", text, re.M))

        return (f"one GPU copy's load: {get('num_requests_running'):.0f} running, {get('num_requests_waiting'):.0f} waiting, "
                f"KV cache {get('kv_cache_usage_perc') * 100:.0f}%, preemptions {get('num_preemptions_total'):.0f}")
    except Exception as err:
        return f"metrics: no reading ({type(err).__name__})"


def ok(rs: list[dict]) -> int:
    return sum(1 for r in rs if r.get("item"))


def report() -> str:
    s1, s2 = rows(M / "one-shot-1" / "rows.jsonl"), rows(M / "one-shot-2" / "rows.jsonl")
    rv, rb = rows(M / "review.jsonl"), rows(M / "rebuild.jsonl")
    scores = [s for r in rv for s in (r.get("scores") or {}).values() if isinstance(s, (int, float))]
    picked = [r["scores"].get(r["pick"]) for r in rv if isinstance(r.get("scores", {}).get(r.get("pick")), (int, float))]
    fixes = [len(r.get("fixes") or []) for r in rv]
    errs = {n: sum(1 for line in (M / f"{n}.out").read_text(errors="ignore").splitlines() if "ERROR" in line or "TIMEOUT" in line or "SKIPPED" in line)
            if (M / f"{n}.out").exists() else 0 for n in ("one-shot-1", "one-shot-2", "review", "rebuild")}  # fmt: skip
    paused = [line for line in (M / "review.out").read_text(errors="ignore").splitlines() if "PAUSED" in line] if (M / "review.out").exists() else []
    cost = (M / "cost.log").read_text().splitlines()[-1] if (M / "cost.log").exists() else "no cost reading"
    out = [f"through phase 1: {through()} prompts",
           f"Inkling Mini one-shot 1: {ok(s1)} valid of {len(s1)}; one-shot 2: {ok(s2)} valid of {len(s2)}",
           f"GPT-6 Sol reviews (best of 2): {len(rv)}" + (f", mean score {sum(scores) / len(scores):.2f} (picked {sum(picked) / len(picked):.2f}), "
                                        f"{sum(fixes) / len(fixes):.1f} fixes each" if scores and picked and fixes else ""),
           f"Inkling Mini rebuilt after Sol: {len(rb)} written, {sum(1 for r in rb if r.get('valid'))} valid",
           f"errors/timeouts: {errs}", metrics(), "cost: " + cost]
    if paused:
        out.append("last Codex pause: " + paused[-1][:140])
    return "\n".join(out)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "wait":
        target = int(sys.argv[2])
        while through() < target and subprocess.run(["pgrep", "-f", "mini/run_all.sh"], capture_output=True).stdout:
            time.sleep(30)
    print(report())
