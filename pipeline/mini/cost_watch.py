"""Watches Modal spend on the Mini endpoint (app halo-inkling-mini) for the 3-phase run; pauses it at the lead's limit.

Every 5 min: `modal billing report --for today --json`, the app's cost minus what it had cost when this started.
Logs to $ITEMS_DATA/csv-mini2/cost.log. At LIMIT dollars of run spend it pauses the Modal work (one-shots, rebuilds; Sol's
reviews go on); everything resumes with `nohup zsh pipeline/mini/run_all.sh`, and the idle GPUs shut down after 5 min. Billing lags up to ~30 min,
so it pauses a little early to land near the limit.
    nohup python3 -m pipeline.mini.cost_watch [start figure] [limit] > /dev/null 2>&1 &      (from the repo root)
"""

import json
import subprocess
import sys
import time
from datetime import datetime

from pipeline.paths import DATA

LOG = DATA / "csv-mini2" / "cost.log"
LIMIT = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0  # the lead's pause point for the Mini run (Dec 7)
EARLY = 1.0    # billing lag allowance: pause when billed spend reaches LIMIT - EARLY
APP = "halo-inkling-mini"


def log(text: str) -> None:
    with LOG.open("a") as f:
        f.write(f"{datetime.now():%F %T} {text}\n")


def spent() -> float:
    out = subprocess.run(["modal", "billing", "report", "--for", "today", "--json"], capture_output=True, text=True, timeout=120).stdout
    return sum(float(r["cost"]) for r in json.loads(out) if r.get("description") == APP)


base = float(sys.argv[1]) if len(sys.argv) > 1 else spent()  # pass the start figure when restarting
log(f"WATCH START: {APP} already at ${base:.2f} today (setup); run limit ${LIMIT:.0f}")
while True:
    time.sleep(300)
    try:
        run = spent() - base
    except Exception as err:  # a failed reading must not stop the watch
        log(f"ERROR {type(err).__name__}: {str(err)[:100]}")
        continue
    log(f"STATUS run spend ${run:.2f} (billing lags up to ~30 min)")
    if run >= LIMIT - EARLY:
        # run_all.sh first (so it never marks phase 1 done), then the Modal work; Sol's reviews (Codex, no Modal cost) go on
        for pattern in ("mini/run_all.sh", "mini/retry_failed.sh", "csv-mini2/one-shot", "pipeline.mini.phases rebuild"):
            subprocess.run(["pkill", "-f", pattern])
        log(f"PAUSED Modal work at ${run:.2f} billed (limit ${LIMIT:.0f}); Sol reviews keep going. "
            "Resume: rerun what was paused (retry_failed.sh for missing one-shots; phases.py rebuild for rebuilds)")
        break
