"""Modal spend alerts, no pausing (the lead's call, Dec 7: no Modal cost limit, but keep alerting).

Every 5 min: `modal billing report --for today --json`, total and per app. Writes $ITEMS_DATA/modal-cost.log: a STATUS line
each check and an ALERT line each time today's total crosses another STEP dollars. Billing lags up to ~30 min.
    nohup python3 -m pipeline.ops.modal_cost_alerts > /dev/null 2>&1 &      stop: pkill -f pipeline.ops.modal_cost_alerts
"""

import json
import subprocess
import time
from collections import defaultdict
from datetime import datetime

from pipeline.paths import DATA

LOG = DATA / "modal-cost.log"
STEP = 5.0


def log(text: str) -> None:
    with LOG.open("a") as f:
        f.write(f"{datetime.now():%F %T} {text}\n")


def today() -> dict[str, float]:
    out = subprocess.run(["modal", "billing", "report", "--for", "today", "--json"], capture_output=True, text=True, timeout=120).stdout
    apps: dict[str, float] = defaultdict(float)
    for row in json.loads(out):
        apps[row.get("description") or row.get("object_id", "?")] += float(row["cost"])
    return apps


last_step = None
log(f"WATCH START: alert every ${STEP:.0f} of today's Modal total, no pausing")
while True:
    try:
        apps = today()
        total = sum(apps.values())
        parts = ", ".join(f"{name} ${cost:.2f}" for name, cost in sorted(apps.items(), key=lambda kv: -kv[1]) if cost >= 0.01)
        log(f"STATUS today ${total:.2f} ({parts})")
        step = int(total // STEP)
        if last_step is not None and step > last_step:
            log(f"ALERT Modal today crossed ${step * STEP:.0f}: now ${total:.2f} ({parts})")
        last_step = step if last_step is None else max(last_step, step)
    except Exception as err:  # a failed reading must not stop the watch
        log(f"ERROR {type(err).__name__}: {str(err)[:100]}")
    time.sleep(300)
