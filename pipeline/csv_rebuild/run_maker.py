"""item_teach, unchanged, plus:
- two metadata fields on every row: `maker_calls` (maker calls the prompt took, checker repairs included) and
  `first_try_passed` (the first reply passed the checker with no repair), for gate 1;
- a spend cap on the Mistral API (the plan's stop rule): every API call adds its cost to
  $ITEMS_DATA/csv-rebuild/state/api_spend.jsonl and no call starts once the total reaches CSV_API_CAP dollars (default 70);
- Vibe calls at once read from $ITEMS_DATA/csv-rebuild/state/vibe_parallel when that file exists (so a running driver can be
  sped up for later stages without a restart); it sets both --workers and SUBS_VIBE_PARALLEL for Vibe runs.

Run from the repo root with item_teach's own arguments:
  uv run -q --no-project --python 3.12 --with numpy python -m pipeline.csv_rebuild.run_maker --prompts ... --out ...
"""

import json
import os
import sys
import threading

from worlds.gen import item_teach

from pipeline.paths import DATA

STATE = DATA / "csv-rebuild" / "state"
SPEND = STATE / "api_spend.jsonl"
PRICE = (0.50, 1.50)  # Mistral Large 4, $ per million tokens in, out (live)
CAP = float(os.environ.get("CSV_API_CAP", "70"))
_calls = threading.local()
_spend_lock = threading.Lock()
_ask, _generate = item_teach.ask_maker, item_teach.generate_item


def spent() -> float:
    if not SPEND.exists():
        return 0.0
    return sum(json.loads(line)["dollars"] for line in SPEND.read_text().splitlines() if line.strip())


def counting_ask(teaching, *args, **kwargs):
    _calls.n = getattr(_calls, "n", 0) + 1
    if teaching.provider != "mistral":
        return _ask(teaching, *args, **kwargs)
    if spent() >= CAP:
        raise RuntimeError(f"Mistral API spend cap reached (${CAP:.0f}, {SPEND})")
    reply = _ask(teaching, *args, **kwargs)
    dollars = (reply.input_tokens * PRICE[0] + reply.output_tokens * PRICE[1]) / 1e6
    with _spend_lock, SPEND.open("a") as f:
        f.write(json.dumps({"in": reply.input_tokens, "out": reply.output_tokens, "dollars": round(dollars, 6)}) + "\n")
    return reply


def counting_generate(*args, **kwargs):
    _calls.n = 0
    row = _generate(*args, **kwargs)
    row["maker_calls"] = _calls.n
    row["first_try_passed"] = row["item"] is not None and _calls.n == 1
    return row


def vibe_parallel() -> None:
    path = STATE / "vibe_parallel"
    argv = sys.argv
    if not path.exists() or "vibe" not in argv[argv.index("--provider") + 1 : argv.index("--provider") + 2]:
        return
    n = int(path.read_text().strip())
    item_teach._SUB_LOCKS["vibe"] = threading.BoundedSemaphore(n)
    if "--workers" in argv:
        argv[argv.index("--workers") + 1] = str(n)
    else:
        argv += ["--workers", str(n)]


item_teach.ask_maker, item_teach.generate_item = counting_ask, counting_generate

if __name__ == "__main__":
    if "--provider" in sys.argv:
        vibe_parallel()
    STATE.mkdir(parents=True, exist_ok=True)
    item_teach.main()
