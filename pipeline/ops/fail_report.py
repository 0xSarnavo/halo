"""First-try failure profile per maker: how often each maker's first answer fails the checker, and why (checker code).

Reads every maker folder's rows.jsonl (and failed.jsonl: failed tries set aside by --retry-failed), takes each row's
first round, and grades its answer with the eval's grader (grade_item + resolve_failure), so the codes match what
`run_item_eval` reports. Writes $ITEMS_DATA/fail-report.json and prints a table. Run from the repo root:
    uv run -q --no-project --python 3.12 --with numpy python -m pipeline.ops.fail_report
"""

import json
from collections import Counter
from pathlib import Path

from worlds.eval.run_item_eval import resolve_failure
from worlds.items.checks import grade_item

from pipeline.paths import DATA

R = DATA
SOURCES = {f"probe/{d.name}": d for d in sorted((R / "item-probe").iterdir()) if (d / "rows.jsonl").exists()
           and not d.name.startswith("gen3d")}  # fmt: skip
SOURCES |= {f"csv-mini2/{d.name}": d for d in sorted((R / "csv-mini2").glob("one-shot-*"))}


def first_tries(folder: Path):
    for name in ("rows.jsonl", "failed.jsonl"):
        path = folder / name
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                first = (row.get("rounds") or [{}])[0]
                yield row.get("prompt") or {}, first.get("item") or (row.get("item") if not row.get("rounds") else None), first.get("reply") or ""


report = {}
for label, folder in SOURCES.items():
    codes, n = Counter(), 0
    for prompt, item, reply in first_tries(folder):
        n += 1
        if item:
            continue
        codes[resolve_failure(grade_item(reply, prompt), reply) or "passes_now"] += 1
    fails = sum(codes.values())
    report[label] = {"first_tries": n, "failed": fails, "valid_rate": round(1 - fails / max(1, n), 3),
                     "failures": dict(codes.most_common())}  # fmt: skip
(R / "fail-report.json").write_text(json.dumps(report, indent=1))
print(f"{'maker':32} {'tries':>6} {'valid':>6}  top failures (checker code: count)")
for label, r in sorted(report.items(), key=lambda kv: kv[1]["valid_rate"]):
    top = ", ".join(f"{c} {k}" for c, k in list(r["failures"].items())[:4])
    print(f"{label:32} {r['first_tries']:6} {r['valid_rate']:6.0%}  {top}")
