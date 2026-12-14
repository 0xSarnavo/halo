"""Draws the render sheets the judge will need, ahead of it, in several processes: sheets/<id>.<cand>.png for every
candidate row with an item. The judge skips a sheet that exists, so with many makers running (the machine busy)
the judge's own threads stop being the bottleneck. Same renderer as the judge (build_lowpoly level 0).

Run from the repo root (loops until the file <rebuild>/state/prerender.stop exists, or once with --once):
  uv run -q --no-project --python 3.12 --with numpy python -m pipeline.csv_rebuild.prerender --rebuild $ITEMS_DATA/csv-rebuild
"""

import argparse
import json
import sys
import time
import uuid
from multiprocessing import Pool
from pathlib import Path

from worlds.items.lowpoly import build_lowpoly
from worlds.items.render import render_sheet

KEYS = {"m1": "mistral-1", "m2": "mistral-2", "m3": "mistral-3", "m4": "mistral-4", "muse": "meta-1",
        "luna": "luna-1a,luna-1b,luna-1c", "fix-vibe": "fix-vibe", "fix-mistral": "fix-mistral",
        "fix-meta": "fix-meta", "fix-codex": "fix-codex"}  # fmt: skip


def draw(job: tuple[dict, str]) -> None:
    item, path = job
    out = Path(path)
    if out.exists():
        return
    tmp = out.with_suffix(f".{uuid.uuid4().hex}.tmp")
    tmp.write_bytes(render_sheet(build_lowpoly(item)))
    tmp.replace(out)


def todo(rebuild: Path) -> list[tuple[dict, str]]:
    jobs = []
    for key, folders in KEYS.items():
        for folder in folders.split(","):
            rows = rebuild / "cand" / folder / "rows.jsonl"
            if not rows.exists():
                continue
            for line in rows.read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line being written
                path = (rebuild / "sheets" / f"{row['id']}.{key}.png").resolve()
                if row.get("item") and not path.exists():
                    jobs.append((row["item"], str(path)))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", type=Path, required=True)
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    (args.rebuild / "sheets").mkdir(exist_ok=True)
    with Pool(args.processes) as pool:
        while True:
            jobs = todo(args.rebuild)
            if jobs:
                pool.map(draw, jobs, chunksize=4)
                sys.stdout.write(f"{time.strftime('%H:%M:%S')} drew {len(jobs)} sheets\n")
                sys.stdout.flush()
            if args.once or (args.rebuild / "state" / "prerender.stop").exists():
                break
            time.sleep(60)


if __name__ == "__main__":
    main()
