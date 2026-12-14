"""A standalone three.js page of items: each card a low-poly mesh (and optionally its blocks) to orbit.

`build_item_page` embeds the entries with `viewer.js`; the CLI builds one from item JSON files or from a
teacher run's rows.jsonl (each row's kept item):

    python -m worlds.items.page runs/items/rows.jsonl -o /tmp/items.html
"""

import argparse
import html
import json
import sys
from pathlib import Path

from worlds.items.lowpoly import build_lowpoly
from worlds.items.mesh import build_palette, mesh_to_json
from worlds.items.voxels import voxelize

VIEWER_PATH = Path(__file__).with_name("viewer.js")
THREE_VERSION = "0.160.0"
_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body{{margin:0;background:#1b1e2e;color:#eceae6;font:14px/1.4 system-ui,sans-serif}}
#stage{{position:fixed;inset:0;width:100vw;height:100vh;pointer-events:none;z-index:5}}
.wrap{{max-width:1280px;margin:0 auto;padding:16px}} h1{{font-size:20px;margin:4px 0 10px}}
.bar{{display:flex;gap:8px;margin-bottom:12px}} .muted{{color:#9a9cab}}
button{{background:#2a2d3c;color:#eceae6;border:1px solid #4a4d5e;border-radius:8px;padding:6px 14px;cursor:pointer}}
button.on{{background:#e0a050;color:#1b1b1b;border-color:#e0a050}} button:disabled{{opacity:.4;cursor:default}}
#grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}}
.card{{background:#232738;border-radius:10px;overflow:hidden}} .view{{height:300px;touch-action:none}}
.cap{{padding:8px 12px;display:flex;justify-content:space-between;gap:8px}}
details{{padding:0 12px 10px}} pre{{background:#14161f;border-radius:6px;padding:8px;max-height:240px;overflow:auto;
font-size:11px;white-space:pre-wrap;word-break:break-all}}
</style>
<script type="importmap">{{"imports":{{"three":"https://cdn.jsdelivr.net/npm/three@{v}/build/three.module.js",
"three/addons/":"https://cdn.jsdelivr.net/npm/three@{v}/examples/jsm/"}}}}</script>
</head><body><canvas id="stage"></canvas><div class="wrap"><h1>{title}</h1>
<div class="bar"><button id="asMesh" class="on">Low-poly</button><button id="asBlocks">Blocks</button></div>
<div id="grid"></div></div>
<script type="application/json" id="items">{items}</script>
<script type="module">{viewer}</script>
</body></html>
"""


def _blocks_to_json(cells: dict) -> dict:
    names = sorted(set(cells.values()))
    index = {name: k for k, name in enumerate(names)}
    return {
        "cells": [v for (x, y, z), name in sorted(cells.items()) for v in (x, y, z, index[name])],
        "palette": build_palette(names),
    }


def build_item_page(entries: list[dict], out: Path, title: str = "Items") -> None:
    """Writes the page to `out`.

    Each entry has `title` and `mesh` (from `mesh_to_json`), and optionally `caption`, `text` (the model's
    answer, shown on demand) and `blocks` (the cells dict {(x, y, z): block}) for the blocks toggle.
    """
    payload = [
        {**entry, "blocks": _blocks_to_json(entry["blocks"])} if entry.get("blocks") else entry for entry in entries
    ]
    items = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    out.write_text(
        _PAGE.format(title=html.escape(title), v=THREE_VERSION, items=items, viewer=VIEWER_PATH.read_text())
    )


def _entry(item: dict, title: str, caption: str) -> dict:
    voxels = voxelize(item)
    return {
        "title": title,
        "caption": caption,
        "mesh": mesh_to_json(build_lowpoly(item, voxels)),
        "blocks": voxels.cells,
        "text": json.dumps(item, indent=1),
    }


def _read_entries(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        entries = []
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("item"):
                verdict = row["rounds"][row["best_round"] - 1].get("critic") or {}
                maker = (row.get("teacher") or {}).get("model", "?")
                caption = f"{row['id']}, {maker}, {len(row['item']['commands'])} commands"
                if "score" in verdict:
                    caption += f", critic {verdict['score']}/5, round {row['best_round']}"
                entries.append(_entry(row["item"], row["prompt"]["text"], caption))
        return entries
    item = json.loads(path.read_text())
    return [_entry(item, item.get("name") or path.stem, f"grid {item['grid']}, {len(item['commands'])} commands")]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a three.js page of item.v1 items.")
    parser.add_argument("inputs", type=Path, nargs="+", help="item .json files or a teacher run's rows.jsonl")
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--title", default="Items")
    args = parser.parse_args()
    entries = [entry for path in args.inputs for entry in _read_entries(path)]
    build_item_page(entries, args.out, args.title)
    sys.stdout.write(f"wrote {args.out} ({len(entries)} items)\n")


if __name__ == "__main__":
    main()
