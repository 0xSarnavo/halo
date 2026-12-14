"""Make a local HTML page of sampled SFT rows for the lead's data review.

    python -m worlds.data.sample_page --file sft-train.jsonl --n 100 --seed 7 --out sample-100.html
"""

import argparse
import base64
import html
import json
import random
from pathlib import Path

from worlds.data.build_files import read_jsonl
from worlds.items.format import parse_item
from worlds.items.lowpoly import build_lowpoly
from worlds.items.render import render_sheet


def make_page(rows: list[dict], n: int, seed: int) -> str:
    """Render one review card per seeded sample."""
    chosen = random.Random(seed).sample(rows, min(n, len(rows)))
    cards = []
    for row in chosen:
        turns = row["prompt"]
        user, assistant = turns[-2:]
        item, _ = parse_item(assistant["content"])
        picture = ("data:image/png;base64," + base64.b64encode(render_sheet(build_lowpoly(item))).decode()) if item else ""
        fields = [f"<h2>{html.escape(row.get('row_id') or '')}</h2>",
                  f"<p><b>Prompt:</b> {html.escape(user['content'])}</p>",
                  f"<p><b>Maker:</b> {html.escape(row.get('teacher_model') or '')} ({html.escape(row.get('teacher_route') or '')}) · score {html.escape(str(row.get('judge_score')))}</p>",
                  f"<p><b>Parts:</b> {html.escape(assistant.get('reasoning_content') or '')}</p>",
                  f'<img src="{picture}" alt="Rendered item" width="320">' if picture else "<p>Item did not parse</p>",
                  f"<pre>{html.escape(assistant['content'])}</pre>"]
        cards.append("<article>" + "\n".join(fields) + "</article>")
    return ("<!doctype html><html><head><meta charset='utf-8'><title>Item row review</title>"
            "<style>body{font:16px system-ui;max-width:900px;margin:auto;background:#eee}article{background:white;padding:24px;margin:24px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>"
            "</head><body><h1>Item row review</h1>" + "\n".join(cards) + "</body></html>")


def main() -> None:
    """Read a Halo SFT file and write a self-contained page."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(make_page(read_jsonl(args.file), args.n, args.seed))
    print(args.out)


if __name__ == "__main__":
    main()
