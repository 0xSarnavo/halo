"""Tile png/<id>.png into a labelled contact sheet (light local Python, Pillow). From the repo root:

    uv run -q --no-project --with pillow python pipeline/modal_jobs/gen3d/contact_sheet.py <out>                                   # all rows -> contact_sheet.png (5 across)
    uv run -q --no-project --with pillow python pipeline/modal_jobs/gen3d/contact_sheet.py <out> terrain terrain_contact_sheet.png # one category, 9 across, smaller tiles
    uv run -q --no-project --with pillow python pipeline/modal_jobs/gen3d/contact_sheet.py <out> sample:30 sample_contact_sheet.png # 30 random rows (seed 0), 9 across
"""
import json
import random
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw

out = Path(sys.argv[1])
category = sys.argv[2] if len(sys.argv) > 2 else None
name = sys.argv[3] if len(sys.argv) > 3 else "contact_sheet.png"
rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
if category and category.startswith("sample:"):
    rows = random.Random(0).sample(rows, int(category.split(":")[1]))
elif category:
    rows = [r for r in rows if r["prompt"].get("category") == category]
tile, cols = (384, 5) if not category else (256, 9)
label, wrap = (28, 60) if not category else (40, 40)
sheet = Image.new("RGB", (cols * tile, ((len(rows) + cols - 1) // cols) * (tile + label)), "white")
draw = ImageDraw.Draw(sheet)
for k, row in enumerate(rows):
    x, y = (k % cols) * tile, (k // cols) * (tile + label)
    sheet.paste(Image.open(out / "png" / f"{row['id']}.png").resize((tile, tile)), (x, y + label))
    text = f"{row['prompt']['text']} (n={row['grid']}, {len(row['cells'])} blocks)"
    draw.multiline_text((x + 6, y + 4), "\n".join(textwrap.wrap(text, wrap)[:3]), fill="black", spacing=1)
sheet.save(out / name)
print(out / name, len(rows), "tiles")
