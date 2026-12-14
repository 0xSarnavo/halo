"""Render each row's blocks with the offline renderer of `worlds` (read/import only) into <out>/png/<id>.png.

    uv run -q --no-project --python 3.12 --with numpy \
        python -m pipeline.modal_jobs.gen3d.render_rows "$ITEMS_DATA/item-probe/gen3d-blip3d" [--skip-existing]   (repo root)
"""
import json
import sys
from pathlib import Path

from worlds.items.mesh import build_mesh
from worlds.items.render import render_sheet

out = Path(sys.argv[1])
skip = "--skip-existing" in sys.argv
(out / "png").mkdir(exist_ok=True)
for line in (out / "rows.jsonl").read_text().splitlines():
    try:
        row = json.loads(line)
    except json.JSONDecodeError:     # a line still being written by batch-voxelize
        continue
    if skip and (out / "png" / f"{row['id']}.png").exists():
        continue
    cells = {(x, y, z): b for x, y, z, b in row["cells"]}
    (out / "png" / f"{row['id']}.png").write_bytes(render_sheet(build_mesh(cells, row["grid"])))
    print(row["id"], row["prompt"]["text"], len(cells), "cells")
