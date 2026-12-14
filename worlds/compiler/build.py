"""The compiler: a plan becomes a standalone three.js page.

`build_scene` turns a solved world into the JSON the viewer draws (library items expanded from their
recipes into shapes in metres); `render_html` embeds it with `viewer.js`. The CLI runs the whole path,
plan -> checker -> solver -> page, and refuses a plan with errors:

    python -m worlds.compiler.build worlds/format/examples/cozy_room.json -o /tmp/room.html
"""

import argparse
import json
import sys
from pathlib import Path

from worlds.compiler.recipes import get_recipe
from worlds.format.schema import check_plan, format_issues, get_catalog, has_errors, is_water_body, parse_plan
from worlds.solver.solve import GRID, Placed, World, item_size, solve

VIEWER_PATH = Path(__file__).with_name("viewer.js")
THREE_VERSION = "0.160.0"
_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>html,body{{margin:0;height:100%;overflow:hidden;background:#111;font:13px system-ui,sans-serif}}
#info{{position:fixed;left:12px;bottom:10px;color:#fff;background:#0008;padding:4px 8px;border-radius:4px}}</style>
<script type="importmap">{{"imports":{{"three":"https://cdn.jsdelivr.net/npm/three@{v}/build/three.module.js",
"three/addons/":"https://cdn.jsdelivr.net/npm/three@{v}/examples/jsm/"}}}}</script>
</head><body><div id="info"></div>
<script type="application/json" id="scene">{scene}</script>
<script type="module">{viewer}</script>
</body></html>
"""


def _scale_part(part: dict, size: list[float], tint: str | None, material: str | None, seed: int) -> dict:
    out = {
        "shape": part["shape"],
        "size": [round(part["size"][a] * size[a], 3) for a in range(3)],
        "at": [round(part["at"][a] * size[a], 3) for a in range(3)],
    }
    for key in ("rot", "taper"):
        if key in part:
            out[key] = part[key]
    out["color"] = tint if part.get("tint") and tint else part.get("color")
    out["material"] = material if part.get("tint") and material else part.get("material")
    if part["shape"] == "blob":
        out["seed"] = seed % 97
    return out


def _object_parts(obj: Placed, seed: int) -> list[dict]:
    if obj.parts is not None:
        return [
            {
                **{k: v for k, v in part.items() if k in ("shape", "rot", "color", "material")},
                "size": [v * obj.scale for v in part["size"]],
                "at": [v * obj.scale for v in part["at"]],
            }
            for part in obj.parts
        ]
    item = get_catalog()[obj.use]
    return [
        _scale_part(p, obj.size, obj.color, obj.material, seed + i)
        for i, p in enumerate(get_recipe(obj.use, item["cat"]))
    ]


def build_scene(world: World, title: str) -> dict:
    """The viewer's input: terrain heights, sky, water, objects as shapes, scatter as shared shapes plus copies."""
    catalog = get_catalog()
    t = world.terrain
    scatter = []
    for k, entry in enumerate(world.scatter):
        if not entry["copies"]:
            continue
        item = catalog[entry["item"]]
        nominal = item_size(entry["item"], 1.0)
        parts = [
            _scale_part(p, nominal, None, None, k * 7 + i)
            for i, p in enumerate(get_recipe(entry["item"], item["cat"]))
        ]
        scatter.append({"parts": parts, "copies": entry["copies"]})
    return {
        "title": title,
        "terrain": {
            "preset": t.preset,
            "size": t.size,
            "grid": GRID,
            "heights": [round(h, 2) for row in t.heights for h in row],
            "snow": t.snow,
            "wall_height": t.wall_height or 2.7,
        },
        "sky": world.sky,
        "water": [
            {"x": w.x, "z": w.z, "r": w.r, "level": round(w.level, 2)}
            for w in world.water
            if w.r or t.preset != "room"
        ],
        "objects": [
            {"id": o.id, "pos": [round(v, 3) for v in o.pos], "rot": o.rot, "parts": _object_parts(o, i * 13)}
            for i, o in enumerate(world.objects)
            if not (o.use and is_water_body(catalog[o.use]))
        ],
        "scatter": scatter,
    }


def render_html(scene: dict) -> str:
    """A standalone page that draws `scene` (three.js loads from a CDN)."""
    payload = json.dumps(scene, separators=(",", ":")).replace("</", "<\\/")
    return _PAGE.format(title=scene["title"], v=THREE_VERSION, scene=payload, viewer=VIEWER_PATH.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a three.js page from a world.v1 plan.")
    parser.add_argument("plan", type=Path)
    parser.add_argument("-o", "--out", type=Path, required=True)
    args = parser.parse_args()
    plan, issues = parse_plan(args.plan.read_text())
    issues = issues or check_plan(plan)
    if has_errors(issues):
        sys.exit(f"{args.plan} does not pass the checker:\n{format_issues(issues)}")
    args.out.write_text(render_html(build_scene(solve(plan), args.plan.stem)))
    sys.stdout.write(f"wrote {args.out}\n")


if __name__ == "__main__":
    main()
