"""The world.v1 format as compact prompt text, built from the checker's own constants so it can't drift.

`build_format_guide("ids")` is short enough for the model's system prompt; `"sizes"` adds each item's
size bands for teacher models writing training plans.
"""

import json
from pathlib import Path
from typing import Literal

from worlds.format import schema

EXAMPLE_PATH = Path(__file__).with_name("examples") / "mountain_lake_cabin.json"


def build_format_guide(detail: Literal["ids", "sizes"] = "ids") -> str:
    """The rules, caps, allowed values, library and one example plan, as plain text."""
    catalog = schema.get_catalog()
    by_setting: dict[str, list[str]] = {}
    for item_id, item in catalog.items():
        label = f"{item_id} h{_band(item['h'])} w{_band(item['w'])}" if detail == "sizes" else item_id
        by_setting.setdefault(item["on"], []).append(label + ("*" if item["scatter"] else ""))
    example = json.dumps(json.loads(EXAMPLE_PATH.read_text()), separators=(",", ":"))
    lines = [
        f"Write one JSON world plan, version {schema.VERSION!r}. Metres, y up, ground y=0, objects face +z.",
        "Top level: version, terrain, sky, objects, optional scatter.",
        f"terrain: preset ({', '.join(schema.TERRAIN_PRESETS)}), size "
        f"({schema.OUTDOOR_SIZE[0]:g}-{schema.OUTDOOR_SIZE[1]:g}, room {schema.ROOM_SIZE[0]:g}-{schema.ROOM_SIZE[1]:g}),"
        ' optional height 0-60, seed, water {"level": n}, snow 0-1, wall_height 2-6 (room only).',
        f"sky: preset ({', '.join(schema.SKY_PRESETS)}), optional fog 0-1.",
        f"objects (1-{schema.MAX_OBJECTS}): id (lowercase, unique), then `use` (a library item) or `parts` + `name`,"
        f" then `at` [x, z] or `place` {{rel, target, optional dist}}; optional rot (degrees),"
        f" scale {schema.SCALE_RANGE[0]:g}-{schema.SCALE_RANGE[1]:g}, color, material.",
        f"rel: {', '.join(schema.RELATIONS)}. `on`/`inside` need a target wide enough; only water items go on water.",
        f"parts ({schema.MIN_PARTS}-{schema.MAX_PARTS} per object): shape ({', '.join(schema.SHAPES)}),"
        " size [w,h,d], at [x,y,z] centre relative to the object's base, optional rot [x,y,z], color, material.",
        f"scatter (up to {schema.MAX_SCATTER}, {schema.MAX_SCATTER_TOTAL} copies in all): item (marked *), count,"
        f" and area ({', '.join(schema.SCATTER_AREAS)}) or around (an object id) + radius.",
        f"material: {', '.join(schema.MATERIALS)}. color: #rrggbb or {', '.join(schema.COLOR_NAMES)}.",
        "Water items, and scatter on the shore, need a lake, pond or river object, or terrain.water.",
        "Library (h = height, w = width bands in metres):" if detail == "sizes" else "Library:",
    ]
    lines += [f"- {setting}: {', '.join(items)}" for setting, items in by_setting.items()]
    lines += ["Example:", example]
    return "\n".join(lines)


def _band(band: list[float]) -> str:
    return f"{band[0]:g}-{band[1]:g}"
