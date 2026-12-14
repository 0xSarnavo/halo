"""Convert an outside text-to-voxel CSV (columns `enhanced_prompt`, `enhanced_completion`) to item.v1, by code only.

The source items claim `item.v1` but write shapes in about ten layouts: a corner or centre plus sizes (dx/dy/dz,
width/height/depth, w/h/d, x_size...), centre plus radii (rx/ry/rz, radius/r with height/h), or two end points
(x2/y2/z2, x1..z2). Each command is read into one inclusive extent, then mapped to our shapes. Where a layout does
not say whether x,y,z is a corner or a centre, the item is converted both ways and the first that passes our
checker is kept (corner first). An item with anything that cannot be mapped is dropped, never patched by hand.

Writes to --out: items.jsonl (converted items that pass the checker), prompts.jsonl (cleaned prompts for our own
makers) and report.json (counts and reasons). Prompts naming a held-out noun are dropped from both files.

    python -m worlds.gen.convert_voxel_csv text_to_voxel_shapes.csv --out runs/csv-clean
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

from worlds.format.schema import has_errors
from worlds.gen.item_prompts import AIRBORNE, HELD_OUT_SIBLINGS
from worlds.items.format import (
    BLOCKS,
    GRIDS,
    HOLLOW_SHAPES,
    MAX_COMMANDS,
    MAX_NAME_CHARS,
    MAX_PART_CHARS,
    check_item_voxels,
)

ORIGINS = ("corner", "center")
MAX_PROMPT_CHARS = 300
DEFAULT_GRID = 24
LINE_RADIUS = 0.5
BLOCK_ALIASES = {
    "gray": "stone", "grey": "stone", "mossy_stone": "stone", "dark_grey": "dark_gray", "light_gray": "stone",
    "dark_brown": "dark_wood", "leather": "brown", "bone": "cream", "ivory": "cream", "sand": "tan", "rope": "tan",
    "brass": "gold", "bronze": "gold", "dark_gold": "gold", "copper": "orange", "metal": "silver", "iron": "silver",
    "dark_blue": "blue", "navy": "blue", "neon_blue": "light_blue", "emerald": "green", "dark_purple": "purple",
    "magenta": "purple", "vermilion": "red",
}  # fmt: skip
LOW_SIDES = {"+x": "+x", "x_pos": "+x", "x+": "+x", "-x": "-x", "x_neg": "-x", "x-": "-x",
             "+z": "+z", "z_pos": "+z", "z+": "+z", "-z": "-z", "z_neg": "-z", "z-": "-z"}  # fmt: skip
SIZE_KEYS = (("dx", "dy", "dz"), ("width", "height", "depth"), ("w", "h", "d"), ("x_size", "y_size", "z_size"))
_PREFIX = re.compile(r"^(generate|create|make|build)\s+(a|an)\s+(procedural\s+)?voxel\s+(model|sculpture|art)\s+of\s+",
                     re.IGNORECASE)  # fmt: skip
_OFF_TOPIC = re.compile(r"(^|\n)\s*(system|user|assistant)\s*:|[{}\[\]]", re.IGNORECASE)


class Unmappable(ValueError):
    """A source command (or item) our format cannot express; `code` names the reason for the report."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code


def _num(command: dict, key: str) -> float:
    value = command.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise Unmappable("bad_number", f"{key} is missing or not a number")
    return float(value)


def _block(command: dict) -> str:
    if command.get("shape") == "air":
        return "air"
    name = command.get("material") or command.get("color")
    name = BLOCK_ALIASES.get(name, name)
    if name not in BLOCKS and name != "air":
        raise Unmappable("unknown_block", repr(name))
    return name


def _extent(command: dict, origin: str) -> tuple[list[float], list[float]]:
    """The inclusive low and high corner of a command's shape, as floats."""
    x, y, z = (_num(command, k) for k in "xyz")
    for keys in SIZE_KEYS:
        if all(k in command for k in keys):
            size = [max(1.0, _num(command, k)) for k in keys]
            break
    else:
        if all(k in command for k in ("rx", "ry", "rz")):  # centre and radii (no sizes given)
            radii = [_num(command, k) for k in ("rx", "ry", "rz")]
            return [x - radii[0], y - radii[1], z - radii[2]], [x + radii[0], y + radii[1], z + radii[2]]
        if "radius" in command or "r" in command:
            radius = _num(command, "radius" if "radius" in command else "r")
        elif "width" in command:
            radius = (_num(command, "width") - 1) / 2
        else:
            raise Unmappable("no_size", "no sizes, radii or radius")
        if command.get("shape") == "sphere":
            return [x - radius, y - radius, z - radius], [x + radius, y + radius, z + radius]
        height = max(1.0, _num(command, "height" if "height" in command else "h"))
        return [x - radius, y, z - radius], [x + radius, y + height - 1, z + radius]
    if origin == "corner":
        return [x, y, z], [x + size[0] - 1, y + size[1] - 1, z + size[2] - 1]
    half = [(s - 1) / 2 for s in size]
    return [x - half[0], y, z - half[2]], [x + half[0], y + size[1] - 1, z + half[2]]


def _line(command: dict) -> dict:
    if all(k in command for k in ("x1", "y1", "z1", "x2", "y2", "z2")):
        start = [_num(command, k) for k in ("x1", "y1", "z1")]
        end = [_num(command, k) for k in ("x2", "y2", "z2")]
    else:
        start = [_num(command, k) for k in "xyz"]
        if any(k in command for k in ("x2", "y2", "z2")):
            end = [_num(command, f"{a}2") if f"{a}2" in command else s for a, s in zip("xyz", start, strict=True)]
        else:
            for keys in (*SIZE_KEYS, ("rx", "ry", "rz")):
                if all(k in command for k in keys):
                    end = [s + _num(command, k) for s, k in zip(start, keys, strict=True)]
                    break
            else:
                size = command.get("size")
                if not (isinstance(size, list) and len(size) == 3):
                    raise Unmappable("line_without_end", "no end point or vector")
                end = [s + _num(dict(zip("xyz", size, strict=True)), k) for s, k in zip(start, "xyz", strict=True)]
    return {"from": [round(v) for v in start], "to": [round(v) for v in end], "radius": LINE_RADIUS}


def _half(v: float) -> float:
    """Rounds to the nearest 0.5, as our centres and radii allow."""
    return round(v * 2) / 2


def convert_command(command: dict, origin: str) -> dict:
    """One source command as an item.v1 command; raises Unmappable."""
    if not isinstance(command, dict):
        raise Unmappable("bad_command", "not an object")
    shape = command.get("shape") or command.get("type")
    block = _block({**command, "shape": shape})
    part = {"part": str(command["part"])[:MAX_PART_CHARS]} if command.get("part") else {}
    if shape == "line":
        return {**part, "line": _line(command), "block": block}
    if shape not in ("box", "air", "sphere", "cylinder", "cone", "wedge"):
        raise Unmappable("unsupported_shape", repr(shape))
    low, high = _extent(command, origin)
    low, high = [round(v) for v in low], [round(v) for v in high]
    box = [*low, *high]
    if shape in ("box", "air"):
        out = {"box": box}
    elif shape == "wedge":
        side = LOW_SIDES.get(str(command.get("dir") or command.get("direction") or "+x"), "+x")
        out = {"wedge": {"box": box, "low": side}}
    else:
        center = [(a + b) / 2 for a, b in zip(low, high, strict=True)]
        radii = [max(0.5, _half((b - a) / 2)) for a, b in zip(low, high, strict=True)]
        if shape == "sphere":
            out = {"sphere": {"center": center, "radius": radii[0] if len(set(radii)) == 1 else radii}}
        else:
            axis = command.get("axis") if command.get("axis") in ("x", "y", "z") else "y"
            k = "xyz".index(axis)
            others = [j for j in range(3) if j != k]
            out = {shape: {"axis": axis, "center": [center[j] for j in others],
                           "radius": max(radii[j] for j in others), "from": low[k], "to": high[k]}}  # fmt: skip
    command_out = {**part, **out, "block": block}
    if command.get("hollow") is True and shape in HOLLOW_SHAPES:
        command_out["hollow"] = True
    return command_out


def convert_item(source: dict, origin: str) -> dict:
    """A source item as an item.v1 item; raises Unmappable. Commands without a shape (model notes) are skipped."""
    grid = source.get("grid")
    if grid not in GRIDS:
        raise Unmappable("bad_grid", repr(grid))
    commands = [c for c in source.get("commands") or [] if isinstance(c, dict) and (c.get("shape") or c.get("type"))]
    if not commands or len(commands) > MAX_COMMANDS:
        raise Unmappable("command_count", str(len(commands)))
    item = {"version": "item.v1", "grid": grid, "commands": [convert_command(c, origin) for c in commands]}
    if source.get("name"):
        item = {"version": "item.v1", "grid": grid, "name": str(source["name"])[:MAX_NAME_CHARS], **item}
    return item


def claimed_maker(source: dict) -> str:
    """The model a source item names for itself (inside the JSON, unverified), or 'unknown'."""
    notes = [source, *(c for c in source.get("commands") or [] if isinstance(c, dict))]
    for note in notes:
        for key in ("model_name", "model"):
            if isinstance(note.get(key), str):
                return note[key]
    info = source.get("model_info") or source.get("metadata")
    if isinstance(info, dict):
        for key in ("model_name", "model", "generator"):
            if isinstance(info.get(key), str):
                return info[key]
    return "unknown"


def clean_prompt(text: str) -> str | None:
    """The prompt as a short item description, or None when it is off-topic or too long."""
    text = " ".join(text.split())
    if not text or len(text) > MAX_PROMPT_CHARS or _OFF_TOPIC.search(text):
        return None
    text = _PREFIX.sub("", text).rstrip(".")
    return text if text[1:2].isupper() else text[:1].lower() + text[1:]  # keep "UFO ...", lower "A red ..."


_HELD_OUT = re.compile(r"\b(" + "|".join(re.escape(n) for n in sorted(HELD_OUT_SIBLINGS, key=len, reverse=True))
                       + r")(e?s)?\b", re.IGNORECASE)  # fmt: skip
_AIRBORNE = re.compile(r"\b(" + "|".join(re.escape(n) for n in AIRBORNE) + r")s?\b", re.IGNORECASE)


def names_held_out(text: str) -> bool:
    return bool(_HELD_OUT.search(text))


def _passes(item: dict, airborne: bool) -> bool:
    issues, _ = check_item_voxels(item, airborne, item["grid"])
    return not has_errors(issues)


def convert_rows(rows: list[dict], source_name: str) -> tuple[list[dict], list[dict], dict]:
    """(items, prompts, report) for the CSV rows."""
    report = Counter()
    reasons = Counter()
    items, prompts, seen = [], [], set()
    for number, row in enumerate(rows, 2):  # line 1 is the header
        text = clean_prompt(row.get("enhanced_prompt", ""))
        if text is None:
            report["prompt_off_topic_or_long"] += 1
            continue
        if names_held_out(text):
            report["prompt_names_held_out_noun"] += 1
            continue
        airborne = bool(_AIRBORNE.search(text))
        try:
            source = json.loads(row.get("enhanced_completion", ""))
        except json.JSONDecodeError:
            source = None
        grid = source.get("grid") if isinstance(source, dict) and source.get("grid") in GRIDS else DEFAULT_GRID
        key = text.lower()
        prompt = {"id": f"csv-{number}", "text": text, "grid": grid, "airborne": airborne, "source": source_name}
        if key not in seen:
            seen.add(key)
            prompts.append(prompt)
        else:
            report["prompt_repeat"] += 1
        if not isinstance(source, dict):
            reasons["bad_json"] += 1
            continue
        kept, last_error = None, ""
        for origin in ORIGINS:
            try:
                item = convert_item(source, origin)
            except Unmappable as err:
                last_error = err.code
                break
            if _passes(item, airborne):
                kept = (item, origin)
                break
            last_error = "fails_checker"
        if kept is None:
            reasons[last_error or "unmappable"] += 1
            continue
        report[f"items_kept_{kept[1]}"] += 1
        items.append({"id": prompt["id"], "prompt": prompt, "item": kept[0], "origin_read_as": kept[1],
                      "teacher": {"provider": source_name, "model": claimed_maker(source), "claimed": True},
                      "source": {"file": source_name, "line": number}})  # fmt: skip
    summary = {"rows": len(rows), "prompts_kept": len(prompts), "items_kept": len(items), **report,
               "items_dropped": dict(reasons.most_common())}  # fmt: skip
    return items, prompts, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert an outside text-to-voxel CSV to item.v1.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    items, prompts, report = convert_rows(rows, args.csv.name)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))
    (args.out / "prompts.jsonl").write_text("".join(json.dumps(p) + "\n" for p in prompts))
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
