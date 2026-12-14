"""The item.v1 format as compact prompt text, built from the format's own constants so it can't drift."""

import json
from pathlib import Path

from worlds.items import format as fmt
from worlds.items.voxels import AIR

EXAMPLES_DIR = Path(__file__).with_name("examples")
GUIDE_EXAMPLE = "table_lamp.json"
ITEM_REQUEST = "Prompt: {text}\nUse grid {grid}. Write the item as one JSON object."


def build_item_guide() -> str:
    """The coordinates, shapes, rules, palette, limits and one short example item, as plain text."""
    families: dict[str, list[str]] = {}
    for name, (_, family) in fmt.PALETTE.items():
        families.setdefault(family, []).append(name)
    palette = "; ".join(f"{family}: {', '.join(names)}" for family, names in families.items())
    example = json.loads((EXAMPLES_DIR / GUIDE_EXAMPLE).read_text())
    commands = ",\n".join(json.dumps(command) for command in example["commands"])
    head = {key: value for key, value in example.items() if key != "commands"}
    example_text = json.dumps(head)[:-1] + ', "commands": [\n' + commands + "\n]}"
    low, high = fmt.LINE_RADIUS
    lines = [
        f"Write one JSON item, version {fmt.VERSION!r}: one object built from shape commands on a voxel grid.",
        f"Top level: version, grid ({', '.join(map(str, fmt.GRIDS))}), optional name (up to {fmt.MAX_NAME_CHARS}"
        f" chars), commands (1-{fmt.MAX_COMMANDS}). Small things use 16, mid 24, big 32.",
        "Coordinates: whole numbers 0..grid-1, ranges include both ends. y is up and the item stands on y=0;"
        " its length runs along x with the front or head at +x; a facade or face points to +z.",
        f"Each command: optional part (a label up to {fmt.MAX_PART_CHARS} chars, written first), exactly one"
        f" shape, block (a palette name or {AIR!r}), optional hollow (true/false).",
        "Shapes:",
        "- box: [x0,y0,z0,x1,y1,z1], two opposite corners.",
        '- sphere: {"center": [x,y,z], "radius": r or [rx,ry,rz]}.',
        '- cylinder: {"axis": "x"|"y"|"z", "center": [a,b], "radius": r, "from": n, "to": n}; center holds'
        " the two non-axis coords in x,y,z order (axis y: [x,z]); from/to run along the axis.",
        "- cone: like cylinder; full radius at `from`, a point at `to`.",
        f'- wedge: {{"box": [x0,y0,z0,x1,y1,z1], "low": {"|".join(map(json.dumps, fmt.WEDGE_LOW_SIDES))}}};'
        " a ramp, full height on the far side and one block high on the low side (roofs, hoods, windscreens).",
        f'- line: {{"from": [x,y,z], "to": [x,y,z], "radius": {low:g}-{high:g}}}; a rod (legs, branches, necks)'
        " that fills exactly from `from` to `to`, never past its ends.",
        f"Radius r ({fmt.MIN_RADIUS:g} to grid/2) gives 2r+1 blocks across; a .5 centre with a .5 radius"
        " gives an even width. Centres and radii may end in .5; corners, from and to are whole numbers.",
        "Every block of a shape must land inside the grid: keep centre - radius >= 0 and centre + radius <= grid-1.",
        f"Commands run in order: later ones overwrite, {AIR!r} carves blocks away. hollow makes a 1-block shell:"
        f" closed for box and sphere, an open tube for cylinder; only {', '.join(fmt.HOLLOW_SHAPES)} take it.",
        "The item must be one connected piece (touching edges or corners count) that stands on y=0; only a"
        " flying thing may float, and then as one piece. Fill most of the grid. Use 2+ colours; every command"
        " should still show in the result.",
        f"Palette by family: {palette}. glass is opaque, glow shines, silver and gold are metallic.",
        "Example:",
        example_text,
    ]
    return "\n".join(lines)


def build_item_request(text: str, grid: int) -> str:
    """The user turn asking for one item: shared by the teacher, the training rows and the eval."""
    return ITEM_REQUEST.format(text=text, grid=grid)
