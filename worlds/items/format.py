"""The item.v1 format: one item as shape commands on a voxel grid, and its constants.

A model writes one JSON object: version, grid (16, 24 or 32), optional name, and commands applied in order
(later ones overwrite; block "air" carves). Integers name blocks 0..grid-1, ranges include both ends, y is
up with the ground at y = 0, the item's length runs along x with its front at +x, and a facade faces +z.
"""

import math
from dataclasses import dataclass, field

from worlds.format.schema import Issue, describe_value, has_errors, is_int, is_number, parse_plan, suggest_closest
from worlds.items.voxels import AIR, Voxels, find_bodies, find_owner, resolve_bounds, voxelize

VERSION = "item.v1"
GRIDS = (16, 24, 32)
MAX_COMMANDS = 120
MAX_NAME_CHARS = 40
MAX_PART_CHARS = 24
AXES = ("x", "y", "z")
SHAPES = ("box", "sphere", "cylinder", "cone", "wedge", "line")
HOLLOW_SHAPES = ("box", "sphere", "cylinder")
WEDGE_LOW_SIDES = ("+x", "-x", "+z", "-z")
LINE_RADIUS = (0.5, 4.0)

# name -> (hex colour, family); families group colours for prompt words like "red" or "wooden".
PALETTE: dict[str, tuple[str, str]] = {
    "white": ("#f1efea", "white"),
    "cream": ("#efe3c8", "white"),
    "stone": ("#8f8d88", "gray"),
    "dark_gray": ("#3c3f46", "gray"),
    "black": ("#202124", "black"),
    "silver": ("#c9ced6", "metal"),
    "gold": ("#e0b040", "gold"),
    "red": ("#c8392f", "red"),
    "dark_red": ("#8e2a25", "red"),
    "orange": ("#e2672a", "orange"),
    "yellow": ("#f2c94c", "yellow"),
    "pink": ("#f2a7bd", "pink"),
    "tan": ("#d8b585", "wood"),
    "oak": ("#b8874f", "wood"),
    "brown": ("#8a5a36", "brown"),
    "dark_wood": ("#5a3b25", "brown"),
    "grass": ("#7cc24a", "green"),
    "green": ("#4f9a3a", "green"),
    "dark_green": ("#2f6b3a", "green"),
    "blue": ("#3a64b8", "blue"),
    "light_blue": ("#8ec5ea", "blue"),
    "purple": ("#7b4fb0", "purple"),
    "glass": ("#9fd3ea", "glass"),
    "glow": ("#ffd98a", "glow"),
}
METALLIC = ("silver", "gold")
EMISSIVE = ("glow",)
BLOCKS = tuple(PALETTE)

MIN_RADIUS = 0.5
FAMILIES = tuple(dict.fromkeys(family for _, family in PALETTE.values()))
MIN_BLOCKS = 24
MIN_BLOCK_SHARE = 0.003
MIN_SIDE_SHARE = 1 / 3
SMALL_SIDE_SHARE = 0.6
MAX_FLOATING_REPORTS = 4

ERROR_CODES = (
    "parse", "bad_type", "missing_field", "unknown_field", "bad_value", "bad_number", "bad_shape",
    "unknown_block", "too_many_commands", "out_of_grid", "wrong_grid", "empty_item", "too_small", "floating_part",
)  # fmt: skip
WARNING_CODES = ("not_grounded", "small_for_grid", "no_effect", "one_colour", "long_part_label")

_TOP_KEYS = ("version", "grid", "name", "commands")
_ITEM_MARKERS = ("version", "grid", "commands")
_COMMAND_KEYS = ("part", *SHAPES, "block", "hollow")
_SHAPE_KEYS = {
    "sphere": ("center", "radius"),
    "cylinder": ("axis", "center", "radius", "from", "to"),
    "cone": ("axis", "center", "radius", "from", "to"),
    "wedge": ("box", "low"),
    "line": ("from", "to", "radius"),
}
_BOX_FORM = "[x0, y0, z0, x1, y1, z1]"
_CENTER_NAMES = {"x": "[y, z]", "y": "[x, z]", "z": "[x, y]"}


@dataclass
class _Context:
    grid: int | None
    issues: list[Issue] = field(default_factory=list)

    def add(self, path: str, code: str, message: str, severity: str = "error") -> None:
        self.issues.append(Issue(path, code, message, severity))


def parse_item(text: object) -> tuple[dict | None, list[Issue]]:
    """Find the item in model output: the last JSON object with a `version` field, else the longest one.

    An object with none of version, grid or commands is a parse issue: it is a command left over from an item
    cut off before it closed, not the item.
    """
    item, issues = parse_plan(text)
    if item is not None and not any(key in item for key in _ITEM_MARKERS):
        return None, [Issue("$", "parse", "no complete item object; the output may stop before the item closes")]
    return item, issues


def check_item(item: object, airborne: bool | None = None, grid: int | None = None) -> list[Issue]:
    """Every way `item` breaks item.v1; no errors (see `has_errors`) means it passes the gates.

    `airborne` False warns on an item that does not touch the ground; None (unknown) never does. A `grid`
    (the one the prompt asked for) makes any other grid a `wrong_grid` error.
    """
    return check_item_voxels(item, airborne, grid)[0]


def check_item_voxels(
    item: object, airborne: bool | None = None, grid: int | None = None
) -> tuple[list[Issue], Voxels | None]:
    """`check_item`'s issues plus the voxels, which exist only when the static checks pass."""
    if not isinstance(item, dict):
        return [Issue("$", "bad_type", "the item must be a JSON object")], None
    asked, grid = grid, item.get("grid")
    ctx = _Context(grid if is_int(grid) and grid in GRIDS else None)
    _check_keys(item, _TOP_KEYS, ("version", "grid", "commands"), "$", ctx)
    if item.get("version") != VERSION:
        ctx.add("version", "bad_value", f"version must be {VERSION!r}")
    if "grid" in item and ctx.grid is None:
        ctx.add(
            "grid", "bad_value", f"{describe_value(grid)} is not a grid size; use one of {', '.join(map(str, GRIDS))}"
        )
    elif asked is not None and ctx.grid is not None and ctx.grid != asked:
        ctx.add(
            "grid", "wrong_grid", f"grid is {ctx.grid} but the prompt asks for grid {asked}; rebuild it on {asked}"
        )
    name = item.get("name")
    if "name" in item and not (isinstance(name, str) and name.strip() and len(name) <= MAX_NAME_CHARS):
        ctx.add("name", "bad_value", f"name must be a short text of 1-{MAX_NAME_CHARS} chars")
    commands = item.get("commands")
    if "commands" in item:
        _check_commands(commands, ctx)
    if has_errors(ctx.issues) or ctx.grid is None:
        return ctx.issues, None
    voxels = voxelize(item)
    _check_voxels(voxels, commands, airborne, ctx)
    return ctx.issues, voxels


def _check_keys(obj: dict, allowed: tuple[str, ...], required: tuple[str, ...], path: str, ctx: _Context) -> None:
    for key in obj:
        if not isinstance(key, str) or key not in allowed:
            ctx.add(
                _join(path, key),
                "unknown_field",
                f"unknown field {describe_value(key)}{suggest_closest(key, allowed)}",
            )
    for key in required:
        if key not in obj:
            ctx.add(_join(path, key), "missing_field", f"missing field {key!r}")


def _join(path: str, key: object) -> str:
    key = key if isinstance(key, str) and len(key) <= 40 else "?"
    return key if path == "$" else f"{path}.{key}"


def _check_commands(commands: object, ctx: _Context) -> None:
    if not isinstance(commands, list):
        ctx.add("commands", "bad_type", "commands must be a list")
        return
    if not commands:
        ctx.add("commands", "empty_item", "commands is empty; build the item from 1 or more shapes")
    if len(commands) > MAX_COMMANDS:
        ctx.add(
            "commands",
            "too_many_commands",
            f"{len(commands)} commands, the cap is {MAX_COMMANDS}; merge shapes or drop small details",
        )
    for i, command in enumerate(commands[:MAX_COMMANDS]):
        _check_command(command, f"commands[{i}]", ctx)


def _check_command(command: object, path: str, ctx: _Context) -> None:
    if not isinstance(command, dict):
        ctx.add(path, "bad_type", 'a command must be a JSON object like {"box": [...], "block": "oak"}')
        return
    _check_keys(command, _COMMAND_KEYS, ("block",), path, ctx)
    shapes = [shape for shape in SHAPES if shape in command]
    if len(shapes) != 1:
        found = f"it has {', '.join(shapes)}" if shapes else "it has none"
        ctx.add(path, "bad_shape", f"give exactly one shape key ({', '.join(SHAPES)}); {found}")
    if "block" in command:
        _check_block(command["block"], path, ctx)
    if "part" in command:
        part = command["part"]
        if not (isinstance(part, str) and part.strip()):
            ctx.add(f"{path}.part", "bad_value", f"part must be a short label of 1-{MAX_PART_CHARS} chars")
        elif len(part) > MAX_PART_CHARS:
            ctx.add(
                f"{path}.part",
                "long_part_label",
                f"part label is {len(part)} chars; keep it to {MAX_PART_CHARS}",
                "warning",
            )
    if "hollow" in command:
        if not isinstance(command["hollow"], bool):
            ctx.add(f"{path}.hollow", "bad_type", "hollow must be true or false")
        elif command["hollow"] and len(shapes) == 1 and shapes[0] not in HOLLOW_SHAPES:
            ctx.add(f"{path}.hollow", "bad_value", f"hollow works on {', '.join(HOLLOW_SHAPES)}, not {shapes[0]}")
    if len(shapes) == 1:
        _check_shape(shapes[0], command[shapes[0]], f"{path}.{shapes[0]}", ctx)


def _check_block(block: object, path: str, ctx: _Context) -> None:
    if not isinstance(block, str):
        ctx.add(f"{path}.block", "bad_type", "block must be a palette name or 'air'")
    elif block not in PALETTE and block != AIR:
        if block in FAMILIES:
            names = [name for name, (_, family) in PALETTE.items() if family == block]
            hint = f"; for {block} use {' or '.join(names)}"
        else:
            hint = suggest_closest(block, (*BLOCKS, AIR))
        ctx.add(f"{path}.block", "unknown_block", f"{describe_value(block)} is not in the palette{hint}")


def _check_shape(shape: str, spec: object, path: str, ctx: _Context) -> None:
    if shape == "box":
        _check_whole_numbers(spec, _BOX_FORM, path, ctx)
        return
    if not isinstance(spec, dict):
        ctx.add(path, "bad_type", f"{shape} must be an object with {', '.join(_SHAPE_KEYS[shape])}")
        return
    _check_keys(spec, _SHAPE_KEYS[shape], _SHAPE_KEYS[shape], path, ctx)
    if shape == "wedge":
        if "box" in spec:
            _check_whole_numbers(spec["box"], _BOX_FORM, f"{path}.box", ctx)
        if "low" in spec and spec["low"] not in WEDGE_LOW_SIDES:
            ctx.add(
                f"{path}.low",
                "bad_value",
                f"{describe_value(spec['low'])} is not a side; use one of {', '.join(WEDGE_LOW_SIDES)}",
            )
    elif shape == "line":
        for key in ("from", "to"):
            if key in spec:
                _check_whole_numbers(spec[key], "[x, y, z]", f"{path}.{key}", ctx)
        if "radius" in spec:
            _check_radius(spec["radius"], *LINE_RADIUS, f"{path}.radius", ctx)
    elif shape == "sphere":
        if "center" in spec:
            _check_center(spec["center"], 3, f"{path}.center", "[x, y, z]", ctx)
        if "radius" in spec:
            _check_sphere_radius(spec["radius"], f"{path}.radius", ctx)
    else:
        _check_round(shape, spec, path, ctx)


def _check_round(shape: str, spec: dict, path: str, ctx: _Context) -> None:
    axis = spec.get("axis")
    if "axis" in spec and axis not in AXES:
        ctx.add(f"{path}.axis", "bad_value", f"{describe_value(axis)} is not an axis; use one of {', '.join(AXES)}")
    if "center" in spec:
        _check_center(
            spec["center"],
            2,
            f"{path}.center",
            _CENTER_NAMES.get(axis, "the 2 non-axis coords") if isinstance(axis, str) else "the 2 non-axis coords",
            ctx,
        )
    if "radius" in spec:
        _check_radius(spec["radius"], MIN_RADIUS, _max_radius(ctx), f"{path}.radius", ctx)
    ends = [spec.get(key) for key in ("from", "to")]
    for key in ("from", "to"):
        if key in spec:
            _check_coordinate(spec[key], f"{path}.{key}", ctx)
    if shape == "cone" and is_int(ends[0]) and ends[0] == ends[1]:
        ctx.add(path, "bad_value", "a cone needs from != to: full radius at `from`, a point at `to`")


def _max_radius(ctx: _Context) -> float:
    return (ctx.grid or max(GRIDS)) / 2


def _check_coordinate(value: object, path: str, ctx: _Context) -> None:
    if not is_int(value):
        ctx.add(path, "bad_number", f"{describe_value(value)} is not a whole number")
    elif ctx.grid is not None and not 0 <= value < ctx.grid:
        ctx.add(path, "out_of_grid", f"{describe_value(value)} is outside 0..{ctx.grid - 1}")


def _check_whole_numbers(value: object, form: str, path: str, ctx: _Context) -> None:
    """A list of grid coordinates shaped like `form`, e.g. "[x, y, z]"."""
    length = form.count(",") + 1
    if not isinstance(value, list) or len(value) != length:
        ctx.add(path, "bad_type", f"must be {form}, {length} whole numbers")
        return
    for i, component in enumerate(value):
        _check_coordinate(component, f"{path}[{i}]", ctx)


def _check_center(value: object, length: int, path: str, names: str, ctx: _Context) -> None:
    if not isinstance(value, list) or len(value) != length:
        ctx.add(path, "bad_type", f"center must be {names}, {length} numbers")
        return
    for i, component in enumerate(value):
        if not is_number(component):
            ctx.add(f"{path}[{i}]", "bad_number", f"{describe_value(component)} is not a finite number")
        elif ctx.grid is not None and not 0 <= component <= ctx.grid - 1:
            ctx.add(f"{path}[{i}]", "out_of_grid", f"{describe_value(component)} is outside 0..{ctx.grid - 1}")


def _check_radius(value: object, low: float, high: float, path: str, ctx: _Context) -> None:
    if not is_number(value) or value <= 0:
        ctx.add(path, "bad_number", f"{describe_value(value)} is not a positive number")
    elif not low <= value <= high:
        ctx.add(path, "bad_value", f"radius {describe_value(value)} is outside {low:g}..{high:g}")


def _check_sphere_radius(value: object, path: str, ctx: _Context) -> None:
    if isinstance(value, list):
        if len(value) != 3:
            ctx.add(path, "bad_type", "radius must be a number or [rx, ry, rz]")
            return
        for i, component in enumerate(value):
            _check_radius(component, MIN_RADIUS, _max_radius(ctx), f"{path}[{i}]", ctx)
    else:
        _check_radius(value, MIN_RADIUS, _max_radius(ctx), path, ctx)


def _command_label(commands: list, index: int) -> str:
    part = commands[index].get("part")
    return f"commands[{index}]" + (f" ({part})" if isinstance(part, str) else "")


def _check_voxels(voxels: Voxels, commands: list, airborne: bool | None, ctx: _Context) -> None:
    grid = voxels.grid
    for i, stats in enumerate(voxels.stats):
        if stats.clipped:
            ctx.add(
                f"commands[{i}]",
                "out_of_grid",
                f"{stats.clipped} blocks of this shape fall outside 0..{grid - 1}; move it in or shrink the radius",
            )
    if has_errors(ctx.issues):
        return
    cells = voxels.cells
    if not cells:
        ctx.add("commands", "empty_item", "the commands leave no blocks; later air commands carve everything away")
        return
    lows, sides = resolve_bounds(cells)
    min_blocks = max(MIN_BLOCKS, round(MIN_BLOCK_SHARE * grid**3))
    if len(cells) < min_blocks or max(sides) < grid * MIN_SIDE_SHARE:
        ctx.add(
            "commands",
            "too_small",
            f"{len(cells)} blocks spanning {max(sides)}; the item needs {min_blocks}+ blocks and a side of "
            f"{math.ceil(grid * MIN_SIDE_SHARE)}+ on grid {grid}",
        )
    bodies = find_bodies(cells)
    for body in bodies[1 : 1 + MAX_FLOATING_REPORTS]:
        owner = find_owner(body, voxels.owners)
        low = resolve_bounds(body)[0]
        path = f"commands[{owner}]" if owner is not None else "commands"
        who = _command_label(commands, owner) if owner is not None else "a command"
        ctx.add(
            path,
            "floating_part",
            f"{who} leaves {len(body)} blocks near {low} touching nothing else; connect them to the main body",
        )
    if has_errors(ctx.issues):
        return
    if airborne is False and lows[1] > 0:
        ctx.add("commands", "not_grounded", f"the lowest block is at y={lows[1]}; stand the item on y=0", "warning")
    if grid > min(GRIDS) and max(sides) < SMALL_SIDE_SHARE * grid:
        ctx.add(
            "commands",
            "small_for_grid",
            f"the item spans {max(sides)} of {grid}; scale it up to use the grid",
            "warning",
        )
    for i, stats in enumerate(voxels.stats):
        if not stats.surviving:
            ctx.add(
                f"commands[{i}]",
                "no_effect",
                "changes nothing in the final item: same blocks again, carves empty space, or later overwritten",
                "warning",
            )
    if len(set(cells.values())) == 1:
        ctx.add("commands", "one_colour", "every block is the same; add a second colour for details", "warning")
