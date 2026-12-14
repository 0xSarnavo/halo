"""Turning item.v1 shape commands into voxels, and splitting voxels into connected bodies.

`voxelize` never raises: a malformed command writes nothing, and only a window just around the grid is
visited, so any input stays cheap. Cells outside the grid are never stored but are counted per command,
which is how the checker rejects a shape that pokes out of the grid.
"""

import math
from collections import Counter
from dataclasses import dataclass, field
from functools import partial

from worlds.format.schema import is_int, is_number

AIR = "air"

MAX_GRID = 64
GRID_MARGIN = 2

AXIS_INDEX = {"x": 0, "y": 1, "z": 2}
# low side -> (axis index of the slope, whether the low end is the high coordinate)
WEDGE_SLOPES = {"+x": (0, True), "-x": (0, False), "+z": (2, True), "-z": (2, False)}
NEIGHBOURS_6 = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_EPS = 1e-9
_NEIGHBOURS_26 = tuple(
    (dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)
)

Cell = tuple[int, int, int]


@dataclass
class CommandStats:
    """What one command did: cells it changed, cells it still owns at the end, cells outside the grid."""

    written: int = 0
    surviving: int = 0
    clipped: int = 0


@dataclass
class Voxels:
    """The voxelized item: block name per filled cell, the command each filled cell came from, per-command stats."""

    grid: int
    cells: dict[Cell, str] = field(default_factory=dict)
    owners: dict[Cell, int] = field(default_factory=dict)
    stats: list[CommandStats] = field(default_factory=list)


def _is_whole(value: object) -> bool:
    """A whole number small enough for float arithmetic."""
    return is_int(value) and is_number(value)


def _numbers(value: object, length: int, whole: bool = False) -> tuple | None:
    """`value` as a tuple of `length` numbers (ints when `whole`), or None."""
    test = _is_whole if whole else is_number
    if isinstance(value, list) and len(value) == length and all(test(v) for v in value):
        return tuple(value)
    return None


def _span(low: float, high: float, grid: int) -> range:
    """Integer coordinates in [low, high] that fall inside the visited window around the grid."""
    start = max(math.floor(low), -GRID_MARGIN)
    stop = min(math.ceil(high), grid - 1 + GRID_MARGIN)
    return range(start, stop + 1) if start <= stop else range(0)


def _disc(a: float, b: float, radius: float, grid: int) -> list[tuple[int, int]]:
    """Cells of a disc of `radius` around (a, b), 2r+1 wide; never empty, so a cone tip keeps its centre block."""
    reach = radius + 0.5
    cells = [
        (p, q)
        for p in _span(a - reach, a + reach, grid)
        for q in _span(b - reach, b + reach, grid)
        if (p - a) ** 2 + (q - b) ** 2 < reach * reach - _EPS
    ]
    if cells:
        return cells
    nearest = [(p, q) for p in {math.floor(a), math.ceil(a)} for q in {math.floor(b), math.ceil(b)}]
    best = min((p - a) ** 2 + (q - b) ** 2 for p, q in nearest)
    return [(p, q) for p, q in nearest if (p - a) ** 2 + (q - b) ** 2 <= best + _EPS]


def _box_cells(spec: object, grid: int) -> set[Cell] | None:
    corners = _numbers(spec, 6, whole=True)
    if corners is None:
        return None
    x0, y0, z0, x1, y1, z1 = corners
    return {
        (x, y, z)
        for x in _span(min(x0, x1), max(x0, x1), grid)
        for y in _span(min(y0, y1), max(y0, y1), grid)
        for z in _span(min(z0, z1), max(z0, z1), grid)
    }


def _sphere_cells(spec: object, grid: int) -> set[Cell] | None:
    if not isinstance(spec, dict):
        return None
    center = _numbers(spec.get("center"), 3)
    radius = spec.get("radius")
    radii = (radius,) * 3 if is_number(radius) else _numbers(radius, 3)
    if center is None or radii is None or min(radii) <= 0:
        return None
    reach = [r + 0.5 for r in radii]
    spans = [_span(c - t, c + t, grid) for c, t in zip(center, reach, strict=True)]
    return {
        (x, y, z)
        for x in spans[0]
        for y in spans[1]
        for z in spans[2]
        if ((x - center[0]) / reach[0]) ** 2 + ((y - center[1]) / reach[1]) ** 2 + ((z - center[2]) / reach[2]) ** 2
        < 1 - _EPS
    }


def _round_cells(spec: object, grid: int, taper: bool) -> set[Cell] | None:
    """A cylinder, or with `taper` a cone whose radius shrinks from `from` to a point at `to`."""
    if not isinstance(spec, dict) or not isinstance(spec.get("axis"), str) or spec["axis"] not in AXIS_INDEX:
        return None
    center = _numbers(spec.get("center"), 2)
    radius, start, end = spec.get("radius"), spec.get("from"), spec.get("to")
    if center is None or not (is_number(radius) and radius > 0 and _is_whole(start) and _is_whole(end)):
        return None
    axis = AXIS_INDEX[spec["axis"]]
    others = [i for i in range(3) if i != axis]
    length = abs(end - start)
    cells = set()
    for h in _span(min(start, end), max(start, end), grid):
        layer_radius = radius * (1 - abs(h - start) / length) if taper and length else radius
        for p, q in _disc(center[0], center[1], layer_radius, grid):
            cell = [0, 0, 0]
            cell[axis], cell[others[0]], cell[others[1]] = h, p, q
            cells.add((cell[0], cell[1], cell[2]))
    return cells


def _wedge_cells(spec: object, grid: int) -> set[Cell] | None:
    """A ramp filling the box: full height on the far side, one block high on the `low` side."""
    if not isinstance(spec, dict) or not isinstance(spec.get("low"), str) or spec["low"] not in WEDGE_SLOPES:
        return None
    box = _box_cells(spec.get("box"), grid)
    if box is None:
        return None
    corners = spec["box"]
    axis, low_is_high = WEDGE_SLOPES[spec["low"]]
    lo, hi = sorted((corners[axis], corners[axis + 3]))
    y0, y1 = sorted((corners[1], corners[4]))
    run, rise = hi - lo, y1 - y0
    low_end = hi if low_is_high else lo
    cells = set()
    for cell in box:
        share = abs(cell[axis] - low_end) / run if run else 1.0
        if cell[1] - y0 < 1 + math.floor(share * rise + 0.5):
            cells.add(cell)
    return cells


def _is_on_rod(point: Cell, start: tuple, end: tuple, reach: float) -> bool:
    """Within `reach` of the segment and inside the slab between its end blocks (half a block past each end).

    The slab cuts the capsule's caps, so a rod fills exactly from `start` to `end` along its direction.
    """
    direction = [e - s for s, e in zip(start, end, strict=True)]
    length2 = sum(d * d for d in direction)
    t = 0.0
    if length2:
        t = sum((p - s) * d for p, s, d in zip(point, start, direction, strict=True)) / length2
        overhang = 0.5 / math.sqrt(length2)
        if not -overhang + _EPS < t < 1 + overhang - _EPS:
            return False
        t = min(1.0, max(0.0, t))
    return math.dist(point, [s + t * d for s, d in zip(start, direction, strict=True)]) < reach - _EPS


def _line_cells(spec: object, grid: int) -> set[Cell] | None:
    """A rod of `radius` from `from` to `to` that never reaches past its ends: legs, branches, necks."""
    if not isinstance(spec, dict):
        return None
    start, end = _numbers(spec.get("from"), 3, whole=True), _numbers(spec.get("to"), 3, whole=True)
    radius = spec.get("radius")
    if start is None or end is None or not (is_number(radius) and radius > 0):
        return None
    reach = radius + 0.5
    spans = [_span(min(s, e) - reach, max(s, e) + reach, grid) for s, e in zip(start, end, strict=True)]
    return {
        (x, y, z) for x in spans[0] for y in spans[1] for z in spans[2] if _is_on_rod((x, y, z), start, end, reach)
    }


SHAPE_CELLS = {
    "box": _box_cells,
    "sphere": _sphere_cells,
    "cylinder": partial(_round_cells, taper=False),
    "cone": partial(_round_cells, taper=True),
    "wedge": _wedge_cells,
    "line": _line_cells,
}


def _shell(cells: set[Cell], directions) -> set[Cell]:
    """The cells with a neighbour (along `directions`) outside the shape: a 1-block skin."""
    return {(x, y, z) for x, y, z in cells if any((x + dx, y + dy, z + dz) not in cells for dx, dy, dz in directions)}


def _command_cells(command: object, grid: int) -> set[Cell]:
    """Cells one command covers inside the visited window; empty for a malformed command."""
    if not isinstance(command, dict):
        return set()
    shapes = [name for name in SHAPE_CELLS if name in command]
    if len(shapes) != 1:
        return set()
    shape = shapes[0]
    cells = SHAPE_CELLS[shape](command[shape], grid)
    if not cells:
        return set()
    if command.get("hollow") is True and shape in ("box", "sphere"):
        return _shell(cells, NEIGHBOURS_6)
    if command.get("hollow") is True and shape == "cylinder":
        axis = AXIS_INDEX[command[shape]["axis"]]
        return _shell(cells, [d for d in NEIGHBOURS_6 if d[axis] == 0])
    return cells


def voxelize(item: object) -> Voxels:
    """The item's filled cells after every command in order (later overwrite, `air` carves); never raises."""
    grid = item.get("grid") if isinstance(item, dict) else None
    if not (is_int(grid) and 1 <= grid <= MAX_GRID):
        return Voxels(grid=0)
    commands = item.get("commands")
    voxels = Voxels(grid=grid)
    for index, command in enumerate(commands if isinstance(commands, list) else []):
        stats = CommandStats()
        voxels.stats.append(stats)
        block = command.get("block") if isinstance(command, dict) else None
        if not isinstance(block, str):
            continue
        for cell in _command_cells(command, grid):
            if not all(0 <= c < grid for c in cell):
                stats.clipped += 1
            elif block == AIR:
                if voxels.cells.pop(cell, None) is not None:
                    voxels.owners[cell] = index
                    stats.written += 1
            elif voxels.cells.get(cell) != block:
                voxels.cells[cell] = block
                voxels.owners[cell] = index
                stats.written += 1
    for index in voxels.owners.values():
        voxels.stats[index].surviving += 1
    voxels.owners = {cell: index for cell, index in voxels.owners.items() if cell in voxels.cells}
    return voxels


def find_bodies(cells) -> list[set[Cell]]:
    """Connected bodies (26-neighbour); everything touching y = 0 is one body, listed first, then largest first."""
    remaining = set(cells)
    grounded: set[Cell] = set()
    loose: list[set[Cell]] = []
    while remaining:
        seed = remaining.pop()
        body, frontier = {seed}, [seed]
        while frontier:
            x, y, z = frontier.pop()
            for dx, dy, dz in _NEIGHBOURS_26:
                neighbour = (x + dx, y + dy, z + dz)
                if neighbour in remaining:
                    remaining.discard(neighbour)
                    body.add(neighbour)
                    frontier.append(neighbour)
        if any(cell[1] == 0 for cell in body):
            grounded |= body
        else:
            loose.append(body)
    loose.sort(key=len, reverse=True)
    return [grounded, *loose] if grounded else loose


def resolve_bounds(cells) -> tuple[list[int], list[int]]:
    """The lowest corner and the side lengths of the box around non-empty `cells`."""
    lows = [min(cell[a] for cell in cells) for a in range(3)]
    return lows, [max(cell[a] for cell in cells) - lows[a] + 1 for a in range(3)]


def find_owner(body: set[Cell], owners: dict[Cell, int]) -> int | None:
    """The command that wrote most of `body`, or None."""
    counts = Counter(owners[cell] for cell in body if cell in owners)
    return counts.most_common(1)[0][0] if counts else None
