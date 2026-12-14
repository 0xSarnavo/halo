"""Structure scores for one item.v1 answer, and the grade that gates them on the checker.

Each score is in [0, 1], or None when the prompt gives it nothing to measure. Any checker error scores 0;
warnings shrink the composite. The visual score (an image model judging the render) is passed in.
"""

from dataclasses import asdict

from worlds.format.schema import has_errors, is_int
from worlds.items.format import PALETTE, check_item_voxels, parse_item
from worlds.items.voxels import NEIGHBOURS_6, Cell, Voxels, resolve_bounds

COLOUR_SHARE = 0.35
DETAIL_COMMANDS = 8
DETAIL_BLOCKS = 3
FILL_SHARE = 0.75
SYMMETRY_IOU = (0.5, 0.9)
ROUND_RATIOS = (1.5, 2.5)
WARNING_DECAY = 0.9
WARNING_FLOOR = 0.7
VISUAL_WEIGHT = 0.6
SCORE_NAMES = ("colour", "proportion", "symmetry", "detail", "fill")


def score_colour(cells: dict[Cell, str], families: set[str]) -> float | None:
    """Share of exposed faces whose block is in one of `families`, over COLOUR_SHARE, capped at 1."""
    if not families or not cells:
        return None
    exposed = matching = 0
    for (x, y, z), block in cells.items():
        faces = sum((x + dx, y + dy, z + dz) not in cells for dx, dy, dz in NEIGHBOURS_6)
        exposed += faces
        if PALETTE.get(block, ("", ""))[1] in families:
            matching += faces
    return min(1.0, matching / exposed / COLOUR_SHARE) if exposed else 0.0


def score_proportion(cells: dict[Cell, str], shape: object) -> float | None:
    """How well the box around the item fits `shape` (long along x, tall, flat or round): 1, 0.5 or 0."""
    if shape not in ("long", "tall", "flat", "round") or not cells:
        return None
    sx, sy, sz = resolve_bounds(cells)[1]
    if shape == "round":
        ratio = max(sx, sy, sz) / min(sx, sy, sz)
        return 1.0 if ratio <= ROUND_RATIOS[0] else 0.5 if ratio <= ROUND_RATIOS[1] else 0.0
    if shape == "long":
        return 1.0 if sx >= max(sy, sz) else 0.5 if sz > max(sx, sy) else 0.0
    if shape == "tall":
        taller = sum(side > sy for side in (sx, sz))
        return (1.0, 0.5, 0.0)[taller]
    shorter = sum(side < sy for side in (sx, sz))
    return (1.0, 0.5, 0.0)[shorter]


def score_symmetry(cells: dict[Cell, str]) -> float | None:
    """Best colour-aware mirror IoU over an x or z plane, mapped from SYMMETRY_IOU onto [0, 1].

    Each axis tries its bounding-box middle and the planes half a block either side, so one stray block that
    stretches the box does not move the mirror off the item's real middle.
    """
    if not cells:
        return None
    best = 0.0
    for axis in (0, 2):
        middle_sum = min(cell[axis] for cell in cells) + max(cell[axis] for cell in cells)
        for mirror_sum in (middle_sum - 1, middle_sum, middle_sum + 1):
            same = 0
            for cell, block in cells.items():
                image = list(cell)
                image[axis] = mirror_sum - cell[axis]
                same += cells.get((image[0], image[1], image[2])) == block
            best = max(best, same / (2 * len(cells) - same))
    low, high = SYMMETRY_IOU
    return min(1.0, max(0.0, (best - low) / (high - low)))


def score_detail(voxels: Voxels) -> float | None:
    """Commands that shape the final item over DETAIL_COMMANDS, times distinct blocks over DETAIL_BLOCKS."""
    if not voxels.cells:
        return None
    effective = sum(stats.surviving > 0 for stats in voxels.stats)
    blocks = len(set(voxels.cells.values()))
    return min(1.0, effective / DETAIL_COMMANDS) * min(1.0, blocks / DETAIL_BLOCKS)


def score_fill(cells: dict[Cell, str], grid: int) -> float | None:
    """The item's longest side as a share of the grid, over FILL_SHARE, capped at 1."""
    if not cells or grid <= 0:
        return None
    return min(1.0, max(resolve_bounds(cells)[1]) / grid / FILL_SHARE)


def _prompt_families(prompt: dict) -> set[str]:
    family = prompt.get("colour_family")
    if isinstance(family, str):
        return {family}
    if isinstance(family, list | tuple):
        return {f for f in family if isinstance(f, str)}
    return set()


def grade_item(text: object, prompt: object, visual: float | None = None) -> dict:
    """Gate, structure scores and composite for one answer; never raises. A prompt `grid` gates the item's grid.

    Returns gate (bool), issues (list of dicts), warnings, scores (name -> float or None), structure,
    visual, composite (None without `visual`) and composite_structure; a failed gate scores 0 throughout.
    """
    prompt = prompt if isinstance(prompt, dict) else {}
    airborne = prompt.get("airborne") if isinstance(prompt.get("airborne"), bool) else None
    grid = prompt.get("grid") if is_int(prompt.get("grid")) else None
    visual = float(visual) if isinstance(visual, int | float) and not isinstance(visual, bool) else None
    item, issues = (text, []) if isinstance(text, dict) else parse_item(text)
    voxels = None
    if item is not None:
        issues, voxels = check_item_voxels(item, airborne, grid)
    warnings = sum(issue.severity == "warning" for issue in issues)
    result = {
        "gate": False,
        "issues": [asdict(issue) for issue in issues],
        "warnings": warnings,
        "scores": dict.fromkeys(SCORE_NAMES, 0.0),
        "structure": 0.0,
        "visual": visual,
        "composite": None if visual is None else 0.0,
        "composite_structure": 0.0,
    }
    if voxels is None or has_errors(issues):
        return result
    cells = voxels.cells
    scores = {
        "colour": score_colour(cells, _prompt_families(prompt)),
        "proportion": score_proportion(cells, prompt.get("shape")),
        "symmetry": score_symmetry(cells) if prompt.get("symmetric", True) else None,
        "detail": score_detail(voxels),
        "fill": score_fill(cells, voxels.grid),
    }
    applicable = [score for score in scores.values() if score is not None]
    structure = sum(applicable) / len(applicable) if applicable else 0.0
    penalty = max(WARNING_FLOOR, WARNING_DECAY**warnings)
    result.update(
        gate=True,
        scores=scores,
        structure=structure,
        composite_structure=penalty * structure,
        composite=None if visual is None else penalty * (VISUAL_WEIGHT * visual + (1 - VISUAL_WEIGHT) * structure),
    )
    return result


def resolve_failure(grade: dict, output: str) -> str | None:
    """Why a row failed the gate, as one checker code: `empty` (no answer text), else the first error's code."""
    if grade.get("gate"):
        return None
    if not str(output or "").strip():
        return "empty"
    return next((i["code"] for i in grade.get("issues", []) if i.get("severity") == "error"), "unknown")
