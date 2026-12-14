"""World checks: numbers measured on a solved world, the grader's second layer after the format gates.

Each check returns a score in [0, 1] plus the measurement behind it. Formulas follow the design research
(`worlds/gen/design_guide.json`); the default view is the viewer's camera at the +x, +z corner.
"""

import math
from dataclasses import dataclass

from worlds.format.schema import get_catalog, is_water_body
from worlds.solver.solve import Placed, World, item_size

TREES = ("pine", "fir", "oak", "birch", "palm", "dead_tree")
CAMERA_SLOPE = {"outdoor": 0.39, "room": 0.55}
STAGE_FIT = (0.07, 0.20)
TREE_LINK = 6.0
PAIR_GAPS = {
    ("sofa", "coffee_table"): (0.3, 0.5),
    ("chair", "desk"): (0.0, 0.15),
    ("chair", "table"): (0.0, 0.15),
    ("tent", "campfire"): (3.5, 8.0),
    ("bench", "campfire"): (0.8, 2.0),
    ("canoe", "dock"): (0.0, 1.0),
    ("rowboat", "dock"): (0.0, 1.0),
}


@dataclass(frozen=True)
class Check:
    """One check's score in [0, 1] and what was measured."""

    name: str
    score: float
    detail: str


def _depth(p: list[float]) -> float:
    return (p[0] + p[2]) / math.sqrt(2)


def _side(p: list[float]) -> float:
    return (p[0] - p[2]) / math.sqrt(2)


def _solid(world: World) -> list[Placed]:
    catalog = get_catalog()
    return [o for o in world.objects if o.size[1] > 0.05 and not (o.use and is_water_body(catalog[o.use]))]


def find_focus(world: World, prompt_things: list[dict]) -> Placed | None:
    """The focus: the largest object that the prompt names, else the largest object."""
    named = ({t.get("use") for t in prompt_things} | {t.get("name") for t in prompt_things}) - {None}
    solid = _solid(world)
    candidates = [o for o in solid if o.use in named or o.name in named] or solid
    return max(candidates, key=lambda o: o.size[0] * o.size[2] * max(o.size[1], 0.1), default=None)


def check_nouns(plan: dict, prompt_things: list[dict]) -> Check:
    """Share of the prompt's things present, counted from `use` and `name` only; a short count earns partial credit."""
    if not prompt_things:
        return Check("nouns", 1.0, "no named things")
    counts: dict[str, int] = {}
    for obj in plan.get("objects", []):
        key = obj.get("use") or (obj.get("name") or "").strip().lower()
        counts[key] = counts.get(key, 0) + 1
    for entry in plan.get("scatter", []):
        counts[entry.get("item")] = counts.get(entry.get("item"), 0) + int(entry.get("count", 0))
    total, missing = 0.0, []
    for thing in prompt_things:
        key = thing.get("use") or thing.get("name")
        have, want = counts.get(key, 0), thing.get("count") or 1
        total += min(1.0, have / want)
        if have == 0:
            missing.append(thing.get("noun", key))
    return Check("nouns", total / len(prompt_things), f"missing: {', '.join(missing) or 'none'}")


def check_overlaps(world: World) -> Check:
    """Solid objects should not sit inside each other (things placed `on` another are exempt)."""
    solid = [o for o in _solid(world) if o.size[1] > 0.3]
    bad = []
    for i, a in enumerate(solid):
        for b in solid[i + 1 :]:
            depth = a.radius * 0.8 + b.radius * 0.8 - math.hypot(a.pos[0] - b.pos[0], a.pos[2] - b.pos[2])
            stacked = abs(a.pos[1] - b.pos[1]) > min(a.size[1], b.size[1]) * 0.9
            if depth > 0.1 and not stacked:
                bad.append(f"{a.id}/{b.id}")
    return Check("overlaps", max(0.0, 1 - 0.25 * len(bad)), f"{len(bad)} overlapping: {', '.join(bad[:4]) or 'none'}")


def check_stage_fit(world: World, focus: Placed | None) -> Check:
    """The focus should fill 7-20% of the terrain's width (outdoors) so it reads from the default view."""
    if focus is None or world.terrain.preset == "room":
        return Check("stage_fit", 1.0, "room or no focus")
    share = max(focus.size[0], focus.size[2]) / world.terrain.size
    low, high = STAGE_FIT
    score = 1.0 if low <= share <= high else max(0.0, 1 - abs(share - (low if share < low else high)) / low)
    return Check(
        "stage_fit", score, f"focus {focus.id} is {share:.0%} of the terrain width (want {low:.0%}-{high:.0%})"
    )


def check_focus_visible(world: World, focus: Placed | None) -> Check:
    """Nothing in front of the focus (toward the camera) should hide more than half of its height."""
    if focus is None:
        return Check("focus_visible", 1.0, "no focus")
    k = CAMERA_SLOPE["room" if world.terrain.preset == "room" else "outdoor"]
    blockers = [(o.id, o.pos, o.size[1], o.size[0]) for o in _solid(world) if o.id != focus.id]
    for entry in world.scatter:
        w, h = item_size(entry["item"], 1)[:2]
        blockers += [(entry["item"], c[:3], h * c[4], w * c[4]) for c in entry["copies"]]
    hiding = [
        name
        for name, pos, h, w in blockers
        if _depth(pos) > _depth(focus.pos)
        and abs(_side(pos) - _side(focus.pos)) < (w + focus.size[0]) / 2
        and h - k * (_depth(pos) - _depth(focus.pos)) > 0.5 * focus.size[1]
    ]
    return Check("focus_visible", 1.0 if not hiding else max(0.0, 1 - 0.2 * len(hiding)),
                 f"{len(hiding)} things hide {focus.id}: {', '.join(sorted(set(hiding))[:4]) or 'none'}")  # fmt: skip


def check_pair_gaps(world: World) -> Check:
    """Things used together sit at real distances (edge to edge), e.g. a coffee table 0.3-0.5 m from a sofa."""
    by_use: dict[str, list[Placed]] = {}
    for o in world.objects:
        if o.use:
            by_use.setdefault(o.use, []).append(o)
    results = []
    for (a_use, b_use), (low, high) in PAIR_GAPS.items():
        for a in by_use.get(a_use, []):
            if not by_use.get(b_use):
                continue
            b = min(by_use[b_use], key=lambda o: math.hypot(o.pos[0] - a.pos[0], o.pos[2] - a.pos[2]))
            angle = math.atan2(b.pos[0] - a.pos[0], b.pos[2] - a.pos[2])
            gap = math.hypot(b.pos[0] - a.pos[0], b.pos[2] - a.pos[2]) - a.reach(angle) - b.reach(angle + math.pi)
            results.append((f"{a.id}-{b.id} {gap:.2f} m (want {low}-{high})", low - 0.05 <= gap <= high + 0.05))
    if not results:
        return Check("pair_gaps", 1.0, "no known pairs")
    return Check("pair_gaps", sum(ok for _, ok in results) / len(results), "; ".join(text for text, _ in results[:4]))


def check_tree_clumps(world: World) -> Check:
    """Trees form clumps and openings (linked within 6 m): at most 45% stand alone and at least one clump of 5+."""
    trees = [c for entry in world.scatter if entry["item"] in TREES for c in entry["copies"]]
    if len(trees) < 6:
        return Check("tree_clumps", 1.0, f"{len(trees)} trees, too few to judge")
    parent = list(range(len(trees)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(trees)):
        for j in range(i):
            if math.hypot(trees[i][0] - trees[j][0], trees[i][2] - trees[j][2]) <= TREE_LINK:
                parent[root(i)] = root(j)
    sizes: dict[int, int] = {}
    for i in range(len(trees)):
        sizes[root(i)] = sizes.get(root(i), 0) + 1
    alone = sum(1 for n in sizes.values() if n == 1) / len(trees)
    big = max(sizes.values())
    score = (1.0 if alone <= 0.45 else max(0.0, 1 - (alone - 0.45) * 2)) * (1.0 if big >= 5 else 0.5)
    return Check("tree_clumps", score, f"{len(trees)} trees, {alone:.0%} alone, largest clump {big}")


def run_world_checks(plan: dict, world: World, prompt_things: list[dict]) -> list[Check]:
    """All world checks for one solved plan."""
    focus = find_focus(world, prompt_things)
    return [
        check_nouns(plan, prompt_things),
        check_overlaps(world),
        check_stage_fit(world, focus),
        check_focus_visible(world, focus),
        check_pair_gaps(world),
        check_tree_clumps(world),
    ]
