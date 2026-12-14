"""The solver: turns a valid world.v1 plan into a placed world.

It builds the terrain height field, carves water bodies, resolves each `place` relation into a position
on the ground (targets first, nudging away from overlaps), snaps wall items to the walls and samples
scatter copies. Deterministic for a given plan: every random choice is seeded from the terrain seed.
"""

import math
import random
from dataclasses import dataclass, field

from worlds.format.schema import get_catalog, is_water_body

GRID = 97
SHORE_WIDTH = 6.0
LAKE_DEPTH = 1.5
WALL_GAP = 0.05
MAX_TRIES = 24
FLAT_HEIGHT = 0.05
SHORE_ANCHORED = ("dock",)
ON_LAND = 1.0
WALL_MOUNTED = {"window": 0.9, "picture_frame": 1.6, "wall_clock": 1.9}
DEPTH_RATIO = {
    "fireplace": 0.35, "window": 0.12, "door": 0.08, "picture_frame": 0.04, "wall_clock": 0.08, "bookshelf": 0.3,
    "wardrobe": 0.55, "kitchen_counter": 0.35, "sofa": 0.42, "bed": 1.0, "bench": 0.35, "canoe": 0.18,
    "rowboat": 0.35, "sailboat": 0.3, "car": 0.42, "bus": 0.22, "bicycle": 0.3, "dock": 0.25, "fence": 0.05,
    "stone_wall": 0.08, "bridge": 0.25, "road": 1.0, "tv": 0.12, "desk": 0.5, "table": 0.6, "sun_lounger": 0.35,
    "surfboard": 0.25, "log": 0.15, "beach_towel": 0.5, "picnic_table": 0.8, "cliff": 0.4, "market_stall": 0.6,
}  # fmt: skip


@dataclass
class Terrain:
    """The ground: a square height field of GRID x GRID samples over [-size/2, size/2]^2."""

    preset: str
    size: float
    heights: list[list[float]]
    water_level: float | None
    snow: float
    wall_height: float | None

    def height_at(self, x: float, z: float) -> float:
        """Ground height at (x, z), bilinear between samples, clamped to the edge."""
        step = self.size / (GRID - 1)
        fx = min(max((x + self.size / 2) / step, 0), GRID - 1.0001)
        fz = min(max((z + self.size / 2) / step, 0), GRID - 1.0001)
        i, j = int(fx), int(fz)
        tx, tz = fx - i, fz - j
        h = self.heights
        top = h[j][i] * (1 - tx) + h[j][i + 1] * tx
        bottom = h[j + 1][i] * (1 - tx) + h[j + 1][i + 1] * tx
        return top * (1 - tz) + bottom * tz

    def slope_at(self, x: float, z: float) -> float:
        d = self.size / (GRID - 1)
        return math.hypot(
            self.height_at(x + d, z) - self.height_at(x - d, z), self.height_at(x, z + d) - self.height_at(x, z - d)
        ) / (2 * d)


@dataclass
class Water:
    """A water body: a disc at `level` (a lake, pond or river object), or the terrain-wide sea when r is None."""

    x: float
    z: float
    r: float | None
    level: float
    kind: str


@dataclass
class Placed:
    """One placed object: centre of its base at `pos`, turned `rot` degrees about y, `size` = [w, h, d] in metres."""

    id: str
    pos: list[float]
    rot: float
    size: list[float]
    use: str | None = None
    name: str | None = None
    parts: list[dict] | None = None
    scale: float = 1.0
    color: str | None = None
    material: str | None = None

    @property
    def radius(self) -> float:
        return max(self.size[0], self.size[2]) / 2

    def reach(self, angle: float) -> float:
        """How far the footprint rectangle extends from its centre toward `angle` (radians, 0 = +z)."""
        local = angle - math.radians(self.rot)
        return abs(self.size[0] / 2 * math.sin(local)) + abs(self.size[2] / 2 * math.cos(local))


@dataclass
class World:
    """A solved world, ready for the compiler and the world checks."""

    terrain: Terrain
    sky: dict
    water: list[Water] = field(default_factory=list)
    objects: list[Placed] = field(default_factory=list)
    scatter: list[dict] = field(default_factory=list)


def _noise(seed: int):
    """A smooth pseudo-random field: a sum of a few seeded sine waves, roughly in [-1, 1]."""
    rng = random.Random(seed)
    waves = [
        (rng.uniform(0.5, 1.5) * k, rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi), 1 / k) for k in (1, 2, 4)
    ]
    total = sum(a for *_, a in waves)

    def field_at(u: float, v: float) -> float:
        return sum(a * math.sin(f * (u * math.cos(t) + v * math.sin(t)) * math.pi + p) for f, t, p, a in waves) / total

    return field_at


def _base_height(preset: str, height: float, u: float, v: float, noise) -> float:
    """Height before water is carved; u, v run from -1 to 1 across the terrain."""
    if preset in ("flat", "room"):
        return 0.0
    if preset == "hills":
        return height * 0.5 * (noise(u, v) + 1)
    if preset == "mountain_valley":
        ramp = min(1.0, max(0.0, math.hypot(u, v) - 0.3) / 0.7) ** 1.5
        back = (2 - u - v) / 4  # 1 at the far corner, 0 at the near one: peaks behind, an open view in front
        return height * (ramp * (0.2 + 0.8 * back) + 0.06 * noise(u * 3, v * 3))
    if preset == "dunes":
        return height * 0.5 * (math.sin(u * 7 + 2 * noise(u, v)) + 1) * 0.6 + height * 0.2 * noise(u, v)
    if preset == "beach":
        return max(-2.0, height * 0.25 * (v + 0.4)) + 0.3 * noise(u * 3, v * 3)
    raise ValueError(f"unknown terrain preset {preset!r}")


def _nominal(band: list[float]) -> float:
    """The size at scale 1: the geometric middle of the band, so a 10-120 m lake is about 35 m, not 65."""
    low, high = band
    return math.sqrt(low * high) if low > 0 else (low + high) / 2


def item_size(use: str, scale: float) -> list[float]:
    """An item's [w, h, d] in metres at `scale`."""
    item = get_catalog()[use]
    w = _nominal(item["w"]) * scale
    h = max(_nominal(item["h"]), 0.02) * scale
    return [w, h, w * DEPTH_RATIO.get(use, 1.0)]


def _parts_size(parts: list[dict], scale: float) -> list[float]:
    lows, highs = [math.inf] * 3, [-math.inf] * 3
    for part in parts:
        for a in range(3):
            lows[a] = min(lows[a], part["at"][a] - part["size"][a] / 2)
            highs[a] = max(highs[a], part["at"][a] + part["size"][a] / 2)
    return [(highs[a] - max(lows[a], 0 if a == 1 else lows[a])) * scale for a in range(3)]


def _solve_order(objects: list[dict]) -> list[dict]:
    """Objects with `at` first, then each `place` after its target (the plan has no cycles)."""
    by_id = {o["id"]: o for o in objects}
    done: set[str] = set()
    ordered: list[dict] = []

    def visit(obj: dict) -> None:
        if obj["id"] in done:
            return
        if "place" in obj:
            visit(by_id[obj["place"]["target"]])
        done.add(obj["id"])
        ordered.append(obj)

    for obj in sorted(objects, key=lambda o: "place" in o):
        visit(obj)
    return ordered


def _is_obstacle(p: Placed) -> bool:
    """Whether other objects should keep clear of `p`: not flat things like rugs, and not water."""
    return p.size[1] > FLAT_HEIGHT and not (p.use and is_water_body(get_catalog()[p.use]))


def _overlap(x: float, z: float, r: float, placed: list[Placed], skip: str | None) -> float:
    return sum(
        max(0.0, r + p.radius - math.hypot(x - p.pos[0], z - p.pos[2]))
        for p in placed
        if p.id != skip and _is_obstacle(p)
    )


def _direction(rot: float, rel: str) -> float | None:
    """The angle (radians, 0 = +z) at which `rel` puts an object relative to a target turned `rot` degrees."""
    base = math.radians(rot)
    offsets = {"in_front_of": 0.0, "behind": math.pi, "left_of": math.pi / 2, "right_of": -math.pi / 2}
    return base + offsets[rel] if rel in offsets else None


def solve(plan: dict) -> World:
    """Place everything in a plan that passed `check_plan` with no errors."""
    t = plan["terrain"]
    preset, size = t["preset"], float(t["size"])
    seed = int(t.get("seed", 0))
    rng = random.Random(seed)
    noise = _noise(seed)
    height = float(t.get("height", 20 if preset == "mountain_valley" else 6))
    heights = [
        [_base_height(preset, height, 2 * i / (GRID - 1) - 1, 2 * j / (GRID - 1) - 1, noise) for i in range(GRID)]
        for j in range(GRID)
    ]
    water_level = float(t["water"]["level"]) if "water" in t else None
    terrain = Terrain(preset, size, heights, water_level, float(t.get("snow", 0)), t.get("wall_height"))
    world = World(terrain, dict(plan["sky"]))
    if water_level is not None:
        world.water.append(Water(0.0, 0.0, None, water_level, "sea"))

    catalog = get_catalog()
    for obj in _solve_order(plan["objects"]):
        world.objects.append(_place(obj, world, catalog, rng))
    for entry in plan.get("scatter", []):
        world.scatter.append(_scatter(entry, world, catalog, rng))
    return world


def _carve(world: World, x: float, z: float, r: float) -> float:
    """Sinks the ground under a water disc and returns the water level, just below the lowest shore point."""
    terrain = world.terrain
    shore = [terrain.height_at(x + r * math.cos(a), z + r * math.sin(a)) for a in [k * math.pi / 8 for k in range(16)]]
    level = min(shore) - 0.2
    step = size_step = terrain.size / (GRID - 1)
    for j in range(GRID):
        for i in range(GRID):
            gx, gz = -terrain.size / 2 + i * size_step, -terrain.size / 2 + j * step
            d = math.hypot(gx - x, gz - z)
            if d < r:
                terrain.heights[j][i] = min(terrain.heights[j][i], level - LAKE_DEPTH * (1 - (d / r) ** 2))
            elif d < r + SHORE_WIDTH:
                blend = (d - r) / SHORE_WIDTH
                terrain.heights[j][i] = min(
                    terrain.heights[j][i], level + 0.15 + blend * (terrain.heights[j][i] - level)
                )
    return level


def _nearest_water(world: World, x: float, z: float, margin: float) -> tuple[float, float, float] | None:
    """The closest point inside water (keeping `margin` from the shore) and its level, or None if there is no water."""
    best = None
    for w in world.water:
        if w.r is None:
            if world.terrain.height_at(x, z) < w.level:
                return x, z, w.level
            continue
        d = math.hypot(x - w.x, z - w.z)
        inner = max(w.r - margin, 0.5)
        px, pz = (x, z) if d <= inner else (w.x + (x - w.x) * inner / d, w.z + (z - w.z) * inner / d)
        gap = max(0.0, d - inner)
        if best is None or gap < best[0]:
            best = (gap, px, pz, w.level)
    return best[1:] if best else None


def _place(obj: dict, world: World, catalog: dict, rng: random.Random) -> Placed:
    scale = float(obj.get("scale", 1))
    use = obj.get("use")
    item = catalog.get(use) if use else None
    obj_size = item_size(use, scale) if use else _parts_size(obj["parts"], scale)
    placed = Placed(
        obj["id"],
        [0.0, 0.0, 0.0],
        float(obj.get("rot", 0)),
        obj_size,
        use,
        obj.get("name"),
        obj.get("parts"),
        scale,
        obj.get("color"),
        obj.get("material"),
    )
    by_id = {p.id: p for p in world.objects}
    terrain = world.terrain
    half = terrain.size / 2
    r = placed.radius

    if "at" in obj:
        x, z = obj["at"]
        target = None
    else:
        rel, target = obj["place"]["rel"], by_id[obj["place"]["target"]]
        gap = obj["place"].get("dist")
        wants_water = bool(item and item["on"] == "water")
        x, z = _resolve_relation(
            rel,
            target,
            placed,
            gap,
            world.objects,
            rng,
            half,
            terrain.preset == "room",
            world if wants_water else None,
        )
        faces_water = rel in ("near", "next_to") and "rot" not in obj and is_water_body(catalog.get(target.use))
        if rel == "facing" or faces_water:
            placed.rot = math.degrees(math.atan2(target.pos[0] - x, target.pos[2] - z))

    if is_water_body(item):
        level = _carve(world, x, z, r)
        world.water.append(Water(x, z, r, level, use))
        placed.pos = [x, level, z]
        return placed
    if use in SHORE_ANCHORED:
        anchored = _anchor_at_shore(world, x, z, placed.size[0])
        if anchored:
            *placed.pos, placed.rot = anchored
            return placed
    if item and item["on"] == "water":
        spot = _nearest_water(world, x, z, r)
        if spot:
            x, z, level = spot
            placed.pos = [x, level, z]
            return placed
    if item and item["on"] == "wall" and terrain.preset == "room":
        x, z, placed.rot = _snap_to_wall(x, z, half, placed.size[2])
    reach_x, reach_z = placed.reach(math.pi / 2), placed.reach(0.0)
    x, z = max(-half + reach_x, min(half - reach_x, x)), max(-half + reach_z, min(half - reach_z, z))
    y = terrain.height_at(x, z)
    if target is not None and obj["place"]["rel"] in ("on", "inside"):
        y = target.pos[1] + (target.size[1] if obj["place"]["rel"] == "on" else 0)
    elif use in WALL_MOUNTED and terrain.preset == "room":
        wall = terrain.wall_height or 2.7
        y = min(WALL_MOUNTED[use] - (0 if use == "window" else placed.size[1] / 2), wall - placed.size[1] - 0.1)
    placed.pos = [x, y, z]
    return placed


def _anchor_at_shore(world: World, x: float, z: float, length: float) -> tuple[float, float, float, float] | None:
    """Puts a long water item (a dock) on the shore nearest (x, z), reaching out over the water.

    Returns x, y, z and the rotation that points its length (local +x) from the shore toward the water's centre.
    """
    pools = [w for w in world.water if w.r]
    if not pools:
        return None
    pool = min(pools, key=lambda w: abs(math.hypot(x - w.x, z - w.z) - w.r))
    angle = math.atan2(x - pool.x, z - pool.z)
    reach = pool.r - (length / 2 - ON_LAND)
    cx, cz = pool.x + reach * math.sin(angle), pool.z + reach * math.cos(angle)
    return cx, pool.level, cz, math.degrees(angle + math.pi) - 90


def _resolve_relation(
    rel, target: Placed, own: Placed, gap, placed, rng, half, indoor: bool, water_world: "World | None" = None
) -> tuple[float, float]:
    """A spot `rel` to `target`, avoiding overlaps; with `water_world`, spots on water win."""
    tx, tz = target.pos[0], target.pos[2]
    if rel in ("on", "inside"):
        return tx, tz
    if gap is None:
        gap = (0.1 if indoor else 0.3) if rel == "next_to" else rng.uniform(*((0.2, 0.7) if indoor else (1.0, 3.0)))
    fixed = _direction(target.rot, rel)
    r = own.radius
    best = None
    for k in range(MAX_TRIES):
        angle = fixed if fixed is not None else rng.uniform(0, 2 * math.pi)
        if fixed is not None and k:
            angle += rng.uniform(-0.6, 0.6) * min(k / 6, 1)
        distance = target.reach(angle) + own.reach(angle + math.pi) + gap
        x, z = tx + distance * math.sin(angle), tz + distance * math.cos(angle)
        cost = _overlap(x, z, r, placed, target.id) + 10 * max(0, abs(x) + r - half, abs(z) + r - half)
        if water_world is not None and not _is_wet(water_world, x, z, r):
            cost += 100
        if best is None or cost < best[0]:
            best = (cost, x, z)
        if cost == 0:
            break
    return best[1], best[2]


def _is_wet(world: "World", x: float, z: float, margin: float) -> bool:
    """Whether (x, z) lies on water with `margin` metres to spare from the shore of a water disc."""
    for w in world.water:
        if w.r is None and world.terrain.height_at(x, z) < w.level:
            return True
        if w.r and math.hypot(x - w.x, z - w.z) <= w.r - margin:
            return True
    return False


def _snap_to_wall(x: float, z: float, half: float, depth: float) -> tuple[float, float, float]:
    """Moves a wall item onto the nearest wall, facing into the room."""
    inset = half - depth / 2 - WALL_GAP
    if abs(x) > abs(z):
        return math.copysign(inset, x), z, -90.0 if x > 0 else 90.0
    return x, math.copysign(inset, z), 180.0 if z > 0 else 0.0


def _scatter(entry: dict, world: World, catalog: dict, rng: random.Random) -> dict:
    item = catalog[entry["item"]]
    terrain = world.terrain
    half = terrain.size / 2
    by_id = {p.id: p for p in world.objects}
    area = entry.get("area", "around")
    copies = []
    on_water = item["on"] == "water"
    for _ in range(entry["count"]):
        for _ in range(MAX_TRIES):
            if area == "around":
                centre = by_id[entry["around"]]
                inner = min(centre.radius, entry["radius"] * 0.9)
                a = rng.uniform(0, 2 * math.pi)
                d = math.sqrt(rng.uniform(inner**2, entry["radius"] ** 2))
                x, z = centre.pos[0] + d * math.sin(a), centre.pos[2] + d * math.cos(a)
            elif area == "edges":
                edge = rng.uniform(half * 0.7, half * 0.97)
                side = rng.choice((-1, 1))
                x, z = (
                    (side * edge, rng.uniform(-half, half))
                    if rng.random() < 0.5
                    else (rng.uniform(-half, half), side * edge)
                )
            elif area == "shore" and any(w.r for w in world.water):
                w = rng.choice([w for w in world.water if w.r])
                a, d = rng.uniform(0, 2 * math.pi), w.r + rng.uniform(0.3, SHORE_WIDTH)
                x, z = w.x + d * math.sin(a), w.z + d * math.cos(a)
            else:
                x, z = rng.uniform(-half, half), rng.uniform(-half, half)
            if abs(x) > half or abs(z) > half:
                continue
            ground = terrain.height_at(x, z)
            wet = any(ground < w.level for w in world.water)
            if wet != on_water:
                continue
            slope = terrain.slope_at(x, z)
            if (area == "slopes" and slope < 0.25) or (area == "flat" and slope > 0.15):
                continue
            if (
                area == "shore"
                and not any(w.r for w in world.water)
                and not (0 < ground - (terrain.water_level or 0) < 1.5)
            ):
                continue
            s = rng.uniform(0.75, 1.25)
            if any(
                math.hypot(x - p.pos[0], z - p.pos[2]) < p.radius + item["w"][0] * s / 2
                for p in world.objects
                if _is_obstacle(p)
            ):
                continue
            y = max(ground, *(w.level for w in world.water)) if on_water else ground
            copies.append([round(x, 2), round(y, 2), round(z, 2), round(rng.uniform(0, 360), 1), round(s, 2)])
            break
    return {"item": entry["item"], "copies": copies}
