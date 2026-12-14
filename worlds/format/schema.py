"""The world.v1 plan format and its checker.

A plan is the JSON a model writes for one prompt. `parse_plan` finds it in the model's text and
`check_plan` lists every way it breaks the format; any error is a grader gate (score 0), a warning
only lowers the score. Pure stdlib and never raises, so the offline eval runs on the public Halo
image as is. Units are metres, y is up, the ground is y = 0, a part's `at` is its centre.
"""

import difflib
import json
import math
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

VERSION = "world.v1"
CATALOG_PATH = Path(__file__).with_name("catalog.json")

TERRAIN_PRESETS = ("flat", "hills", "mountain_valley", "dunes", "beach", "room")
SKY_PRESETS = ("dawn", "day", "sunset", "night", "overcast", "indoor")
SCATTER_AREAS = ("everywhere", "edges", "shore", "slopes", "flat")
RELATIONS = ("near", "next_to", "on", "in_front_of", "behind", "left_of", "right_of", "facing", "inside")
SHAPES = ("box", "cylinder", "sphere", "cone", "prism")
MATERIALS = ("wood", "stone", "metal", "glass", "grass", "sand", "water", "snow", "brick", "plastic", "fabric")
COLOR_NAMES = (
    "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown",
    "black", "white", "grey", "beige", "teal", "navy", "gold", "silver",
)  # fmt: skip

MAX_OBJECTS = 40
MAX_SCATTER = 12
MAX_SCATTER_TOTAL = 2000
MIN_PARTS = 2
MAX_PARTS = 30
MAX_PARTS_TOTAL = 200
MAX_PARTS_EXTENT = 40.0
OUTDOOR_SIZE = (30.0, 200.0)
ROOM_SIZE = (3.0, 20.0)
SCALE_RANGE = (0.25, 4.0)
WALL_SNAP = 0.5
MAX_TEXT_CHARS = 60_000
MAX_PARSE_ATTEMPTS = 64
MAX_NAME_CHARS = 40
MAX_INT = 10**15

ERROR_CODES = (
    "parse", "bad_type", "missing_field", "unknown_field", "bad_value", "bad_number", "out_of_range",
    "over_cap", "too_few", "unknown_item", "unknown_shape", "duplicate_id", "bad_target", "cycle",
    "wrong_setting", "no_water", "bad_relation", "too_dense", "hidden_part", "bad_size",
)  # fmt: skip
WARNING_CODES = ("off_wall", "off_surface")

_INDOOR_ONLY = ("floor", "wall")
_OUTDOOR_ONLY = ("ground", "water")
_CONTAINING_RELATIONS = ("on", "inside")
_ID = re.compile(r"[a-z][a-z0-9_]{0,31}")
_HEX = re.compile(r"#[0-9a-fA-F]{6}")
_TOP_KEYS = ("version", "terrain", "sky", "scatter", "objects")
_TERRAIN_KEYS = ("preset", "size", "height", "seed", "water", "snow", "wall_height")
_SKY_KEYS = ("preset", "fog")
_SCATTER_KEYS = ("item", "area", "around", "radius", "count")
_OBJECT_KEYS = ("id", "use", "name", "parts", "at", "place", "rot", "scale", "color", "material")
_PLACE_KEYS = ("rel", "target", "dist")
_PART_KEYS = ("shape", "size", "at", "rot", "color", "material")


@dataclass(frozen=True)
class Issue:
    """One problem in a plan: a JSON path such as `objects[2].place.target`, a stable code, a short message."""

    path: str
    code: str
    message: str
    severity: str = "error"


@dataclass
class _Context:
    """What the per-field checks need to know about the whole plan."""

    size: float
    is_room: bool
    has_water: bool
    objects: dict[str, dict] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)

    def add(self, path: str, code: str, message: str, severity: str = "error") -> None:
        self.issues.append(Issue(path, code, message, severity))


@cache
def get_catalog() -> dict[str, dict]:
    """The library items by id, read once from catalog.json."""
    data = json.loads(CATALOG_PATH.read_text())
    return {item["id"]: item for item in data["items"]}


def has_errors(issues: list[Issue]) -> bool:
    """Whether any issue gates the plan (warnings do not)."""
    return any(issue.severity == "error" for issue in issues)


def format_issues(issues: list[Issue], limit: int = 12) -> str:
    """The issues as short lines, errors first, for a model to repair its plan from."""
    ordered = sorted(issues, key=lambda issue: issue.severity != "error")
    lines = [f"{issue.severity}: {issue.path}: {issue.message}" for issue in ordered[:limit]]
    if len(ordered) > limit:
        lines.append(f"... and {len(ordered) - limit} more")
    return "\n".join(lines)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    obj: dict = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {describe_value(key)}")
        obj[key] = value
    return obj


_DECODER = json.JSONDecoder(object_pairs_hook=_reject_duplicate_keys)


def parse_plan(text: object) -> tuple[dict | None, list[Issue]]:
    """Find the plan in model output: the last JSON object with a `version` field, else the longest one."""
    if not isinstance(text, str):
        return None, [Issue("$", "parse", "model output is not text")]
    if len(text) > MAX_TEXT_CHARS:
        return None, [Issue("$", "parse", f"output is {len(text)} chars, the limit is {MAX_TEXT_CHARS}")]
    versioned, longest, longest_span, error = None, None, 0, None
    pos = 0
    for _ in range(MAX_PARSE_ATTEMPTS):
        start = text.find("{", pos)
        if start < 0:
            break
        try:
            value, end = _DECODER.raw_decode(text, start)
        except json.JSONDecodeError as err:
            error, pos = f"invalid JSON: {err.msg} at char {err.pos}", start + 1
            continue
        except (ValueError, RecursionError) as err:
            error, pos = f"invalid JSON: {describe_value(str(err))}", start + 1
            continue
        if isinstance(value, dict):
            if "version" in value:
                versioned = value
            elif end - start > longest_span:
                longest, longest_span = value, end - start
        pos = end
    plan = versioned if versioned is not None else longest
    if plan is not None:
        return plan, []
    return None, [Issue("$", "parse", error or "no JSON object found")]


def check_plan(plan: object) -> list[Issue]:
    """Every way `plan` breaks world.v1; no errors (see `has_errors`) means it passes the gates."""
    if not isinstance(plan, dict):
        return [Issue("$", "bad_type", "the plan must be a JSON object")]
    terrain = plan.get("terrain")
    raw_objects = plan.get("objects")
    objects = raw_objects[:MAX_OBJECTS] if isinstance(raw_objects, list) else []
    ctx = _Context(
        size=OUTDOOR_SIZE[1],
        is_room=isinstance(terrain, dict) and terrain.get("preset") == "room",
        has_water=_has_water(terrain, objects),
    )
    _check_keys(plan, _TOP_KEYS, ("version", "terrain", "sky", "objects"), "$", ctx)
    if plan.get("version") != VERSION:
        ctx.add("version", "bad_value", f"version must be {VERSION!r}")
    _check_terrain(terrain, ctx)
    _check_sky(plan.get("sky"), ctx)
    _check_objects(raw_objects, objects, ctx)
    _check_scatter(plan.get("scatter", []), ctx)
    _check_place_cycles(objects, ctx)
    return ctx.issues


def describe_value(value: object) -> str:
    """A short, safe rendering of any JSON value for a message."""
    if isinstance(value, str):
        return repr(value if len(value) <= 40 else value[:37] + "...")
    if isinstance(value, bool) or value is None:
        return json.dumps(value)
    if isinstance(value, int):
        return str(value) if abs(value) < 10**12 else "a huge number"
    if isinstance(value, float):
        return f"{value:g}"
    return {list: "a list", dict: "an object"}.get(type(value), "a value")


def suggest_closest(value: object, choices) -> str:
    """A `did you mean` hint, or the empty string."""
    if not isinstance(value, str):
        return ""
    match = difflib.get_close_matches(value[:40], list(choices), n=1, cutoff=0.6)
    return f"; did you mean {match[0]!r}?" if match else ""


def is_number(value: object) -> bool:
    """A JSON number every check can do float arithmetic on: no bools, NaN, infinities or giant integers."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return abs(value) <= MAX_INT
    return isinstance(value, float) and math.isfinite(value)


def is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_water_body(item: dict | None) -> bool:
    """Whether a library item is a flat body of water (lake, pond, river) that boats and shores need."""
    return item is not None and item["cat"] == "water" and item["on"] == "ground" and item["h"][1] <= 1


def _has_water(terrain: object, objects: list) -> bool:
    if isinstance(terrain, dict) and isinstance(terrain.get("water"), dict):
        return True
    catalog = get_catalog()
    return any(
        isinstance(obj, dict) and isinstance(obj.get("use"), str) and is_water_body(catalog.get(obj["use"]))
        for obj in objects
    )


def _check_keys(obj: dict, allowed: tuple[str, ...], required: tuple[str, ...], path: str, ctx: _Context) -> None:
    for key in obj:
        if not isinstance(key, str) or key not in allowed:
            ctx.add(
                f"{path}.{key}", "unknown_field", f"unknown field {describe_value(key)}{suggest_closest(key, allowed)}"
            )
    for key in required:
        if key not in obj:
            ctx.add(f"{path}.{key}", "missing_field", f"missing field {key!r}")


def _check_number(value: object, low: float, high: float, path: str, ctx: _Context) -> bool:
    if not is_number(value):
        ctx.add(path, "bad_number", f"{describe_value(value)} is not a finite number")
        return False
    if not low <= value <= high:
        ctx.add(path, "out_of_range", f"{describe_value(value)} is outside [{low:g}, {high:g}]")
        return False
    return True


def _check_choice(value: object, choices: tuple[str, ...], path: str, ctx: _Context) -> bool:
    if isinstance(value, str) and value in choices:
        return True
    hint = suggest_closest(value, choices) or f"; use one of {', '.join(choices)}"
    ctx.add(path, "bad_value", f"{describe_value(value)} is not allowed{hint}")
    return False


def _check_vector(value: object, length: int, low: float, high: float, path: str, ctx: _Context) -> bool:
    if not isinstance(value, list) or len(value) != length:
        ctx.add(path, "bad_type", f"must be a list of {length} numbers")
        return False
    ok = True
    for i, component in enumerate(value):
        ok = _check_number(component, low, high, f"{path}[{i}]", ctx) and ok
    return ok


def _check_look(obj: dict, path: str, ctx: _Context) -> None:
    color = obj.get("color")
    if color is not None and not (isinstance(color, str) and (_HEX.fullmatch(color) or color in COLOR_NAMES)):
        hint = suggest_closest(color, COLOR_NAMES)
        ctx.add(f"{path}.color", "bad_value", f"{describe_value(color)} is not #rrggbb or a basic colour name{hint}")
    if "material" in obj:
        _check_choice(obj["material"], MATERIALS, f"{path}.material", ctx)


def _check_terrain(terrain: object, ctx: _Context) -> None:
    if not isinstance(terrain, dict):
        ctx.add("terrain", "bad_type", "terrain must be an object")
        return
    _check_keys(terrain, _TERRAIN_KEYS, ("preset", "size"), "terrain", ctx)
    _check_choice(terrain.get("preset"), TERRAIN_PRESETS, "terrain.preset", ctx)
    low, high = ROOM_SIZE if ctx.is_room else OUTDOOR_SIZE
    if _check_number(terrain.get("size"), low, high, "terrain.size", ctx):
        ctx.size = float(terrain["size"])
    if "height" in terrain:
        _check_number(terrain["height"], 0, 60, "terrain.height", ctx)
    if "seed" in terrain and not (is_int(terrain["seed"]) and 0 <= terrain["seed"] < 2**31):
        ctx.add("terrain.seed", "bad_value", "seed must be a whole number in [0, 2^31)")
    if "snow" in terrain:
        _check_number(terrain["snow"], 0, 1, "terrain.snow", ctx)
    if "water" in terrain:
        water = terrain["water"]
        if not isinstance(water, dict) or set(water) != {"level"}:
            ctx.add("terrain.water", "bad_type", 'water must be {"level": number}')
        else:
            _check_number(water["level"], -60, 60, "terrain.water.level", ctx)
    if "wall_height" in terrain:
        if not ctx.is_room:
            ctx.add("terrain.wall_height", "bad_value", "wall_height is only for the room preset")
        _check_number(terrain["wall_height"], 2, 6, "terrain.wall_height", ctx)


def _check_sky(sky: object, ctx: _Context) -> None:
    if not isinstance(sky, dict):
        ctx.add("sky", "bad_type", "sky must be an object")
        return
    _check_keys(sky, _SKY_KEYS, ("preset",), "sky", ctx)
    _check_choice(sky.get("preset"), SKY_PRESETS, "sky.preset", ctx)
    if "fog" in sky:
        _check_number(sky["fog"], 0, 1, "sky.fog", ctx)


def _check_objects(raw: object, objects: list, ctx: _Context) -> None:
    if not isinstance(raw, list):
        ctx.add("objects", "bad_type", "objects must be a list")
        return
    if not raw:
        ctx.add("objects", "too_few", "a world needs at least one object")
    if len(raw) > MAX_OBJECTS:
        ctx.add("objects", "over_cap", f"{len(raw)} objects, the cap is {MAX_OBJECTS}; only the first are checked")
    for i, obj in enumerate(objects):
        oid = obj.get("id") if isinstance(obj, dict) else None
        if isinstance(oid, str) and _ID.fullmatch(oid):
            if oid in ctx.objects:
                ctx.add(f"objects[{i}].id", "duplicate_id", f"id {oid!r} is used twice; give each object its own id")
            else:
                ctx.objects[oid] = obj
    total_parts = sum(_check_object(obj, f"objects[{i}]", ctx) for i, obj in enumerate(objects))
    if total_parts > MAX_PARTS_TOTAL:
        ctx.add("objects", "over_cap", f"{total_parts} parts in all, the cap is {MAX_PARTS_TOTAL}")


def _check_object(obj: object, path: str, ctx: _Context) -> int:
    """Checks one object and returns its part count."""
    if not isinstance(obj, dict):
        ctx.add(path, "bad_type", "an object must be a JSON object")
        return 0
    _check_keys(obj, _OBJECT_KEYS, ("id",), path, ctx)
    oid = obj.get("id")
    if not (isinstance(oid, str) and _ID.fullmatch(oid)):
        ctx.add(f"{path}.id", "bad_value", "id must be lowercase letters, digits and _, starting with a letter")
    has_use, has_parts = "use" in obj, "parts" in obj
    n_parts = 0
    if has_use == has_parts:
        ctx.add(path, "bad_value", "give exactly one of `use` (a library item) or `parts`")
    elif has_use:
        _check_use(obj["use"], path, ctx)
    else:
        n_parts = _check_parts(obj["parts"], obj.get("scale", 1), f"{path}.parts", ctx)
        name = obj.get("name")
        if not (isinstance(name, str) and 0 < len(name.strip()) <= MAX_NAME_CHARS):
            ctx.add(
                f"{path}.name", "missing_field", "an object built from parts needs a short name, e.g. 'lighthouse'"
            )
    has_at, has_place = "at" in obj, "place" in obj
    half = ctx.size / 2
    if has_at == has_place:
        ctx.add(path, "bad_value", "give exactly one of `at` [x, z] or `place`")
    elif has_at:
        if _check_vector(obj["at"], 2, -half, half, f"{path}.at", ctx):
            _check_wall_item(obj, path, ctx)
    else:
        _check_place(obj, path, ctx)
    if "rot" in obj:
        _check_number(obj["rot"], -360, 360, f"{path}.rot", ctx)
    if "scale" in obj:
        _check_number(obj["scale"], *SCALE_RANGE, f"{path}.scale", ctx)
    _check_look(obj, path, ctx)
    _check_surface_item(obj, path, ctx)
    return n_parts


def _check_use(use: object, path: str, ctx: _Context) -> None:
    catalog = get_catalog()
    item = catalog.get(use) if isinstance(use, str) else None
    if item is None:
        hint = suggest_closest(use, catalog) or "; build it from `parts` with a `name` instead"
        ctx.add(f"{path}.use", "unknown_item", f"{describe_value(use)} is not in the library{hint}")
    elif item["on"] in (_OUTDOOR_ONLY if ctx.is_room else _INDOOR_ONLY):
        where = "indoors" if ctx.is_room else "outdoors"
        ctx.add(f"{path}.use", "wrong_setting", f"{use!r} does not belong {where}")
    elif item["on"] == "water" and not ctx.has_water:
        ctx.add(f"{path}.use", "no_water", f"{use!r} needs water: add a lake, pond or river, or set terrain.water")


def _check_place(obj: dict, path: str, ctx: _Context) -> None:
    place, own_id = obj["place"], obj.get("id")
    path = f"{path}.place"
    if not isinstance(place, dict):
        ctx.add(path, "bad_type", 'place must be an object like {"rel": "near", "target": "lake"}')
        return
    _check_keys(place, _PLACE_KEYS, ("rel", "target"), path, ctx)
    rel_ok = _check_choice(place.get("rel"), RELATIONS, f"{path}.rel", ctx)
    target = place.get("target")
    if not isinstance(target, str):
        ctx.add(f"{path}.target", "bad_target", "target must be the id of another object")
    elif target == own_id:
        ctx.add(f"{path}.target", "bad_target", "an object can't be placed relative to itself")
    elif target not in ctx.objects:
        ctx.add(
            f"{path}.target",
            "bad_target",
            f"no object with id {describe_value(target)}{suggest_closest(target, ctx.objects)}",
        )
    elif rel_ok and place["rel"] in _CONTAINING_RELATIONS:
        _check_containment(obj, ctx.objects[target], place["rel"], path, ctx)
    if "dist" in place:
        _check_number(place["dist"], 0, ctx.size, f"{path}.dist", ctx)


def _resolve_width(obj: dict, smallest: bool) -> float | None:
    """The object's footprint width in metres (smallest or largest it can be), or None if unknown."""
    scale = obj.get("scale", 1)
    scale = scale if is_number(scale) and scale > 0 else 1
    if isinstance(obj.get("use"), str):
        item = get_catalog().get(obj["use"])
        return item["w"][0 if smallest else 1] * scale if item else None
    box = _resolve_parts_box(obj.get("parts"))
    return max(box[0], box[2]) * scale if box else None


def _check_containment(obj: dict, target: dict, rel: str, path: str, ctx: _Context) -> None:
    target_item = get_catalog().get(target.get("use")) if isinstance(target.get("use"), str) else None
    own_item = get_catalog().get(obj.get("use")) if isinstance(obj.get("use"), str) else None
    if is_water_body(target_item) and not (own_item and own_item["on"] == "water"):
        ctx.add(f"{path}.rel", "bad_relation", f"only water items can go {rel} a {target['use']}; use `near`")
        return
    own, room = _resolve_width(obj, smallest=True), _resolve_width(target, smallest=False)
    if own is not None and room is not None and own > room:
        ctx.add(
            f"{path}.rel",
            "bad_relation",
            f"this object is at least {own:.1f} m wide and can't go {rel} one at most {room:.1f} m wide; use `near`",
        )


def _check_wall_item(obj: dict, path: str, ctx: _Context) -> None:
    item = get_catalog().get(obj.get("use")) if isinstance(obj.get("use"), str) else None
    if not (ctx.is_room and item and item["on"] == "wall"):
        return
    x, z = obj["at"]
    half = ctx.size / 2
    if half - max(abs(x), abs(z)) > WALL_SNAP:
        snapped = [x, math.copysign(half, z)] if abs(z) >= abs(x) else [math.copysign(half, x), z]
        ctx.add(
            f"{path}.at",
            "off_wall",
            f"{obj['use']!r} hangs on a wall but is {half - max(abs(x), abs(z)):.1f} m from one; try {snapped}",
            "warning",
        )


def _check_surface_item(obj: dict, path: str, ctx: _Context) -> None:
    item = get_catalog().get(obj.get("use")) if isinstance(obj.get("use"), str) else None
    place = obj.get("place")
    if item and item["on"] == "surface" and not (isinstance(place, dict) and place.get("rel") == "on"):
        ctx.add(
            path, "off_surface", f"{obj['use']!r} sits on furniture; place it with rel 'on' and a target", "warning"
        )


def _resolve_parts_box(parts: object) -> tuple[float, float, float] | None:
    """Width, height and depth of the box around all valid parts (rotation ignored), or None."""
    lows, highs = [math.inf] * 3, [-math.inf] * 3
    for part in parts[:MAX_PARTS] if isinstance(parts, list) else []:
        size, at = (part.get("size"), part.get("at")) if isinstance(part, dict) else (None, None)
        if not (_is_vec3(size) and _is_vec3(at)):
            continue
        for axis in range(3):
            lows[axis] = min(lows[axis], at[axis] - size[axis] / 2)
            highs[axis] = max(highs[axis], at[axis] + size[axis] / 2)
    if lows[0] == math.inf:
        return None
    return highs[0] - lows[0], highs[1] - lows[1], highs[2] - lows[2]


def _is_vec3(value: object) -> bool:
    return isinstance(value, list) and len(value) == 3 and all(is_number(v) for v in value)


def _check_parts(parts: object, scale: object, path: str, ctx: _Context) -> int:
    if not isinstance(parts, list):
        ctx.add(path, "bad_type", "parts must be a list")
        return 0
    if len(parts) < MIN_PARTS:
        ctx.add(path, "too_few", f"{len(parts)} part(s); build it from at least {MIN_PARTS}, or use a library item")
    elif len(parts) > MAX_PARTS:
        ctx.add(path, "over_cap", f"{len(parts)} parts, the cap is {MAX_PARTS}; only the first are checked")
    valid: list[tuple[int, dict]] = []
    for i, part in enumerate(parts[:MAX_PARTS]):
        part_path = f"{path}[{i}]"
        if not isinstance(part, dict):
            ctx.add(part_path, "bad_type", "a part must be a JSON object")
            continue
        _check_keys(part, _PART_KEYS, ("shape", "size", "at"), part_path, ctx)
        shape_ok = isinstance(part.get("shape"), str) and part["shape"] in SHAPES
        if not shape_ok:
            hint = suggest_closest(part.get("shape"), SHAPES) or f"; use one of {', '.join(SHAPES)}"
            ctx.add(f"{part_path}.shape", "unknown_shape", f"{describe_value(part.get('shape'))} is not a shape{hint}")
        size_ok = _check_vector(part.get("size"), 3, 0.02, 100, f"{part_path}.size", ctx)
        at_ok = _check_vector(part.get("at"), 3, -100, 100, f"{part_path}.at", ctx)
        rot_ok = "rot" not in part or _check_vector(part["rot"], 3, -360, 360, f"{part_path}.rot", ctx)
        _check_look(part, part_path, ctx)
        if shape_ok and size_ok and at_ok and rot_ok:
            valid.append((i, part))
    _check_parts_geometry(valid, path, ctx)
    box = _resolve_parts_box(parts)
    scale = scale if is_number(scale) and scale > 0 else 1
    if box and max(box) * scale > MAX_PARTS_EXTENT:
        ctx.add(path, "bad_size", f"the parts span {max(box) * scale:.0f} m, the cap is {MAX_PARTS_EXTENT:g} m")
    return len(parts)


def _is_unrotated(part: dict) -> bool:
    return all(angle == 0 for angle in part.get("rot", [0, 0, 0]))


def _check_parts_geometry(valid: list[tuple[int, dict]], path: str, ctx: _Context) -> None:
    """Flags parts that add nothing visible: exact copies, parts under the ground, boxes hidden in boxes."""
    seen: dict[str, int] = {}
    for i, part in valid:
        key = json.dumps([part["shape"], part["size"], part["at"], part.get("rot")])
        if key in seen:
            ctx.add(f"{path}[{i}]", "hidden_part", f"same shape, size and place as part {seen[key]}; remove it")
            continue
        seen[key] = i
        if part["at"][1] + part["size"][1] / 2 <= 0:
            ctx.add(f"{path}[{i}]", "hidden_part", "this part is entirely below the ground (y = 0)")
            continue
        for j, outer in valid:
            if j == i or outer["shape"] != "box" or not (_is_unrotated(part) and _is_unrotated(outer)):
                continue
            inside = all(
                abs(part["at"][a] - outer["at"][a]) + part["size"][a] / 2 <= outer["size"][a] / 2 for a in range(3)
            )
            if inside and part["size"] != outer["size"]:
                ctx.add(f"{path}[{i}]", "hidden_part", f"this part is hidden inside box part {j}")
                break


def _check_scatter(scatter: object, ctx: _Context) -> None:
    if not isinstance(scatter, list):
        ctx.add("scatter", "bad_type", "scatter must be a list")
        return
    if len(scatter) > MAX_SCATTER:
        ctx.add("scatter", "over_cap", f"{len(scatter)} entries, the cap is {MAX_SCATTER}; only the first are checked")
    if scatter and ctx.is_room:
        ctx.add("scatter", "wrong_setting", "a room has no scatter; place objects instead")
    catalog = get_catalog()
    total = 0
    for i, entry in enumerate(scatter[:MAX_SCATTER]):
        path = f"scatter[{i}]"
        if not isinstance(entry, dict):
            ctx.add(path, "bad_type", "a scatter entry must be a JSON object")
            continue
        _check_keys(entry, _SCATTER_KEYS, ("item", "count"), path, ctx)
        name = entry.get("item")
        item = catalog.get(name) if isinstance(name, str) else None
        if item is None:
            hint = suggest_closest(name, [k for k, v in catalog.items() if v["scatter"]])
            ctx.add(f"{path}.item", "unknown_item", f"{describe_value(name)} is not in the library{hint}")
        elif not item["scatter"]:
            ctx.add(f"{path}.item", "bad_value", f"{name!r} can't be scattered; add it as an object")
        elif item["on"] == "water" and not ctx.has_water:
            ctx.add(
                f"{path}.item", "no_water", f"{name!r} needs water: add a lake, pond or river, or set terrain.water"
            )
        count = entry.get("count")
        count_ok = is_int(count) and _check_number(count, 1, MAX_SCATTER_TOTAL, f"{path}.count", ctx)
        if not is_int(count):
            ctx.add(f"{path}.count", "bad_number", f"{describe_value(count)} is not a whole number")
        elif count_ok:
            total += count
        area = _check_scatter_area(entry, path, ctx)
        if item and count_ok and area and count * item["w"][0] ** 2 > area:
            ctx.add(
                f"{path}.count",
                "too_dense",
                f"{count} {name} need at least {count * item['w'][0] ** 2:.0f} m², the area is {area:.0f} m²",
            )
    if total > MAX_SCATTER_TOTAL:
        ctx.add("scatter", "over_cap", f"{total} scattered copies, the cap is {MAX_SCATTER_TOTAL}")


def _check_scatter_area(entry: dict, path: str, ctx: _Context) -> float | None:
    """Checks where a scatter entry goes and returns its area in m², or None if unknown."""
    has_area, has_around = "area" in entry, "around" in entry
    if "radius" in entry and not has_around:
        ctx.add(f"{path}.radius", "bad_value", "radius goes with `around`")
    if has_area == has_around:
        ctx.add(path, "bad_value", "give exactly one of `area` or `around` (with `radius`)")
        return None
    if has_area:
        if not _check_choice(entry["area"], SCATTER_AREAS, f"{path}.area", ctx):
            return None
        if entry["area"] == "shore" and not ctx.has_water:
            ctx.add(f"{path}.area", "no_water", "a shore needs water: add a lake, pond or river, or set terrain.water")
        return ctx.size**2
    around = entry["around"]
    if not isinstance(around, str) or around not in ctx.objects:
        hint = suggest_closest(around, ctx.objects)
        ctx.add(f"{path}.around", "bad_target", f"no object with id {describe_value(around)}{hint}")
    if not _check_number(entry.get("radius"), 1, ctx.size, f"{path}.radius", ctx):
        return None
    return math.pi * entry["radius"] ** 2


def _check_place_cycles(objects: list, ctx: _Context) -> None:
    """Flags `place` chains that loop back on themselves, which no solver can resolve."""
    targets = {
        obj["id"]: obj["place"]["target"]
        for obj in objects
        if isinstance(obj, dict)
        and isinstance(obj.get("id"), str)
        and isinstance(obj.get("place"), dict)
        and isinstance(obj["place"].get("target"), str)
        and obj["place"]["target"] != obj["id"]
    }
    reported: set[str] = set()
    for start in targets:
        chain, node = [], start
        while node in targets and node not in chain:
            chain.append(node)
            node = targets[node]
        if node == start and start not in reported:
            reported.update(chain)
            ctx.add("objects", "cycle", f"placement loops: {' -> '.join([*chain, start])}; anchor one with `at`")
