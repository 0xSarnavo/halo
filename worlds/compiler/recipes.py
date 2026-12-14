"""How each library item is drawn: a recipe of simple shapes in a unit box.

Sizes and positions are fractions of the placed item's [w, h, d]; x and z are centred, y runs from the
base (0) to the top (1) and `at` is a shape's centre. `tint` marks the shapes an object's `color` recolours.
The shapes are the plan's own (box, cylinder, sphere, cone, prism) plus `blob`, a lumpy sphere for rocks
and leaves, and an optional `taper` (top radius / bottom radius) for cylinders. Items without a recipe
fall back to their category's.
"""

BARK, LEAF, PINE, STONE, WOOD, ROOF = "#6b4a2f", "#5d9443", "#3d7d45", "#8d8c86", "#9a6b3f", "#8c3b2e"


def _p(shape, size, at, color=None, material=None, tint=False, rot=None, taper=None):
    part = {"shape": shape, "size": size, "at": at}
    for key, value in (("color", color), ("material", material), ("rot", rot), ("taper", taper)):
        if value is not None:
            part[key] = value
    if tint:
        part["tint"] = True
    return part


def _conifer(tiers: int, color: str) -> list[dict]:
    parts = [_p("cylinder", [0.12, 0.3, 0.12], [0, 0.15, 0], BARK, "wood", taper=0.7)]
    for k in range(tiers):
        frac = k / tiers
        parts.append(_p("cone", [1 - 0.55 * frac, 0.42, 1 - 0.55 * frac], [0, 0.32 + 0.2 * k, 0], color, tint=True))
    return parts


def _broadleaf(trunk: str, leaf: str, blobs: int = 4) -> list[dict]:
    parts = [_p("cylinder", [0.14, 0.5, 0.14], [0, 0.25, 0], trunk, "wood", taper=0.65)]
    spots = [(0, 0.72, 0, 0.75), (0.22, 0.62, 0.1, 0.5), (-0.2, 0.64, -0.12, 0.5), (0.05, 0.86, -0.15, 0.45)]
    parts += [_p("blob", [s, s * 0.85, s], [x, y, z], leaf, tint=True) for x, y, z, s in spots[:blobs]]
    return parts


def _house(wall: str, roof: str, wall_material: str = "wood") -> list[dict]:
    return [
        _p("box", [1, 0.62, 0.86], [0, 0.31, 0], wall, wall_material, tint=True),
        _p("prism", [1.08, 0.38, 0.94], [0, 0.81, 0], roof, "wood"),
        _p("box", [0.18, 0.36, 0.02], [0, 0.18, 0.44], "#4a3424", "wood"),
        _p("box", [0.16, 0.14, 0.02], [-0.3, 0.38, 0.44], "#a8d8f0", "glass"),
        _p("box", [0.16, 0.14, 0.02], [0.3, 0.38, 0.44], "#a8d8f0", "glass"),
        _p("box", [0.1, 0.2, 0.1], [0.3, 0.9, -0.15], "#7a7a7a", "brick"),
    ]


RECIPES: dict[str, list[dict]] = {
    "pine": _conifer(4, PINE),
    "fir": _conifer(5, "#356e48"),
    "oak": _broadleaf(BARK, LEAF),
    "birch": _broadleaf("#e8e4da", "#8fbf5a", 3),
    "dead_tree": [
        _p("cylinder", [0.12, 1, 0.12], [0, 0.5, 0], "#5b4636", "wood", taper=0.3),
        _p("cylinder", [0.05, 0.4, 0.05], [0.12, 0.65, 0], "#5b4636", "wood", rot=[0, 0, -40], taper=0.3),
    ],
    "palm": [_p("cylinder", [0.1, 0.9, 0.1], [0, 0.45, 0], "#8a6d4a", "wood", rot=[0, 0, 6], taper=0.7)]
    + [
        _p("cone", [0.9, 0.08, 0.25], [0.3 * dx, 0.9, 0.3 * dz], "#4f8f3a", tint=True, rot=[0, ry, 20])
        for dx, dz, ry in ((1, 0, 0), (-1, 0, 180), (0, 1, 90), (0, -1, 270), (0.7, 0.7, 45))
    ],
    "bush": [
        _p("blob", [1, 0.8, 1], [0, 0.4, 0], "#4e8a3c", tint=True),
        _p("blob", [0.6, 0.55, 0.6], [0.25, 0.5, 0.1], "#5a9a45", tint=True),
    ],
    "fern": [
        _p("cone", [1, 0.25, 0.3], [0, 0.4, 0], "#4b8a3a", rot=[0, a, 35], tint=True) for a in (0, 72, 144, 216, 288)
    ],
    "grass_tuft": [
        _p("cone", [0.25, 1, 0.25], [x, 0.5, z], "#6aa84f", tint=True)
        for x, z in ((0, 0), (0.25, 0.1), (-0.2, 0.15), (0.05, -0.25))
    ],
    "flowers": [
        _p("cylinder", [0.05, 0.8, 0.05], [x, 0.4, z], "#4f8a3a") for x, z in ((0, 0), (0.3, 0.2), (-0.25, 0.1))
    ]
    + [
        _p("sphere", [0.22, 0.2, 0.22], [x, 0.85, z], c, tint=True)
        for x, z, c in ((0, 0, "#e94f6b"), (0.3, 0.2, "#f4d03f"), (-0.25, 0.1, "#ffffff"))
    ],
    "reeds": [
        _p("cylinder", [0.08, 1, 0.08], [x, 0.5, z], "#7a9a4a", taper=0.2, rot=[r, 0, -r])
        for x, z, r in ((0, 0, 0), (0.25, 0.1, 6), (-0.2, 0.2, -5), (0.1, -0.25, 4))
    ],
    "mushroom": [
        _p("cylinder", [0.3, 0.6, 0.3], [0, 0.3, 0], "#f0e6d2"),
        _p("sphere", [1, 0.5, 1], [0, 0.75, 0], "#c0392b", tint=True),
    ],
    "rock_small": [_p("blob", [1, 1, 0.85], [0, 0.45, 0], STONE, "stone", tint=True)],
    "rock": [
        _p("blob", [1, 1, 0.9], [0, 0.45, 0], STONE, "stone", tint=True),
        _p("blob", [0.5, 0.5, 0.5], [0.35, 0.25, 0.2], "#7d7c77", "stone"),
    ],
    "boulder": [_p("blob", [1, 1, 0.95], [0, 0.48, 0], "#84837d", "stone", tint=True)],
    "cliff": [
        _p("blob", [1, 1, 1], [0, 0.5, 0], "#8a8478", "stone", tint=True),
        _p("blob", [0.6, 0.7, 0.8], [0.3, 0.4, 0.3], "#7f796e", "stone"),
    ],
    "log": [_p("cylinder", [0.2, 1, 0.2], [0, 0.5, 0], BARK, "wood", rot=[0, 0, 90])],
    "stump": [
        _p("cylinder", [1, 1, 1], [0, 0.5, 0], BARK, "wood", taper=0.85),
        _p("cylinder", [0.92, 0.02, 0.92], [0, 1, 0], "#c9a46a", "wood"),
    ],
    "cactus": [
        _p("cylinder", [0.3, 1, 0.3], [0, 0.5, 0], "#4f8a4a", tint=True),
        _p("cylinder", [0.18, 0.35, 0.18], [0.25, 0.6, 0], "#4f8a4a", tint=True),
        _p("cylinder", [0.18, 0.3, 0.18], [-0.25, 0.5, 0], "#4f8a4a", tint=True),
    ],
    "cactus_small": [_p("sphere", [1, 1, 1], [0, 0.5, 0], "#5a9a52", tint=True)],
    "dune": [_p("sphere", [1, 1, 1], [0, 0, 0], "#e2c98f", "sand", tint=True)],
    "waterfall": [
        _p("box", [1, 1, 0.15], [0, 0.5, 0], "#bfe3f5", "water", tint=True),
        _p("blob", [1.2, 0.4, 1], [0, 0.15, 0.3], "#e8f4fb", "water"),
        _p("blob", [1.4, 1.1, 0.8], [0, 0.6, -0.45], "#8a8478", "stone"),
    ],
    "dock": [_p("box", [1, 0.25, 1], [0, 0.85, 0], WOOD, "wood", tint=True)]
    + [_p("cylinder", [0.06, 1, 0.24], [x, 0.4, z], "#5b4636", "wood") for x in (-0.45, 0.45) for z in (-0.4, 0, 0.4)],
    "canoe": [
        _p("sphere", [1, 0.9, 1], [0, 0.45, 0], "#c0392b", tint=True),
        _p("box", [0.85, 0.05, 0.7], [0, 0.82, 0], "#6b4a2f", "wood"),
    ],
    "rowboat": [
        _p("sphere", [1, 0.9, 1], [0, 0.45, 0], "#e8e2d4", "wood", tint=True),
        _p("box", [0.1, 0.1, 0.8], [0, 0.85, 0], WOOD, "wood", rot=[0, 90, 0]),
    ],
    "cabin": _house("#8a5a35", "#5a3b2a"),
    "house": _house("#e8dcc8", ROOF, "brick"),
    "cottage": _house("#f0e8d8", "#6b4a2f", "stone"),
    "shed": _house("#7a5a40", "#4a3a30"),
    "barn": _house("#a03a2a", "#5a5a5a"),
    "beach_hut": _house("#5ab4d6", "#ffffff"),
    "tent": [_p("prism", [1, 1, 1], [0, 0.5, 0], "#d9822b", "fabric", tint=True)],
    "campfire": [_p("cylinder", [0.15, 0.9, 0.15], [0, 0.12, 0], BARK, "wood", rot=[0, a, 90]) for a in (0, 60, 120)]
    + [
        _p("cone", [0.45, 0.8, 0.45], [0, 0.5, 0], "#ff8c2a"),
        _p("blob", [0.9, 0.25, 0.9], [0, 0.08, 0], "#777", "stone"),
    ],
    "bench": [
        _p("box", [1, 0.08, 1], [0, 0.48, 0], WOOD, "wood", tint=True),
        _p("box", [1, 0.35, 0.08], [0, 0.78, -0.45], WOOD, "wood", tint=True),
    ]
    + [_p("box", [0.06, 0.48, 0.9], [x, 0.24, 0], "#3a3a3a", "metal") for x in (-0.45, 0.45)],
    "picnic_table": [_p("box", [1, 0.06, 0.45], [0, 0.97, 0], WOOD, "wood", tint=True)]
    + [_p("box", [1, 0.05, 0.18], [0, 0.55, z], WOOD, "wood") for z in (-0.42, 0.42)]
    + [_p("box", [0.06, 1, 0.06], [x, 0.5, 0], WOOD, "wood") for x in (-0.42, 0.42)],
    "lamp_post": [
        _p("cylinder", [0.25, 1, 0.25], [0, 0.5, 0], "#2e2e2e", "metal", tint=True),
        _p("sphere", [0.7, 0.08, 0.7], [0, 0.97, 0], "#fff3c4"),
    ],
    "sofa": [
        _p("box", [1, 0.45, 0.85], [0, 0.22, 0.05], "#4f7a8a", "fabric", tint=True),
        _p("box", [1, 0.55, 0.22], [0, 0.6, -0.4], "#4f7a8a", "fabric", tint=True),
        _p("box", [0.12, 0.35, 0.85], [-0.46, 0.55, 0.05], "#4f7a8a", "fabric", tint=True),
        _p("box", [0.12, 0.35, 0.85], [0.46, 0.55, 0.05], "#4f7a8a", "fabric", tint=True),
    ],
    "armchair": [
        _p("box", [1, 0.45, 0.9], [0, 0.22, 0.05], "#b9a58f", "fabric", tint=True),
        _p("box", [1, 0.55, 0.22], [0, 0.6, -0.4], "#b9a58f", "fabric", tint=True),
        _p("box", [0.16, 0.3, 0.9], [-0.42, 0.55, 0.05], "#b9a58f", "fabric", tint=True),
        _p("box", [0.16, 0.3, 0.9], [0.42, 0.55, 0.05], "#b9a58f", "fabric", tint=True),
    ],
    "coffee_table": [_p("box", [1, 0.12, 1], [0, 0.94, 0], WOOD, "wood", tint=True)]
    + [_p("box", [0.08, 0.88, 0.08], [x, 0.44, z], WOOD, "wood") for x in (-0.42, 0.42) for z in (-0.42, 0.42)],
    "table": [_p("box", [1, 0.06, 1], [0, 0.97, 0], WOOD, "wood", tint=True)]
    + [_p("box", [0.06, 0.94, 0.06], [x, 0.47, z], WOOD, "wood") for x in (-0.45, 0.45) for z in (-0.45, 0.45)],
    "chair": [
        _p("box", [1, 0.08, 1], [0, 0.48, 0], WOOD, "wood", tint=True),
        _p("box", [1, 0.5, 0.08], [0, 0.76, -0.46], WOOD, "wood", tint=True),
    ]
    + [_p("box", [0.08, 0.48, 0.08], [x, 0.24, z], WOOD, "wood") for x in (-0.44, 0.44) for z in (-0.44, 0.44)],
    "mug": [
        _p("cylinder", [1, 1, 1], [0, 0.5, 0], "#f5f5f5", "plastic", tint=True),
        _p("cylinder", [0.85, 0.02, 0.85], [0, 0.99, 0], "#4a2c1a"),
    ],
    "fireplace": [
        _p("box", [1, 1, 1], [0, 0.5, 0], "#a2513b", "brick", tint=True),
        _p("box", [0.6, 0.55, 0.3], [0, 0.32, 0.4], "#1e1612"),
        _p("cone", [0.3, 0.3, 0.2], [0, 0.2, 0.35], "#ff8c2a"),
        _p("box", [1.1, 0.06, 1.1], [0, 1.0, 0.05], "#6b4a2f", "wood"),
    ],
    "floor_lamp": [
        _p("cylinder", [0.5, 0.04, 0.5], [0, 0.02, 0], "#2e2e2e", "metal"),
        _p("cylinder", [0.08, 0.85, 0.08], [0, 0.45, 0], "#2e2e2e", "metal"),
        _p("cylinder", [1, 0.2, 1], [0, 0.9, 0], "#f2e3c4", "fabric", taper=0.6, tint=True),
    ],
    "bookshelf": [_p("box", [1, 1, 1], [0, 0.5, 0], WOOD, "wood", tint=True)]
    + [
        _p("box", [0.9, 0.18, 0.2], [0, 0.12 + 0.24 * k, 0.42], c, "fabric")
        for k, c in enumerate(("#8e3b46", "#3b5e8e", "#5e8e3b", "#b88a2e"))
    ],
    "window": [
        _p("box", [1, 1, 1], [0, 0.5, 0], "#f2efe8", "wood", tint=True),
        _p("box", [0.86, 0.86, 1.05], [0, 0.5, 0], "#bfe3f5", "glass"),
    ],
    "door": [
        _p("box", [1, 1, 1], [0, 0.5, 0], "#7a5232", "wood", tint=True),
        _p("sphere", [0.08, 0.04, 2], [0.38, 0.48, 0], "#d4af37", "metal"),
    ],
    "potted_plant": [
        _p("cylinder", [0.6, 0.35, 0.6], [0, 0.17, 0], "#b5603b", "plastic", taper=1.25),
        _p("blob", [1, 0.7, 1], [0, 0.65, 0], "#4e8a3c", tint=True),
    ],
    "rug": [_p("box", [1, 1, 1], [0, 0.5, 0], "#b5523b", "fabric", tint=True)],
    "bed": [
        _p("box", [1, 0.45, 1], [0, 0.22, 0], WOOD, "wood"),
        _p("box", [0.96, 0.2, 0.96], [0, 0.55, 0.02], "#e8e4f0", "fabric", tint=True),
        _p("box", [0.9, 0.12, 0.2], [0, 0.71, -0.36], "#ffffff", "fabric"),
    ],
}

CATEGORY_FALLBACK: dict[str, list[dict]] = {
    "nature": [_p("blob", [1, 1, 1], [0, 0.5, 0], LEAF, tint=True)],
    "water": [_p("box", [1, 1, 1], [0, 0.5, 0], "#3d7fb5", "water", tint=True)],
    "building": _house("#d8cbb4", ROOF, "brick"),
    "street": [_p("box", [1, 1, 1], [0, 0.5, 0], "#6f7378", "metal", tint=True)],
    "room": [_p("box", [1, 1, 1], [0, 0.5, 0], "#b08a63", "wood", tint=True)],
    "beach": [_p("box", [1, 1, 1], [0, 0.5, 0], "#e8d3a6", "plastic", tint=True)],
    "misc": [_p("box", [1, 1, 1], [0, 0.5, 0], "#9a7b55", "wood", tint=True)],
}


def get_recipe(item_id: str, category: str) -> list[dict]:
    """The item's own recipe, or its category's stand-in."""
    return RECIPES.get(item_id) or CATEGORY_FALLBACK[category]
