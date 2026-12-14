"""Tests for the low-poly item mesher: one primitive per command, overwrites and carving resolved by clipping,
then the open sharp edges chamfered.

Tests of sizing and of how commands combine pass `bevel=0` where they pin exact geometry: the chamfer is a
separate step, pinned by the tests at the end.
"""

import time

import numpy as np
import pytest

from worlds.items import lowpoly, render
from worlds.items.lowpoly import BEVEL, DEFAULT_DETAIL, DETAILS, Detail, build_lowpoly, clear_chamfer_layouts
from worlds.items.mesh import Mesh, build_block_mesh
from worlds.items.voxels import voxelize

SHARP = {"bevel": 0}


def _item(*commands, grid=16) -> dict:
    return {"version": "item.v1", "grid": grid, "commands": list(commands)}


def _box(x0, y0, z0, x1, y1, z1, block="red", **extra) -> dict:
    return {"box": [x0, y0, z0, x1, y1, z1], "block": block, **extra}


def _arrays(mesh: Mesh):
    verts = np.array(mesh.verts, dtype=float).reshape(-1, 3)
    tris = np.array(mesh.tris, dtype=np.int64).reshape(-1, 3)
    normals = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    return verts, tris, normals


def _volume(mesh: Mesh) -> float:
    verts, tris, _ = _arrays(mesh)
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def _area(mesh: Mesh, block: str, normal=None) -> float:
    """Area of the triangles of `block`, optionally only those facing `normal`."""
    _, _, normals = _arrays(mesh)
    lengths = np.linalg.norm(normals, axis=1)
    keep = np.array(mesh.blocks) == block
    if normal is not None:
        keep &= normals @ np.array(normal, dtype=float) > 0.999 * lengths
    return float(lengths[keep].sum() / 2)


def _directions(mesh: Mesh) -> set:
    """The distinct unit normals of the mesh's triangles, rounded."""
    _, _, normals = _arrays(mesh)
    return {tuple(n) for n in np.round(normals / np.linalg.norm(normals, axis=1)[:, None], 5).tolist()}


def _labels(mesh: Mesh, frame_mesh: Mesh, view: str, size: int = 96) -> np.ndarray:
    """What each pixel shows: -1 background, else an index into the sorted palette. Framed by `frame_mesh`."""
    names = sorted(render.PALETTE)
    out = np.full(size * size, -1, dtype=np.int64)
    verts, tris, normals = _arrays(mesh)
    frame = np.array(frame_mesh.verts, dtype=float)
    low, high = frame.min(axis=0), frame.max(axis=0)
    right, up, toward = render._camera(view)
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
    cx, cy = corners @ right, corners @ up
    scale = size * (1 - 2 * render.MARGIN) / max(np.ptp(cx), np.ptp(cy))
    sx = (verts @ right - (cx.max() + cx.min()) / 2) * scale + size / 2
    sy = size / 2 - (verts @ up - (cy.max() + cy.min()) / 2) * scale
    facing = normals @ toward > 0
    block = np.array([names.index(b) for b in mesh.blocks])[facing]
    screen = np.stack([sx, sy], axis=1)[tris[facing]][:, [0, 2, 1]]
    depth = (verts @ toward)[tris[facing]][:, [0, 2, 1]]
    pixel, tri = render._rasterise(screen, depth, size)
    out[pixel] = block[tri]
    return out.reshape(size, size)


def _differing(item: dict, **options) -> float:
    """Share of the block mesh's pixels, over all four views, where the low-poly mesh shows something else."""
    voxels = voxelize(item)
    blocks, mesh = build_block_mesh(voxels.cells, item["grid"]), build_lowpoly(item, voxels, **options)
    differ = total = 0
    for view in render.VIEWS:
        a, b = _labels(blocks, blocks, view), _labels(mesh, blocks, view)
        differ += (a != b).sum()
        total += (a >= 0).sum()
    return differ / total


# ---- one command, one primitive ------------------------------------------------------------------------


def test_a_box_is_twelve_triangles_on_its_corners():
    mesh = build_lowpoly(_item(_box(2, 0, 3, 9, 4, 6)), **SHARP)
    verts, _, _ = _arrays(mesh)
    assert len(mesh.blocks) == 12 and set(mesh.blocks) == {"red"}
    assert verts.min(axis=0).tolist() == [2, 0, 3] and verts.max(axis=0).tolist() == [10, 5, 7]
    assert _volume(mesh) == pytest.approx(8 * 5 * 4)


@pytest.mark.parametrize(("radius", "sides"), [(0.5, 4), (2, 8), (4, 12), (9, 16)])
def test_a_cylinder_is_a_prism_with_few_sides_and_the_volume_of_its_blocks(radius, sides):
    cylinder = {"axis": "y", "center": [12, 12], "radius": radius, "from": 1, "to": 6}
    item = _item({"cylinder": cylinder, "block": "oak"}, grid=24)
    mesh = build_lowpoly(item, **SHARP, detail=0)
    _, _, normals = _arrays(mesh)
    assert len(mesh.blocks) == 2 * sides + 2 * (sides - 2)
    upright = np.abs(normals[:, 1]) < 1e-9
    unit = np.round(normals[upright] / np.linalg.norm(normals[upright], axis=1)[:, None], 6)
    assert upright.sum() == 2 * sides and len({tuple(n) for n in unit.tolist()}) == sides
    assert _volume(mesh) == pytest.approx(len(voxelize(item).cells), rel=1e-3)  # vertices are rounded to 3 places


def test_a_one_block_rod_is_exactly_its_blocks():
    assert (
        _differing(_item({"line": {"from": [2, 3, 4], "to": [12, 3, 4], "radius": 0.5}, "block": "silver"}), **SHARP)
        == 0
    )


def test_a_sphere_is_an_80_face_icosphere_with_the_volume_of_its_blocks():
    item = _item({"sphere": {"center": [12, 12, 12], "radius": 6}, "block": "blue"}, grid=24)
    mesh = build_lowpoly(item, detail=0)
    verts, tris, normals = _arrays(mesh)
    assert len(mesh.blocks) == 80
    assert (np.einsum("ij,ij->i", normals, verts[tris].mean(axis=1) - 12.5) > 0).all()
    assert _volume(mesh) == pytest.approx(len(voxelize(item).cells), rel=0.01)
    mirrored = verts * [-1, 1, 1] + [25, 0, 0]
    assert {tuple(v) for v in np.round(mirrored, 3).tolist()} == {tuple(v) for v in np.round(verts, 3).tolist()}


def test_a_small_sphere_is_an_icosahedron():
    assert (
        len(build_lowpoly(_item({"sphere": {"center": [8, 8, 8], "radius": 1.5}, "block": "blue"}), detail=0).blocks)
        == 20
    )


def test_a_cone_is_a_pyramid_from_its_first_layer_to_the_end_of_its_last():
    item = _item({"cone": {"axis": "y", "center": [8, 8], "radius": 4, "from": 2, "to": 9}, "block": "green"})
    verts, _, _ = _arrays(build_lowpoly(item, **SHARP, detail=0))
    assert len(verts) == 13 and verts[:, 1].min() == 2 and verts[:, 1].max() == 10
    apex = verts[verts[:, 1] == 10]
    assert len(apex) == 1 and apex[0].tolist() == [8.5, 10, 8.5]


def test_a_wedge_is_one_flat_slope():
    item = _item({"wedge": {"box": [2, 0, 3, 9, 5, 8], "low": "+x"}, "block": "dark_red"})
    mesh = build_lowpoly(item, **SHARP)
    _, _, normals = _arrays(mesh)
    slope = (normals[:, 1] > 1e-9) & (normals[:, 0] > 1e-9)
    assert slope.sum() == 2 and len(mesh.blocks) <= 12
    assert abs(_volume(mesh) - len(voxelize(item).cells)) < 0.1 * len(voxelize(item).cells)


# ---- commands combine as the voxels do ---------------------------------------------------------------------


BOX_ITEM = _item(
    _box(0, 0, 0, 15, 1, 15, "grass"),
    _box(3, 2, 3, 12, 8, 12, "oak", hollow=True),
    _box(6, 2, 12, 9, 6, 12, "air"),  # a doorway through the wall
    _box(5, 8, 5, 10, 8, 10, "glass"),  # a skylight flush in the roof
    _box(2, 1, 2, 4, 1, 4, "stone"),  # a paving stone flush in the ground
    _box(7, 9, 7, 8, 12, 8, "dark_red"),
    _box(0, 0, 6, 0, 1, 9, "air"),  # a notch out of the ground's edge
)


def test_box_items_look_exactly_like_their_blocks():
    """Boxes, hollow boxes, flush decals and box carves: nothing to approximate, so every pixel must agree."""
    assert _differing(BOX_ITEM, **SHARP) <= 0.002


def test_a_carve_that_ends_on_a_lower_part_shows_that_part_as_its_floor():
    """The floor of the carve lies in the plane between two commands; it must not fall through."""
    item = _item(_box(0, 0, 0, 15, 1, 15, "stone"), _box(0, 2, 0, 15, 4, 15, "grass"), _box(5, 2, 5, 10, 4, 10, "air"))
    mesh = build_lowpoly(item, **SHARP)
    assert _area(mesh, "stone", (0, 1, 0)) == pytest.approx(6 * 6)
    assert _area(mesh, "grass", (0, 1, 0)) == pytest.approx(16 * 16 - 6 * 6)
    assert _differing(item, **SHARP) == 0


def test_a_flush_decal_replaces_the_face_under_it_instead_of_sharing_its_plane():
    item = _item(_box(0, 0, 0, 9, 3, 9, "oak"), _box(3, 3, 3, 5, 3, 5, "gold"))
    mesh = build_lowpoly(item, **SHARP)
    assert _area(mesh, "gold", (0, 1, 0)) == pytest.approx(9)
    assert _area(mesh, "oak", (0, 1, 0)) == pytest.approx(100 - 9)


def test_a_part_that_only_passes_through_a_later_part_is_not_cut():
    """A post through a table top: 12 + 12 triangles, no slivers around the joint."""
    mesh = build_lowpoly(_item(_box(4, 0, 4, 5, 9, 5, "oak"), _box(0, 5, 0, 9, 6, 9, "tan")), **SHARP)
    assert len(mesh.blocks) == 24


def test_a_round_carve_leaves_a_low_poly_hole():
    item = _item(
        _box(0, 0, 0, 15, 9, 3, "stone"),
        {"cylinder": {"axis": "z", "center": [8, 4], "radius": 3, "from": 0, "to": 3}, "block": "air"},
    )
    mesh = build_lowpoly(item, **SHARP, detail=0)
    _, _, normals = _arrays(mesh)
    walls = np.abs(normals[:, 2]) < 1e-9 * np.linalg.norm(normals, axis=1) + 1e-12
    unit = np.round(normals[walls] / np.linalg.norm(normals[walls], axis=1)[:, None], 5)
    assert len({tuple(n) for n in unit.tolist()}) == 12  # the hole's 12 walls; the block's sides face 4 of those ways
    assert (np.array(mesh.blocks)[walls] == "stone").all()
    assert _volume(mesh) == pytest.approx(len(voxelize(item).cells), rel=0.01)


def test_a_hollow_cylinder_is_an_open_tube():
    item = _item(
        {
            "cylinder": {"axis": "y", "center": [8, 8], "radius": 5, "from": 0, "to": 5},
            "block": "stone",
            "hollow": True,
        }
    )
    mesh = build_lowpoly(item, **SHARP)
    cells = voxelize(item).cells
    rim = sum(1 for cell in cells if cell[1] == 5)
    assert _area(mesh, "stone", (0, 1, 0)) == pytest.approx(rim, rel=1e-3)
    assert _volume(mesh) == pytest.approx(len(cells), rel=1e-3)


def test_a_part_ends_where_a_later_part_took_its_last_layer():
    """The tower's top layer belongs to the roof: no tower wall may show beside the cone."""
    item = _item(
        {"cylinder": {"axis": "y", "center": [8, 8], "radius": 3, "from": 0, "to": 6}, "block": "white"},
        {"cone": {"axis": "y", "center": [8, 8], "radius": 3, "from": 6, "to": 8}, "block": "dark_red"},
    )
    mesh = build_lowpoly(item)
    verts, tris, _ = _arrays(mesh)
    white = np.array(mesh.blocks) == "white"
    assert verts[tris[white]].reshape(-1, 3)[:, 1].max() == 6


def test_paint_on_a_round_part_shows():
    """An eye is one block of the head's skin: it must colour the head's facets, not vanish under them."""
    item = _item(
        {"sphere": {"center": [12, 12, 12], "radius": 6}, "block": "pink"},
        _box(16, 14, 9, 16, 15, 10, "black"),
        grid=24,
    )
    voxels = voxelize(item)
    assert any(voxels.cells.get((17, y, z)) is None for y in (14, 15) for z in (9, 10))  # the eye is on the surface
    mesh = build_lowpoly(item, voxels)
    blocks = build_block_mesh(voxels.cells, 24)
    black = sorted(render.PALETTE).index("black")
    seen, wanted = ((_labels(m, blocks, "front") == black).sum() for m in (mesh, blocks))
    assert seen >= 0.5 * wanted > 0


def test_a_leg_running_into_a_body_does_not_paint_it():
    item = _item(
        {"sphere": {"center": [12, 12, 12], "radius": 6}, "block": "pink"},
        {"line": {"from": [12, 0, 12], "to": [12, 8, 12], "radius": 1}, "block": "brown"},
        grid=24,
    )
    mesh = build_lowpoly(item)
    verts, tris, _ = _arrays(mesh)
    brown = verts[tris[np.array(mesh.blocks) == "brown"]].reshape(-1, 3)
    assert np.abs(brown[:, [0, 2]] - 12.5).max() < 2  # brown stays on the leg's own prism


def test_commands_that_left_no_block_add_nothing():
    base = _item(_box(0, 0, 0, 9, 9, 9, "oak"))
    buried = _item(_box(2, 2, 2, 5, 5, 5, "red"), _box(0, 0, 0, 9, 9, 9, "oak"), _box(12, 12, 12, 13, 13, 13, "air"))
    assert build_lowpoly(buried) == build_lowpoly(base)


# ---- contracts ---------------------------------------------------------------------------------------------


def test_the_mesh_is_the_same_every_time():
    item = _item(
        {"sphere": {"center": [8, 6, 8], "radius": [6, 4, 5]}, "block": "blue"},
        {"cylinder": {"axis": "x", "center": [6, 8], "radius": 2, "from": 0, "to": 15}, "block": "air"},
        {"line": {"from": [2, 10, 3], "to": [13, 14, 12], "radius": 0.5}, "block": "gold"},
    )
    first = build_lowpoly(item)
    assert all(build_lowpoly(item) == first for _ in range(3))


def test_empty_and_broken_items_give_a_mesh_without_raising():
    assert build_lowpoly(_item()) == Mesh([], [], [])
    broken = _item(
        _box(0, 0, 0, 3, 3, 3),
        {"sphere": {"center": [8, 8], "radius": -1}, "block": "red"},
        {"line": 7, "block": "red"},
        "junk",
        {"box": [0, 0, 0, 1, 1, 1]},
    )
    assert build_lowpoly(broken) == build_lowpoly(_item(_box(0, 0, 0, 3, 3, 3)))
    assert len(build_lowpoly(broken, **SHARP).blocks) == 12


def test_every_triangle_has_a_block_and_some_area():
    item = _item(
        _box(0, 0, 0, 15, 2, 15, "grass"),
        {"sphere": {"center": [8, 4, 8], "radius": [5, 2, 4]}, "block": "green"},
        {"cylinder": {"axis": "y", "center": [8, 8], "radius": 2, "from": 0, "to": 5}, "block": "air"},
        _box(3, 2, 3, 4, 2, 4, "yellow"),
    )
    mesh = build_lowpoly(item, detail=0)
    _, _, normals = _arrays(mesh)
    assert len(mesh.blocks) * 3 == len(mesh.tris) and set(mesh.blocks) <= set(render.PALETTE)
    assert (np.linalg.norm(normals, axis=1) > 1e-9).all()
    assert len(mesh.blocks) < 600


def test_a_busy_32_grid_item_meshes_fast():
    commands = [_box(0, 0, 0, 31, 2, 31, "grass")]
    for k in range(40):
        x, z = 3 + 6 * (k % 5), 3 + 3 * (k // 5)
        commands.append(
            {
                "sphere": {"center": [x, 3 + k % 3, z], "radius": [3, 1.5, 2]},
                "block": ["green", "dark_green", "stone"][k % 3],
            }
        )
    commands.append({"cylinder": {"axis": "x", "center": [2, 16], "radius": 2, "from": 0, "to": 31}, "block": "air"})
    item = _item(*commands, grid=32)
    voxels = voxelize(item)
    start = time.perf_counter()
    mesh = build_lowpoly(item, voxels, detail=0)
    assert time.perf_counter() - start < 1.0 and 0 < len(mesh.blocks) < 6000


# ---- soft edges: open sharp edges are chamfered, joints are not --------------------------------------------


def test_a_lone_box_has_every_edge_and_corner_chamfered():
    """6 inset faces, 12 strips at 45 degrees, 8 corner triangles: 44 triangles inside the box of its blocks."""
    mesh = build_lowpoly(_item(_box(2, 0, 3, 9, 4, 6)), detail=0)
    verts, _, _ = _arrays(mesh)
    directions = _directions(mesh)
    half, third = round(2**-0.5, 5), round(3**-0.5, 5)
    assert len(mesh.blocks) == 44 and len(directions) == 26
    assert sum(1 for d in directions if sorted(map(abs, d)) == [0, half, half]) == 12
    assert sum(1 for d in directions if sorted(map(abs, d)) == [third] * 3) == 8
    assert verts.min(axis=0).tolist() == [2, 0, 3] and verts.max(axis=0).tolist() == [10, 5, 7]
    assert _area(mesh, "red", (0, 1, 0)) == pytest.approx((8 - 2 * BEVEL) * (4 - 2 * BEVEL))
    assert 0.97 * 8 * 5 * 4 < _volume(mesh) < 8 * 5 * 4


def test_a_cylinder_has_its_rims_chamfered_and_its_sides_kept():
    item = _item({"cylinder": {"axis": "y", "center": [8, 8], "radius": 2, "from": 1, "to": 6}, "block": "oak"})
    mesh = build_lowpoly(item, detail=0)
    _, _, normals = _arrays(mesh)
    unit = normals / np.linalg.norm(normals, axis=1)[:, None]
    assert len(mesh.blocks) == 2 * 6 + 8 * 2 + 16 * 2  # two caps, eight sides, sixteen rim strips
    assert np.isclose(np.abs(unit[:, 1]), 2**-0.5, atol=0.01).sum() == 16 * 2


def test_parts_pressed_together_keep_the_joint_sharp():
    """Three bars side by side read as one wall in the blocks: only the wall's outer rim is chamfered, no grooves."""
    item = _item(*(_box(x, 0, 0, x, 3, 0, "oak") for x in range(3)))
    mesh = build_lowpoly(item)
    assert _area(mesh, "oak", (0, 0, 1)) == pytest.approx((3 - 2 * BEVEL) * (4 - 2 * BEVEL))


def test_a_stack_meets_in_one_outline():
    """A box standing on a wider one: its foot stays sharp, the wider box's free rim is chamfered."""
    item = _item(_box(0, 0, 0, 9, 1, 9, "stone"), _box(3, 2, 3, 6, 5, 6, "oak"))
    mesh = build_lowpoly(item)
    verts, tris, _ = _arrays(mesh)
    oak = verts[tris[np.array(mesh.blocks) == "oak"]].reshape(-1, 3)
    foot = oak[oak[:, 1] == 2]
    assert foot[:, [0, 2]].min() == 3 and foot[:, [0, 2]].max() == 7  # the foot reaches the box's full width
    assert _area(mesh, "stone", (0, 1, 0)) == pytest.approx((10 - 2 * BEVEL) ** 2)


def test_spheres_and_carves_stay_unchamfered():
    sphere = _item({"sphere": {"center": [12, 12, 12], "radius": 6}, "block": "blue"}, grid=24)
    assert build_lowpoly(sphere) == build_lowpoly(sphere, **SHARP)
    carved = _item(_box(0, 0, 0, 9, 9, 9, "stone"), _box(3, 3, 0, 6, 6, 9, "air"))
    mesh, sharp = build_lowpoly(carved), build_lowpoly(carved, **SHARP)
    hole = (1, 0, 0)
    # only the outer face loses its rim strips; the hole's walls keep their full area
    assert _area(mesh, "stone", hole) - _area(sharp, "stone", hole) == pytest.approx((10 - 2 * BEVEL) ** 2 - 100)


def test_soft_box_items_still_look_like_their_blocks():
    assert _differing(BOX_ITEM) < 0.05


def test_a_cached_chamfer_fits_every_shape_that_shares_it():
    """Boxes of different sizes reuse one chamfer layout: the mesh must equal the one built from a cold cache."""
    item = _item(_box(1, 0, 2, 3, 6, 9, "oak"))
    clear_chamfer_layouts()
    cold = build_lowpoly(item)
    clear_chamfer_layouts()
    build_lowpoly(_item(_box(0, 0, 0, 12, 1, 4, "stone")))
    assert build_lowpoly(item) == cold


@pytest.mark.parametrize(
    ("warm", "item"),
    [
        (
            {"wedge": {"box": [0, 0, 0, 9, 3, 5], "low": "+x"}, "block": "stone"},
            {"wedge": {"box": [2, 0, 3, 6, 6, 8], "low": "+x"}, "block": "dark_red"},
        ),
        (
            {"cone": {"axis": "y", "center": [8, 8], "radius": 4, "from": 0, "to": 3}, "block": "stone"},
            {"cone": {"axis": "y", "center": [8, 8], "radius": 4, "from": 0, "to": 12}, "block": "green"},
        ),
    ],
)
def test_shapes_of_another_slope_do_not_share_a_chamfer(warm, item):
    clear_chamfer_layouts()
    cold = build_lowpoly(_item(item))
    clear_chamfer_layouts()
    build_lowpoly(_item(warm))
    assert build_lowpoly(_item(item)) == cold


def _top_area_with_a_block_on_its_edge(length: int) -> float:
    """A 10 x 3 x 4 slab with a wall `length` blocks long standing on its top front edge: the slab's top area."""
    item = _item(_box(0, 0, 0, 9, 2, 3, "oak"), _box(0, 3, 0, length - 1, 5, 0, "stone"))
    return _area(build_lowpoly(item), "oak", (0, 1, 0))


def test_an_edge_stays_sharp_only_where_most_of_it_is_pressed():
    open_front = (10 - 2 * BEVEL) * (4 - 2 * BEVEL)
    assert _top_area_with_a_block_on_its_edge(4) == pytest.approx(open_front)  # 40% covered: still an edge
    assert _top_area_with_a_block_on_its_edge(6) == pytest.approx(open_front + BEVEL * (10 - 2 * BEVEL))  # 60%


def test_the_chamfer_is_at_most_a_quarter_of_the_shortest_edge():
    mesh = build_lowpoly(_item(_box(4, 4, 4, 4, 4, 4)), bevel=0.4)
    assert _area(mesh, "red", (0, 1, 0)) == pytest.approx(0.5**2)


def test_a_notch_carved_from_an_edge_has_sharp_walls():
    """The notch's floor keeps its full width; only the stone's own vertical corner chamfers nick its two corners."""
    mesh = build_lowpoly(_item(_box(0, 0, 0, 9, 9, 9, "stone"), _box(0, 7, 0, 9, 9, 2, "air")), detail=0)
    verts, tris, normals = _arrays(mesh)
    up = normals[:, 1] > 0.999 * np.linalg.norm(normals, axis=1)
    floor = up & np.isclose(verts[tris][:, :, 1].mean(axis=1), 7)
    assert float(np.linalg.norm(normals[floor], axis=1).sum() / 2) == pytest.approx(10 * 3 - BEVEL**2)


def test_a_flat_ellipsoid_keeps_its_facets_unchamfered():
    item = _item({"sphere": {"center": [8, 6, 8], "radius": [6, 1, 5]}, "block": "green"})
    assert (
        build_lowpoly(item, detail=0) == build_lowpoly(item, **SHARP, detail=0)
        and len(build_lowpoly(item, detail=0).blocks) == 80
    )


def test_a_chamfer_keeps_the_count_of_faces_that_tells_boxes_from_round_parts():
    voxels = voxelize(_item(_box(2, 0, 3, 9, 4, 6)))
    (prim,) = lowpoly.build_prims(_item(_box(2, 0, 3, 9, 4, 6)), voxels, DETAILS[0], lowpoly._filled(voxels))
    assert len(prim.outer.normals) == 26 and prim.outer.facets == 6
    assert prim.outer.trimmed(1, 3.0, True).facets == 7


@pytest.mark.parametrize(
    "command",
    [
        {"cylinder": {"axis": "x", "center": [8, 8], "radius": 3, "from": 2, "to": 12}, "block": "oak"},
        {"cone": {"axis": "z", "center": [8, 8], "radius": 5, "from": 1, "to": 13}, "block": "green"},
        {"wedge": {"box": [2, 0, 3, 9, 5, 8], "low": "-z"}, "block": "dark_red"},
        {"line": {"from": [2, 3, 4], "to": [12, 9, 11], "radius": 1}, "block": "silver"},
    ],
)
def test_every_shape_is_a_closed_surface_facing_out(command):
    mesh = build_lowpoly(_item(command))
    verts, tris, normals = _arrays(mesh)
    directed = {(int(a), int(b)) for tri in tris for a, b in zip(tri, np.roll(tri, -1), strict=True)}
    assert all((b, a) in directed for a, b in directed)  # every edge is walked both ways: no gap, no flipped face
    centre = verts[np.unique(tris)].mean(axis=0)
    assert (np.einsum("ij,ij->i", normals, verts[tris].mean(axis=1) - centre) > 0).all()
    assert _volume(mesh) > 0


@pytest.mark.parametrize(
    "command",
    [
        {"sphere": {"center": [8, 8, 8], "radius": 1e6}, "block": "red"},
        {"sphere": {"center": [8, 8, 8], "radius": [1e6, 0.3, 1e6]}, "block": "red"},
        {"cylinder": {"axis": "y", "center": [8, 8], "radius": 1e6, "from": 0, "to": 3}, "block": "red"},
        {"cone": {"axis": "y", "center": [8, 8], "radius": 1e6, "from": 0, "to": 9}, "block": "red"},
        {"line": {"from": [0, 0, 0], "to": [300, 300, 300], "radius": 0.5}, "block": "red"},
        {"line": {"from": [-1000000, 4, 4], "to": [1000000, 4, 4], "radius": 1e6}, "block": "red"},
    ],
)
def test_a_huge_shape_costs_no_more_than_the_grid(command):
    start = time.perf_counter()
    mesh = build_lowpoly(_item(command))
    assert time.perf_counter() - start < 1.0 and mesh.blocks


# ---- the detail knob ---------------------------------------------------------------------------------------


MIXED = _item(
    _box(0, 0, 0, 15, 1, 15, "grass"),
    {"sphere": {"center": [6, 6, 6], "radius": 4}, "block": "pink"},
    {"cylinder": {"axis": "y", "center": [11, 11], "radius": 3, "from": 2, "to": 9}, "block": "white"},
    {"cone": {"axis": "y", "center": [11, 11], "radius": 3, "from": 10, "to": 13}, "block": "dark_red"},
    _box(2, 2, 11, 5, 4, 14, "oak"),
)


def test_the_default_is_the_chosen_level_and_level_zero_is_unchanged():
    assert DETAILS[0] == Detail() and build_lowpoly(MIXED) == build_lowpoly(MIXED, detail=DEFAULT_DETAIL)
    assert (Detail().bevel, Detail().bevel_segments, Detail().max_sides, Detail().max_frequency) == (BEVEL, 1, 16, 2)
    sphere = _item({"sphere": {"center": [12, 12, 12], "radius": 6}, "block": "blue"}, grid=24)
    assert DEFAULT_DETAIL == 3 and len(build_lowpoly(sphere, detail=0).blocks) == 80
    assert len(build_lowpoly(sphere).blocks) > 80  # the default level cuts round shapes finer


def test_a_higher_level_never_cuts_round_shapes_coarser():
    areas, reaches = np.linspace(0.5, 400, 800), np.linspace(0.5, 20, 400)
    for low, high in zip(DETAILS, DETAILS[1:], strict=False):
        assert all(high.sides(a) >= low.sides(a) for a in areas)
        assert all(high.frequency(r) >= low.frequency(r) for r in reaches)
        assert high.bevel_segments >= low.bevel_segments
        assert high.bevel_segments == 1 or low.bevel_segments == 1 or high.round_from <= low.round_from
    counts = [len(build_lowpoly(MIXED, detail=level).blocks) for level in range(len(DETAILS))]
    assert counts == sorted(counts) and counts[-1] > counts[0]


@pytest.mark.parametrize("level", range(1, len(DETAILS)))
def test_every_level_is_deterministic_and_keeps_the_blocks_picture(level):
    clear_chamfer_layouts()
    first = build_lowpoly(MIXED, detail=level)
    clear_chamfer_layouts()
    build_lowpoly(BOX_ITEM, detail=level)
    assert build_lowpoly(MIXED, detail=level) == first
    assert _differing(BOX_ITEM, detail=level) < 0.05


def test_finer_levels_use_finer_spheres_and_more_sides():
    sphere = _item({"sphere": {"center": [12, 12, 12], "radius": 6}, "block": "blue"}, grid=24)
    assert [len(build_lowpoly(sphere, detail=level).blocks) for level in range(4)] == [80, 180, 320, 320]
    wide = _item(
        {"cylinder": {"axis": "y", "center": [12, 12], "radius": 9, "from": 1, "to": 6}, "block": "oak"}, grid=24
    )
    for level, sides in ((0, 16), (1, 24)):
        _, _, normals = _arrays(build_lowpoly(wide, detail=level, **SHARP))
        upright = np.abs(normals[:, 1]) < 1e-9
        assert (
            len(
                {
                    tuple(n)
                    for n in np.round(normals[upright] / np.linalg.norm(normals[upright], axis=1)[:, None], 5).tolist()
                }
            )
            == sides
        )


def test_a_24_sided_prism_is_chamfered_too():
    wide = _item(
        {"cylinder": {"axis": "y", "center": [12, 12], "radius": 9, "from": 1, "to": 6}, "block": "oak"}, grid=24
    )
    _, _, normals = _arrays(build_lowpoly(wide, detail=1))
    unit = normals / np.linalg.norm(normals, axis=1)[:, None]
    assert np.isclose(np.abs(unit[:, 1]), 2**-0.5, atol=0.01).sum() == 2 * 24 * 2  # two rims of 24 strips


def test_a_rounded_level_rounds_long_edges_and_keeps_short_ones_flat():
    """Level 2 rounds edges of 2 blocks or more with two flats at 22.5 and 67.5 degrees; a 1-block edge keeps one."""
    tilts = {
        round(float(np.degrees(np.arccos(abs(d[1])))), 1)
        for d in _directions(build_lowpoly(_item(_box(2, 0, 3, 9, 4, 6)), detail=2))
    }
    assert {22.5, 67.5} <= tilts and 45.0 not in tilts
    rod = _item(_box(2, 0, 3, 2, 0, 3))
    assert 45.0 in {
        round(float(np.degrees(np.arccos(abs(d[1])))), 1) for d in _directions(build_lowpoly(rod, detail=2))
    }
