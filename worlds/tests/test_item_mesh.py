"""Tests for the item mesher, the PNG renderer and the item page: closed outward skins, faithful pictures."""

import json
import struct
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worlds.items.format import PALETTE
from worlds.items.mesh import Mesh, build_block_mesh, build_mesh, mesh_to_json
from worlds.items.page import build_item_page
from worlds.items.render import BACKGROUND, SIZE, VIEWS, render_sheet, render_view


def _box(x0, y0, z0, x1, y1, z1, block="red") -> dict:
    return {(x, y, z): block for x in range(x0, x1 + 1) for y in range(y0, y1 + 1) for z in range(z0, z1 + 1)}


def _ball(centre: float, radius: float, n: int, block="blue") -> dict:
    return {
        (x, y, z): block
        for x in range(n)
        for y in range(n)
        for z in range(n)
        if (x - centre) ** 2 + (y - centre) ** 2 + (z - centre) ** 2 <= radius**2
    }


def _arrays(mesh: Mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts = np.array(mesh.verts, dtype=float)
    tris = np.array(mesh.tris).reshape(-1, 3)
    normals = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    return verts, tris, normals


def _signed_volume(mesh: Mesh) -> float:
    verts, tris, _ = _arrays(mesh)
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def _exposed_faces(cells: dict) -> int:
    steps = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    return sum((x + dx, y + dy, z + dz) not in cells for x, y, z in cells for dx, dy, dz in steps)


def _decode_png(data: bytes) -> np.ndarray:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, header = 8, b"", None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind, body = data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + length]
        assert struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0] == zlib.crc32(kind + body)
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    width, height, depth, colour_type = header[:4]
    assert (depth, colour_type) == (8, 2)
    raw = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(height, 1 + 3 * width)
    assert not raw[:, 0].any()
    return raw[:, 1:].reshape(height, width, 3)


# An L-shaped body with a post at one end: concave, and different seen from front and back.
ASYMMETRIC = {**_box(2, 0, 4, 25, 4, 12), **_box(20, 5, 4, 25, 16, 12, "blue"), **_box(4, 5, 7, 5, 9, 8, "yellow")}


def test_cube_mesh_is_closed_and_consistently_wound():
    mesh = build_mesh(_box(0, 0, 0, 2, 2, 2), 8)
    _, tris, _ = _arrays(mesh)
    edges = Counter((a, b) for t in tris.tolist() for a, b in zip(t, t[1:] + t[:1], strict=True))
    assert all(count == 1 and edges[(b, a)] == 1 for (a, b), count in edges.items())
    assert _signed_volume(mesh) > 0


@pytest.mark.parametrize(
    ("cells", "centre"), [(_box(3, 1, 2, 9, 5, 7), (6.5, 3.5, 5.0)), (_ball(15.5, 11, 32), (16, 16, 16))]
)
def test_every_triangle_faces_away_from_the_solid_on_convex_items(cells, centre):
    verts, tris, normals = _arrays(build_mesh(cells, 32))
    outward = verts[tris].mean(axis=1) - np.array(centre)
    assert (np.einsum("ij,ij->i", normals, outward) > 0).all()


def test_concave_item_encloses_positive_volume_close_to_its_blocks():
    volume = _signed_volume(build_mesh(ASYMMETRIC, 32))
    assert 0.85 * len(ASYMMETRIC) < volume <= len(ASYMMETRIC)


def test_block_mesh_faces_point_from_a_filled_block_to_an_empty_one():
    verts, tris, normals = _arrays(build_block_mesh(ASYMMETRIC, 32))
    unit = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    centroid = verts[tris].mean(axis=1)
    inside = {tuple(c) for c in np.floor(centroid - 0.5 * unit).astype(int).tolist()}
    outside = {tuple(c) for c in np.floor(centroid + 0.5 * unit).astype(int).tolist()}
    assert inside <= set(ASYMMETRIC) and not outside & set(ASYMMETRIC)


def test_two_facets_per_exposed_face():
    box = _box(2, 0, 1, 8, 3, 5)
    assert len(build_mesh(box, 16).tris) // 3 == 2 * 2 * (7 * 4 + 4 * 5 + 7 * 5)
    assert len(build_mesh(ASYMMETRIC, 32).blocks) == 2 * _exposed_faces(ASYMMETRIC)
    assert len(build_block_mesh(ASYMMETRIC, 32).blocks) == 2 * _exposed_faces(ASYMMETRIC)


def test_facets_take_the_block_they_skin():
    cells = {**_box(0, 0, 0, 3, 1, 3, "oak"), **_box(0, 2, 0, 3, 3, 3, "glow")}
    mesh = build_mesh(cells, 16)
    verts, tris, normals = _arrays(mesh)
    blocks = np.array(mesh.blocks)
    top, bottom = (
        normals[:, 1] > 0.9 * np.linalg.norm(normals, axis=1),
        normals[:, 1] < -0.9 * np.linalg.norm(normals, axis=1),
    )
    assert set(blocks[top]) == {"glow"} and set(blocks[bottom]) == {"oak"}
    assert set(mesh.blocks) == {"oak", "glow"}


def test_cells_outside_the_grid_are_refused():
    with pytest.raises(ValueError, match="outside"):
        build_mesh({(16, 0, 0): "red"}, 16)


def test_mesh_json_indexes_its_palette():
    mesh = build_mesh({**_box(0, 0, 0, 2, 2, 2, "gold"), **_box(3, 0, 0, 4, 1, 1, "glow")}, 16)
    data = mesh_to_json(mesh)
    assert len(data["v"]) == 3 * len(mesh.verts) and data["t"] == mesh.tris and len(data["b"]) == len(mesh.blocks)
    assert data["palette"] == [["glow", PALETTE["glow"][0], "glow"], ["gold", PALETTE["gold"][0], "metal"]]
    assert [data["palette"][k][0] for k in data["b"]] == mesh.blocks


def test_view_png_decodes_to_the_requested_size_with_background_corners():
    image = _decode_png(render_view(build_mesh(_box(4, 0, 4, 10, 6, 10), 16), "front"))
    assert image.shape == (SIZE, SIZE, 3)
    assert tuple(image[0, 0]) == BACKGROUND and tuple(image[-1, -1]) == BACKGROUND
    small = _decode_png(render_view(build_mesh(_box(4, 0, 4, 10, 6, 10), 16), "top", size=100))
    assert small.shape == (100, 100, 3)


def test_red_box_renders_red_in_the_middle():
    image = _decode_png(render_view(build_mesh(_box(4, 0, 4, 10, 6, 10), 16), "front")).astype(int)
    r, g, b = image[SIZE // 2 - 4 : SIZE // 2 + 4, SIZE // 2 - 4 : SIZE // 2 + 4].reshape(-1, 3).mean(axis=0)
    assert r > 90 and r > 2 * g and r > 2 * b


def test_glow_ignores_the_light():
    image = _decode_png(render_view(build_block_mesh(_box(4, 0, 4, 10, 6, 10, "glow"), 16), "side"))
    assert tuple(image[SIZE // 2, SIZE // 2]) == tuple(int(PALETTE["glow"][0][k : k + 2], 16) for k in (1, 3, 5))


def test_front_and_back_differ_on_an_asymmetric_item():
    mesh = build_mesh(ASYMMETRIC, 32)
    front, back = (_decode_png(render_view(mesh, view)).astype(int) for view in ("front", "back"))
    assert np.abs(front - back).mean() > 5


def test_sheet_tiles_the_four_views():
    mesh = build_mesh(ASYMMETRIC, 32)
    sheet = _decode_png(render_sheet(mesh))
    assert sheet.shape == (2 * SIZE, 2 * SIZE, 3)
    for k, view in enumerate(VIEWS):
        tile = sheet[(k // 2) * SIZE : (k // 2 + 1) * SIZE, (k % 2) * SIZE : (k % 2 + 1) * SIZE]
        alone = _decode_png(render_view(mesh, view))
        assert np.array_equal(tile[2:-2, 2:-2], alone[2:-2, 2:-2])


def test_empty_mesh_renders_background():
    image = _decode_png(render_view(Mesh([], [], []), "front", size=32))
    assert (image == np.array(BACKGROUND, dtype=np.uint8)).all()


def test_a_32_grid_view_renders_under_a_second():
    mesh = build_mesh({**_ball(15.5, 14, 32), **_box(0, 0, 0, 31, 2, 31, "grass")}, 32)
    assert len(mesh.blocks) > 7000
    start = time.perf_counter()
    render_view(mesh, "front")
    assert time.perf_counter() - start < 1.0


def test_page_embeds_meshes_and_blocks(tmp_path):
    cells = _box(0, 0, 0, 2, 1, 1, "oak")
    entry = {"title": "a </script> crate", "mesh": mesh_to_json(build_mesh(cells, 16)), "blocks": cells}
    out = tmp_path / "items.html"
    build_item_page([entry, {"title": "plain", "mesh": mesh_to_json(build_mesh(cells, 16))}], out)
    page = out.read_text()
    payload = page.split('<script type="application/json" id="items">')[1].split("</script>")[0]
    entries = json.loads(payload)
    assert entries[0]["title"] == "a </script> crate" and len(entries[0]["blocks"]["cells"]) == 4 * len(cells)
    assert entries[0]["blocks"]["palette"] == [["oak", PALETTE["oak"][0], ""]] and "blocks" not in entries[1]
    assert "three@0.160.0" in page and "buildBlocks" in page
