"""Item pictures without a browser or GPU: an orthographic z-buffer rasteriser over a Mesh, written as PNG.

Each view frames the item's bounding box with a margin, draws flat-shaded triangles at twice the output size
and averages down. `render_sheet` tiles the four VIEWS into one image for a vision critic.
"""

import math
import struct
import zlib

import numpy as np

from worlds.items.format import EMISSIVE, PALETTE
from worlds.items.mesh import Mesh

# name -> (azimuth from +x towards +z, elevation), degrees; the camera sits on that side looking at the item.
VIEWS = {"front": (45, 30), "back": (225, 30), "side": (90, 10), "top": (45, 80)}
SIZE = 384
SUPERSAMPLE = 2
MARGIN = 0.08
BACKGROUND = (0xE8, 0xEC, 0xF1)
LIGHT = np.array([0.35, 0.8, 0.5]) / np.linalg.norm([0.35, 0.8, 0.5])
AMBIENT = 0.45
SHEET_LINE = (0xC4, 0xCA, 0xD3)


def _rgb(hex_colour: str) -> tuple[int, int, int]:
    return tuple(int(hex_colour[k : k + 2], 16) for k in (1, 3, 5))


def encode_png(image: np.ndarray) -> bytes:
    """An 8-bit RGB PNG of an (h, w, 3) uint8 array."""
    height, width, _ = image.shape
    rows = np.concatenate([np.zeros((height, 1), dtype=np.uint8), image.reshape(height, -1)], axis=1)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
        + chunk(b"IEND", b"")
    )


def _camera(view: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit vectors (right, up, towards the camera) for a view name."""
    az, el = (math.radians(a) for a in VIEWS[view])
    toward = np.array([math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)])
    right = np.cross(-toward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    return right, np.cross(right, -toward), toward


def _triangle_colours(blocks: list[str], normals: np.ndarray) -> np.ndarray:
    """Flat-shaded RGB per triangle (floats 0..255); emissive blocks ignore the light."""
    names = sorted(set(blocks))
    lookup = {name: k for k, name in enumerate(names)}
    base = np.array([_rgb(PALETTE[name][0]) for name in names], dtype=float)
    glow = np.array([name in EMISSIVE for name in names])
    index = np.array([lookup[name] for name in blocks], dtype=np.int64)
    shade = AMBIENT + (1 - AMBIENT) * np.clip(normals @ LIGHT, 0, None)
    shade = np.where(glow[index], 1.0, shade)
    return base[index] * shade[:, None]


def _rasterise(screen: np.ndarray, depth: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Per triangle (rows of 3 screen points with positive signed area), the pixels it wins in the z-buffer.

    Returns (pixel index, triangle index) pairs, one per covered pixel. Every triangle's bounding box is
    expanded into candidate pixels at once, so the cost is numpy work over all candidates, not a Python loop.
    """
    low = np.clip(np.ceil(screen.min(axis=1) - 0.5), 0, size).astype(np.int64)
    high = np.clip(np.floor(screen.max(axis=1) - 0.5), -1, size - 1).astype(np.int64)
    width = np.maximum(high[:, 0] - low[:, 0] + 1, 0)
    count = width * np.maximum(high[:, 1] - low[:, 1] + 1, 0)
    tri = np.repeat(np.arange(len(screen)), count)
    if not len(tri):
        return np.zeros(0, dtype=np.int64), tri
    local = np.arange(len(tri)) - np.repeat(np.cumsum(count) - count, count)
    w = width[tri]
    px = low[tri, 0] + local % w + 0.5
    py = low[tri, 1] + local // w + 0.5
    a, b, c = screen[tri, 0], screen[tri, 1], screen[tri, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    w0 = (b[:, 0] - px) * (c[:, 1] - py) - (b[:, 1] - py) * (c[:, 0] - px)
    w1 = (c[:, 0] - px) * (a[:, 1] - py) - (c[:, 1] - py) * (a[:, 0] - px)
    w2 = area - w0 - w1
    eps = -1e-6 * np.abs(area)
    inside = (w0 >= eps) & (w1 >= eps) & (w2 >= eps) & (area > 0)
    tri, px, py, w0, w1, w2, area = (arr[inside] for arr in (tri, px, py, w0, w1, w2, area))
    z = (w0 * depth[tri, 0] + w1 * depth[tri, 1] + w2 * depth[tri, 2]) / area
    pixel = py.astype(np.int64) * size + px.astype(np.int64)
    nearest = np.full(size * size, -np.inf)
    np.maximum.at(nearest, pixel, z)
    wins = z >= nearest[pixel]
    return pixel[wins], tri[wins]


def _draw(mesh: Mesh, view: str, size: int) -> np.ndarray:
    """The view as an (size, size, 3) uint8 image."""
    canvas = size * SUPERSAMPLE
    image = np.empty((canvas * canvas, 3))
    image[:] = BACKGROUND
    if mesh.tris:
        verts = np.asarray(mesh.verts, dtype=float)
        tris = np.asarray(mesh.tris, dtype=np.int64).reshape(-1, 3)
        right, up, toward = _camera(view)
        low, high = verts.min(axis=0), verts.max(axis=0)
        corners = np.array(
            [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
        )
        cx, cy = corners @ right, corners @ up
        scale = canvas * (1 - 2 * MARGIN) / max(np.ptp(cx), np.ptp(cy), 1e-6)
        mid = np.array([(cx.max() + cx.min()) / 2, (cy.max() + cy.min()) / 2])
        sx = (verts @ right - mid[0]) * scale + canvas / 2
        sy = canvas / 2 - (verts @ up - mid[1]) * scale
        normals = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
        lengths = np.linalg.norm(normals, axis=1)
        facing = (normals @ toward > 0) & (lengths > 0)
        colours = _triangle_colours(mesh.blocks, normals / np.maximum(lengths, 1e-12)[:, None])[facing]
        tris = tris[facing]
        screen = np.stack([sx, sy], axis=1)[tris]
        # Flipping y makes camera-facing (counter-clockwise) triangles clockwise on screen; swap two corners back.
        screen = screen[:, [0, 2, 1]]
        depth = (verts @ toward)[tris][:, [0, 2, 1]]
        pixel, tri = _rasterise(screen, depth, canvas)
        image[pixel] = colours[tri]
    image = image.reshape(size, SUPERSAMPLE, size, SUPERSAMPLE, 3).mean(axis=(1, 3))
    return np.clip(np.round(image), 0, 255).astype(np.uint8)


def render_view(mesh: Mesh, view: str, size: int = SIZE) -> bytes:
    """One view (a key of VIEWS) of the mesh as a size x size PNG."""
    return encode_png(_draw(mesh, view, size))


def render_sheet(mesh: Mesh, size: int = SIZE) -> bytes:
    """The four VIEWS in a 2 x 2 grid (front, back on top; side, top below) as a 2*size PNG."""
    tiles = [_draw(mesh, view, size) for view in VIEWS]
    sheet = np.concatenate([np.concatenate(tiles[:2], axis=1), np.concatenate(tiles[2:], axis=1)], axis=0)
    sheet[size - 1 : size + 1, :] = SHEET_LINE
    sheet[:, size - 1 : size + 1] = SHEET_LINE
    return encode_png(sheet)
