"""The gallery's list pictures: one item drawn as a still 3/4 view, in two looks (low-poly and plain blocks).

Shared by build.py (local drawing) and pipeline/modal_jobs/gallery_thumbs.py (drawing on Modal), so both give the
same pixels under the same file names. Needs the repo root on sys.path (for `worlds`) and numpy.

A job is a dict: {"name": thumb file name, "item": item.v1, "size": px, "salt": "", "cells": packed cells or None,
"want": ["poly", "blocks"]}. `cells` are only sent for bare blocks with no commands (TRELLIS); other items are
voxelised from their commands.
"""
import base64
import hashlib
import json
import struct
import zlib

import numpy as np
from worlds.items import render
from worlds.items.lowpoly import build_lowpoly
from worlds.items.mesh import Mesh, build_mesh
from worlds.items.voxels import voxelize

THUMB_VIEW = (40, 28)  # azimuth, elevation in degrees: a 3/4 view from the front right, a little above
THUMB_VERSION = "4"  # bump to redraw every cached thumbnail (4: low-poly detail level 3, the default since Dec 7)


def thumb_name(item: dict, size: int, salt: str = "") -> str:
    """thumbs/<hash>.png: the hash covers everything that shapes the picture, so a file is never stale."""
    return hashlib.sha1(f"{THUMB_VERSION}|{size}|{THUMB_VIEW}|{json.dumps(item, sort_keys=True)}{salt}".encode()).hexdigest()[:16] + ".png"


def block_name(name: str) -> str:
    """The blocks look sits beside the low-poly picture: <hash>.b.png."""
    return name.replace(".png", ".b.png")


def cells_salt(cells: dict) -> str:
    """Bare blocks have no commands, so the item alone does not tell them apart: their cells go in the names."""
    return hashlib.sha1(json.dumps(sorted(cells.items())).encode()).hexdigest()


def pack_cells(cells: dict) -> str:
    return base64.b64encode(zlib.compress(json.dumps([[*c, b] for c, b in cells.items()]).encode(), 6)).decode()


def unpack_cells(text: str) -> dict:
    return {(x, y, z): b for x, y, z, b in json.loads(zlib.decompress(base64.b64decode(text)))}


def item_mesh(item: dict, voxels, cells: dict) -> Mesh:
    """The low-poly mesh built from the item's commands and their voxels; bare blocks with no commands (TRELLIS)
    keep the voxel skin."""
    return build_lowpoly(item, voxels) if item["commands"] else build_mesh(cells, item["grid"])


def _png_rgba(image: np.ndarray) -> bytes:
    height, width, _ = image.shape
    rows = np.concatenate([np.zeros((height, 1), dtype=np.uint8), image.reshape(height, -1)], axis=1)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows.tobytes(), 9)) + chunk(b"IEND", b"")


def thumbnail(mesh, size: int, supersample: int = 3, margin: float = 0.06) -> bytes:
    """A 3/4 view of the mesh, framed to fit, as an RGBA PNG on a transparent ground (the page picks the backdrop);
    edges are smoothed by supersampling."""
    render.VIEWS["gallery"] = THUMB_VIEW
    canvas = size * supersample
    rgb, alpha = np.zeros((canvas * canvas, 3)), np.zeros(canvas * canvas)
    verts = np.asarray(mesh.verts, dtype=float)
    tris = np.asarray(mesh.tris, dtype=np.int64).reshape(-1, 3)
    right, up, toward = render._camera("gallery")
    cx, cy = verts @ right, verts @ up
    scale = canvas * (1 - 2 * margin) / max(np.ptp(cx), np.ptp(cy), 1e-6)
    sx = (cx - (cx.max() + cx.min()) / 2) * scale + canvas / 2
    sy = canvas / 2 - (cy - (cy.max() + cy.min()) / 2) * scale
    normals = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    lengths = np.linalg.norm(normals, axis=1)
    facing = (normals @ toward > 0) & (lengths > 0)
    colours = render._triangle_colours(mesh.blocks, normals / np.maximum(lengths, 1e-12)[:, None])[facing]
    tris = tris[facing]
    screen = np.stack([sx, sy], axis=1)[tris][:, [0, 2, 1]]
    depth = (verts @ toward)[tris][:, [0, 2, 1]]
    pixel, tri = render._rasterise(screen, depth, canvas)
    rgb[pixel], alpha[pixel] = colours[tri], 1
    rgb = rgb.reshape(size, supersample, size, supersample, 3).sum(axis=(1, 3))
    alpha = alpha.reshape(size, supersample, size, supersample).sum(axis=(1, 3))
    image = np.zeros((size, size, 4), dtype=np.uint8)
    image[..., :3] = np.clip(np.round(rgb / np.maximum(alpha, 1e-9)[..., None]), 0, 255)
    image[..., 3] = np.round(alpha / supersample**2 * 255)
    return _png_rgba(image)


def make_job(item: dict, size: int, salt: str, cells: dict | None, want: list[str]) -> dict:
    return {"name": thumb_name(item, size, salt), "item": item, "size": size, "salt": salt,
            "cells": pack_cells(cells) if salt and cells else None, "want": want}


_FACES = (  # (neighbour offset, the face's 4 corners as offsets from the block's low corner), wound outward
    ((1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
    ((-1, 0, 0), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
    ((0, 1, 0), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
    ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
    ((0, 0, 1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
    ((0, 0, -1), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
)


def cube_mesh(cells: dict) -> Mesh:
    """Plain blocks: two triangles per block face that touches empty space, coloured by its block (the Blocks look)."""
    verts, tris, blocks = [], [], []
    for (x, y, z), name in cells.items():
        for (dx, dy, dz), corners in _FACES:
            if (x + dx, y + dy, z + dz) in cells:
                continue
            k = len(verts)
            verts += [[x + cx, y + cy, z + cz] for cx, cy, cz in corners]
            tris += [k, k + 1, k + 2, k, k + 2, k + 3]
            blocks += [name, name]
    return Mesh(verts, tris, blocks)


def draw_job(job: dict) -> list[tuple[str, bytes]]:
    """[(file name, PNG bytes)] for each look the job wants; [] when the item has no blocks."""
    item, size, salt = job["item"], job["size"], job.get("salt", "")
    name = thumb_name(item, size, salt)
    if name != job["name"]:
        raise ValueError(f"name mismatch: job says {job['name']}, the item gives {name}")
    voxels, cells = None, unpack_cells(job["cells"]) if job.get("cells") else None
    if cells is None:
        voxels = voxelize(item)
        cells = voxels.cells
    if not cells:
        return []
    supersample = 2 if size > 300 else 3
    out = []
    if "poly" in job["want"]:
        out.append((name, thumbnail(item_mesh(item, voxels, cells), size, supersample)))
    if "blocks" in job["want"]:
        out.append((block_name(name), thumbnail(cube_mesh(cells), size, supersample)))
    return out
