"""Meshes for bare voxels without commands (a 3D generator's blocks; an item's own mesh is `worlds.items.lowpoly`):
a faceted skin (naive surface nets) or plain cubes. Both take `cells` ({(x, y, z): block}) on a grid of size n,
block (x, y, z) filling [x, x+1] x [y, y+1] x [z, z+1], and return a `Mesh` whose triangles wind outward and carry
the block they skin. Only the bounding box (plus one empty layer) is visited, vectorised with numpy.
"""

from dataclasses import dataclass

import numpy as np

from worlds.items.format import EMISSIVE, METALLIC, PALETTE

# The 12 edges of a unit cube as (corner a, corner b), corners as (dx, dy, dz) offsets.
_EDGES = tuple(
    (a, tuple(a[k] + (k == axis) for k in range(3)))
    for axis in range(3)
    for a in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1))
    if a[axis] == 0
)
# Cell offsets (in the two other axes, cyclic after the face axis) around an edge, counter-clockwise.
_RING = ((0, 0), (-1, 0), (-1, -1), (0, -1))
_KINDS = {**dict.fromkeys(METALLIC, "metal"), **dict.fromkeys(EMISSIVE, "glow")}


@dataclass
class Mesh:
    """Triangles over shared vertices: `tris` is flat (three vertex indices each), `blocks` is per triangle."""

    verts: list[list[float]]
    tris: list[int]
    blocks: list[str]


@dataclass
class _Solid:
    """The item's blocks as a padded int grid over its bounding box: 0 is empty, k is names[k - 1]."""

    grid: np.ndarray
    origin: np.ndarray
    names: list[str]


def _build_solid(cells: dict, n: int) -> _Solid:
    keys = np.array(list(cells), dtype=np.int64).reshape(-1, 3)
    if len(keys) and (keys.min() < 0 or keys.max() >= n):
        raise ValueError(f"a cell lies outside the 0..{n - 1} grid; voxelize clips to the grid before meshing")
    names = sorted(set(cells.values()))
    if not len(keys):
        return _Solid(np.zeros((1, 1, 1), dtype=np.int16), np.zeros(3, dtype=np.int64), names)
    origin = keys.min(axis=0) - 1
    grid = np.zeros(tuple(keys.max(axis=0) - origin + 2), dtype=np.int16)
    index = {name: k + 1 for k, name in enumerate(names)}
    local = keys - origin
    grid[local[:, 0], local[:, 1], local[:, 2]] = [index[cells[tuple(key)]] for key in keys.tolist()]
    return _Solid(grid, origin, names)


def _exposed_faces(solid: _Solid):
    """Yields (axis, sign, blocks) for every block face whose neighbour across `axis` in direction `sign` is empty."""
    filled = solid.grid > 0
    for axis in range(3):
        for sign in (1, -1):
            neighbour = np.roll(filled, -sign, axis=axis)
            yield axis, sign, np.argwhere(filled & ~neighbour)


def _pick_split(points: np.ndarray, axis: int, sign: int) -> np.ndarray:
    """Two triangles per quad (rows of 4 vertex positions): the shorter diagonal, unless it would flip a triangle."""
    p0, p1, p2, p3 = points[:, 0], points[:, 1], points[:, 2], points[:, 3]

    def facing(a, b, c):
        return sign * np.cross(b - a, c - a)[:, axis]

    ok_a = (facing(p0, p1, p2) > 0) & (facing(p0, p2, p3) > 0)
    ok_b = (facing(p0, p1, p3) > 0) & (facing(p1, p2, p3) > 0)
    shorter_b = np.linalg.norm(p1 - p3, axis=1) < np.linalg.norm(p0 - p2, axis=1)
    return ok_b & (shorter_b | ~ok_a)


def _assemble(verts: np.ndarray, quads: list[np.ndarray], splits: list[np.ndarray], owners: list[np.ndarray], names):
    if not quads:
        return Mesh([], [], [])
    quad = np.concatenate(quads)
    use_b = np.concatenate(splits)[:, None]
    first = np.where(use_b, quad[:, [0, 1, 3]], quad[:, [0, 1, 2]])
    second = np.where(use_b, quad[:, [1, 2, 3]], quad[:, [0, 2, 3]])
    tris = np.stack([first, second], axis=1).reshape(-1)
    owner = np.repeat(np.concatenate(owners), 2)
    return Mesh(np.round(verts, 3).tolist(), tris.tolist(), [names[k - 1] for k in owner.tolist()])


def build_mesh(cells: dict, n: int) -> Mesh:
    """The surface-nets skin: one vertex per dual cell that straddles the surface, one quad per exposed face.

    A dual cell's corners are the centres of 8 neighbouring blocks; its vertex is the mean of the midpoints of
    its edges that cross from solid to empty. Each quad is coloured by the solid block whose face it replaces.
    """
    solid = _build_solid(cells, n)
    filled = solid.grid > 0
    size = np.array(filled.shape) - 1
    corner = {
        (dx, dy, dz): filled[dx : dx + size[0], dy : dy + size[1], dz : dz + size[2]]
        for dx in (0, 1)
        for dy in (0, 1)
        for dz in (0, 1)
    }
    total = np.zeros((*size, 3))
    count = np.zeros(tuple(size))
    for a, b in _EDGES:
        crossing = corner[a] != corner[b]
        total += crossing[..., None] * ((np.array(a) + np.array(b)) / 2)
        count += crossing
    straddling = count > 0
    vertex_id = np.full(tuple(size), -1, dtype=np.int64)
    vertex_id[straddling] = np.arange(int(straddling.sum()))
    cell_pos = np.argwhere(straddling)
    verts = cell_pos + total[straddling] / count[straddling][:, None] + solid.origin + 0.5
    quads, splits, owners = [], [], []
    for axis, sign, blocks in _exposed_faces(solid):
        if not len(blocks):
            continue
        u, v = (axis + 1) % 3, (axis + 2) % 3
        edge = blocks.copy()
        if sign < 0:
            edge[:, axis] -= 1
        ring = []
        for du, dv in _RING:
            c = edge.copy()
            c[:, u] += du
            c[:, v] += dv
            ring.append(vertex_id[c[:, 0], c[:, 1], c[:, 2]])
        quad = np.stack(ring if sign > 0 else [ring[0], ring[3], ring[2], ring[1]], axis=1)
        quads.append(quad)
        splits.append(_pick_split(verts[quad], axis, sign))
        owners.append(solid.grid[blocks[:, 0], blocks[:, 1], blocks[:, 2]])
    return _assemble(verts, quads, splits, owners, solid.names)


def build_block_mesh(cells: dict, n: int) -> Mesh:
    """The blocks as cubes: two triangles per exposed block face, vertices at the face corners."""
    solid = _build_solid(cells, n)
    parts, quads, owners = [], [], []
    offset = 0
    for axis, sign, blocks in _exposed_faces(solid):
        if not len(blocks):
            continue
        u, v = (axis + 1) % 3, (axis + 2) % 3
        corners = []
        for du, dv in ((1, 1), (0, 1), (0, 0), (1, 0)):
            c = (blocks + solid.origin).astype(float)
            c[:, axis] += sign > 0
            c[:, u] += du
            c[:, v] += dv
            corners.append(c)
        if sign < 0:
            corners = [corners[0], corners[3], corners[2], corners[1]]
        parts.append(np.stack(corners, axis=1).reshape(-1, 3))
        quads.append(offset + np.arange(4 * len(blocks)).reshape(-1, 4))
        owners.append(solid.grid[blocks[:, 0], blocks[:, 1], blocks[:, 2]])
        offset += 4 * len(blocks)
    verts = np.concatenate(parts) if parts else np.zeros((0, 3))
    return _assemble(verts, quads, [np.zeros(len(q), dtype=bool) for q in quads], owners, solid.names)


def build_palette(names: list[str]) -> list[list[str]]:
    """The browser's palette for `names`: [name, hex, kind] each, kind "metal", "glow" or ""."""
    return [[name, PALETTE[name][0], _KINDS.get(name, "")] for name in names]


def mesh_to_json(mesh: Mesh) -> dict:
    """The browser's form: flat vertex and index arrays, a per-triangle index into `palette` ([name, hex, kind])."""
    names = sorted(set(mesh.blocks))
    index = {name: k for k, name in enumerate(names)}
    return {
        "v": [c for vert in mesh.verts for c in vert],
        "t": mesh.tris,
        "b": [index[name] for name in mesh.blocks],
        "palette": build_palette(names),
    }
