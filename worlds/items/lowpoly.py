"""An item's mesh from its commands: each command becomes one low-poly convex primitive sized to its blocks, with
its open sharp edges chamfered, and overwrites and air carving are resolved by clipping convex polygons against
the later primitives. Pure numpy, deterministic. `build_lowpoly(item, voxels=None) -> Mesh`; mesh space puts block
(x, y, z) at [x, x+1]^3.
"""

import functools
import itertools
import math
from dataclasses import dataclass, field, replace

import numpy as np

from worlds.items.mesh import Mesh
from worlds.items.voxels import AIR, AXIS_INDEX, GRID_MARGIN, WEDGE_SLOPES, voxelize

EPS = 1e-5
SLIVER = 3e-5  # a strip thinner than this is not worth a cut
WALL = 1e-4  # an air command's walls sit this far outside its region
COPLANAR = 2e-4  # two parallel faces this close share a plane (more than WALL: a wall and a decal on it do)
SIDE_STEPS = ((4.5, 4), (30.0, 8), (250.0, 12))  # a cross-section up to this many blocks has that many sides
MAX_SIDES = 16  # and a larger one this many
BEVEL = 0.15  # chamfer width (blocks) on both faces beside an open sharp edge of a solid primitive
SHARP_CORNER = 120.0  # degrees: an edge whose faces meet at less than this inside angle is chamfered
SMALL_SPHERE = 2.0  # largest semi-axis (blocks) up to which a sphere is a plain icosahedron
SCALE_LIMITS = (0.88, 1.18)  # how far volume calibration may stretch a sphere
PAINT_MAX = 1.0  # a decal lies at most this far under the surface it paints
PAINT_CLEAR = 0.05
PAINT_SHARE = 0.5  # share of a command's exposed block faces that must lie under a surface before it paints
PAINT_SIDE = 0.25  # and the share of one side's exposed faces before it paints on that side
CHAMFER_CACHE = 4096  # chamfer layouts kept, oldest dropped first (the probe corpus needs ~3,400; ~74% are hits)
_WAYS = ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1))

_chamfer_layouts = {}  # (normals, corner order, face sizes, cut edges, segments, rounded) -> `_chamfer_layout`


@dataclass(frozen=True)
class Detail:
    """How finely round shapes are cut and how edges are softened; `DETAILS` holds the levels."""

    side_steps: tuple = SIDE_STEPS  # (cross-section area in blocks up to which, sides of a prism or pyramid)
    max_sides: int = MAX_SIDES  # sides above the last step
    sphere_steps: tuple = ((SMALL_SPHERE, 1),)  # (largest semi-axis up to which, icosphere frequency)
    max_frequency: int = 2  # frequency above the last step: 1 is 20 faces, 2 is 80, 3 is 180, 4 is 320
    bevel: float = BEVEL
    bevel_segments: int = 1  # a flat chamfer, or a rounded edge of this many flats
    round_from: float = 0.0  # only edges at least this long (blocks) are rounded; shorter ones keep one flat

    def sides(self, area: float) -> int:
        return next((sides for limit, sides in self.side_steps if area <= limit), self.max_sides)

    def frequency(self, reach: float) -> int:
        return next((step for limit, step in self.sphere_steps if reach <= limit), self.max_frequency)


_FINE_SIDES = ((4.5, 4), (12.0, 8), (35.0, 12), (80.0, 16), (160.0, 20))
# Level 0 is the default; each higher level spends more triangles on round shapes and edges, never fewer. Means
# over the probe corpus: 813, 1056, 1229 and 1526 triangles per item, IoU and colour at or above level 0.
DETAILS = (
    Detail(),
    Detail(_FINE_SIDES, 24, ((1.5, 1), (3.0, 2)), 3, BEVEL, 2, 6.0),
    Detail(_FINE_SIDES, 24, ((1.5, 1), (2.5, 2), (5.0, 3)), 4, BEVEL, 2, 2.0),
    Detail(_FINE_SIDES, 24, ((1.5, 1), (2.0, 2), (3.5, 3)), 4, BEVEL, 3, 1.5),
)
DEFAULT_DETAIL = 3  # the lead's pick (Dec 7) after the blind level review: finest spheres, 3-flat rounded edges


# ---------------------------------------------------------------------------------------------------------
# Convex polyhedra
# ---------------------------------------------------------------------------------------------------------


def _newell(points):
    """Newell's normals of polygons (..., k, 3): each is twice the polygon's area long."""
    nxt = np.concatenate([points[..., 1:, :], points[..., :1, :]], axis=-2)
    return np.stack(
        [
            (points[..., 1] * nxt[..., 2] - points[..., 2] * nxt[..., 1]).sum(axis=-1),
            (points[..., 2] * nxt[..., 0] - points[..., 0] * nxt[..., 2]).sum(axis=-1),
            (points[..., 0] * nxt[..., 1] - points[..., 1] * nxt[..., 0]).sum(axis=-1),
        ],
        axis=-1,
    )


class Convex:
    """A convex polyhedron as face polygons (each (k, 3), counter-clockwise seen from outside) and one plane
    per face with normal . x <= offset inside. Given `normals`, the polygons are taken as already wound.
    `facets` counts the faces before any chamfer (what tells a round shape from a box); `smooth` marks an
    icosphere, which has no sharp edge to chamfer."""

    def __init__(self, polygons, normals=None, *, facets: int | None = None, smooth: bool = False):
        self.smooth = smooth
        if normals is not None:
            self.polygons, self.normals = list(polygons), normals
            self.offsets = np.einsum("ij,ij->i", normals, np.array([pts[0] for pts in self.polygons]))
            self._finish(facets)
            return
        centre = np.concatenate(polygons).mean(axis=0)
        by_size = {}
        for pts in polygons:
            by_size.setdefault(len(pts), []).append(pts)
        self.polygons, normals, offsets = [], [], []
        for group in by_size.values():
            points = np.array(group)
            normal = _newell(points)
            length = np.linalg.norm(normal, axis=1)
            real = length > 1e-9
            points, normal = points[real], normal[real] / length[real, None]
            inward = np.einsum("ij,ij->i", normal, points.mean(axis=1) - centre) < 0
            points[inward] = points[inward, ::-1]
            normal[inward] *= -1
            self.polygons += list(points)
            normals.append(normal)
            offsets.append(np.einsum("ij,ij->i", normal, points[:, 0]))
        self.normals, self.offsets = np.concatenate(normals), np.concatenate(offsets)
        self._finish(facets)

    def _finish(self, facets: int | None):
        self.planes = np.concatenate([self.normals, self.offsets[:, None]], axis=1).tolist()
        points = np.concatenate(self.polygons)
        self.low, self.high = points.min(axis=0), points.max(axis=0)
        self.facets = len(self.normals) if facets is None else facets

    def faces(self, flip=False):
        return [pts[::-1] if flip else pts for pts in self.polygons]

    def trimmed(self, axis: int, value: float, keep_below: bool) -> "Convex":
        """This polyhedron cut by the plane x[axis] = value, with the cut capped."""
        sign = 1.0 if keep_below else -1.0
        kept, rim = [], []
        for pts in self.polygons:
            side = sign * (pts[:, axis] - value)
            if side.max() <= EPS:
                kept.append(pts)
                continue
            if side.min() >= -EPS:
                continue
            inside, _ = _cut(pts.tolist(), side.tolist())
            if inside is not None:
                kept.append(np.array(inside))
                rim += [p for p in inside if abs(p[axis] - value) < 1e-9]
        if len(rim) < 3 or not kept:
            return self
        rim = np.array(rim)
        u, v = (axis + 1) % 3, (axis + 2) % 3
        mid = rim.mean(axis=0)
        order = np.argsort(np.arctan2(rim[:, v] - mid[v], rim[:, u] - mid[u]), kind="stable")
        rim = rim[order]
        keep = np.ones(len(rim), dtype=bool)
        keep[1:] = np.linalg.norm(rim[1:] - rim[:-1], axis=1) > 1e-7
        return Convex(kept + [rim[keep]], facets=self.facets + 1, smooth=self.smooth)


def _box(low, high) -> Convex:
    (x0, y0, z0), (x1, y1, z1) = low, high
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=float)
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    return Convex([v[f] for f in faces])


def _extrude(base, offset) -> Convex:
    """A prism: the polygon `base` (k, 3) swept by `offset`."""
    top = base + offset
    k = len(base)
    sides = [np.array([base[a], base[(a + 1) % k], top[(a + 1) % k], top[a]]) for a in range(k)]
    return Convex([base, top, *sides])


def _pyramid(base, apex) -> Convex:
    k = len(base)
    return Convex([base] + [np.array([base[a], base[(a + 1) % k], apex]) for a in range(k)])


def _ring(area: float, k: int) -> np.ndarray:
    """A regular polygon (k, 2) of that area with flats facing the two axes (k a multiple of 4)."""
    radius = math.sqrt(2 * area / (k * math.sin(2 * math.pi / k)))
    angle = math.pi / k + 2 * math.pi * np.arange(k) / k
    return radius * np.stack([np.cos(angle), np.sin(angle)], axis=1)


def _polygon_area(ring) -> float:
    """Area of a polygon (k, 2)."""
    nxt = np.roll(ring, -1, axis=0)
    return 0.5 * abs(float((ring[:, 0] * nxt[:, 1] - ring[:, 1] * nxt[:, 0]).sum()))


def _build_icospheres():
    """[(unit vertices, triangles, volume)] for the icosahedron and its once-subdivided 80-face sphere.

    The icosahedron stands with an edge on top, so it mirrors in all three coordinate planes.
    """
    phi = (1 + 5**0.5) / 2
    verts = [(0, s, t * phi) for s in (-1, 1) for t in (-1, 1)]
    verts += [(s, t * phi, 0) for s in (-1, 1) for t in (-1, 1)]
    verts += [(t * phi, 0, s) for s in (-1, 1) for t in (-1, 1)]
    verts = np.array(verts, dtype=float)
    verts /= np.linalg.norm(verts[0])
    gaps = np.linalg.norm(verts[:, None] - verts[None], axis=2)
    near = gaps < np.sort(gaps[0])[1] * 1.01
    faces = [
        (a, b, c)
        for a in range(12)
        for b in range(a + 1, 12)
        for c in range(b + 1, 12)
        if near[a, b] and near[b, c] and near[a, c]
    ]
    points, index, fine = [tuple(v) for v in verts], {}, []

    def mid(a, b):
        key = (min(a, b), max(a, b))
        if key not in index:
            m = verts[a] + verts[b]
            index[key] = len(points)
            points.append(tuple(m / np.linalg.norm(m)))
        return index[key]

    for a, b, c in faces:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        fine += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    out = []
    for v, f in ((verts, faces), (np.array(points), fine)):
        tri = np.array(Convex([v[list(face)] for face in f]).polygons)
        volume = float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6)
        out.append((tri, volume))
    return out


_ICO = _build_icospheres()


@functools.cache
def _icosphere(frequency: int) -> tuple[np.ndarray, float]:
    """(unit triangles (f, 3, 3), volume) of the icosahedron with each face cut into frequency^2 triangles."""
    if frequency <= 2:
        return _ICO[frequency - 1]
    n = frequency
    lattice = [(i, j) for i in range(n + 1) for j in range(n + 1 - i)]
    cells = [((i, j), (i + 1, j), (i, j + 1)) for i, j in lattice if i + j < n]
    cells += [((i + 1, j), (i + 1, j + 1), (i, j + 1)) for i, j in lattice if i + j < n - 1]
    tris = []
    for a, b, c in _ICO[0][0]:
        for cell in cells:
            corners = np.array([a + (b - a) * i / n + (c - a) * j / n for i, j in cell])
            tris.append(corners / np.linalg.norm(corners, axis=1)[:, None])
    tri = np.array(Convex(tris).polygons)
    return tri, float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6)


def _ellipsoid(centre, semi, frequency) -> Convex:
    return Convex(list(_icosphere(frequency)[0] * semi + centre), smooth=True)


def _around(points, normal) -> np.ndarray:
    """The order that walks points (k, 3) lying in a plane with that normal around their centre."""
    mid = points.mean(axis=0)
    first = points[np.argmax(np.linalg.norm(points - mid, axis=1))] - mid
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    return np.argsort(np.arctan2((points - mid) @ second, (points - mid) @ first), kind="stable")  # counter-clockwise


def _edges(rings) -> dict:
    """Each edge (corner a, corner b with a < b) of faces given as rings of corner ids -> the faces it bounds."""
    edges = {}
    for face, ring in enumerate(rings):
        for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
            edges.setdefault((min(a, b), max(a, b)), []).append(face)
    return edges


def _open_edges(points, rings, normals, offsets, edges, filled) -> tuple:
    """The edges sharper than SHARP_CORNER that the voxels show as edges: on both faces, the blocks just outside
    the face along the edge are mostly empty. An edge pressed against another part stays sharp, so no chamfer
    opens a seam between two parts that the blocks show as one surface. `filled` is the grid padded by one."""
    sharp = math.cos(math.radians(180 - SHARP_CORNER))
    found = [
        (edge, faces)
        for edge, faces in edges.items()
        if len(faces) == 2 and normals[faces[0]] @ normals[faces[1]] <= sharp
    ]
    if not found:
        return ()
    axes = np.argmax(np.abs(normals), axis=1)
    planes = offsets * np.sign(normals[np.arange(len(axes)), axes])
    on_grid = (np.abs(normals).max(axis=1) > 1 - 1e-9) & (np.abs(planes - np.round(planes)) < 1e-6)
    sides = [(k, edge, face) for k, (edge, faces) in enumerate(found) for face in faces if on_grid[face]]
    blocked = np.zeros(len(found), dtype=bool)
    if sides:
        which = np.array([k for k, _, _ in sides])
        start = points[[edge[0] for _, edge, _ in sides]]
        along = points[[edge[1] for _, edge, _ in sides]] - start
        normal = normals[[face for _, _, face in sides]]
        inward = np.cross(normal, along)
        inward /= np.linalg.norm(inward, axis=1)[:, None]
        centre = np.array([points[rings[face]].mean(axis=0) for _, _, face in sides])
        inward *= np.where(np.einsum("ij,ij->i", centre - start, inward) < 0, -1.0, 1.0)[:, None]
        steps = np.maximum(np.round(np.linalg.norm(along, axis=1)).astype(np.int64), 1)
        # one probe per block of the edge, but only where the edge crosses the padded grid: the rest is empty
        offset = start + 0.5 * inward + 0.5 * normal
        with np.errstate(divide="ignore", invalid="ignore"):
            near = (-1 - offset) / along
            far = (filled.shape[0] - 1 - offset) / along
        flat = np.abs(along) < 1e-12
        inside = ((offset >= -1) & (offset <= filled.shape[0] - 1)) | ~flat
        enter = np.where(flat, 0.0, np.minimum(near, far)).max(axis=1).clip(0, 1)
        leave = np.where(flat, 1.0, np.maximum(near, far)).min(axis=1).clip(0, 1)
        first = np.floor(enter * steps).astype(np.int64)
        count = np.where(inside.all(axis=1), np.minimum(np.ceil(leave * steps).astype(np.int64), steps) - first, 0)
        count = np.maximum(count, 0)
        side = np.repeat(np.arange(len(sides)), count)
        t = (first[side] + np.arange(len(side)) - np.repeat(np.cumsum(count) - count, count) + 0.5) / steps[side]
        probe = offset[side] + t[:, None] * along[side]
        cell = np.clip(np.floor(probe).astype(np.int64) + 1, 0, filled.shape[0] - 1)
        share = np.bincount(side, filled[cell[:, 0], cell[:, 1], cell[:, 2]], minlength=len(sides)) / steps
        blocked[which[share >= 0.5]] = True
    return tuple(edge for (edge, _), shut in zip(found, blocked.tolist(), strict=True) if not shut)


def _chamfer_layout(normals, offsets, keys, rings, edges, cut, width: float, segments: int, rounded: tuple):
    """The faces of a convex (`normals`, `offsets`, corners `keys`, faces as `rings` of corner ids, `edges` from
    `_edges`) with the edges in `cut` chamfered `width` wide on both faces (one flat, or for the edges in
    `rounded` `segments` flats on the arc that meets both faces there), and every corner whose three edges were all cut cut too. Returns (old corner per point, offset from it / width, points per face, outward normal
    per face), the faces' points listed one face after another.

    The new points lie near the old corners: each triple of the planes through an old corner (its faces, its
    edges' cuts, its own cut) is solved and kept where it lies inside every plane. All cuts move linearly with
    `width`, so the offsets only depend on the normals, the corners' order and `cut`.
    """
    faces_at, step = [[] for _ in keys], {}
    for face, ring in enumerate(rings):
        for j, vertex in enumerate(ring):
            faces_at[vertex].append(face)
            step[face, vertex] = (ring[j - 1], ring[(j + 1) % len(ring)])
    planes_n, planes_d, extra_at, cut_edges = [], [], [[] for _ in keys], [0] * len(keys)
    for a, b in cut:
        n0, n1 = normals[edges[a, b]]
        cos = float(n0 @ n1)
        angle = math.acos(max(-1.0, cos))
        flats = segments if (a, b) in rounded else 1
        if flats == 1:
            normal = (n0 + n1) / np.linalg.norm(n0 + n1)
            planes_n.append(normal)
            planes_d.append(float(normal @ keys[a]) - width * math.sin(angle / 2))
        else:
            # chords of the arc of radius r that touches both faces `width` from the edge
            radius = width / math.tan(angle / 2)
            centre = keys[a] - radius * (n0 + n1) / (1 + cos)
            for k in range(flats):
                mid = angle * (k + 0.5) / flats
                normal = (math.sin(angle - mid) * n0 + math.sin(mid) * n1) / math.sin(angle)
                planes_n.append(normal)
                planes_d.append(float(normal @ centre) + radius * math.cos(angle / (2 * flats)))
        for vertex in (a, b):
            extra_at[vertex] += range(len(normals) + len(planes_d) - flats, len(normals) + len(planes_d))
            cut_edges[vertex] += 1
    for vertex, faces in enumerate(faces_at):
        if len(faces) == 3 and cut_edges[vertex] == 3:
            normal = normals[faces].sum(axis=0)
            normal /= np.linalg.norm(normal)
            reach = []
            for face in faces:
                before, after = (keys[k] - keys[vertex] for k in step[face, vertex])
                before, after = before / np.linalg.norm(before), after / np.linalg.norm(after)
                sine = max(float(np.linalg.norm(np.cross(before, after))), 1e-9)
                reach.append(float(normal @ (keys[vertex] + width * (before + after) / sine)))
            planes_n.append(normal)
            planes_d.append(max(reach))
            extra_at[vertex].append(len(normals) + len(planes_d) - 1)
    all_n = np.concatenate([normals, np.array(planes_n)])
    all_d = np.concatenate([offsets, np.array(planes_d)])
    origin, triples = [], []
    for vertex, extra in enumerate(extra_at):
        for triple in itertools.combinations(faces_at[vertex] + extra, 3) if extra else ():
            origin.append(vertex)
            triples.append(triple)
    matrices = all_n[np.array(triples)]
    solvable = np.abs(np.linalg.det(matrices)) > 1e-9
    solved = np.linalg.solve(matrices[solvable], all_d[np.array(triples)][solvable][..., None])[..., 0]
    untouched = [k for k, extra in enumerate(extra_at) if not extra]
    origin = np.array(untouched + np.array(origin)[solvable].tolist(), dtype=np.int64)
    points = np.concatenate([keys[untouched], solved])
    inside = (points @ all_n.T - all_d).max(axis=1) <= 1e-5
    points, origin = points[inside], origin[inside]
    # four planes through one point (two rim cuts meeting a side edge) solve to copies a rounding error apart
    close = np.linalg.norm(points[:, None] - points[None], axis=2) < 1e-4
    first = ~np.tril(close, -1).any(axis=1)
    points, origin = points[first], origin[first]
    on = np.abs(points @ all_n.T - all_d) < 1e-5
    shifts = np.round((points - keys[origin]) / width, 6)  # rounded: the same for every shape that shares them
    rank = np.lexsort((*shifts.T[::-1], origin))  # an order fixed by the layout's key, not by this shape's size
    place = np.empty(len(rank), dtype=np.int64)
    place[rank] = np.arange(len(rank))
    picks, kept = [], []
    for j in range(len(all_d)):
        pick = np.flatnonzero(on[:, j])
        if len(pick) >= 3:
            pick = pick[_around(points[pick], all_n[j])]
            picks.append(np.roll(pick, -int(np.argmin(place[pick]))))  # every shape sharing it fans the same way
            kept.append(j)
    pick = np.concatenate(picks)
    return origin[pick], shifts[pick], [len(k) for k in picks], np.round(all_n[kept], 12)


def _chamfered(convex: Convex, width: float, filled: np.ndarray, segments: int, round_from: float) -> Convex:
    """`convex` with its open edges (`_open_edges`) chamfered `width` wide (`_chamfer_layout`), the width at
    most a quarter of the shortest edge so every cut stays near its own corner. Layouts are cached in a frame
    fixed to the shape, so boxes, and rods of one cross-section whatever their slant, share them."""
    normals = convex.normals
    crossing = np.flatnonzero(np.abs(normals @ normals[0]) < 0.9)
    if not len(crossing):
        return convex  # a flat sliver
    across = normals[crossing[0]] - (normals[crossing[0]] @ normals[0]) * normals[0]
    across /= np.linalg.norm(across)
    frame = np.array([across, normals[0], np.cross(across, normals[0])])
    sizes = [len(pts) for pts in convex.polygons]
    points = np.concatenate(convex.polygons)
    _, first, ids = np.unique(np.round(points @ frame.T, 6), axis=0, return_index=True, return_inverse=True)
    ids = ids.reshape(-1).tolist()
    starts = np.cumsum([0] + sizes[:-1]).tolist()
    rings = [ids[start : start + size] for start, size in zip(starts, sizes, strict=True)]
    edges = _edges(rings)
    corners = points[first]
    pairs = np.array(list(edges))
    width = min(width, 0.25 * float(np.linalg.norm(corners[pairs[:, 0]] - corners[pairs[:, 1]], axis=1).min()))
    cut = _open_edges(corners, rings, normals, convex.offsets, edges, filled) if width >= 1e-3 else ()
    if not cut:
        return convex
    turned = normals @ frame.T
    lengths = {edge: float(np.linalg.norm(corners[edge[0]] - corners[edge[1]])) for edge in cut}
    rounded = tuple(edge for edge in cut if segments > 1 and lengths[edge] >= round_from - 1e-6)
    key = (np.round(turned, 6).tobytes(), tuple(ids), tuple(sizes), cut, segments, rounded)
    layout = _chamfer_layouts.get(key)
    if layout is None:
        if len(_chamfer_layouts) >= CHAMFER_CACHE:
            del _chamfer_layouts[next(iter(_chamfer_layouts))]
        layout = _chamfer_layout(
            turned, convex.offsets, corners @ frame.T, rings, edges, cut, width, segments, rounded
        )
        _chamfer_layouts[key] = layout
    origin, shifts, counts, turned_normals = layout
    moved = corners[origin] + width * shifts @ frame
    return Convex(np.split(moved, np.cumsum(counts)[:-1]), turned_normals @ frame, facets=convex.facets)


def clear_chamfer_layouts() -> None:
    """Empties the chamfer layout cache (meshes never depend on what it holds; tests prove that with it)."""
    _chamfer_layouts.clear()


# ---------------------------------------------------------------------------------------------------------
# Commands -> primitives, sized so each has the volume (or cross-section) of its own blocks
# ---------------------------------------------------------------------------------------------------------


@dataclass
class Prim:
    index: int
    block: str
    air: bool
    kind: str
    outer: Convex
    inner: Convex | None = None
    paint: list = field(default_factory=list)  # extra regions that recolour earlier faces instead of removing them


def _bounds(mask, firsts):
    """Inclusive block bounds (low, high) of a boolean grid whose axes start at `firsts`."""
    low, high = [], []
    for axis, first in enumerate(firsts):
        along = np.flatnonzero(mask.any(axis=tuple(k for k in range(mask.ndim) if k != axis)))
        low.append(first + int(along[0]))
        high.append(first + int(along[-1]))
    return low, high


def _span(low: float, high: float, grid: int) -> tuple[np.ndarray, bool]:
    """The integers from floor(low) to ceil(high) inside voxelize's window around the grid, and whether the window
    cut any off: a shape is only counted block by block there, so a huge one costs no more than the grid."""
    first, last = math.floor(low), math.ceil(high)
    start, stop = max(first, -GRID_MARGIN), min(last, grid - 1 + GRID_MARGIN)
    return np.arange(start, stop + 1), (start, stop) != (first, last)


def _disc(a: float, b: float, radius: float, hollow: bool, grid: int):
    """(blocks in one layer of voxelize's disc, blocks left without its 1-block rim, low (p, q), high (p, q)); a disc
    the window cuts is sized by its area instead."""
    reach = radius + 0.5
    (p, cut_p), (q, cut_q) = _span(a - reach, a + reach, grid), _span(b - reach, b + reach, grid)
    mask = (p[:, None] - a) ** 2 + (q[None, :] - b) ** 2 < reach * reach - 1e-9
    if not mask.any():
        return 1.0, 0.0, [math.floor(a), math.floor(b)], [math.ceil(a), math.ceil(b)]
    low, high = _bounds(mask, (int(p[0]), int(q[0])))
    if cut_p or cut_q:
        return math.pi * reach**2, math.pi * max(reach - 1, 0) ** 2 if hollow else 0.0, low, high
    core = 0.0
    if hollow:
        pad = np.pad(mask, 1)
        core = float((pad[1:-1, 1:-1] & pad[2:, 1:-1] & pad[:-2, 1:-1] & pad[1:-1, 2:] & pad[1:-1, :-2]).sum())
    return float(mask.sum()), core, low, high


def _axis_frame(axis: int):
    others = [k for k in range(3) if k != axis]
    u, v, w = np.zeros(3), np.zeros(3), np.zeros(3)
    u[others[0]], v[others[1]], w[axis] = 1, 1, 1
    return u, v, w, others


def _round_prims(spec, taper, hollow, detail: Detail, grid: int):
    """(outer, inner, own low, own high) for a cylinder or a cone."""
    axis = AXIS_INDEX[spec["axis"]]
    u, v, w, others = _axis_frame(axis)
    start, end = spec["from"], spec["to"]
    low, high = min(start, end), max(start, end) + 1
    length = abs(end - start)
    centre = u * (spec["center"][0] + 0.5) + v * (spec["center"][1] + 0.5)
    area, core, disc_low, disc_high = _disc(*spec["center"], spec["radius"], hollow and not taper, grid)
    own_low, own_high = [0, 0, 0], [0, 0, 0]
    own_low[axis], own_high[axis] = low, high - 1
    for k in range(2):
        own_low[others[k]], own_high[others[k]] = disc_low[k], disc_high[k]
    sides = detail.sides(area)
    ring = _ring(area, sides)
    if taper and length:
        base_at, apex_at = (low, high) if end > start else (high, low)
        base = centre + w * base_at + ring[:, :1] * u + ring[:, 1:] * v
        return _pyramid(base, centre + w * apex_at), None, own_low, own_high
    outer = _extrude(centre + w * low + ring[:, :1] * u + ring[:, 1:] * v, w * (high - low))
    inner = None
    if core > 0:
        # the hole runs one block past both ends, so the tube's end faces are never mistaken for its wall
        ring = _ring(core, sides)
        inner = _extrude(centre + w * (low - 1) + ring[:, :1] * u + ring[:, 1:] * v, w * (high - low + 2))
    return outer, inner, own_low, own_high


def _sphere_prims(spec, hollow, detail: Detail, grid: int):
    radius = spec["radius"]
    radii = np.array(radius if isinstance(radius, list) else [radius] * 3, dtype=float)
    reach = radii + 0.5
    centre = np.array(spec["center"], dtype=float)
    spans = [_span(c - t, c + t, grid) for c, t in zip(centre, reach, strict=True)]
    grids = [values for values, _ in spans]
    if not all(len(values) for values in grids):
        return None
    firsts = [int(values[0]) for values in grids]
    x, y, z = np.meshgrid(*grids, indexing="ij", sparse=True)
    inside = ((x - centre[0]) / reach[0]) ** 2 + ((y - centre[1]) / reach[1]) ** 2 + (
        (z - centre[2]) / reach[2]
    ) ** 2 < 1 - 1e-9
    if not inside.any():
        return None
    low, high = _bounds(inside, firsts)
    flat = [k for k in range(3) if low[k] == high[k]]
    cut = any(clipped for _, clipped in spans)  # then sized by the ellipsoid's volume or the plate's area
    if flat and inside.sum() > 1:
        # one layer of blocks: a plate with the ellipse's outline, so a patch drawn into a surface stays flush
        axis = flat[0]
        u, v, w, others = _axis_frame(axis)
        count = math.pi * float(reach[others].prod()) if cut else float(inside.sum())
        ring = _ring(1.0, detail.sides(count)) * reach[others]
        ring *= math.sqrt(count / _polygon_area(ring))
        base = u * (centre[others[0]] + 0.5) + v * (centre[others[1]] + 0.5) + w * low[axis]
        return _extrude(base + ring[:, :1] * u + ring[:, 1:] * v, w), None, low, high
    frequency = detail.frequency(float(reach.max()))
    count = 4 / 3 * math.pi * float(reach.prod()) if cut else float(inside.sum())
    scale = (count / (_icosphere(frequency)[1] * reach.prod())) ** (1 / 3)
    scale = min(max(scale, SCALE_LIMITS[0]), SCALE_LIMITS[1])
    outer = _ellipsoid(centre + 0.5, reach * scale, frequency)
    inner = None
    if hollow and reach.min() - 1 >= 0.5:
        inner = _ellipsoid(centre + 0.5, (reach - 1) * scale, frequency)
    return outer, inner, low, high


def _wedge_prim(spec):
    corners = spec["box"]
    lows = np.array([min(corners[k], corners[k + 3]) for k in range(3)], dtype=float)
    highs = np.array([max(corners[k], corners[k + 3]) for k in range(3)], dtype=float) + 1
    own = lows.astype(int).tolist(), (highs - 1).astype(int).tolist()
    axis, low_is_high = WEDGE_SLOPES[spec["low"]]
    run, rise = highs[axis] - lows[axis] - 1, highs[1] - lows[1] - 1
    if run <= 0 or rise <= 0:
        return _box(lows, highs), None, *own
    lip = min(1.0, max(0.0, 1 - 0.5 * rise / run))
    low_at, high_at = (highs[axis], lows[axis]) if low_is_high else (lows[axis], highs[axis])
    profile = [(low_at, lows[1]), (high_at, lows[1]), (high_at, highs[1])]
    if lip > 0.05:
        profile.append((low_at, lows[1] + lip))
    width = 2 - axis
    base = np.zeros((len(profile), 3))
    base[:, axis] = [p[0] for p in profile]
    base[:, 1] = [p[1] for p in profile]
    base[:, width] = lows[width]
    offset = np.zeros(3)
    offset[width] = highs[width] - lows[width]
    return _extrude(base, offset), None, *own


def _line_prim(spec, detail: Detail, grid: int):
    start, end = np.array(spec["from"], dtype=float), np.array(spec["to"], dtype=float)
    reach = spec["radius"] + 0.5
    direction = end - start
    length = float(np.linalg.norm(direction))
    if length == 0:
        return _sphere_prims({"center": list(start), "radius": spec["radius"]}, False, detail, grid)
    spans = [_span(min(s, e) - reach, max(s, e) + reach, grid) for s, e in zip(start, end, strict=True)]
    grids = [values for values, _ in spans]
    if not all(len(values) for values in grids):
        return None
    firsts = [int(values[0]) for values in grids]
    x, y, z = np.meshgrid(*grids, indexing="ij", sparse=True)
    t = ((x - start[0]) * direction[0] + (y - start[1]) * direction[1] + (z - start[2]) * direction[2]) / length**2
    along = t
    overhang = 0.5 / length
    slab = (t > -overhang + 1e-9) & (t < 1 + overhang - 1e-9)
    t = np.clip(t, 0, 1)
    dist2 = (
        (x - start[0] - t * direction[0]) ** 2
        + (y - start[1] - t * direction[1]) ** 2
        + (z - start[2] - t * direction[2]) ** 2
    )
    rod = slab & (dist2 < (reach - 1e-9) ** 2)
    if not rod.any():
        return None
    if any(clipped for _, clipped in spans):
        # the window holds only part of the rod: its blocks per unit of the length that lies inside
        seen = np.broadcast_to(along, rod.shape)[rod]
        area = max(float(rod.sum()) / ((seen.max() - seen.min()) * length + 1), 1.0)
    else:
        area = max(float(rod.sum()) / (length + 1), 1.0)
    w = direction / length
    aligned = np.flatnonzero(np.abs(w) > 1 - 1e-9)
    if len(aligned):
        u, v, _, _ = _axis_frame(int(aligned[0]))
    else:
        u = np.cross(w, [0.0, 1.0, 0.0])
        if np.linalg.norm(u) < 1e-6:
            u = np.array([1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(w, u)
    ring = _ring(area, detail.sides(area))
    base = start + 0.5 - 0.5 * w + ring[:, :1] * u + ring[:, 1:] * v
    return _extrude(base, w * (length + 1)), None, *_bounds(rod, firsts)


def _box_prims(spec, hollow):
    lows = np.array([min(spec[k], spec[k + 3]) for k in range(3)], dtype=float)
    highs = np.array([max(spec[k], spec[k + 3]) for k in range(3)], dtype=float) + 1
    inner = _box(lows + 1, highs - 1) if hollow and (highs - lows >= 3).all() else None
    return _box(lows, highs), inner, lows.astype(int).tolist(), (highs - 1).astype(int).tolist()


def _filled(voxels) -> np.ndarray:
    """The filled blocks as a bool grid padded by one empty layer: block (x, y, z) at [x + 1, y + 1, z + 1]."""
    filled = np.zeros((voxels.grid + 2,) * 3, dtype=bool)
    cells = np.array(list(voxels.cells), dtype=np.int64).reshape(-1, 3) + 1
    filled[cells[:, 0], cells[:, 1], cells[:, 2]] = True
    return filled


def _owned_bounds(voxels, count: int):
    """Per command, the inclusive bounds of the blocks it still owns: (low (count, 3), high (count, 3))."""
    low = np.full((count, 3), 10**6, dtype=np.int64)
    high = np.full((count, 3), -(10**6), dtype=np.int64)
    if voxels.owners:
        cells = np.array(list(voxels.owners), dtype=np.int64)
        index = np.fromiter(voxels.owners.values(), dtype=np.int64, count=len(cells))
        np.minimum.at(low, index, cells)
        np.maximum.at(high, index, cells)
    return low, high


def build_prims(item: dict, voxels, detail: Detail, filled: np.ndarray) -> list[Prim]:
    """One primitive per command that still shows in the voxels (a solid owns a block, an air command's carved
    block is still empty), sized from the blocks voxelize draws for it so the volume matches:

        box       the box of its blocks; hollow: minus the box one block smaller on every side
        cylinder  prism with `detail.sides` sides and the area of one layer of its disc; hollow: minus the
                  same prism with the area of the disc without its rim, running through both ends (an open tube)
        cone      pyramid on the first layer's polygon, apex on the axis at the far end of the last layer
        sphere    icosphere of `detail.frequency` (20 faces when small, 80 above at level 0) scaled to its blocks'
                  volume; one layer of blocks: a plate with the ellipse's outline; hollow: minus one block smaller
        wedge     ramp prism: full height on the far side, a lip of at most one block on the low side
        line      prism along the line with the rod's cross-section area, cut flat half a block past both ends

    A solid one is chamfered `detail.bevel` wide (`_chamfered`), then trimmed wherever whole layers of its blocks were
    lost, so a tower whose top layer a later roof overwrote ends where the voxels say. `filled` is `_filled`."""
    commands = item["commands"]
    grid = voxels.grid
    kept_low, kept_high = _owned_bounds(voxels, len(commands))
    prims = []
    for index, command in enumerate(commands):
        if not isinstance(command, dict) or index >= len(voxels.stats) or not voxels.stats[index].surviving:
            continue
        hollow = command.get("hollow") is True
        air = command["block"] == AIR
        if "box" in command:
            built, kind = _box_prims(command["box"], hollow), "box"
        elif "sphere" in command:
            built, kind = _sphere_prims(command["sphere"], hollow, detail, grid), "sphere"
        elif "cylinder" in command:
            built, kind = _round_prims(command["cylinder"], False, hollow, detail, grid), "cylinder"
        elif "cone" in command:
            built, kind = _round_prims(command["cone"], True, False, detail, grid), "cone"
        elif "wedge" in command:
            built, kind = _wedge_prim(command["wedge"]), "wedge"
        elif "line" in command:
            built, kind = _line_prim(command["line"], detail, grid), "line"
        else:
            continue
        if built is None:
            continue
        outer, inner, own_low, own_high = built
        if not air:
            if detail.bevel > 0 and not outer.smooth:
                outer = _chamfered(outer, detail.bevel, filled, detail.bevel_segments, detail.round_from)
            for axis in range(3):
                # whole layers of this command were overwritten (or fell outside the grid): end where the voxels do
                if kept_low[index, axis] > max(own_low[axis], 0):
                    outer = outer.trimmed(axis, float(kept_low[index, axis]), False)
                if kept_high[index, axis] < min(own_high[axis], grid - 1):
                    outer = outer.trimmed(axis, float(kept_high[index, axis] + 1), True)
        prims.append(Prim(index, command["block"], air, kind, outer, inner))
    return prims


# ---------------------------------------------------------------------------------------------------------
# Clipping convex polygons against convex primitives
# ---------------------------------------------------------------------------------------------------------


def _cut(points, side):
    """Split a convex polygon (a list of (x, y, z)) by a plane; `side` (one number per corner) is negative inside.

    Returns (inside, outside) as lists of corners; a part with fewer than 3 corners is None.
    """
    inside, outside = [], []
    count = len(points)
    for a in range(count):
        b = a + 1 if a + 1 < count else 0
        sa, sb = side[a], side[b]
        pa = points[a]
        if sa < 0:
            inside.append(pa)
        else:
            outside.append(pa)
        if (sa < 0) != (sb < 0):
            t = sa / (sa - sb)
            pb = points[b]
            point = (pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1]), pa[2] + t * (pb[2] - pa[2]))
            inside.append(point)
            outside.append(point)
    return (inside if len(inside) >= 3 else None), (outside if len(outside) >= 3 else None)


def split_convex(poly, convex: Convex, shift: float):
    """(the part of `poly` inside `convex`, the parts outside). `shift` > 0 counts the boundary as inside.

    A part thinner than SLIVER is not split off: with the boundary inside, a polygon that pokes out by less
    stays whole inside; with the boundary outside, one that dips in by less stays whole outside.
    """
    side = poly @ convex.normals.T - (convex.offsets + shift)
    if (side.min(axis=0) >= 0).any():
        return None, [poly]
    crossing = np.flatnonzero(side.max(axis=0) >= 0).tolist()
    if not crossing:
        return poly, []
    current, outside = poly.tolist(), []
    planes = convex.planes
    for plane in crossing:
        nx, ny, nz, offset = planes[plane]
        offset += shift
        side = [x * nx + y * ny + z * nz - offset for x, y, z in current]
        far, near = max(side), min(side)
        if shift > 0:
            if far <= SLIVER:
                continue
            if near >= -SLIVER:
                outside.append(np.array(current))
                return None, outside
        else:
            if near >= -SLIVER:
                outside.append(np.array(current))
                return None, outside
            if far <= SLIVER:
                continue
        current, out = _cut(current, side)
        if out is not None:
            outside.append(np.array(out))
        if current is None:
            return None, outside
    return np.array(current), outside


def split_region(poly, prim: Prim, closed: bool):
    """(parts of `poly` inside the command's region, parts outside). The region is outer minus inner."""
    shift = EPS if closed else -EPS
    inside, outside = split_convex(poly, prim.outer, shift)
    if inside is None:
        return [], outside
    if prim.inner is None:
        return [inside], outside
    in_hole, in_shell = split_convex(inside, prim.inner, -shift)
    return in_shell, outside + ([in_hole] if in_hole is not None else [])


def own_faces(prim: Prim) -> list[np.ndarray]:
    """The command's faces with normals pointing from solid to empty (so an air command's are inside out).

    An air command's faces sit WALL outside its region: a wall is drawn where the far side is solid, so a
    carve that ends exactly on the top of a lower part shows that part's top as its floor.
    """
    if prim.inner is None:
        faces = prim.outer.faces(flip=prim.air)
    else:
        faces = []
        for poly in prim.outer.faces(flip=prim.air):
            faces += split_convex(poly, prim.inner, EPS)[1]
        for poly in prim.inner.faces(flip=not prim.air):
            inside = split_convex(poly, prim.outer, -EPS)[0]
            if inside is not None:
                faces.append(inside)
    if prim.air:
        moved = []
        for poly in faces:
            normal = _newell(poly)
            moved.append(poly - WALL * normal / max(float(np.linalg.norm(normal)), 1e-12))
        faces = moved
    return faces


def _pad(polys) -> np.ndarray:
    """Convex polygons as one (f, k, 3) array; a short polygon repeats its last corner."""
    width = max(len(p) for p in polys)
    points = np.empty((len(polys), width, 3))
    for k, poly in enumerate(polys):
        points[k, : len(poly)] = poly
        points[k, len(poly) :] = poly[-1]
    return points


def _sort(points, convexes, shift: float) -> np.ndarray:
    """(f, c) int8: for face f and convex c, 0 outside (a plane of c separates them), 1 wholly inside, 2 other.

    One numpy pass over every plane of every convex. `shift` > 0 counts a convex's boundary as inside. A 2 may
    still be outside (near a corner no single plane separates); the cutter sorts that out.
    """
    normals = np.concatenate([c.normals for c in convexes])
    offsets = np.concatenate([c.offsets for c in convexes]) + shift
    starts = np.cumsum([0] + [len(c.normals) for c in convexes[:-1]])
    side = points @ normals.T - offsets  # (f, k, planes)
    outside = np.logical_or.reduceat(side.min(axis=1) >= 0, starts, axis=1)
    inside = np.logical_and.reduceat(side.max(axis=1) < 0, starts, axis=1)
    # the boxes around face and convex must overlap too: near a corner no single plane may separate them
    low, high = points.min(axis=1), points.max(axis=1)
    lows, highs = np.array([c.low for c in convexes]), np.array([c.high for c in convexes])
    outside |= ((high[:, None] < lows[None] - EPS) | (low[:, None] > highs[None] + EPS)).any(axis=2)
    return np.where(outside, 0, np.where(inside, 1, 2)).astype(np.int8)


def _flush(points, prims) -> np.ndarray:
    """(f, c) bool: face f lies in the plane of a face of prims[c] and faces the same way (a hollow's inner
    wall faces into its hole)."""
    normal = _newell(points)
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
    offset = np.einsum("ij,ij->i", normal, points[:, 0])
    normals, offsets, sizes = [], [], []
    for prim in prims:
        normals.append(prim.outer.normals)
        offsets.append(prim.outer.offsets)
        sizes.append(len(prim.outer.normals))
        if prim.inner is not None:
            normals.append(-prim.inner.normals)
            offsets.append(-prim.inner.offsets)
            sizes[-1] += len(prim.inner.normals)
    starts = np.cumsum([0] + sizes[:-1])
    same = (normal @ np.concatenate(normals).T > 1 - 1e-7) & (
        np.abs(offset[:, None] - np.concatenate(offsets)[None]) < COPLANAR
    )
    return np.logical_or.reduceat(same, starts, axis=1)


# ---------------------------------------------------------------------------------------------------------
# Decals: a box painted into an earlier round part must show
# ---------------------------------------------------------------------------------------------------------


class _Pushed:
    """A convex with the planes that face `direction` moved out by `reach`: the region a decal paints."""

    def __init__(self, convex: Convex, direction, reach: float):
        self.normals = convex.normals
        self.offsets = convex.offsets + reach * np.maximum(convex.normals @ direction, 0)
        self.planes = np.concatenate([self.normals, self.offsets[:, None]], axis=1).tolist()
        self.low, self.high = convex.low - reach, convex.high + reach


def apply_paint(prims: list[Prim], voxels, touch, filled: np.ndarray) -> None:
    """Gives decals their paint regions.

    A command is paint when at least PAINT_SHARE of the faces of its own blocks that the voxels show lie
    under the surface of earlier solid round primitives, by at most PAINT_MAX (an eye on a head, a door on a
    tower; not a leg running into a body). For each side d with at least PAINT_SIDE of its shown faces
    under a surface, its primitive pushed out on side d, just past the deepest of them, recolours the earlier
    faces inside it.
    """
    hosts = [k for k, prim in enumerate(prims) if not prim.air and prim.kind != "box"]
    decals = [
        k
        for k, prim in enumerate(prims)
        if not prim.air and prim.inner is None and any(h < k and touch[k, h] for h in hosts)
    ]
    if not decals:
        return
    cells = np.array(list(voxels.owners), dtype=np.int64)
    owner = np.fromiter(voxels.owners.values(), dtype=np.int64, count=len(cells))
    wanted = np.zeros(int(owner.max()) + 1, dtype=bool)
    wanted[[prims[k].index for k in decals]] = True
    chosen = wanted[owner]
    cells, owner = cells[chosen], owner[chosen]
    centres, ways, owners = [], [], []
    for way, (axis, sign) in enumerate(_WAYS):
        step = np.zeros(3, dtype=np.int64)
        step[axis] = sign
        beyond = cells + 1 + step
        shown = ~filled[beyond[:, 0], beyond[:, 1], beyond[:, 2]]
        centres.append(cells[shown] + 0.5 + 0.5 * step)
        ways.append(np.full(int(shown.sum()), way))
        owners.append(owner[shown])
    centres, ways, owners = np.concatenate(centres), np.concatenate(ways), np.concatenate(owners)
    for k in decals:
        mine = owners == prims[k].index
        if not mine.any():
            continue
        points, way = centres[mine], ways[mine]
        need = np.zeros(len(points))
        for h in hosts:
            if h >= k:
                break
            host = prims[h].outer
            if not touch[k, h]:
                continue
            side = points @ host.normals.T - host.offsets
            inside = (side < -EPS).all(axis=1)
            hole = prims[h].inner
            if hole is not None and inside.any():
                inside &= ~(points @ hole.normals.T - hole.offsets < EPS).all(axis=1)
            if not inside.any():
                continue
            for w in np.unique(way[inside]).tolist():
                axis, sign = _WAYS[w]
                rate = sign * host.normals[:, axis]
                pick = np.flatnonzero(inside & (way == w))
                with np.errstate(divide="ignore", invalid="ignore"):
                    travel = np.where(rate > 1e-9, -side[pick] / rate, np.inf).min(axis=1)
                need[pick] = np.maximum(need[pick], travel)
        # a face buried deeper than PAINT_MAX is not paint on a surface: it is a part running into another part
        need[need > PAINT_MAX] = 0
        if (need > 1e-6).mean() < PAINT_SHARE:
            continue  # most of what the voxels show of this command stands clear: it is a part, not paint
        for w in np.unique(way[need > 1e-6]).tolist():
            depth = need[way == w]
            if (depth > 1e-6).mean() < PAINT_SIDE:
                continue
            axis, sign = _WAYS[w]
            reach = float(depth.max()) + PAINT_CLEAR
            if prims[k].outer.facets > 12:
                # a round decal paints through a prism fitted to its shown block faces, not its 80 planes
                shown = points[way == w]
                u, v, along, others = _axis_frame(axis)
                low, high = shown.min(axis=0), shown.max(axis=0)
                half = (high[others] - low[others]) / 2 + 0.5
                ring = _ring(1.0, DETAILS[0].sides(float(len(shown)))) * half
                ring *= min(math.sqrt(len(shown) / _polygon_area(ring)), 1.1)
                mid = (low + high) / 2
                start = (low[axis] - 1.0) if sign > 0 else (high[axis] + 1.0)
                end = (high[axis] + reach) if sign > 0 else (low[axis] - reach)
                base = u * mid[others[0]] + v * mid[others[1]] + along * start
                prims[k].paint.append(_extrude(base + ring[:, :1] * u + ring[:, 1:] * v, along * (end - start)))
            else:
                direction = np.zeros(3)
                direction[axis] = sign
                prims[k].paint.append(_Pushed(prims[k].outer, direction, reach))


# ---------------------------------------------------------------------------------------------------------
# The mesher
# ---------------------------------------------------------------------------------------------------------


def _overlaps(prims):
    lows = np.array([p.outer.low for p in prims])
    highs = np.array([p.outer.high for p in prims])
    for k, prim in enumerate(prims):
        for region in prim.paint:
            lows[k], highs[k] = np.minimum(lows[k], region.low), np.maximum(highs[k], region.high)
    return ((lows[:, None] <= highs[None] + EPS) & (lows[None] <= highs[:, None] + EPS)).all(axis=2)


def build_polygons(item: dict, voxels=None, detail: Detail = DETAILS[0]):
    """The visible faces as (polygon (k, 3), block) pairs, in command order.

    The last command whose region holds a point decides it, as in voxelize (a hollow command's region is its outer
    primitive minus its inner one). A face loses what lies inside a later air command's region. A face wholly
    inside a later solid is dropped; one that only passes through it stays whole for the z-buffer to hide, unless
    it lies in the plane of one of that solid's faces facing the same way (a flush decal), where it is cut so two
    colours never share a plane. An air command's faces, turned inside out and moved WALL outside its region,
    show where they run through an earlier solid, in that solid's block. A decal lying just under an earlier
    round part's surface recolours that part's faces (`apply_paint`). The mesh is not watertight.
    """
    voxels = voxels or voxelize(item)
    if not voxels.cells or not isinstance(item.get("commands"), list):
        return []
    filled = _filled(voxels)
    prims = build_prims(item, voxels, detail, filled)
    if not prims:
        return []
    apply_paint(prims, voxels, _overlaps(prims), filled)
    touch = _overlaps(prims)
    count = len(prims)
    # an earlier solid can hide a later one's faces only if no air command ever opened it
    opened = [any(prims[c].air and touch[b, c] for c in range(b + 1, count)) for b in range(count)]
    out = []
    for a, prim in enumerate(prims):
        polys = own_faces(prim)
        if not polys:
            continue
        points = _pad(polys)
        if not prim.air:
            hiders = [
                prims[b].outer
                for b in range(a)
                if touch[a, b] and not (prims[b].air or prims[b].inner is not None or opened[b])
            ]
            if hiders:
                shown = np.flatnonzero(~(_sort(points, hiders, -EPS) == 1).any(axis=1))
                if not len(shown):
                    continue
                polys, points = [polys[k] for k in shown.tolist()], points[shown]
        pieces = [[(poly, None)] for poly in polys]  # per face: (polygon, block painted on it or None)

        # later commands, in order: each one's region, then its paint regions
        cutters = []  # (prim, convex, is paint)
        for b in range(a + 1, count):
            if touch[a, b]:
                cutters.append((prims[b], prims[b].outer, False))
                if not prim.air:
                    cutters += [(prims[b], region, True) for region in prims[b].paint]
        if cutters:
            state = _sort(points, [c[1] for c in cutters], EPS)
            flush = _flush(points, [c[0] for c in cutters])
            for f, c in zip(*(index.tolist() for index in np.nonzero(state)), strict=True):
                if not pieces[f]:
                    continue
                later, convex, is_paint = cutters[c]
                if is_paint:
                    if state[f, c] == 1:
                        pieces[f] = [(poly, later.block) for poly, _ in pieces[f]]
                        continue
                    recoloured = []
                    for poly, block in pieces[f]:
                        inside, outside = split_convex(poly, convex, EPS)
                        if inside is not None:
                            recoloured.append((inside, later.block))
                        recoloured += [(part, block) for part in outside]
                    pieces[f] = recoloured
                elif later.inner is None and state[f, c] == 1:
                    pieces[f] = []
                elif later.air or flush[f, c]:
                    # a face is cut where an air command removes it, or where it lies in the plane of a later
                    # solid's face (a flush decal), which would otherwise flicker
                    pieces[f] = [
                        (part, block) for poly, block in pieces[f] for part in split_region(poly, later, True)[1]
                    ]
                elif later.inner is not None:
                    # passing through a later shell: only pieces wholly inside its wall go
                    pieces[f] = [(poly, block) for poly, block in pieces[f] if split_region(poly, later, True)[1]]
                # otherwise the face only passes through a later solid, which hides the rest: leave it whole

        if not prim.air:
            out += [(poly, block or prim.block) for face in pieces for poly, block in face]
            continue
        # an air command's walls show only where they run through an earlier solid, in that solid's block
        earlier = [prims[b] for b in range(a - 1, -1, -1) if touch[a, b]]
        if not earlier:
            continue
        state = _sort(points, [p.outer for p in earlier], -EPS)
        for f, c in zip(*(index.tolist() for index in np.nonzero(state)), strict=True):
            if not pieces[f]:
                continue
            solid = earlier[c]
            if solid.inner is None and state[f, c] == 1:
                if not solid.air:
                    out += [(poly, solid.block) for poly, _ in pieces[f]]
                pieces[f] = []
                continue
            rest = []
            for poly, _ in pieces[f]:
                inside, outside = split_region(poly, solid, False)
                if not solid.air:
                    out += [(part, solid.block) for part in inside]
                rest += [(part, None) for part in outside]
            pieces[f] = rest
    return out


def polygons_to_mesh(polys) -> Mesh:
    """Fan-triangulates the polygons over shared vertices (positions rounded to 3 places)."""
    if not polys:
        return Mesh([], [], [])
    points = np.concatenate([poly for poly, _ in polys])
    unique, inverse = np.unique(np.round(points, 3), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1).tolist()
    tris, blocks, start = [], [], 0
    for poly, block in polys:
        ids = inverse[start : start + len(poly)]
        start += len(poly)
        for k in range(1, len(ids) - 1):
            a, b, c = ids[0], ids[k], ids[k + 1]
            if a != b and b != c and a != c:
                tris += (a, b, c)
                blocks.append(block)
    return Mesh(unique.tolist(), tris, blocks)


def build_lowpoly(item: dict, voxels=None, *, detail: int = DEFAULT_DETAIL, bevel: float | None = None) -> Mesh:
    """The low-poly mesh of an item from its commands; triangles wind outward and carry their block. `detail`
    picks a level of `DETAILS`; `bevel` overrides its chamfer width (0 keeps every edge sharp). An item with no
    blocks gives an empty Mesh."""
    settings = DETAILS[detail] if bevel is None else replace(DETAILS[detail], bevel=bevel)
    return polygons_to_mesh(build_polygons(item, voxels, settings))
