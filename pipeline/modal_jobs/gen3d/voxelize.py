"""Turn a coloured mesh (GLB) into our item blocks: {(x, y, z): palette name} on an n-cell grid.

Steps: load, orient (y up, front at +x, length along x), scale so the largest extent spans n cells, sample the
surface densely, mark surface cells, fill the inside, colour each surface cell by a majority vote of its samples
mapped to the nearest palette colour in CIELAB, give inside cells the colour of the nearest surface cell, and drop
tiny loose bits. Runs on Modal (trimesh, scipy); only small JSON comes back.
"""
import io

import numpy as np


def _lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB in [0, 1], shape (..., 3) -> CIELAB (D65)."""
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _hex(h: str) -> np.ndarray:
    return np.array([int(h[k:k + 2], 16) for k in (1, 3, 5)]) / 255.0


def _rot_y(deg: float) -> np.ndarray:
    """Rotation about +y that turns +z towards +x for deg=90."""
    r = np.radians(deg)
    return np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])


def voxelize_glb(glb: bytes, n: int, palette: dict, long: bool = False, front_is_plus_z: bool = True,
                 samples: int = 400_000, min_part_share: float = 0.02, colour_mode: str = "mean") -> dict:
    """long: the prompt's shape is long, so turn the length onto x if it is not there already. "auto" (prompts with no
    shape): turn only when the item is over 1.5 times longer along z than along x.
    colour_mode: "mean" (average the samples of a cell in Lab, then nearest palette colour) or "vote" (each sample
    picks its nearest palette colour, the cell takes the most common one)."""
    import trimesh
    from scipy import ndimage

    notes = []
    mesh = trimesh.load(io.BytesIO(glb), file_type="glb", force="mesh", process=False)
    vis = mesh.visual
    if isinstance(vis, trimesh.visual.TextureVisuals):
        vis = vis.to_color()
        notes.append("texture converted to vertex colours")
    vcol = np.asarray(vis.vertex_colors, dtype=np.float64)[:, :3] / 255.0
    if len(vcol) != len(mesh.vertices):
        vcol = np.tile(np.asarray(vis.face_colors, dtype=np.float64)[:1, :3] / 255.0, (len(mesh.vertices), 1))
        notes.append("no per-vertex colours; used one face colour")

    # Orient. The GLB is y-up already (generator output converted z-up -> y-up, glTF front = +z).
    v = np.asarray(mesh.vertices, dtype=np.float64)
    if front_is_plus_z:
        v = v @ _rot_y(90).T          # front +z -> +x
    ext = v.max(0) - v.min(0)
    if (long == "auto" and ext[2] > ext[0] * 1.5) or (long is True and ext[2] > ext[0] * 1.05):
        v = v @ _rot_y(90).T          # length along x (the front is then on a side, so say so)
        notes.append("turned 90 deg so the length runs along x (front direction lost)")
        ext = v.max(0) - v.min(0)

    # Scale and place: largest extent -> n cells, centred on x/z, base at y = 0.
    lo, hi = v.min(0), v.max(0)
    scale = n / max(ext.max(), 1e-9)
    centre = (lo + hi) / 2
    g = (v - centre) * scale
    g[:, 0] += n / 2
    g[:, 2] += n / 2
    g[:, 1] = (v[:, 1] - lo[1]) * scale

    # Dense surface samples with interpolated colour, plus the vertices themselves.
    placed = trimesh.Trimesh(vertices=g, faces=mesh.faces, process=False)
    pts, fidx = trimesh.sample.sample_surface(placed, samples, seed=0)
    tri = placed.triangles[fidx]
    bary = np.nan_to_num(trimesh.triangles.points_to_barycentric(tri, pts), nan=1 / 3)
    cols = np.einsum("ij,ijk->ik", np.clip(bary, 0, 1), vcol[placed.faces[fidx]])
    pts = np.concatenate([pts, g])
    cols = np.concatenate([cols, vcol])

    idx = np.clip(np.floor(pts).astype(int), 0, n - 1)
    names = list(palette)
    pal_lab = _lab(np.stack([_hex(palette[k]) for k in names]))
    sample_lab = _lab(np.clip(cols, 0, 1))
    nearest = np.argmin(((sample_lab[:, None, :] - pal_lab[None]) ** 2).sum(-1), axis=1) if colour_mode == "vote" else None

    flat = (idx[:, 0] * n + idx[:, 1]) * n + idx[:, 2]
    count = np.bincount(flat, minlength=n ** 3)
    surface = count > 0
    if colour_mode == "vote":
        votes = np.zeros((n ** 3, len(names)), dtype=np.int32)
        np.add.at(votes, (flat, nearest), 1)
        surf_colour = votes.argmax(1)
    else:
        mean_lab = np.stack([np.bincount(flat, weights=sample_lab[:, k], minlength=n ** 3) for k in range(3)], 1)
        mean_lab /= np.maximum(count, 1)[:, None]
        surf_colour = np.argmin(((mean_lab[:, None, :] - pal_lab[None]) ** 2).sum(-1), axis=1)

    surface_grid = surface.reshape(n, n, n)
    solid = ndimage.binary_fill_holes(surface_grid)
    # Inside cells take the colour of the nearest surface cell.
    _, near = ndimage.distance_transform_edt(~surface_grid, return_indices=True)
    colour_grid = surf_colour.reshape(n, n, n)[near[0], near[1], near[2]]

    # Drop small loose bits (6-connected parts under min_part_share of the cells).
    labels, count = ndimage.label(solid)
    sizes = np.bincount(labels.ravel())[1:]
    keep = np.zeros(count + 1, dtype=bool)
    keep[1:] = sizes >= max(3, min_part_share * sizes.sum())
    dropped = int(sizes[~keep[1:]].sum())
    if dropped:
        notes.append(f"dropped {int((~keep[1:]).sum())} loose bits ({dropped} cells)")
    if keep[1:].sum() > 1:
        notes.append(f"{int(keep[1:].sum())} separate parts kept")
    solid &= keep[labels]

    # Re-ground: after dropping bits the lowest cell may sit above y = 0.
    xs, ys, zs = np.nonzero(solid)
    shift = int(ys.min()) if len(ys) else 0
    if shift:
        notes.append(f"lowered by {shift} after dropping bits")
    cells = [[int(x), int(y) - shift, int(z), names[colour_grid[x, y, z]]] for x, y, z in zip(xs, ys, zs, strict=False)]
    counts = {}
    for c in cells:
        counts[c[3]] = counts.get(c[3], 0) + 1
    footprint = float(solid.any(axis=1).sum()) / (n * n)     # share of the n x n columns with any block
    return {"cells": cells, "notes": notes, "footprint": footprint, "colours": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
            "extent_cells": [int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1), int(zs.max() - zs.min() + 1)]
            if len(xs) else [0, 0, 0]}
