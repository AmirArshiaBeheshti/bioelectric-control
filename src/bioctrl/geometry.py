"""Real and 3-D tissue geometry: segmentation label images, flat-shaded images
(e.g. CellProfiler output), 3-D lattices and cell division / growth."""
from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from .tissue import Tissue


def tissue_from_labels(labels: np.ndarray, pixel_size: float = 1.0, min_contact: int = 1,
                       min_area: int = 1) -> tuple[Tissue, np.ndarray]:
    """Build a tissue from a 2-D or 3-D integer label image (0 = background).

    Two cells are connected by a gap junction when their labels touch (face
    adjacency); ``edge_weight`` holds the contact length/area in pixels, which
    scales gap-junction coupling. Returns ``(tissue, label_ids)`` with
    ``label_ids[k]`` the label of cell k.
    """
    lab = np.asarray(labels)
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    ids = ids[counts >= min_area]
    index = {int(v): k for k, v in enumerate(ids)}
    # centroids
    coords = np.indices(lab.shape).reshape(lab.ndim, -1).T
    flat = lab.ravel()
    keep = np.isin(flat, ids)
    sums = np.zeros((len(ids), lab.ndim))
    lut = np.full(int(lab.max()) + 1, -1)
    lut[ids] = np.arange(len(ids))
    k = lut[flat[keep]]
    np.add.at(sums, k, coords[keep])
    cnt = np.bincount(k, minlength=len(ids))
    centroids = sums / cnt[:, None]
    # contacts along each axis
    pairs = []
    for ax in range(lab.ndim):
        a = np.moveaxis(lab, ax, 0)
        x, y = a[:-1].ravel(), a[1:].ravel()
        m = (x != y) & (x > 0) & (y > 0)
        pairs.append(np.c_[x[m], y[m]])
    P = np.concatenate(pairs) if pairs else np.zeros((0, 2), int)
    P = P[np.isin(P[:, 0], ids) & np.isin(P[:, 1], ids)]
    P = np.sort(lut[P], axis=1)
    if len(P):
        uniq, w = np.unique(P, axis=0, return_counts=True)
        sel = w >= min_contact
        edges, weights = uniq[sel], w[sel].astype(float)
    else:
        edges, weights = np.zeros((0, 2), int), np.zeros(0)
    pos = centroids[:, ::-1] if lab.ndim == 2 else centroids  # (row, col) -> (x, y)
    if lab.ndim == 2:
        pos = np.c_[pos[:, 0], lab.shape[0] - 1 - pos[:, 1]]
    t = Tissue(pos * pixel_size, edges)
    t.edge_weight = weights
    return t, ids


def cells_from_flat_image(image, min_area: int = 30, background_values=(), max_area_factor: float = 10.0):
    """Segment an image in which every cell is filled with one flat value.

    This is the output format of CellProfiler's "measure intensity + display"
    step used for DiBAC4(3) Vmem imaging. Connected pixels with identical value
    form one cell. Regions larger than ``max_area_factor`` x the median cell area
    are unsegmented background and are dropped (with per-image autoscaling a real
    cell can be pure black or white, so colour alone cannot identify background).
    Returns ``(tissue, values, labels)`` with ``values`` the cell intensities (0-1).
    """
    from skimage.measure import label as cc_label

    img = np.asarray(image)
    if img.ndim == 3:
        img = img[..., :3].astype(int)
        key = (img[..., 0] << 16) | (img[..., 1] << 8) | img[..., 2]
        gray = img.mean(-1) / 255.0
    else:
        key = img.astype(np.int64)
        gray = img.astype(float) / (255.0 if img.max() > 1 else 1.0)
    lab = cc_label(key + 1, background=0, connectivity=1)
    for bv in background_values:
        lab[key == bv] = 0
    ids, counts = np.unique(lab, return_counts=True)
    real = ids[ids > 0]
    rc = counts[ids > 0]
    med = np.median(rc[rc >= min_area]) if np.any(rc >= min_area) else 1
    drop = real[(rc < min_area) | (rc > max_area_factor * med)]
    lab[np.isin(lab, drop)] = 0
    tissue, ids = tissue_from_labels(lab, min_area=min_area)
    flat_lab = lab.ravel()
    vals = np.bincount(flat_lab, weights=gray.ravel(), minlength=lab.max() + 1)
    cnt = np.bincount(flat_lab, minlength=lab.max() + 1)
    values = vals[ids] / np.maximum(cnt[ids], 1)
    return tissue, values, lab


# -------------------------------------------------------------------- 3-D
def lattice3d(nx: int, ny: int, nz: int, kind: str = "hcp", spacing: float = 1.0) -> Tissue:
    """3-D cell aggregate on a cubic (6 neighbours) or hexagonal-close-packed (12) lattice."""
    if kind == "cubic":
        g = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1)
        pts = g.reshape(-1, 3).astype(float)
    elif kind == "hcp":
        pts = []
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    pts.append((2 * i + (j + k) % 2, np.sqrt(3) * (j + (k % 2) / 3), 2 * np.sqrt(6) / 3 * k))
        pts = np.array(pts) / 2.0
    else:
        raise ValueError("kind must be 'cubic' or 'hcp'")
    return Tissue.from_points(pts * spacing, 1.05 * spacing)


def spheroid(n_cells: int = 500, spacing: float = 1.0) -> Tissue:
    """Roughly spherical 3-D aggregate (organoid-like) cut from an HCP lattice."""
    side = int(np.ceil((n_cells * 3 / (4 * np.pi) * 1.4) ** (1 / 3) * 2)) + 2
    t = lattice3d(side, side, side, "hcp", spacing)
    c = t.positions.mean(0)
    order = np.argsort(np.linalg.norm(t.positions - c, axis=1), kind="stable")[:n_cells]
    pts = t.positions[np.sort(order)]
    return Tissue.from_points(pts, 1.05 * spacing)


# ----------------------------------------------------------------- growth
def neighbour_graph(positions: np.ndarray, max_factor: float = 1.6) -> np.ndarray:
    """Delaunay neighbours, dropping links longer than ``max_factor`` x median link."""
    pts = np.asarray(positions, float)
    if len(pts) < pts.shape[1] + 1:
        return np.array([(i, j) for i in range(len(pts)) for j in range(i + 1, len(pts))], int).reshape(-1, 2)
    tri = Delaunay(pts)
    e = set()
    for s in tri.simplices:
        for a in range(len(s)):
            for b in range(a + 1, len(s)):
                e.add((min(s[a], s[b]), max(s[a], s[b])))
    e = np.array(sorted(e))
    L = np.linalg.norm(pts[e[:, 0]] - pts[e[:, 1]], axis=1)
    return e[L <= max_factor * np.median(L)]


def divide(tissue: Tissue, cells, rng=None, offset: float = 0.5) -> tuple[Tissue, np.ndarray]:
    """Divide the given cells. Each daughter appears next to its mother, mother and
    daughter shift apart, and the gap-junction graph is rebuilt from the new positions.

    Returns ``(new_tissue, parent)`` where ``parent[k]`` is the old index whose
    state cell k inherits (use it to copy Vmem, concentrations, channel levels).
    Regions are inherited too.
    """
    rng = np.random.default_rng(rng)
    cells = np.atleast_1d(np.asarray(cells, int))
    pos = tissue.positions.copy()
    d = rng.normal(size=(len(cells), pos.shape[1]))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    spacing = np.median(np.linalg.norm(pos[tissue.edges[:, 0]] - pos[tissue.edges[:, 1]], axis=1)) if tissue.n_edges else 1.0
    new = pos[cells] + offset * spacing * d
    pos[cells] -= offset * spacing * d * 0.5
    all_pos = np.vstack([pos, new])
    parent = np.concatenate([np.arange(tissue.n_cells), cells])
    # relax overlaps a little so spacing stays tissue-like
    tree = cKDTree(all_pos)
    for _ in range(5):
        pairs = tree.query_pairs(0.8 * spacing, output_type="ndarray")
        if not len(pairs):
            break
        v = all_pos[pairs[:, 0]] - all_pos[pairs[:, 1]]
        L = np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        push = 0.5 * (0.8 * spacing - L) * v / L
        np.add.at(all_pos, pairs[:, 0], push)
        np.add.at(all_pos, pairs[:, 1], -push)
        tree = cKDTree(all_pos)
    t = Tissue(all_pos, neighbour_graph(all_pos))
    for name, m in tissue.regions.items():
        t.add_region(name, m[parent])
    return t, parent
