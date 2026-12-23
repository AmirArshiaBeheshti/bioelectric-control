"""Tissue geometry: cell positions, gap-junction connectivity and regions."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Tissue:
    """A 2-D sheet of cells coupled by gap junctions.

    Attributes
    ----------
    positions : (N, 2) array of cell centres (arbitrary length units).
    edges : (E, 2) int array; each row ``(i, j)`` with ``i < j`` is one gap-junction link.
    regions : mapping from region name to a boolean mask of length N.
    edge_weight : (E,) relative contact size of each link (1 by default; from
        segmentation it is the shared boundary length/area).
    positions may be 2-D or 3-D.
    """

    positions: np.ndarray
    edges: np.ndarray
    regions: dict[str, np.ndarray] = field(default_factory=dict)
    edge_weight: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=float)
        self.edges = np.asarray(self.edges, dtype=int).reshape(-1, 2)
        if self.edge_weight is None:
            self.edge_weight = np.ones(len(self.edges))
        if self.edges.size and self.edges.max() >= self.n_cells:
            raise ValueError("edge index out of range")
        for name, m in self.regions.items():
            self.regions[name] = self._check_mask(m)

    # ------------------------------------------------------------------ basics
    @property
    def n_cells(self) -> int:
        return int(self.positions.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.edges.shape[0])

    def _check_mask(self, mask) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.n_cells,):
            raise ValueError(f"mask must have shape ({self.n_cells},), got {mask.shape}")
        return mask

    def degree(self) -> np.ndarray:
        return np.bincount(self.edges.ravel(), minlength=self.n_cells)

    # ----------------------------------------------------------------- regions
    def add_region(self, name: str, mask) -> np.ndarray:
        self.regions[name] = self._check_mask(mask)
        return self.regions[name]

    def add_circle_region(self, name: str, center=None, radius: float = 3.0) -> np.ndarray:
        if center is None:
            center = self.positions.mean(axis=0)
        d = np.linalg.norm(self.positions - np.asarray(center, float), axis=1)
        return self.add_region(name, d <= radius)

    def add_rectangle_region(self, name: str, xmin, xmax, ymin, ymax) -> np.ndarray:
        x, y = self.positions.T
        return self.add_region(name, (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax))

    def add_region_from_function(self, name: str, fn: Callable[[np.ndarray, np.ndarray], np.ndarray]):
        x, y = self.positions.T
        return self.add_region(name, fn(x, y))

    def edge_types(self, region: str) -> np.ndarray:
        """Label each edge 0 = inside-inside, 1 = outside-outside, 2 = boundary."""
        m = self.regions[region]
        a, b = m[self.edges[:, 0]], m[self.edges[:, 1]]
        t = np.full(self.n_edges, 2, dtype=int)
        t[a & b] = 0
        t[~a & ~b] = 1
        return t

    # ------------------------------------------------------------ constructors
    @classmethod
    def hexagonal(cls, n_cells: int = 200, spacing: float = 1.0, aspect: float = 1.0) -> "Tissue":
        """Roughly round/rectangular patch of ``n_cells`` cells on a hexagonal lattice.

        Each interior cell touches 6 neighbours, as in an epithelium.
        """
        if n_cells < 1:
            raise ValueError("n_cells must be positive")
        cols = int(np.ceil(np.sqrt(n_cells * aspect / (np.sqrt(3) / 2))))
        rows = int(np.ceil(n_cells / cols))
        pts = []
        for r in range(rows):
            for c in range(cols):
                pts.append((c + 0.5 * (r % 2), r * np.sqrt(3) / 2))
        pts = np.array(pts) * spacing
        # keep the n_cells closest to the centre -> compact patch
        ctr = pts.mean(axis=0)
        order = np.argsort(np.linalg.norm(pts - ctr, axis=1), kind="stable")[:n_cells]
        pts = pts[np.sort(order)]
        return cls(pts, _neighbour_edges(pts, 1.05 * spacing))

    @classmethod
    def square(cls, rows: int, cols: int, spacing: float = 1.0) -> "Tissue":
        yy, xx = np.mgrid[0:rows, 0:cols]
        pts = np.c_[xx.ravel(), yy.ravel()].astype(float) * spacing
        return cls(pts, _neighbour_edges(pts, 1.05 * spacing))

    @classmethod
    def from_points(cls, positions, cutoff: float) -> "Tissue":
        """Connect every pair of cells closer than ``cutoff``."""
        positions = np.asarray(positions, float)
        return cls(positions, _neighbour_edges(positions, cutoff))


def _neighbour_edges(pts: np.ndarray, cutoff: float) -> np.ndarray:
    from scipy.spatial import cKDTree

    pairs = cKDTree(pts).query_pairs(cutoff, output_type="ndarray")
    if pairs.size == 0:
        return np.zeros((0, 2), dtype=int)
    pairs = np.sort(pairs, axis=1)
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
