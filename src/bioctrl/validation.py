"""Compare simulated and measured Vmem patterns with statistics that survive per-image
autoscaling of voltage-dye images (any increasing affine map of intensity).

* Moran's I: spatial autocorrelation on the gap-junction graph (+1 clustered,
  0 random, <0 checkerboard). Invariant to affine rescaling.
* Geary's C: local-difference autocorrelation (1 random, <1 clustered).
* skewness / kurtosis of cell values: shape of the distribution, affine invariant.
* neighbour correlation length: graph distance at which Moran's I at lag d drops
  below 1/e of its lag-1 value.
* label-assortativity of the brightest quartile: do depolarized cells cluster.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import shortest_path

from .tissue import Tissue


def _W(tissue: Tissue, weighted: bool = False):
    N = tissue.n_cells
    w = tissue.edge_weight if weighted else np.ones(tissue.n_edges)
    i, j = tissue.edges.T
    return sparse.coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(N, N)).tocsr()


def morans_i(values, tissue: Tissue, W=None) -> float:
    x = np.asarray(values, float)
    z = x - x.mean()
    W = _W(tissue) if W is None else W
    S0 = W.sum()
    den = (z ** 2).sum()
    if den == 0 or S0 == 0:
        return np.nan
    return float(len(x) / S0 * (z @ (W @ z)) / den)


def gearys_c(values, tissue: Tissue) -> float:
    x = np.asarray(values, float)
    z = x - x.mean()
    i, j = tissue.edges.T
    S0 = 2 * len(i)
    den = (z ** 2).sum()
    if den == 0 or S0 == 0:
        return np.nan
    return float((len(x) - 1) * 2 * ((x[i] - x[j]) ** 2).sum() / (2 * S0 * den))


def moran_correlogram(values, tissue: Tissue, max_lag: int = 6) -> np.ndarray:
    x = np.asarray(values, float)
    z = x - x.mean()
    D = shortest_path(_W(tissue), unweighted=True, directed=False)
    out = []
    den = (z ** 2).sum()
    for d in range(1, max_lag + 1):
        M = (D == d)
        S0 = M.sum()
        out.append(len(x) / S0 * (z @ (M @ z)) / den if S0 and den else np.nan)
    return np.array(out)


def correlation_length(values, tissue: Tissue, max_lag: int = 8) -> float:
    c = moran_correlogram(values, tissue, max_lag)
    if not np.isfinite(c[0]) or c[0] <= 0:
        return 0.0
    below = np.where(c < c[0] / np.e)[0]
    if len(below) == 0:
        return float(max_lag)
    k = below[0]
    if k == 0:
        return 1.0
    # linear interpolation between lag k and k+1 (lags are 1-based)
    a, b = c[k - 1], c[k]
    return float(k + (a - c[0] / np.e) / (a - b))


def bright_cluster_assortativity(values, tissue: Tissue, q: float = 0.75) -> float:
    """Fraction of edges from top-quartile cells that lead to other top-quartile cells,
    divided by the fraction expected at random (1 = random, >1 clustered)."""
    x = np.asarray(values, float)
    hi = x >= np.quantile(x, q)
    i, j = tissue.edges.T
    from_hi = hi[i] | hi[j]
    both = hi[i] & hi[j]
    if from_hi.sum() == 0:
        return np.nan
    observed = 2 * both.sum() / (both.sum() + from_hi.sum())
    p = hi.mean()
    expected = p
    return float(observed / expected) if expected else np.nan


@dataclass
class PatternStats:
    n_cells: int
    morans_i: float
    gearys_c: float
    skewness: float
    kurtosis: float
    corr_length: float
    bright_assort: float

    def as_dict(self):
        return self.__dict__.copy()


def pattern_stats(values, tissue: Tissue) -> PatternStats:
    from scipy.stats import kurtosis, skew
    x = np.asarray(values, float)
    return PatternStats(len(x), morans_i(x, tissue), gearys_c(x, tissue), float(skew(x)),
                        float(kurtosis(x)), correlation_length(x, tissue), bright_cluster_assortativity(x, tissue))


def permutation_null(values, tissue: Tissue, n: int = 200, seed: int = 0) -> np.ndarray:
    """Moran's I of randomly shuffled values on the same graph (null distribution)."""
    rng = np.random.default_rng(seed)
    W = _W(tissue)
    x = np.asarray(values, float)
    return np.array([morans_i(rng.permutation(x), tissue, W) for _ in range(n)])
