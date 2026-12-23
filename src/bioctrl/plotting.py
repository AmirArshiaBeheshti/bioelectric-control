"""Matplotlib helpers (imported lazily so the core has no plotting dependency)."""
from __future__ import annotations

import numpy as np


def plot_tissue(tissue, values, ax=None, vmin=-60, vmax=0, cmap="coolwarm", outline=None,
                title=None, colorbar=True):
    """Draw each cell as a hexagon coloured by ``values`` (e.g. Vmem in mV)."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))
    ang = np.deg2rad(np.arange(6) * 60 + 30)
    r = 0.577
    polys = [np.c_[x + r * np.cos(ang), y + r * np.sin(ang)] for x, y in tissue.positions]
    pc = PolyCollection(polys, array=np.asarray(values), cmap=cmap, edgecolors="none")
    pc.set_clim(vmin, vmax)
    ax.add_collection(pc)
    if outline is not None:
        m = tissue.regions[outline] if isinstance(outline, str) else np.asarray(outline)
        ax.scatter(*tissue.positions[m].T, s=4, c="k", marker=".", linewidths=0)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)
    if colorbar:
        ax.figure.colorbar(pc, ax=ax, shrink=0.7, label="Vmem (mV)")
    return pc


def plot_traces(result, mask, ax=None, index: int = 0, stim=None):
    """Mean +- range of Vmem over time for cells inside and outside ``mask``."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3))
    V = result.V[index]
    for sel, label, color in ((mask, "target region", "#c0392b"), (~mask, "rest of tissue", "#2c6fbb")):
        ax.plot(result.t, V[:, sel].mean(1), color=color, label=label)
        ax.fill_between(result.t, V[:, sel].min(1), V[:, sel].max(1), color=color, alpha=0.2, lw=0)
    if stim is not None:
        ax.axvspan(*stim, color="0.85", zorder=0, label="stimulus on")
    ax.set_xlabel("time (a.u.)")
    ax.set_ylabel("Vmem (mV)")
    ax.legend(frameon=False, fontsize=8)
    return ax
