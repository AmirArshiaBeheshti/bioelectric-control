"""Arbitrary target Vmem patterns: regions, stripes, gradients, images, functions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tissue import Tissue


@dataclass
class TargetPattern:
    """Per-cell target Vmem (mV), tolerance (mV) and weight.

    A cell counts as correct when ``|V - target| <= tol``. For two-state
    (polarized / depolarized) targets you can instead give ``classes`` and
    thresholds via :meth:`two_state`.
    """

    target: np.ndarray
    tol: np.ndarray | float = 5.0
    weight: np.ndarray | float = 1.0
    name: str = "pattern"

    def __post_init__(self):
        self.target = np.asarray(self.target, float)
        n = self.target.shape[0]
        self.tol = np.broadcast_to(np.asarray(self.tol, float), (n,)).copy()
        self.weight = np.broadcast_to(np.asarray(self.weight, float), (n,)).copy()

    @property
    def n_cells(self):
        return self.target.shape[0]

    # ---------------------------------------------------------------- scoring
    def error(self, V):
        """Weighted mean squared excess error beyond tolerance (mV^2 / 100), per batch row."""
        V = np.atleast_2d(V)
        ex = np.maximum(np.abs(V - self.target) - self.tol, 0.0) / 10.0
        return (self.weight * ex ** 2).sum(-1) / self.weight.sum()

    def accuracy(self, V):
        V = np.atleast_2d(V)
        return (np.abs(V - self.target) <= self.tol).mean(-1)

    # ----------------------------------------------------------- constructors
    @classmethod
    def from_regions(cls, tissue: Tissue, values: dict, background: float = -50.0, tol=5.0):
        t = np.full(tissue.n_cells, float(background))
        for region, v in values.items():
            t[tissue.regions[region]] = v
        return cls(t, tol, name="regions:" + ",".join(values))

    @classmethod
    def from_mask(cls, mask, on: float = -5.0, off: float = -50.0, tol=8.0):
        mask = np.asarray(mask, bool)
        return cls(np.where(mask, on, off), tol, name="mask")

    @classmethod
    def stripes(cls, tissue: Tissue, period: float, axis: int = 0, on=-5.0, off=-50.0, duty=0.5,
                phase: float = 0.0, tol=8.0):
        x = tissue.positions[:, axis] - tissue.positions[:, axis].min() + phase
        mask = (x % period) < duty * period
        return cls(np.where(mask, on, off), tol, name=f"stripes(p={period:g})")

    @classmethod
    def gradient(cls, tissue: Tissue, axis: int = 0, v_start=-55.0, v_end=-10.0, tol=4.0):
        x = tissue.positions[:, axis]
        u = (x - x.min()) / max(np.ptp(x), 1e-12)
        return cls(v_start + u * (v_end - v_start), tol, name="gradient")

    @classmethod
    def from_function(cls, tissue: Tissue, fn, tol=5.0):
        return cls(fn(*tissue.positions.T), tol, name="function")

    @classmethod
    def from_image(cls, tissue: Tissue, image, v_black=-50.0, v_white=-5.0, tol=8.0, flip_y=True):
        """Sample a grayscale image (2-D array or file path) at the cell positions.

        The image is stretched over the tissue's bounding box; black -> ``v_black``.
        """
        if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
            from PIL import Image
            image = np.asarray(Image.open(image).convert("L"), float) / 255.0
        img = np.asarray(image, float)
        if img.ndim == 3:
            img = img[..., :3].mean(-1)
        if img.max() > 1.0:
            img = img / 255.0
        H, W = img.shape
        p = tissue.positions[:, :2]
        lo, hi = p.min(0), p.max(0)
        u = (p - lo) / np.maximum(hi - lo, 1e-12)
        col = np.clip(np.round(u[:, 0] * (W - 1)).astype(int), 0, W - 1)
        row = (1 - u[:, 1]) if flip_y else u[:, 1]
        row = np.clip(np.round(row * (H - 1)).astype(int), 0, H - 1)
        v = img[row, col]
        return cls(v_black + v * (v_white - v_black), tol, name="image")

    @classmethod
    def letter(cls, tissue: Tissue, char: str = "A", on=-5.0, off=-50.0, tol=8.0, size=64):
        """Render a character with Pillow's default font and use it as the target."""
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("L", (size, size), 0)
        d = ImageDraw.Draw(img)
        try:
            font = ImageFont.load_default(size=int(size * 0.9))
        except TypeError:  # Pillow < 10.1
            font = ImageFont.load_default()
        box = d.textbbox((0, 0), char, font=font)
        d.text(((size - (box[2] - box[0])) / 2 - box[0], (size - (box[3] - box[1])) / 2 - box[1]),
               char, fill=255, font=font)
        return cls.from_image(tissue, np.asarray(img) / 255.0, v_black=off, v_white=on, tol=tol)

    def binarize(self, threshold: float | None = None) -> np.ndarray:
        thr = np.mean([self.target.min(), self.target.max()]) if threshold is None else threshold
        return self.target > thr
