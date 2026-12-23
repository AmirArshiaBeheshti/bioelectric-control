"""Ready-made cell-type models with their sources.

``hipsc_wtc11`` reproduces the published BETSE model of WTC11 human iPSC colonies
(Norfleet et al. 2024, Cells 13:1136, doi:10.3390/cells13131136; configuration
iPSC_cluster2356.yaml in github.com/andre-norfleet/BETSE-repo): PSO-optimised
membrane diffusion constants, a random 50 % of cells with lower K+ permeability
plus Kv3.1 channels, voltage-gated gap junctions (threshold 50 mV, minimum 0.05).

``betse_default`` is BETSE 1.5's default configuration (mammal ions).
``xenopus_ectoderm`` uses BETSE's amphibian ion profile with BETSE default
permeabilities; it is *not* calibrated and is meant as a starting point for
:func:`bioctrl.biophys.calibrate.calibrate`.
"""
from __future__ import annotations

import numpy as np

from ..tissue import Tissue
from .engine import Biophysics, Geometry
from .library import ION_PROFILES, Connexin, CONNEXINS


def betse_connexin(threshold_mV: float, g_min: float, window_mV: float = 15.0, T: float = 310.0) -> str:
    """Register (and return the name of) a gating curve matching BETSE's gj settings."""
    from .library import F, R
    name = f"BETSE_{threshold_mV:g}_{g_min:g}_{window_mV:g}"
    CONNEXINS.setdefault(name, Connexin(name, threshold_mV, g_min, R * T / (F * window_mV * 1e-3),
                                        f"BETSE gj gating: threshold {threshold_mV} mV, min {g_min}", ""))
    return name


def hipsc_wtc11(tissue: Tissue, spot_fraction: float = 0.5, seed: int | None = 0,
                spot_mask: np.ndarray | None = None) -> Biophysics:
    N = tissue.n_cells
    if spot_mask is None:
        spot_mask = np.random.default_rng(seed).random(N) < spot_fraction
    return Biophysics(
        profile=ION_PROFILES["hipsc"],
        Dm={"Na": 4.478e-18, "K": np.where(spot_mask, 1.274e-17, 2.74384e-17), "Cl": 1.973e-19, "M": 0.3e-20},
        channels={"Kv3.1": np.where(spot_mask, 6.71e-16, 0.0)},
        connexin=betse_connexin(50.0, 0.05),
        gj_surface=1.0e-7, alpha_NaK=1.0e-7, Cm=0.05, T=310.0,
        geometry=Geometry(radius=5.0e-6, height=10.0e-6, spacing=26e-9),
    )


def betse_default(tissue: Tissue | None = None) -> Biophysics:
    return Biophysics(
        profile=ION_PROFILES["mammal"],
        Dm={"Na": 2.0e-18, "K": 1.0e-18, "Cl": 1.0e-18, "M": 1.0e-18},
        connexin=betse_connexin(15.0, 0.10), gj_surface=5.0e-8, alpha_NaK=1.0e-7, Cm=0.05,
    )


def xenopus_ectoderm(tissue: Tissue | None = None) -> Biophysics:
    return Biophysics(
        profile=ION_PROFILES["amphibian"],
        Dm={"Na": 2.0e-18, "K": 1.0e-18, "Cl": 1.0e-18, "M": 1.0e-18},
        connexin="Cx43", gj_surface=5.0e-8, alpha_NaK=1.0e-7, Cm=0.05, T=295.0,
    )


PRESETS = {"hipsc_wtc11": hipsc_wtc11, "betse_default": betse_default, "xenopus_ectoderm": xenopus_ectoderm}
