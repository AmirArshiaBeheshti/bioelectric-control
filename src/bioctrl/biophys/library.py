"""Ion profiles, ion channels and connexins with their literature sources.

All gating kinetics below are written in millivolts and milliseconds, the units
of the source papers; the engine converts to SI. Channel kinetics are ported from
BETSE 1.5 (BSD-2-clause, Pietak & Levin 2016, doi:10.3389/fbioe.2016.00055),
which in turn took them from the cited electrophysiology papers, so simulations
here and in BETSE use identical channel models.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import jax.numpy as jnp

F = 96485.0   # Faraday constant [C/mol] (BETSE value)
R = 8.314     # gas constant [J/(mol K)] (BETSE value)

#: Ion species simulated: valence. "M" is BETSE's charge-balancing anion; proteins
#: ("P") are impermeant and enter only through charge balance.
IONS = ("Na", "K", "Cl", "M")
VALENCE = {"Na": 1, "K": 1, "Cl": -1, "M": -1}

#: Free-solution diffusion constants [m^2/s] used for gap-junction flux (BETSE defaults).
D_FREE = {"Na": 1.33e-9, "K": 1.96e-9, "Cl": 2.03e-9, "M": 1.0e-9}


@dataclass(frozen=True)
class IonProfile:
    """Intra- and extracellular concentrations [mM = mol/m^3]."""

    name: str
    cell: dict
    env: dict
    source: str = ""

    def with_env(self, **changes) -> "IonProfile":
        """Copy with modified bath, e.g. ``profile.with_env(K=20.0)`` for K+ supplementation.

        Na+ is lowered by the same amount so that osmolarity and charge stay balanced,
        the usual way K+-supplemented media are made.
        """
        env = dict(self.env)
        for ion, value in changes.items():
            if ion == "K" and "Na" in env:
                env["Na"] -= value - env["K"]
            env[ion] = float(value)
        return IonProfile(self.name + "+" + ",".join(f"{k}{v:g}" for k, v in changes.items()),
                          dict(self.cell), env, self.source)


def _balance(c: dict, protein: float) -> dict:
    """Add the anion M- so that the compartment is electroneutral (as BETSE does)."""
    out = {k: float(c.get(k, 0.0)) for k in ("Na", "K", "Cl")}
    charge = out["Na"] + out["K"] - out["Cl"] - protein
    out["M"] = max(charge, 0.0)
    return out


ION_PROFILES = {
    # BETSE 1.5 betse/science/parameters.py, "mammal" profile
    "mammal": IonProfile(
        "mammal",
        _balance({"Na": 12.0, "K": 139.0, "Cl": 4.0}, 135.0),
        _balance({"Na": 145.0, "K": 5.0, "Cl": 115.0}, 10.0),
        "BETSE 1.5 'mammal' ion profile",
    ),
    # BETSE 1.5, "amphibian" (Xenopus) profile
    "amphibian": IonProfile(
        "amphibian",
        _balance({"Na": 8.0, "K": 125.0, "Cl": 20.0}, 100.0),
        _balance({"Na": 14.5, "K": 0.5, "Cl": 10.5}, 0.0),
        "BETSE 1.5 'amphibian' ion profile (0.1x MMR-like medium)",
    ),
    # WTC11 hiPSC colony model of Norfleet et al. 2024 (Cells 13:1136), BETSE config
    # iPSC_cluster2356.yaml in github.com/andre-norfleet/BETSE-repo
    "hipsc": IonProfile(
        "hipsc",
        _balance({"Na": 8.0, "K": 100.0, "Cl": 60.0}, 33.95),
        _balance({"Na": 113.74, "K": 3.26, "Cl": 100.96}, 32.96),
        "Norfleet et al. 2024 hiPSC BETSE configuration",
    ),
}


# ----------------------------------------------------------------- channels
@dataclass(frozen=True)
class Channel:
    """A gated channel: open probability ``m^p * h^q`` times its maximal permeability.

    ``m_inf, m_tau, h_inf, h_tau`` take Vmem in mV and return the steady-state
    gate value or time constant in ms. ``selectivity`` gives the relative
    permeability of each ion when open.
    """

    name: str
    selectivity: dict
    m_inf: Callable
    m_tau: Callable
    m_pow: int = 1
    h_inf: Callable | None = None
    h_tau: Callable | None = None
    h_pow: int = 0
    v_offset: float = 0.0   # BETSE applies a -10 mV shift to some models
    source: str = ""
    gene: tuple = field(default_factory=tuple)  # human gene symbols (for omics priors)

    def gates_inf(self, V):
        V = V + self.v_offset
        h = self.h_inf(V) if self.h_inf else jnp.ones_like(V)
        return self.m_inf(V), h

    def taus(self, V):
        V = V + self.v_offset
        h = self.h_tau(V) if self.h_tau else jnp.ones_like(V)
        return self.m_tau(V), h

    def open_prob(self, m, h):
        return m ** self.m_pow * h ** self.h_pow


def _boltz(v_half, k):
    return lambda V: 1.0 / (1.0 + jnp.exp((V - v_half) / k))


def _rate(a, x, c):
    """a*x / (1 - exp(-x/c)) with its limit a*c at x == 0 (HH-style rate, per ms)."""
    xs = jnp.where(jnp.abs(x) < 1e-6, 1e-6, x)
    return jnp.where(jnp.abs(x) < 1e-6, a * c, a * xs / (1.0 - jnp.exp(-xs / c)))


def _nav_am(V):
    return _rate(0.182, V + 35.0, 9.0)


def _nav_bm(V):
    return _rate(0.124, -V - 35.0, 9.0)


def _nav_ah(V):
    return _rate(0.024, V + 50.0, 5.0)


def _nav_bh(V):
    return _rate(0.0091, -V - 75.000123, 5.0)


CHANNELS = {
    "Kir2.1": Channel(
        "Kir2.1", {"K": 1.0},
        m_inf=_boltz(-96.48, 23.26), m_tau=lambda V: 3.7 - 3.37 / (1 + jnp.exp((V + 32.9) / 27.93)),
        h_inf=_boltz(-168.28, -44.13), h_tau=lambda V: 0.85 + 306.3 / (1 + jnp.exp((V + 118.29) / -27.23)),
        h_pow=2, source="Makary et al. 2005 J Physiol 568:749 (via BETSE Kir2p1)", gene=("KCNJ2",),
    ),
    "HCN2": Channel(
        "HCN2", {"K": 1.0, "Na": 0.2},
        m_inf=_boltz(-99.0, 6.2), m_tau=lambda V: 184.0 + 0.0 * V,
        v_offset=-10.0, source="Moosmang et al. 2001 Eur J Biochem 268:1646 (via BETSE HCN2)", gene=("HCN2",),
    ),
    "Kv3.1": Channel(
        "Kv3.1", {"K": 1.0},
        m_inf=_boltz(18.7, -9.7), m_tau=lambda V: 20.0 / (1 + jnp.exp((V + 46.56) / -44.14)),
        source="Rettig et al. 1992 EMBO J 11:2473 (via BETSE Kv3p1)", gene=("KCNC1",),
    ),
    "Nav1.2": Channel(
        "Nav1.2", {"Na": 1.0},
        m_inf=lambda V: _nav_am(V) / (_nav_am(V) + _nav_bm(V)),
        m_tau=lambda V: 1.0 / (_nav_am(V) + _nav_bm(V)), m_pow=3,
        h_inf=_boltz(-65.0, 6.2),
        h_tau=lambda V: 1.0 / (_nav_ah(V) + _nav_bh(V)),
        h_pow=1, v_offset=-10.0,
        source="Hamill et al. 1991 Cereb Cortex 1:48 (via BETSE Nav1p2)", gene=("SCN2A",),
    ),
    "K_leak": Channel(
        "K_leak", {"K": 1.0}, m_inf=lambda V: jnp.ones_like(V), m_tau=lambda V: jnp.ones_like(V), m_pow=0,
        source="ungated K+ leak (two-pore-domain K2P family)", gene=("KCNK1", "KCNK2", "KCNK3", "KCNK5", "KCNK6", "KCNK9"),
    ),
    # Light-gated cation channel used as an actuator; reversal ~0 mV because it passes Na+ and K+.
    "ChR2": Channel(
        "ChR2", {"Na": 1.0, "K": 1.0}, m_inf=lambda V: jnp.ones_like(V), m_tau=lambda V: jnp.ones_like(V), m_pow=0,
        source="channelrhodopsin-2-like non-selective cation actuator (opening set by light schedule)",
    ),
}


# ---------------------------------------------------------------- connexins
@dataclass(frozen=True)
class Connexin:
    """Steady-state transjunctional-voltage gating (two-state Boltzmann, symmetric homotypic):

    g(Vj) = g_min + (1 - g_min) / (1 + exp(z F (|Vj| - V0) / (R T)))
    """

    name: str
    V0: float      # mV
    g_min: float
    z: float       # gating valence
    source: str = ""
    gene: str = ""

    def gate(self, Vj_mV, T=310.0):
        A = self.z * F / (R * T) * 1e-3   # per mV
        return self.g_min + (1.0 - self.g_min) / (1.0 + jnp.exp(A * (jnp.abs(Vj_mV) - self.V0)))


CONNEXINS = {
    # Desplantez et al. 2004 Pflugers Arch 448:363 (HeLa, homotypic); means of -/+ Vj polarities
    "Cx43": Connexin("Cx43", 61.85, 0.255, 3.15, "Desplantez et al. 2004 Pflugers Arch 448:363", "GJA1"),
    "Cx45": Connexin("Cx45", 38.7, 0.165, 2.6, "Desplantez et al. 2004 Pflugers Arch 448:363", "GJC1"),
    # Cx40-tag/Cx40-tag, same laboratory, Table 1 of PMC3069306
    "Cx40": Connexin("Cx40", 47.0, 0.22, 3.55, "Desplantez/Weingart lab, PMC3069306 Table 1", "GJA5"),
    # Compr Physiol 2012 review table (V1/2, Gmin); z not tabulated there -> z = 2 assumed
    "Cx26": Connexin("Cx26", 95.0, 0.19, 2.0, "Compr Physiol 2012, doi:10.1002/cphy.c110051 (z assumed)", "GJB2"),
    "Cx32": Connexin("Cx32", 61.5, 0.26, 2.0, "Compr Physiol 2012, doi:10.1002/cphy.c110051 (z assumed)", "GJB1"),
    # BETSE default voltage-sensitive gap junction (threshold 50 mV, minimum 0.05)
    "BETSE": Connexin("BETSE", 50.0, 0.05, 1.7, "BETSE 1.5 default gj gating (threshold 50 mV, min 0.05)", ""),
    "ungated": Connexin("ungated", 1e6, 1.0, 1.0, "no voltage gating", ""),
}
