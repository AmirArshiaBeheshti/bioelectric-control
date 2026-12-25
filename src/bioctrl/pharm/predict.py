"""From a drug's target actions to a predicted change in tissue Vmem, with uncertainty.

The chain is:

    concentration -> Hill occupancy of each target -> that target's conductance factor
    -> conductance of the ion it carries, weighted by the target's expression share
    -> membrane model -> resting Vmem

Every step that is uncertain is sampled rather than assumed: the potency (from the
spread of the measurements behind it), the efficacy of an opener, the expression
shares, and the baseline conductances of the tissue itself. Predictions are therefore
distributions, and a drug whose effect is not separable from zero says so.

Drug and control are solved as a matched pair for each sample, so the reported change
is within-sample and does not inherit the tissue's own parameter variance.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..biophys.engine import Biophysics, compile_model, initial_state, simulate_biophys, solve_steady_state
from ..tissue import Tissue
from .library import GENE_ION, OPEN, Drug

ION_KEYS = ("K", "Na", "Cl")

#: Intracellular concentrations outside this band mean the cell has run its gradients
#: down rather than settled at a new resting potential. Such a prediction is reported,
#: but marked not viable, because the model has no volume regulation or cell death.
VIABLE = {"Na": (0.5, 60.0), "K": (20.0, 200.0), "Cl": (1.0, 150.0)}

#: Default exposure. A drug is judged by where Vmem has got to after a realistic
#: incubation, not at infinite time: pump inhibition in particular keeps moving for
#: hours, and its asymptote is gradient collapse, not a resting state.
DEFAULT_EXPOSURE_S = 1800.0


@dataclass
class TissueContext:
    """What a prediction needs about the cells being treated.

    Attributes
    ----------
    bio : the calibrated :class:`~bioctrl.biophys.Biophysics` of the untreated tissue.
    shares : gene symbol -> fraction of its ion's conductance that this gene carries,
        normally from :func:`bioctrl.omics.channel_expression` of the same cells.
    prior_log10_sd : per-quantity spread of the baseline conductances, as log10 units,
        for sampling the tissue the drug acts on.
    """

    bio: Biophysics
    shares: dict
    prior_log10_sd: dict = field(default_factory=lambda: {"K": 0.29, "Na": 0.29, "Cl": 0.08,
                                                          "pump": 0.11, "gj": 0.21})

    @property
    def genes(self) -> list:
        return sorted(self.shares)

    def share(self, gene: str) -> float:
        return float(self.shares.get(gene, 0.0))


def ion_multipliers(factors: dict, shares: dict) -> dict:
    """Per-quantity conductance multipliers from per-gene conductance factors.

    A gene carrying share *s* of its ion's conductance and multiplied by *f* changes
    that ion's total conductance by ``1 + s (f - 1)``; the contributions add.
    """
    out = {k: 1.0 for k in (*ION_KEYS, "pump", "gj")}
    for gene, f in factors.items():
        ion = GENE_ION.get(gene)
        if ion is None:
            continue
        out[ion] = out[ion] + shares.get(gene, 0.0) * (f - 1.0)
    return {k: max(v, 0.0) for k, v in out.items()}


def apply_multipliers(bio: Biophysics, mult: dict) -> Biophysics:
    """A copy of ``bio`` with its conductances scaled by ``mult``."""
    Dm = {k: np.asarray(v, float) * mult.get(k, 1.0) for k, v in bio.Dm.items()}
    return replace(bio, Dm=Dm, alpha_NaK=np.asarray(bio.alpha_NaK, float) * mult.get("pump", 1.0),
                   gj_block=np.asarray(bio.gj_block, float) * mult.get("gj", 1.0))


def sample_actions(drug: Drug, rng, efficacy_log10_sd: float = 0.2) -> Drug:
    """One draw of a drug's pharmacology: potencies from their measured spread, and
    the efficacy of each opener from its prior."""
    acts = []
    for a in drug.actions:
        p = a.potency_nM * 10.0 ** (a.log10_sd * rng.standard_normal())
        eff = a.efficacy * 10.0 ** (efficacy_log10_sd * rng.standard_normal()) if a.direction == OPEN else a.efficacy
        acts.append(replace(a, potency_nM=float(p), efficacy=float(max(eff, 1.0))))
    return replace(drug, actions=acts)


def sample_tissue_multipliers(ctx: TissueContext, rng) -> dict:
    """One draw of the untreated tissue's own conductances."""
    return {k: 10.0 ** (sd * rng.standard_normal()) for k, sd in ctx.prior_log10_sd.items()}


def _free_tissue(n: int) -> Tissue:
    return Tissue(np.c_[np.arange(n, dtype=float), np.zeros(n)], np.zeros((0, 2), dtype=int))


def _stack(bio: Biophysics, mults: list) -> Biophysics:
    """One Biophysics whose N cells each carry one entry of ``mults``."""
    n = len(mults)
    base = {k: float(np.mean(np.asarray(v, float))) for k, v in bio.Dm.items()}
    Dm = {k: np.full(n, base[k]) for k in bio.Dm}
    for k in ION_KEYS:
        if k in Dm:
            Dm[k] = Dm[k] * np.array([m.get(k, 1.0) for m in mults])
    alpha = float(np.mean(np.asarray(bio.alpha_NaK, float))) * np.array([m.get("pump", 1.0) for m in mults])
    ch = {name: np.full(n, float(np.mean(np.asarray(v, float)))) for name, v in bio.channels.items()}
    return replace(bio, Dm=Dm, alpha_NaK=alpha, channels=ch, connexin="ungated", gj_block=0.0)


def viable(c) -> np.ndarray:
    """True where every intracellular concentration is still in a physiological band."""
    from .library import GENE_ION  # noqa: F401  (keeps the import graph obvious)
    from ..biophys.library import IONS
    c = np.atleast_2d(np.asarray(c, float))
    ok = np.ones(c.shape[0], dtype=bool)
    for k, ion in enumerate(IONS):
        if ion in VIABLE:
            lo, hi = VIABLE[ion]
            ok &= (c[:, k] >= lo) & (c[:, k] <= hi)
    return ok


@dataclass
class EffectSamples:
    """Paired drug and control membrane potentials, one pair per sample."""

    drug: np.ndarray      # (n_samples,) Vmem with the drug [mV]
    control: np.ndarray   # (n_samples,) Vmem of the same sampled tissue, untreated
    converged: np.ndarray
    viable: np.ndarray | None = None       # intracellular ions still physiological
    exposure_s: float | None = None

    @property
    def delta(self) -> np.ndarray:
        return self.drug - self.control

    @property
    def usable(self) -> np.ndarray:
        return self.converged if self.viable is None else (self.converged & self.viable)

    def summary(self) -> dict:
        d = self.delta[self.usable]
        frac_viable = float(np.mean(self.viable)) if self.viable is not None else 1.0
        if d.size == 0:
            return dict(n=0, delta_mV=np.nan, lo=np.nan, hi=np.nan, p_hyperpolarizing=np.nan,
                        sign_confidence=np.nan, viable_fraction=frac_viable)
        lo, hi = np.percentile(d, [2.5, 97.5])
        p_hyper = float(np.mean(d < 0))
        return dict(n=int(d.size), delta_mV=float(np.median(d)), lo=float(lo), hi=float(hi),
                    p_hyperpolarizing=p_hyper, sign_confidence=float(max(p_hyper, 1 - p_hyper)),
                    viable_fraction=frac_viable)


def solve_batch(ctx: TissueContext, mults: list, exposure_s: float | None = DEFAULT_EXPOSURE_S,
                dt: float = 1.0):
    """Vmem and intracellular concentrations for a batch of parameter sets.

    With ``exposure_s`` the cells start from their untreated resting state and are
    integrated for that long, which is what an incubation measures. With
    ``exposure_s=None`` the asymptotic steady state is solved instead; for anything
    that touches the pump the asymptote is gradient run-down, so prefer an exposure.
    """
    tissue = _free_tissue(len(mults))
    bio = _stack(ctx.bio, mults)
    if exposure_s is None:
        s, info = solve_steady_state(tissue, bio)
        res = np.asarray(info.get("per_cell_residual", np.zeros(len(mults))))
        return np.asarray(s.V), np.asarray(s.c), res < 1e-5
    rest, info0 = solve_steady_state(tissue, _stack(ctx.bio, [{} for _ in mults]))
    r = simulate_biophys(tissue, bio, t_end=exposure_s, dt=dt, state=rest,
                         record_every=max(1, int(exposure_s / dt)))
    V, c = np.asarray(r.final.V), np.asarray(r.final.c)
    return V, c, np.isfinite(V) & (np.asarray(info0.get("per_cell_residual", np.zeros(len(mults)))) < 1e-5)


def predict_effect(ctx: TissueContext, drug: Drug, conc_nM: float, n_samples: int = 200,
                   rng=None, vary_pharmacology: bool = True, vary_tissue: bool = True,
                   exposure_s: float | None = DEFAULT_EXPOSURE_S) -> EffectSamples:
    """Vmem with and without ``drug`` at ``conc_nM`` after ``exposure_s``, over ``n_samples`` draws.

    Both members of a pair see the same sampled tissue, so their difference isolates
    the drug. Cells are solved independently, which is exact for an isolated cell and
    is the regime the hiPSC data supports (weak gap-junction coupling).
    """
    rng = np.random.default_rng(rng)
    mults = []
    for _ in range(n_samples):
        tm = sample_tissue_multipliers(ctx, rng) if vary_tissue else {}
        d = sample_actions(drug, rng) if vary_pharmacology else drug
        dm = ion_multipliers(d.at(conc_nM), ctx.shares)
        mults.append({k: tm.get(k, 1.0) * dm.get(k, 1.0) for k in set(tm) | set(dm)})
        mults.append(dict(tm))                                   # matched control
    V, c, ok = solve_batch(ctx, mults, exposure_s)
    V = V.reshape(n_samples, 2)
    vb = viable(c).reshape(n_samples, 2).all(1)
    return EffectSamples(V[:, 0], V[:, 1], ok.reshape(n_samples, 2).all(1), vb, exposure_s)
