"""Screening: rank drugs, and pairs of drugs, by their predicted effect on tissue Vmem.

Two tiers, because they cost very different amounts:

* :func:`screen` treats cells as independent. That is exact for an isolated cell and
  a good approximation wherever gap-junction coupling is weak, and it is fast enough
  to put every drug through a full uncertainty analysis.
* :func:`confirm_on_tissue` re-runs the surviving hits on a real, coupled tissue with
  the full model, which is the check that tier 1 did not mislead.

Nothing here decides that a drug is useful. It produces a ranked, uncertainty-aware
shortlist for an experiment.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import numpy as np
import pandas as pd

from ..biophys.engine import solve_steady_state
from .library import Drug, TargetAction
from .predict import (DEFAULT_EXPOSURE_S, EffectSamples, TissueContext, _free_tissue, _stack,
                      apply_multipliers, ion_multipliers, sample_actions, sample_tissue_multipliers,
                      solve_batch, viable)


def _rows_for(ctx, drugs, concentrations, n_samples, rng, pair=False):
    """Build one (drug, control) pair of parameter sets per sample, for every drug and
    concentration, and return them with an index that says which is which."""
    mults, index = [], []
    for item in drugs:
        ds = item if isinstance(item, (tuple, list)) else (item,)
        for conc in concentrations:
            for s in range(n_samples):
                tm = sample_tissue_multipliers(ctx, rng)
                factors = {}
                for d in ds:
                    sampled = sample_actions(d, rng)
                    for g, f in sampled.at(conc).items():
                        factors[g] = factors.get(g, 1.0) * f    # independent action on a shared target
                dm = ion_multipliers(factors, ctx.shares)
                mults.append({k: tm.get(k, 1.0) * dm.get(k, 1.0) for k in set(tm) | set(dm)})
                mults.append(dict(tm))
                index.append((" + ".join(d.name for d in ds), conc, s))
    return mults, index


def screen(ctx: TissueContext, drugs, concentrations=(1000.0, 10000.0), n_samples: int = 100,
           rng=None, batch: int = 4000, progress=None,
           exposure_s: float | None = DEFAULT_EXPOSURE_S) -> pd.DataFrame:
    """Predicted change in Vmem for every drug at every concentration after ``exposure_s``.

    One row per drug and concentration: the median change, its 95 % interval, the
    fraction of samples that agree on the sign, and the fraction in which the cell's
    ion gradients are still physiological. A large change with a low viable fraction
    is gradient run-down, not bioelectric control, and should not be ranked as a hit.
    """
    rng = np.random.default_rng(rng)
    mults, index = _rows_for(ctx, drugs, concentrations, n_samples, rng)
    V = np.full(len(mults), np.nan)
    ok = np.zeros(len(mults), dtype=bool)
    vb = np.zeros(len(mults), dtype=bool)
    for start in range(0, len(mults), batch):
        chunk = mults[start:start + batch]
        v, c, good = solve_batch(ctx, chunk, exposure_s)
        sl = slice(start, start + len(chunk))
        V[sl], ok[sl], vb[sl] = v, good, viable(c)
        if progress:
            progress(min(start + batch, len(mults)), len(mults))
    V, ok, vb = V.reshape(-1, 2), ok.reshape(-1, 2).all(1), vb.reshape(-1, 2).all(1)
    df = pd.DataFrame(index, columns=["drug", "conc_nM", "sample"])
    df["delta"], df["control_mV"], df["ok"], df["viable"] = V[:, 0] - V[:, 1], V[:, 1], ok, vb
    out = []
    for (name, conc), g in df[df.ok].groupby(["drug", "conc_nM"], sort=False):
        d = g.delta.to_numpy()
        lo, hi = np.percentile(d, [2.5, 97.5])
        p_hyper = float(np.mean(d < 0))
        out.append(dict(drug=name, conc_nM=conc, n=len(d), delta_mV=float(np.median(d)),
                        lo_mV=float(lo), hi_mV=float(hi), control_mV=float(np.median(g.control_mV)),
                        p_hyperpolarizing=p_hyper, sign_confidence=max(p_hyper, 1 - p_hyper),
                        viable_fraction=float(g.viable.mean()), abs_delta_mV=abs(float(np.median(d))),
                        exposure_s=exposure_s))
    return pd.DataFrame(out).sort_values("abs_delta_mV", ascending=False).reset_index(drop=True)


def annotate(table: pd.DataFrame, drugs) -> pd.DataFrame:
    """Add each drug's targets, potency, approval status and strength of evidence.

    ``evidence_tier`` grades how much measurement a prediction rests on, because a
    potency taken from one record carries far more risk than one taken from twenty:
    ``strong`` (at least five measurements on every target it acts on), ``moderate``
    (at least two), ``weak`` (a single measurement somewhere).
    """
    by = {d.name: d for d in drugs}
    rows = []
    for _, r in table.iterrows():
        parts = [by[n] for n in str(r.drug).split(" + ") if n in by]
        acts = [a for d in parts for a in d.actions]
        tg = sorted({a.gene for a in acts})
        n_min = min((a.n_measurements for a in acts), default=0)
        rows.append(dict(targets=",".join(tg), n_targets=len(tg),
                         best_potency_nM=min((d.best_potency_nM for d in parts), default=np.nan),
                         max_phase=min((d.max_phase for d in parts), default=np.nan),
                         min_measurements=n_min,
                         evidence_tier="strong" if n_min >= 5 else "moderate" if n_min >= 2 else "weak",
                         curated_direction=any(a.evidence.endswith("curated") or "curated" in a.evidence for a in acts),
                         evidence="; ".join(sorted({a.evidence for a in acts}))[:200]))
    return pd.concat([table.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def confirm_on_tissue(ctx: TissueContext, tissue, drugs, conc_nM: float, n_samples: int = 1,
                      rng=None, statistic=None) -> pd.DataFrame:
    """Re-run drugs on a real, gap-junction-coupled tissue with the full model.

    ``statistic`` is an optional ``f(V, tissue) -> float`` recorded alongside the mean
    Vmem, e.g. :func:`bioctrl.validation.morans_i` for the spatial pattern.
    """
    rng = np.random.default_rng(rng)
    base_state, _ = solve_steady_state(tissue, ctx.bio)
    V0 = np.asarray(base_state.V)
    rows = [dict(drug="(untreated)", conc_nM=0.0, sample=0, mean_mV=float(V0.mean()), sd_mV=float(V0.std()),
                 delta_mV=0.0, statistic=float(statistic(V0, tissue)) if statistic else np.nan, converged=True)]
    for d in drugs:
        for s in range(n_samples):
            sd = sample_actions(d, rng) if n_samples > 1 else d
            mult = ion_multipliers(sd.at(conc_nM), ctx.shares)
            st, info = solve_steady_state(tissue, apply_multipliers(ctx.bio, mult), state=base_state)
            V = np.asarray(st.V)
            rows.append(dict(drug=d.name, conc_nM=conc_nM, sample=s, mean_mV=float(V.mean()), sd_mV=float(V.std()),
                             delta_mV=float(V.mean() - V0.mean()),
                             statistic=float(statistic(V, tissue)) if statistic else np.nan,
                             converged=bool(info["converged"])))
    return pd.DataFrame(rows)


def screen_pairs(ctx: TissueContext, drugs, conc_nM: float, singles: pd.DataFrame,
                 n_samples: int = 60, rng=None, max_pairs: int | None = None, **kw) -> pd.DataFrame:
    """Score every pair of drugs against the Bliss-independence expectation.

    The expected change of a pair under independence is the sum of the single-drug
    changes. ``beyond_additive_mV`` is how much further the pair goes in the direction
    the pair is already moving: positive means more than its parts, negative means the
    two drugs get in each other's way, which is what happens when both spend the same
    driving force.
    """
    rng = np.random.default_rng(rng)
    single = {r.drug: r.delta_mV for _, r in singles[singles.conc_nM == conc_nM].iterrows()}
    pairs = [p for p in combinations(drugs, 2)]
    if max_pairs:
        pairs = pairs[:max_pairs]
    tab = screen(ctx, pairs, concentrations=(conc_nM,), n_samples=n_samples, rng=rng, **kw)
    exp = [single.get(a.name, np.nan) + single.get(b.name, np.nan) for a, b in pairs]
    key = {" + ".join([a.name, b.name]): e for (a, b), e in zip(pairs, exp)}
    tab["expected_mV"] = tab.drug.map(key)
    tab["excess_mV"] = tab.delta_mV - tab.expected_mV
    tab["beyond_additive_mV"] = tab.excess_mV * np.sign(tab.expected_mV.fillna(0.0))
    return tab.sort_values("delta_mV").reset_index(drop=True)
