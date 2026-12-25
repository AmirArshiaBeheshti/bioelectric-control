"""Which approved drugs can move the resting potential of a human iPSC colony?

Builds the whole chain from public data: what the cells express (scRNA-seq), what the
drugs do (ChEMBL), and what that does to Vmem (full electrodiffusion model), with
uncertainty at every step. See docs/HYPOTHESIS.md for the result and its limits.

    git lfs install && git clone https://github.com/andre-norfleet/BETSE-repo
    python examples/drug_screen_hipsc.py \
        --data BETSE-repo \
        --scrna "BETSE-repo/single cell RNA Seq data pluripotent/MK01_PP_U/outs/raw_feature_bc_matrix"

Needs network access to www.ebi.ac.uk and rest.uniprot.org the first time; ChEMBL
records are cached afterwards. About 15 minutes end to end on two CPU cores.
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "docs" / "pharm"


def load_colony(repo):
    """The largest control colony image, segmented into cells and contacts."""
    from PIL import Image

    from bioctrl.geometry import cells_from_flat_image
    files = sorted(glob.glob(os.path.join(repo, "QuantitativeImageAnalysis", "2021 in vitro outcomes",
                                          "Ctrlall_*", "*.png")))
    sizes = {f: Image.open(f).size[0] for f in files}
    best, n_best, out = None, 0, None
    for f in [f for f in files if sizes[f] == max(sizes.values())][:20]:
        t, v, lab = cells_from_flat_image(np.asarray(Image.open(f)), 30)
        if 250 <= t.n_cells <= 700 and t.n_cells > n_best:
            best, n_best, out = f, t.n_cells, (t, v, lab)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="clone of andre-norfleet/BETSE-repo")
    ap.add_argument("--scrna", required=True, help="10x raw_feature_bc_matrix directory")
    ap.add_argument("--samples", type=int, default=120)
    ap.add_argument("--cache", default=str(OUT / "cache"))
    a = ap.parse_args()

    import scanpy as sc

    import bioctrl as bc
    from bioctrl.biophys import solve_steady_state
    from bioctrl.biophys.presets import hipsc_wtc11
    from bioctrl.omics import conductance_shares, edge_connexins
    from bioctrl.pharm import TissueContext, annotate, build_drug_table, confirm_on_tissue, screen, screen_pairs
    from bioctrl.validation import morans_i

    OUT.mkdir(parents=True, exist_ok=True)

    # 1. what the cells express
    ad = sc.read_10x_mtx(a.scrna)
    ad = ad[np.asarray((ad.X > 0).sum(1)).ravel() >= 1000].copy()
    sh = conductance_shares(ad)
    shares = dict(zip(sh.gene, sh.share))
    sh.to_csv(OUT / "conductance_shares.csv", index=False)
    print(f"{ad.n_obs} cells; leading genes per quantity:")
    for q, g in sh.groupby("quantity"):
        print(f"  {q:5s} " + ", ".join(f"{r.gene} {r.share:.2f}" for r in g.head(4).itertuples()))

    # 2. what the drugs do
    drugs = build_drug_table(sorted(shares), cache_dir=a.cache)
    drugs = [d for d in (x.restrict(shares) for x in drugs) if d.actions]
    print(f"\n{len(drugs)} approved small-molecule drugs act on an expressed target")

    # 3. the untreated model: omics-informed, no Kv3.1 (KCNC1 is not expressed here)
    one = bc.Tissue.square(1, 1)
    base = hipsc_wtc11(one, spot_mask=np.zeros(1, bool))
    bio = base.replace(channels={}, Dm={k: float(np.mean(np.asarray(v))) for k, v in base.Dm.items()})
    ctx = TissueContext(bio, shares)
    rest, _ = solve_steady_state(one, bio)
    print(f"untreated model: {float(rest.V[0]):.2f} mV")

    # 4. tier 1 - every drug, with uncertainty, at a 30 min exposure
    tab = annotate(screen(ctx, drugs, concentrations=(1000.0, 10000.0), n_samples=a.samples, rng=0), drugs)
    tab.to_csv(OUT / "screen_all_drugs.csv", index=False)
    t10 = tab[tab.conc_nM == 10000.0]
    cols = ["drug", "delta_mV", "lo_mV", "hi_mV", "viable_fraction", "targets", "best_potency_nM", "evidence_tier"]
    print("\nmost hyperpolarizing at 10 uM (cells still viable):")
    print(t10[(t10.delta_mV < 0) & (t10.viable_fraction > 0.9)].sort_values("delta_mV").head(8)[cols].round(2).to_string(index=False))
    print(f"\n{int((t10.abs_delta_mV < 0.5).sum())} of {len(t10)} drugs change Vmem by less than 0.5 mV")
    herg = t10[t10.targets == "KCNH2"]
    print(f"hERG-only drugs: n={len(herg)}, median |delta| {herg.abs_delta_mV.median():.2f} mV")
    print("flagged as gradient run-down:", ", ".join(t10[t10.viable_fraction <= 0.9].drug) or "none")

    # 5. tier 2 - the hits on the real colony, with gap junctions
    colony, dibac, _ = load_colony(a.data)
    rng = np.random.default_rng(7)
    cx = edge_connexins(colony, {"Cx43": 0.841, "Cx45": 0.159}, seed=11)
    d_med = np.median(np.linalg.norm(colony.positions[colony.edges[:, 0]] - colony.positions[colony.edges[:, 1]], axis=1))
    P = colony.positions / d_med
    f = np.exp(-((P[:, None] - P[None]) ** 2).sum(-1) / 2.0) @ rng.standard_normal(colony.n_cells)
    dm = {k: float(np.mean(np.asarray(v))) for k, v in base.Dm.items()}
    dm["K"] = dm["K"] * np.exp(0.667 * f / f.std() - 0.667 ** 2 / 2)
    bio_col = base.replace(channels={}, connexin=cx, gj_surface=1e-9, Dm=dm)
    picks = [d for d in drugs if d.name in list(t10[t10.viable_fraction > 0.9].sort_values("delta_mV").drug.head(6))
             + ["Digoxin"]]
    tis = confirm_on_tissue(TissueContext(bio_col, shares), colony, picks, 10000.0, statistic=morans_i)
    tis["single_cell_mV"] = tis.drug.map(dict(zip(t10.drug, t10.delta_mV)))
    tis.to_csv(OUT / "tissue_confirmation.csv", index=False)
    print(f"\ncolony of {colony.n_cells} cells, measured Moran's I {morans_i(dibac, colony):.3f}")
    print(tis[["drug", "mean_mV", "delta_mV", "single_cell_mV", "statistic"]].round(2).to_string(index=False))

    # 6. the negative control: gap-junction block, which the measurements already tested
    print("\ngap-junction inhibition (18b-GA in the published experiment):")
    for label, blk in [("untreated", 1.0), ("25 % block (10 uM)", 0.75), ("75 % block (60 uM)", 0.25)]:
        s, _ = solve_steady_state(colony, bio_col.replace(gj_block=blk))
        V = np.asarray(s.V)
        print(f"  {label:20s} mean {V.mean():7.2f} mV   Moran's I {morans_i(V, colony):.3f}")
    print("  measured: control 0.519, 10 uM 0.540, 60 uM 0.519")

    # 7. combinations
    cand = [d for d in drugs if d.name in list(t10[t10.viable_fraction > 0.9].sort_values("delta_mV").drug.head(8))
            + ["Digoxin"]]
    pairs = screen_pairs(ctx, cand, 10000.0, t10, n_samples=60, rng=5)
    pairs.to_csv(OUT / "drug_pairs.csv", index=False)
    print("\nbest combinations:")
    print(pairs.head(5)[["drug", "delta_mV", "expected_mV", "beyond_additive_mV"]].round(2).to_string(index=False))
    print(f"\ntables written to {OUT}")


if __name__ == "__main__":
    main()
