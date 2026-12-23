"""From single-cell RNA-seq to bioelectric model priors (WTC11 hiPSC, Norfleet et al. 2024).

The 10x matrix (untreated pluripotent sample MK01_PP_U) is stored with Git LFS in
github.com/andre-norfleet/BETSE-repo under
"single cell RNA Seq data pluripotent/MK01_PP_U/outs/raw_feature_bc_matrix/".

    git lfs install && git clone https://github.com/andre-norfleet/BETSE-repo
    python examples/omics_hipsc.py "BETSE-repo/single cell RNA Seq data pluripotent/MK01_PP_U/outs/raw_feature_bc_matrix"
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc

import bioctrl as bc
from bioctrl.biophys.presets import hipsc_wtc11
from bioctrl.omics import audit_model, biological_log_sd, channel_expression, connexin_composition

OUT = Path(__file__).resolve().parents[1] / "docs"
adata = sc.read_10x_mtx(sys.argv[1])
ngenes = np.asarray((adata.X > 0).sum(1)).ravel()
adata = adata[ngenes >= 1000].copy()       # drop empty droplets
print(f"{adata.n_obs} cells")

df = channel_expression(adata)
print("\nmost abundant bioelectric genes (detected in >= 20 % of cells):")
print(df[df.detection >= 0.2].sort_values("cp10k", ascending=False).head(15).round(3).to_string(index=False))
print("\naudit of the published BETSE hiPSC model against expression:")
print(audit_model(hipsc_wtc11(bc.Tissue.hexagonal(10)), adata).round(3).to_string(index=False))
comp = connexin_composition(adata)
print("\nconnexin composition:", {k: round(v, 3) for k, v in comp.items()})
sig = {c: biological_log_sd(adata, c) for c in ["K_leak", "Kv", "Cl", "connexin", "NaK_pump", "ENaC"]}
print("cell-to-cell log-normal sigma (Poisson-corrected):", {k: round(v, 3) for k, v in sig.items()})

# figure: detection vs abundance of channel / connexin / pump genes, model components highlighted
fig, ax = plt.subplots(figsize=(6.5, 4.2), layout="constrained")
cls_col = {"K_leak": "#2c6fbb", "Kir": "#2c6fbb", "Kv": "#5dade2", "KCa": "#5dade2", "Nav": "#e67e22", "ENaC": "#e67e22",
           "HCN": "#e67e22", "Cl": "#27ae60", "connexin": "#c0392b", "NaK_pump": "#8e44ad", "V_ATPase": "#8e44ad",
           "TRP": "#95a5a6", "Cav": "#95a5a6", "innexin_like": "#95a5a6"}
d = df[df.cp10k > 0]
ax.scatter(d.detection, d.cp10k, s=12, c=[cls_col.get(c, "0.6") for c in d.cls], alpha=0.8, linewidths=0)
offsets = {"GJA1": (-10, 7), "GJC1": (-8, -12), "LRRC8A": (4, 4), "CLIC1": (-36, -11), "ATP1A1": (4, -10),
           "SCNN1A": (-38, 4), "KCNQ2": (-34, 4)}
for g in ["GJA1", "GJC1", "KCNC1", "KCNJ2", "HCN2", "KCNK1", "KCNK5", "ATP1A1", "CLIC1", "SCNN1A", "KCNQ2", "LRRC8A"]:
    r = d[d.gene == g]
    if len(r):
        ax.annotate(g, (r.detection.iloc[0], r.cp10k.iloc[0]), fontsize=7, xytext=offsets.get(g, (3, 3)),
                    textcoords="offset points")
ax.set_xlim(-0.02, 1.0)
ax.set_yscale("log")
ax.set_xlabel("fraction of cells detected")
ax.set_ylabel("mean expression (CP10K)")
ax.set_title(f"Bioelectric genes in hiPSC (n = {adata.n_obs} cells)", fontsize=9)
for lab, col in [("K⁺ channels", "#2c6fbb"), ("Na⁺ / HCN", "#e67e22"), ("Cl⁻", "#27ae60"), ("connexins", "#c0392b"),
                 ("pumps", "#8e44ad")]:
    ax.scatter([], [], c=col, s=12, label=lab)
ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.savefig(OUT / "omics_hipsc.png", dpi=150)
