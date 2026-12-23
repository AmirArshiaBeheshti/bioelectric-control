"""Validate bioelectric models against real hiPSC Vmem imaging (Norfleet et al. 2024).

Data: github.com/andre-norfleet/BETSE-repo (DiBAC4(3) images of WTC11 hiPSC colonies,
already segmented by CellProfiler and autoscaled per image; scRNA-seq of the same line).

    git clone https://github.com/andre-norfleet/BETSE-repo
    python examples/validate_hipsc.py BETSE-repo            # full run (~30 min on 2 cores)
    python examples/validate_hipsc.py --plot-only           # redraw from docs/validation/*.csv

Because each image is autoscaled, absolute Vmem is unknown; we compare statistics that
are invariant to any affine intensity map, chiefly Moran's I (spatial autocorrelation on
the cell-contact graph). Models are simulated with full electrodiffusion on the *real
segmented geometry* of control colonies, under each experimental condition:

  control, K+ 10 / 20 mM, 18b-GA 10 / 60 uM (25 % / 75 % GJ block), GJA1 knock-down,
  50:50 mosaic of wild-type and GJA1-knock-down cells.

Hypotheses
  H1  published model: random 50 % of cells with lower K+ permeability + Kv3.1, GJ as published
  H2  same, but heterogeneity spatially correlated over ~1 cell
  H3  omics-informed: K-leak variability sigma = 0.67 and Cx43:Cx45 = 84:16 from scRNA-seq,
      no Kv3.1 (KCNC1 detected in 4 % of cells); knock-down removes only Cx43 junctions
  H4  correlated heterogeneity (~1 cell) with 100x weaker gap-junction coupling
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "docs" / "validation"
ORDER = ["control", "K10", "K20", "bGA10", "bGA60", "GJA1_KD", "mosaic"]
GROUPS = {"control": ["Ctrlall_1", "Ctrlall_2", "Ctrlall_3"], "K10": ["K10all_1"], "K20": ["K20all_1"],
          "bGA10": ["bGA10all_1"], "bGA60": ["bGA60all_1", "bGA60all_1samp"],
          "GJA1_KD": ["LBC2GJA1set_1", "LBC2GJA1set_2"],
          "mosaic": ["GJMosaicWTC11LBC2GJA1_1", "GJMosaicLBC2LBC2GJA1_1", "GJMosaicLBC2LBC2GJA1_fin"]}


def experimental_stats(root):
    from PIL import Image
    from bioctrl.geometry import cells_from_flat_image
    from bioctrl.validation import pattern_stats, permutation_null
    rows = []
    base = Path(root) / "QuantitativeImageAnalysis" / "2021 in vitro outcomes"
    for cond, dirs in GROUPS.items():
        for d in dirs:
            for f in sorted(glob.glob(str(base / d / "*.png"))):
                img = np.asarray(Image.open(f))
                t, v, _ = cells_from_flat_image(img, 30)
                if t.n_cells < 30 or np.ptp(v) == 0:
                    continue
                s = pattern_stats(v, t).as_dict()
                null = permutation_null(v, t, 50)
                s.update(cond=cond, folder=d, file=os.path.basename(f), size=img.shape[0],
                         moran_z=(s["morans_i"] - null.mean()) / null.std())
                rows.append(s)
    return pd.DataFrame(rows).drop_duplicates(subset=["cond", "file"])


def model_stats(root, n_geo=4, seeds=2):
    from PIL import Image
    from bioctrl.biophys import solve_steady_state
    from bioctrl.biophys.calibrate import apply_condition
    from bioctrl.biophys.presets import hipsc_wtc11
    from bioctrl.geometry import cells_from_flat_image
    from bioctrl.omics import edge_connexins
    from bioctrl.validation import correlation_length, morans_i

    base_dir = Path(root) / "QuantitativeImageAnalysis" / "2021 in vitro outcomes" / "Ctrlall_1"
    files = [f for f in sorted(glob.glob(str(base_dir / "*.png"))) if np.asarray(Image.open(f)).shape[0] == 512][:n_geo]

    def field(t, ell, rng):
        d = np.median(np.linalg.norm(t.positions[t.edges[:, 0]] - t.positions[t.edges[:, 1]], axis=1))
        P = t.positions / d
        K = np.exp(-((P[:, None] - P[None]) ** 2).sum(-1) / (2 * ell ** 2))
        f = K @ rng.standard_normal(t.n_cells)
        return f > np.median(f)

    rows = []
    for gi, f in enumerate(files):
        t, _, _ = cells_from_flat_image(np.asarray(Image.open(f)), 30)
        for seed in range(seeds):
            rng = np.random.default_rng(100 * gi + seed)
            kd = rng.random(t.n_cells) < 0.5
            kd_edge = kd[t.edges[:, 0]] | kd[t.edges[:, 1]]
            models = {
                "H1 published": (hipsc_wtc11(t, spot_mask=rng.random(t.n_cells) < 0.5), None),
                "H2 correlated": (hipsc_wtc11(t, spot_mask=field(t, 1.0, rng)), None),
                "H4 correlated + weak GJ": (hipsc_wtc11(t, spot_mask=field(t, 1.0, rng)).replace(gj_surface=1e-9), None),
            }
            cx = edge_connexins(t, {"Cx43": 0.841, "Cx45": 0.159}, seed=int(rng.integers(1 << 30)))
            is43 = np.array([c == "Cx43" for c in cx])
            b3 = hipsc_wtc11(t, spot_mask=np.zeros(t.n_cells, bool))
            b3 = b3.replace(Dm={**b3.Dm, "K": 2.74384e-17 * np.exp(0.667 * rng.standard_normal(t.n_cells) - 0.667 ** 2 / 2)},
                            channels={}, connexin=cx)
            models["H3 omics-informed"] = (b3, is43)
            for name, (bio, c43) in models.items():
                kd_block = np.where(c43, 0.0, 1.0) if c43 is not None else 0.0
                mos_block = np.where((c43 if c43 is not None else True) & kd_edge, 0.0, 1.0)
                conds = {"control": bio, "K10": apply_condition(bio, {"K": 10.0}), "K20": apply_condition(bio, {"K": 20.0}),
                         "bGA10": bio.replace(gj_block=0.75), "bGA60": bio.replace(gj_block=0.25),
                         "GJA1_KD": bio.replace(gj_block=kd_block), "mosaic": bio.replace(gj_block=mos_block)}
                st0 = None
                for c, b in conds.items():
                    s, info = solve_steady_state(t, b, state=st0)
                    st0 = s if c == "control" else st0
                    V = np.asarray(s.V)
                    rows.append(dict(model=name, geo=gi, seed=seed, cond=c, converged=info["converged"],
                                     vmean=V.mean(), vsd=V.std(), moran=morans_i(V, t), corrlen=correlation_length(V, t)))
        print(f"geometry {gi + 1}/{len(files)} done", flush=True)
    return pd.DataFrame(rows)


def plot(exp, table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ex = exp[exp["size"] == 2304].groupby("cond").morans_i
    med, lo, hi = ex.median().reindex(ORDER), ex.quantile(0.25).reindex(ORDER), ex.quantile(0.75).reindex(ORDER)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [2.2, 1]}, layout="constrained")
    x = np.arange(len(ORDER))
    ax.bar(x, med, color="0.8", width=0.7, label="experiment (median, IQR)")
    ax.errorbar(x, med, yerr=[med - lo, hi - med], fmt="none", ecolor="0.35", capsize=3)
    styles = {"H1 published": ("#7f8c8d", "o"), "H3 omics-informed": ("#2c6fbb", "s"),
              "H4 correlated + weak GJ": ("#c0392b", "D")}
    for name, (col, mk) in styles.items():
        row = table[table.hypothesis.str.startswith(name.split()[0] + " ")]
        if len(row):
            ax.plot(x, row.iloc[0][ORDER].astype(float), mk + "-", color=col, ms=5, lw=1.2, label=f"{name}")
    ax.set_xticks(x, ["control", "K⁺ 10", "K⁺ 20", "18βGA 10", "18βGA 60", "GJA1 KD", "mosaic"], fontsize=8)
    ax.set_ylabel("Moran's I of Vmem")
    ax.set_ylim(-0.05, 0.95)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    ax.set_title("Spatial clustering of resting Vmem in hiPSC colonies", fontsize=9)
    t2 = table[~table.hypothesis.str.startswith("EXPERIMENT")]
    ax2.barh(range(len(t2)), t2.rmse, color=["#7f8c8d", "#bbbbbb", "#2c6fbb", "#c0392b"][:len(t2)])
    short = {"H1": "H1 published", "H2": "H2 correlated", "H3": "H3 omics-informed", "H4": "H4 correlated\n+ weak GJ"}
    ax2.set_yticks(range(len(t2)), [short.get(h[:2], h) for h in t2.hypothesis], fontsize=7.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("RMSE vs experiment (7 conditions)")
    for k, v in enumerate(t2.rmse):
        ax2.text(v + 0.005, k, f"{v:.3f}", va="center", fontsize=7.5)
    ax2.set_xlim(0, max(t2.rmse) * 1.3)
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", nargs="?", help="path to a clone of andre-norfleet/BETSE-repo")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--geometries", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.plot_only:
        if not a.repo:
            sys.exit("give the path to BETSE-repo, or --plot-only")
        exp = experimental_stats(a.repo)
        exp.to_csv(OUT / "experimental_stats.csv", index=False)
        mod = model_stats(a.repo, a.geometries)
        mod.to_csv(OUT / "model_stats_example.csv", index=False)
        ex = exp[exp["size"] == 2304].groupby("cond").morans_i.median().reindex(ORDER)
        rows = []
        for name, g in mod.groupby("model"):
            v = g.groupby("cond").moran.median().reindex(ORDER)
            rows.append(dict(hypothesis=name, rmse=float(np.sqrt(np.mean((v - ex) ** 2))),
                             max_err=float(np.max(np.abs(v - ex))), **v.round(3).to_dict()))
        rows.append(dict(hypothesis="EXPERIMENT (2304 px, median)", rmse=0, max_err=0, **ex.round(3).to_dict()))
        pd.DataFrame(rows).to_csv(OUT / "hypothesis_table.csv", index=False)
    exp = pd.read_csv(OUT / "experimental_stats.csv")
    table = pd.read_csv(OUT / "hypothesis_table.csv")
    print(table.round(3).to_string(index=False))
    plot(exp, table, HERE / "docs" / "validation_hipsc.png")
    print("figure: docs/validation_hipsc.png")
