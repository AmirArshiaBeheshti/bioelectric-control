"""Single-cell / spatial transcriptomics -> priors for bioelectric parameters.

Works on any :class:`anndata.AnnData` with raw counts (10x, Scanpy, Seurat-converted,
Visium/Xenium/MERFISH with ``obsm['spatial']``). Gene symbols are human; mouse and
Xenopus symbols are matched case-insensitively (Kcnj2, kcnj2.L/.S).

What it gives you
-----------------
* :func:`channel_expression` - detection rate and mean CP10K of every bioelectric
  gene (channels, connexins, pumps) overall or per cell type.
* :func:`audit_model` - checks a model's channels and connexins against expression
  (flags channels whose genes are not detected).
* :func:`connexin_composition` - relative connexin mix -> per-edge connexin types.
* :func:`group_scaling` - per-cell-type permeability multipliers from expression.
* :func:`biological_log_sd` - cell-to-cell variability (log-normal sigma) of a gene
  class after removing Poisson sampling noise; use it as the ``sigma`` of
  robustness analyses instead of guessing.
* :func:`tissue_from_spatial` - a Tissue (positions + neighbour graph + cell-type
  regions) straight from spatial transcriptomics coordinates.

Caveat: mRNA is a proxy. It ignores translation, trafficking, gating by ligands and
post-translational regulation, so treat outputs as priors to be calibrated.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

GENE_SETS = {
    "K_leak": ["KCNK1", "KCNK2", "KCNK3", "KCNK4", "KCNK5", "KCNK6", "KCNK9", "KCNK10", "KCNK12", "KCNK13",
               "KCNK15", "KCNK16", "KCNK17", "KCNK18"],
    "Kir": ["KCNJ1", "KCNJ2", "KCNJ3", "KCNJ4", "KCNJ5", "KCNJ6", "KCNJ8", "KCNJ10", "KCNJ11", "KCNJ12",
            "KCNJ13", "KCNJ14", "KCNJ15", "KCNJ16"],
    "Kv": ["KCNA1", "KCNA2", "KCNA3", "KCNA4", "KCNA5", "KCNA6", "KCNA7", "KCNA10", "KCNB1", "KCNB2",
           "KCNC1", "KCNC2", "KCNC3", "KCNC4", "KCND1", "KCND2", "KCND3", "KCNQ1", "KCNQ2", "KCNQ3", "KCNQ4",
           "KCNQ5", "KCNH1", "KCNH2", "KCNH5", "KCNH6", "KCNH7", "KCNH8", "KCNS1", "KCNS2", "KCNS3", "KCNG1",
           "KCNG2", "KCNG3", "KCNG4", "KCNF1", "KCNV1", "KCNV2"],
    "KCa": ["KCNMA1", "KCNN1", "KCNN2", "KCNN3", "KCNN4", "KCNT1", "KCNT2", "KCNU1"],
    "Nav": ["SCN1A", "SCN2A", "SCN3A", "SCN4A", "SCN5A", "SCN8A", "SCN9A", "SCN10A", "SCN11A"],
    "ENaC": ["SCNN1A", "SCNN1B", "SCNN1D", "SCNN1G"],
    "HCN": ["HCN1", "HCN2", "HCN3", "HCN4"],
    "Cl": ["CLCN1", "CLCN2", "CLCN3", "CLCN4", "CLCN5", "CLCN6", "CLCN7", "CFTR", "ANO1", "ANO2", "ANO6",
           "BEST1", "BEST2", "BEST3", "LRRC8A", "LRRC8B", "LRRC8C", "LRRC8D", "LRRC8E", "CLIC1", "CLIC4"],
    "TRP": ["TRPM4", "TRPM7", "TRPV4", "TRPC1", "TRPC3", "TRPC4", "TRPC6", "TRPA1"],
    "Cav": ["CACNA1A", "CACNA1B", "CACNA1C", "CACNA1D", "CACNA1E", "CACNA1G", "CACNA1H", "CACNA1I"],
    "connexin": ["GJA1", "GJA3", "GJA4", "GJA5", "GJA8", "GJA9", "GJA10", "GJB1", "GJB2", "GJB3", "GJB4",
                 "GJB5", "GJB6", "GJB7", "GJC1", "GJC2", "GJC3", "GJD2", "GJD3", "GJD4", "GJE1"],
    "innexin_like": ["PANX1", "PANX2", "PANX3"],
    "NaK_pump": ["ATP1A1", "ATP1A2", "ATP1A3", "ATP1A4", "ATP1B1", "ATP1B2", "ATP1B3", "FXYD1", "FXYD2"],
    "V_ATPase": ["ATP6V0A1", "ATP6V0A2", "ATP6V0A4", "ATP6V1A", "ATP6V1B1", "ATP6V1B2"],
}

#: model ion / channel each gene class informs
CLASS_TO_MODEL = {
    "K_leak": ("Dm", "K"), "Kir": ("channels", "Kir2.1"), "HCN": ("channels", "HCN2"),
    "Nav": ("channels", "Nav1.2"), "ENaC": ("Dm", "Na"), "Cl": ("Dm", "Cl"), "NaK_pump": ("alpha_NaK", None),
}

GENE_TO_CONNEXIN = {"GJA1": "Cx43", "GJC1": "Cx45", "GJA5": "Cx40", "GJB2": "Cx26", "GJB1": "Cx32"}


def _match(var_names, symbol):
    """Index of a human symbol in var_names, accepting mouse/Xenopus forms."""
    names = pd.Index(var_names)
    if symbol in names:
        return [names.get_loc(symbol)]
    low = names.str.lower()
    s = symbol.lower()
    hits = np.where((low == s) | low.str.match(rf"^{re.escape(s)}\.(l|s)$"))[0]
    return list(hits)


def _counts_and_size(adata, layer=None):
    from scipy import sparse
    X = adata.layers[layer] if layer else adata.X
    X = sparse.csr_matrix(X)
    size = np.asarray(X.sum(1)).ravel()
    return X, size


def _gene_matrix(adata, genes, layer=None):
    X, size = _counts_and_size(adata, layer)
    cols, found = [], []
    for g in genes:
        idx = _match(adata.var_names, g)
        if idx:
            cols.append(np.asarray(X[:, idx].sum(1)).ravel())
            found.append(g)
    M = np.stack(cols, 1) if cols else np.zeros((adata.n_obs, 0))
    return M, size, found


def channel_expression(adata, groupby: str | None = None, layer: str | None = None,
                       gene_sets: dict | None = None) -> pd.DataFrame:
    """Tidy table: gene, class, group, detection fraction, mean CP10K."""
    sets = gene_sets or GENE_SETS
    rows = []
    groups = [("all", np.ones(adata.n_obs, bool))] if groupby is None else \
        [(g, (adata.obs[groupby] == g).values) for g in adata.obs[groupby].unique()]
    for cls, genes in sets.items():
        M, size, found = _gene_matrix(adata, genes, layer)
        for name, mask in groups:
            for k, g in enumerate(found):
                c = M[mask, k]
                rows.append(dict(gene=g, cls=cls, group=name, detection=float(np.mean(c > 0)),
                                 cp10k=float(np.mean(c / np.maximum(size[mask], 1) * 1e4))))
    return pd.DataFrame(rows)


def class_scores(adata, layer=None, gene_sets=None) -> pd.DataFrame:
    """Per-cell CP10K summed over each gene class."""
    sets = gene_sets or GENE_SETS
    out = {}
    for cls, genes in sets.items():
        M, size, _ = _gene_matrix(adata, genes, layer)
        out[cls] = M.sum(1) / np.maximum(size, 1) * 1e4
    return pd.DataFrame(out, index=adata.obs_names)


def audit_model(bio, adata, min_detection: float = 0.1, layer=None) -> pd.DataFrame:
    """Flag model channels/connexins whose genes are rarely detected in the data."""
    from .biophys.library import CHANNELS, CONNEXINS
    rows = []
    for name in getattr(bio, "channels", {}):
        genes = CHANNELS[name].gene
        if not genes:
            continue
        M, size, found = _gene_matrix(adata, genes, layer)
        det = float(np.mean(M.sum(1) > 0)) if found else 0.0
        rows.append(dict(component=name, genes=",".join(genes), detection=det,
                         verdict="supported" if det >= min_detection else "NOT SUPPORTED by expression"))
    cxs = bio.connexin if isinstance(bio.connexin, (list, tuple)) else [bio.connexin]
    for cx in set(cxs):
        gene = CONNEXINS[cx].gene if cx in CONNEXINS else ""
        if gene:
            M, size, found = _gene_matrix(adata, [gene], layer)
            det = float(np.mean(M[:, 0] > 0)) if found else 0.0
            rows.append(dict(component=cx, genes=gene, detection=det,
                             verdict="supported" if det >= min_detection else "NOT SUPPORTED by expression"))
    for gene, cx in GENE_TO_CONNEXIN.items():
        M, size, found = _gene_matrix(adata, [gene], layer)
        det = float(np.mean(M[:, 0] > 0)) if found else 0.0
        if det >= min_detection and cx not in cxs:
            rows.append(dict(component=cx, genes=gene, detection=det, verdict="EXPRESSED but missing from model"))
    return pd.DataFrame(rows)


def connexin_composition(adata, layer=None, min_detection: float = 0.05) -> dict:
    """Relative connexin mix (CP10K share) among connexins with a gating model."""
    M, size, found = _gene_matrix(adata, list(GENE_TO_CONNEXIN), layer)
    cp = (M / np.maximum(size[:, None], 1) * 1e4).mean(0)
    det = (M > 0).mean(0)
    keep = {GENE_TO_CONNEXIN[g]: float(c) for g, c, d in zip(found, cp, det) if d >= min_detection}
    tot = sum(keep.values())
    return {k: v / tot for k, v in keep.items()} if tot else {}


def edge_connexins(tissue, composition: dict, seed: int | None = 0, mode: str = "sample") -> list:
    """Assign a connexin type to every gap junction from a composition dict.

    mode "sample": each junction drawn with the given probabilities; "dominant":
    all junctions use the most abundant connexin.
    """
    names = list(composition)
    if mode == "dominant":
        best = max(composition, key=composition.get)
        return [best] * tissue.n_edges
    p = np.array([composition[n] for n in names])
    rng = np.random.default_rng(seed)
    return list(rng.choice(names, size=tissue.n_edges, p=p / p.sum()))


def group_scaling(adata, groupby: str, cls: str, reference: str | None = None, layer=None,
                  exponent: float = 1.0) -> dict:
    """Multiplier per group for the parameter informed by gene class ``cls``:
    (mean class CP10K in group / in reference group or overall) ** exponent."""
    s = class_scores(adata, layer)[cls]
    g = adata.obs[groupby]
    ref = s[g == reference].mean() if reference is not None else s.mean()
    return {k: float((s[g == k].mean() / ref) ** exponent) if ref > 0 else np.nan for k in g.unique()}


def biological_log_sd(adata, cls: str, layer=None, min_mean_counts: float = 0.5) -> float:
    """Cell-to-cell log-normal sigma of a gene class's expression, after subtracting
    Poisson (sampling) noise: CV2_bio = CV2_obs - mean(1/(s_i * mu)), sigma = sqrt(log(1+CV2_bio)).

    Returns NaN if the class is too lowly expressed to tell biology from sampling noise.
    """
    M, size, _ = _gene_matrix(adata, GENE_SETS[cls], layer)
    c = M.sum(1)
    if c.mean() < min_mean_counts:
        return float("nan")
    sf = size / size.mean()
    x = c / sf
    mu, var = x.mean(), x.var()
    cv2 = var / mu ** 2 - np.mean(1.0 / sf) / mu
    return float(np.sqrt(np.log1p(max(cv2, 0.0))))


def tissue_from_spatial(adata, key: str = "spatial", groupby: str | None = None, k_neighbours: int | None = None,
                        cutoff_factor: float = 1.5):
    """Tissue from spatial coordinates (``adata.obsm[key]``) with Delaunay neighbours;
    each category of ``groupby`` becomes a region."""
    from .geometry import neighbour_graph
    from .tissue import Tissue
    pos = np.asarray(adata.obsm[key], float)
    t = Tissue(pos, neighbour_graph(pos, cutoff_factor))
    if groupby is not None:
        for g in adata.obs[groupby].unique():
            t.add_region(str(g), (adata.obs[groupby] == g).values)
    return t


#: How a gene's expression turns into a share of a model conductance.
#:
#: Channels of the same ion sit in the membrane in parallel, so each carries a share
#: of that ion's conductance in proportion to how much of it there is. A pump is not
#: like that: its alpha subunit is the catalytic one and the beta and FXYD subunits are
#: obligatory partners, so a drug that inhibits an alpha isoform stops the whole pump
#: rather than a fraction of it. Shares are therefore taken over the alpha isoforms
#: alone, and the accessory subunits, which are not what the drugs bind, are left out.
SHARE_GROUPS = {
    "K": ["K_leak", "Kir", "Kv", "KCa"],
    "Na": ["Nav", "ENaC", "HCN", "TRP", "Cav"],
    "Cl": ["Cl"],
    "pump": ["NaK_pump"],
    "gj": ["connexin"],
}
#: Genes that are obligatory partners rather than parallel units; see SHARE_GROUPS.
ACCESSORY_SUBUNITS = {"ATP1B1", "ATP1B2", "ATP1B3", "FXYD1", "FXYD2"}


def conductance_shares(adata, layer=None, min_detection: float = 0.05, gene_sets: dict | None = None,
                       groups: dict | None = None) -> pd.DataFrame:
    """Share of each model conductance carried by each expressed gene.

    Returns a tidy table with ``gene``, ``cls``, ``quantity`` (K, Na, Cl, pump or gj),
    ``detection``, ``cp10k`` and ``share``, where the shares of one quantity sum to 1.
    Feed ``dict(zip(df.gene, df.share))`` to :class:`bioctrl.pharm.TissueContext`.

    Genes detected in fewer than ``min_detection`` of cells are dropped: a transcript
    seen in a handful of cells cannot be assumed to make a working channel.
    """
    expr = channel_expression(adata, layer=layer, gene_sets=gene_sets)
    groups = groups or SHARE_GROUPS
    cls_to_quantity = {c: q for q, cs in groups.items() for c in cs}
    df = expr[expr.cls.isin(cls_to_quantity)].copy()
    df["quantity"] = df.cls.map(cls_to_quantity)
    df = df[(df.detection >= min_detection) & (df.cp10k > 0) & ~df.gene.isin(ACCESSORY_SUBUNITS)].copy()
    df["share"] = df.groupby("quantity").cp10k.transform(lambda s: s / s.sum())
    return df.sort_values(["quantity", "share"], ascending=[True, False]).reset_index(drop=True)
