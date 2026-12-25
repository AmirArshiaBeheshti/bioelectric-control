"""Build a drug table from ChEMBL bioactivity records.

ChEMBL is the source for both halves of what a prediction needs: how potently a
compound acts on an ion channel, and whether that compound is an approved medicine.
Nothing is entered by hand except the direction of action for the drug-target pairs
listed in :data:`bioctrl.pharm.library.DIRECTION_OVERRIDES`.

    genes = ["KCNQ2", "ATP1A1", "SCNN1A"]
    drugs = build_drug_table(genes, cache_dir=".cache")

Needs network access to ``www.ebi.ac.uk`` and ``rest.uniprot.org``. Results are
cached, so a second call costs nothing.
"""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from .library import OPEN, Drug, TargetAction, assign_direction

CHEMBL = "https://www.ebi.ac.uk/chembl/api/data"
UNIPROT = "https://rest.uniprot.org/uniprotkb"
HEADERS = {"User-Agent": "bioctrl (research; biophysical modelling)", "Accept": "application/json"}
ACTIVITY_TYPES = "IC50,Ki,Kd,EC50,AC50,Potency"

#: Targets whose data ChEMBL keeps on a complex or family record rather than a subunit.
COMPLEX_SEARCH = {"ATP1A1": "Sodium/potassium-transporting ATPase", "GJA1": "Gap junction alpha-1"}


def _get(url: str, tries: int = 4, pause: float = 0.15):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as r:
                out = json.loads(r.read().decode())
            time.sleep(pause)
            return out
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 + 3 * k)


def _cached(cache_dir, name, make):
    if not cache_dir:
        return make()
    path = os.path.join(cache_dir, name)
    if os.path.exists(path):
        return pd.read_csv(path)
    df = make()
    os.makedirs(cache_dir, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def uniprot_accession(gene: str) -> str | None:
    """Reviewed human UniProt accession for a gene symbol."""
    q = urllib.parse.quote(f"gene_exact:{gene} AND organism_id:9606 AND reviewed:true")
    d = _get(f"{UNIPROT}/search?query={q}&fields=accession&format=json&size=1")
    r = d.get("results") or []
    return r[0]["primaryAccession"] if r else None


def chembl_target(accession: str) -> str | None:
    """Human single-protein ChEMBL target for a UniProt accession."""
    d = _get(f"{CHEMBL}/target.json?target_components__accession={accession}&limit=20")
    sp = [t for t in d.get("targets", []) if t.get("target_type") == "SINGLE PROTEIN"
          and t.get("organism") == "Homo sapiens"]
    return sp[0]["target_chembl_id"] if sp else None


def activities(target_id: str, min_pchembl: float = 4.5, max_records: int = 20000) -> list:
    """Every potency record for a ChEMBL target, down to ``min_pchembl`` (4.5 ~ 30 uM)."""
    out, off = [], 0
    while off < max_records:
        d = _get(f"{CHEMBL}/activity.json?target_chembl_id={target_id}&pchembl_value__gte={min_pchembl}"
                 f"&standard_type__in={ACTIVITY_TYPES}&limit=1000&offset={off}")
        out.extend(d.get("activities", []))
        off += 1000
        if not d.get("page_meta", {}).get("next"):
            break
    return out


def approved_molecules() -> dict:
    """Every ChEMBL molecule that has reached approval, keyed by ChEMBL id."""
    out, off = {}, 0
    while True:
        d = _get(f"{CHEMBL}/molecule.json?max_phase=4&limit=1000&offset={off}")
        for m in d.get("molecules", []):
            out[m["molecule_chembl_id"]] = dict(
                name=(m.get("pref_name") or m["molecule_chembl_id"]).title(),
                max_phase=float(m.get("max_phase") or 0), mtype=m.get("molecule_type"),
                withdrawn=bool(m.get("withdrawn_flag")),
                atc=",".join(list(m.get("atc_classifications") or [])[:3]))
        off += 1000
        if not d.get("page_meta", {}).get("next"):
            break
    return out


def fetch_activities(genes, cache_dir: str | None = None, min_pchembl: float = 4.5,
                     include_complexes: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Raw potency records for every gene, as a tidy table."""
    def make():
        rows = []
        for gene in genes:
            acc = uniprot_accession(gene)
            tids = []
            if acc:
                t = chembl_target(acc)
                if t:
                    tids.append(t)
            if include_complexes and gene in COMPLEX_SEARCH:
                d = _get(f"{CHEMBL}/target/search.json?q={urllib.parse.quote(COMPLEX_SEARCH[gene])}&limit=25")
                tids += [t["target_chembl_id"] for t in d.get("targets", [])
                         if t.get("target_type") in ("PROTEIN COMPLEX", "PROTEIN COMPLEX GROUP", "PROTEIN FAMILY")][:4]
            for tid in dict.fromkeys(tids):
                for a in activities(tid, min_pchembl):
                    rows.append(dict(gene=gene, target=tid, mol=a.get("molecule_chembl_id"),
                                     stype=a.get("standard_type"), rel=a.get("standard_relation"),
                                     value=a.get("standard_value"), units=a.get("standard_units"),
                                     pchembl=a.get("pchembl_value"), assay=a.get("assay_chembl_id"),
                                     desc=(a.get("assay_description") or "")[:300],
                                     organism=a.get("target_organism"), doc=a.get("document_chembl_id")))
            if verbose:
                print(f"  {gene:9s} {len(rows):7d} records so far", flush=True)
        return pd.DataFrame(rows)
    return _cached(cache_dir, "chembl_activities.csv", make)


def build_drug_table(genes, cache_dir: str | None = None, min_pchembl: float = 4.5,
                     approved_only: bool = True, small_molecules_only: bool = True,
                     verbose: bool = True) -> list:
    """Approved drugs acting on ``genes``, as :class:`~bioctrl.pharm.library.Drug` objects.

    One action per drug-target pair: the potency is the geometric median of that pair's
    measurements and the spread is their log10 standard deviation, so a pair measured
    once carries more uncertainty than one measured twenty times.
    """
    act = fetch_activities(genes, cache_dir, min_pchembl, verbose=verbose)
    mols = approved_molecules() if approved_only else {}
    a = act.copy()
    a["value"] = pd.to_numeric(a["value"], errors="coerce")
    a = a[(a.units == "nM") & a.value.notna() & (a.value > 0) & a.rel.isin(["=", "~"])]
    a = a[a.organism.isin(["Homo sapiens"]) | a.organism.isna()]
    if approved_only:
        a = a[a.mol.isin(mols)]
    a = a.assign(log10=np.log10(a.value))
    by_mol = {}
    for (mol, gene), g in a.groupby(["mol", "gene"]):
        meta = mols.get(mol, dict(name=mol, max_phase=np.nan, mtype="Small molecule", withdrawn=False, atc=""))
        dirs = [assign_direction(meta["name"], gene, r.stype, r.desc) for r in g.itertuples()]
        direction = OPEN if sum(d for d, _ in dirs) > 0 else -1
        why = [w for d, w in dirs if d == direction]
        reason = "curated" if any(w.startswith("curated") for w in why) else max(set(why), key=why.count)
        sd = float(np.std(g.log10)) if len(g) > 2 else 0.5
        by_mol.setdefault(mol, []).append(TargetAction(
            gene=gene, potency_nM=float(10 ** np.median(g.log10)), direction=direction,
            n_measurements=len(g), log10_sd=float(np.clip(sd, 0.15, 1.0)),
            evidence=f"ChEMBL n={len(g)}; {reason}"))
    out = []
    for mol, acts in by_mol.items():
        meta = mols.get(mol, dict(name=mol, max_phase=np.nan, mtype="Small molecule", withdrawn=False, atc=""))
        if small_molecules_only and meta.get("mtype") != "Small molecule":
            continue
        out.append(Drug(name=meta["name"], actions=acts, chembl_id=mol, max_phase=meta["max_phase"],
                        atc=meta.get("atc", ""), note="withdrawn" if meta.get("withdrawn") else ""))
    return sorted(out, key=lambda d: d.name)
