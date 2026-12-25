"""Drugs, their molecular targets, and how a target maps onto the tissue model.

A :class:`Drug` carries one :class:`TargetAction` per molecular target it is known
to modulate. Each action records a measured potency, a *direction* (block or open),
how that direction was decided, and the spread of the underlying measurements, so
every prediction downstream can carry its uncertainty.

Nothing here is invented: potencies come from ChEMBL bioactivity records
(:mod:`bioctrl.pharm.chembl`), and a direction is either read from the assay
description or taken from the curated table below, which cites its source.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

import numpy as np

#: Which model quantity a gene's conductance belongs to.
GENE_ION = {
    # potassium
    "KCNQ1": "K", "KCNQ2": "K", "KCNQ3": "K", "KCNQ4": "K", "KCNQ5": "K",
    "KCNK1": "K", "KCNK2": "K", "KCNK3": "K", "KCNK5": "K", "KCNK6": "K", "KCNK9": "K",
    "KCNK10": "K", "KCNK12": "K", "KCNK13": "K", "KCNK15": "K", "KCNK16": "K", "KCNK17": "K", "KCNK18": "K",
    "KCNJ1": "K", "KCNJ2": "K", "KCNJ3": "K", "KCNJ4": "K", "KCNJ5": "K", "KCNJ8": "K", "KCNJ10": "K",
    "KCNJ11": "K", "KCNJ12": "K", "KCNJ13": "K", "KCNJ14": "K", "KCNJ15": "K", "KCNJ16": "K",
    "KCNA1": "K", "KCNA2": "K", "KCNA3": "K", "KCNA4": "K", "KCNA5": "K", "KCNA7": "K", "KCNA10": "K",
    "KCNB1": "K", "KCNB2": "K", "KCNC1": "K", "KCNC2": "K", "KCNC3": "K", "KCNC4": "K",
    "KCND1": "K", "KCND2": "K", "KCND3": "K", "KCNH1": "K", "KCNH2": "K", "KCNH5": "K", "KCNH6": "K",
    "KCNH7": "K", "KCNH8": "K", "KCNS1": "K", "KCNS2": "K", "KCNS3": "K", "KCNG1": "K", "KCNG2": "K",
    "KCNG3": "K", "KCNG4": "K", "KCNF1": "K", "KCNV1": "K", "KCNV2": "K",
    "KCNMA1": "K", "KCNN1": "K", "KCNN2": "K", "KCNN3": "K", "KCNN4": "K", "KCNT1": "K", "KCNT2": "K", "KCNU1": "K",
    # sodium and non-selective cation (depolarizing)
    "SCN1A": "Na", "SCN2A": "Na", "SCN3A": "Na", "SCN4A": "Na", "SCN5A": "Na", "SCN8A": "Na",
    "SCN9A": "Na", "SCN10A": "Na", "SCN11A": "Na",
    "SCNN1A": "Na", "SCNN1B": "Na", "SCNN1D": "Na", "SCNN1G": "Na",
    "HCN1": "Na", "HCN2": "Na", "HCN3": "Na", "HCN4": "Na",
    "TRPM4": "Na", "TRPM7": "Na", "TRPV4": "Na", "TRPC1": "Na", "TRPC3": "Na", "TRPC4": "Na",
    "TRPC6": "Na", "TRPA1": "Na",
    "CACNA1A": "Na", "CACNA1B": "Na", "CACNA1C": "Na", "CACNA1D": "Na", "CACNA1E": "Na",
    "CACNA1G": "Na", "CACNA1H": "Na", "CACNA1I": "Na",
    # chloride
    "CLCN1": "Cl", "CLCN2": "Cl", "CLCN3": "Cl", "CLCN4": "Cl", "CLCN5": "Cl", "CLCN6": "Cl", "CLCN7": "Cl",
    "CFTR": "Cl", "ANO1": "Cl", "ANO2": "Cl", "ANO6": "Cl", "BEST1": "Cl", "BEST2": "Cl", "BEST3": "Cl",
    "LRRC8A": "Cl", "LRRC8B": "Cl", "LRRC8C": "Cl", "LRRC8D": "Cl", "LRRC8E": "Cl",
    "CLIC1": "Cl", "CLIC4": "Cl",
    # Na/K-ATPase and gap junctions are separate model quantities
    "ATP1A1": "pump", "ATP1A2": "pump", "ATP1A3": "pump", "ATP1A4": "pump",
    "ATP1B1": "pump", "ATP1B2": "pump", "ATP1B3": "pump", "FXYD1": "pump", "FXYD2": "pump",
    "GJA1": "gj", "GJA3": "gj", "GJA4": "gj", "GJA5": "gj", "GJA8": "gj", "GJB1": "gj", "GJB2": "gj",
    "GJB3": "gj", "GJB4": "gj", "GJB5": "gj", "GJB6": "gj", "GJC1": "gj", "GJC2": "gj", "GJC3": "gj",
    "GJD2": "gj", "GJD3": "gj", "PANX1": "gj",
}

BLOCK, OPEN = -1, +1

#: Direction of action for drug-target pairs whose pharmacology is established.
#: Key is ``(lowercase drug name, gene)``. Used in place of the keyword heuristic,
#: and recorded as the evidence for that action.
DIRECTION_OVERRIDES = {
    # KCNQ (Kv7) openers - anticonvulsants acting by opening the M-current
    ("retigabine", "KCNQ2"): (OPEN, "Kv7 opener (anticonvulsant class mechanism)"),
    ("ezogabine", "KCNQ2"): (OPEN, "Kv7 opener (anticonvulsant class mechanism)"),
    ("flupirtine", "KCNQ2"): (OPEN, "Kv7 opener (analgesic class mechanism)"),
    ("retigabine", "KCNQ3"): (OPEN, "Kv7 opener"),
    ("flupirtine", "KCNQ3"): (OPEN, "Kv7 opener"),
    # KATP openers / blockers
    ("diazoxide", "KCNJ8"): (OPEN, "K-ATP opener"),
    ("diazoxide", "KCNJ11"): (OPEN, "K-ATP opener"),
    ("minoxidil", "KCNJ8"): (OPEN, "K-ATP opener"),
    ("pinacidil", "KCNJ8"): (OPEN, "K-ATP opener"),
    ("nicorandil", "KCNJ8"): (OPEN, "K-ATP opener"),
    ("glibenclamide", "KCNJ11"): (BLOCK, "sulfonylurea, K-ATP blocker"),
    ("glyburide", "KCNJ11"): (BLOCK, "sulfonylurea, K-ATP blocker"),
    ("gliclazide", "KCNJ11"): (BLOCK, "sulfonylurea, K-ATP blocker"),
    ("glimepiride", "KCNJ11"): (BLOCK, "sulfonylurea, K-ATP blocker"),
    ("tolbutamide", "KCNJ11"): (BLOCK, "sulfonylurea, K-ATP blocker"),
    # BK / SK openers
    ("riluzole", "KCNN2"): (OPEN, "SK-channel potentiator"),
    ("chlorzoxazone", "KCNN2"): (OPEN, "SK-channel potentiator"),
    # Na/K-ATPase inhibitors
    ("digoxin", "ATP1A1"): (BLOCK, "cardiac glycoside, Na/K-ATPase inhibitor"),
    ("digitoxin", "ATP1A1"): (BLOCK, "cardiac glycoside, Na/K-ATPase inhibitor"),
    ("ouabain", "ATP1A1"): (BLOCK, "cardiac glycoside, Na/K-ATPase inhibitor"),
    ("proscillaridin", "ATP1A1"): (BLOCK, "cardiac glycoside, Na/K-ATPase inhibitor"),
    # ENaC blockers
    ("amiloride", "SCNN1A"): (BLOCK, "ENaC blocker, potassium-sparing diuretic"),
    ("triamterene", "SCNN1A"): (BLOCK, "ENaC blocker, potassium-sparing diuretic"),
    # CFTR potentiator
    ("ivacaftor", "CFTR"): (OPEN, "CFTR potentiator"),
    # gap-junction inhibitors
    ("carbenoxolone", "GJA1"): (BLOCK, "gap-junction inhibitor"),
    ("mefloquine", "GJA1"): (BLOCK, "gap-junction inhibitor"),
    ("quinine", "GJA1"): (BLOCK, "gap-junction inhibitor"),
    ("quinidine", "GJA1"): (BLOCK, "gap-junction inhibitor"),
}

#: Wording that states the compound opens or potentiates the channel. The lookbehinds
#: matter: without them "activat" matches "inactivation", which appears in nearly every
#: sodium-channel patch-clamp protocol, and "agonist" matches "antagonist".
OPEN_RE = re.compile(r"(?<!in)(?<!de)activat|opener|potentiat|(?<!ant)agonist|enhanc|facilitat")
#: Wording that states block of the channel itself.
BLOCK_RE = re.compile(r"inhibit|block|antagonis|displac")
#: Wording that implies a decrease without naming the channel as its object. Weaker than
#: the two above, because "reduction in contractile tone" is the readout of a channel
#: *opener*, and a binding constant says nothing about direction.
WEAK_BLOCK_RE = re.compile(r"suppress|reduc|binding affinity|inactivat")
#: ChEMBL writes "<action> of <target> ... assessed as <readout>". Only the part before
#: the readout describes what the compound does to the channel.
READOUT_RE = re.compile(r"\bassessed as\b|\bmeasured as\b")

#: Kept for callers that inspected the old word lists; :func:`assign_direction` no
#: longer uses them.
OPEN_WORDS = ("activat", "opener", "potentiat", "agonist", "enhanc", "facilitat")
BLOCK_WORDS = ("inhibit", "block", "antagonis", "suppress", "reduc", "displac", "binding affinity")


@dataclass(frozen=True)
class TargetAction:
    """One drug acting on one gene product.

    Attributes
    ----------
    gene : human gene symbol; must be in :data:`GENE_ION`.
    potency_nM : geometric median of the measured IC50/Ki/Kd/EC50 values [nM].
    direction : ``BLOCK`` (-1) or ``OPEN`` (+1).
    hill : Hill coefficient of the concentration-response (1 unless measured).
    n_measurements, log10_sd : how many independent values and their spread in log10
        units; the spread drives the uncertainty of every prediction.
    efficacy : for an opener, the fold increase in that target's conductance at
        full occupancy. Openers vary; 3 is a deliberate middle value, and
        :func:`bioctrl.pharm.predict.sample_actions` varies it.
    evidence : where the potency and the direction came from.
    """

    gene: str
    potency_nM: float
    direction: int = BLOCK
    hill: float = 1.0
    n_measurements: int = 1
    log10_sd: float = 0.5
    efficacy: float = 3.0
    evidence: str = ""

    @property
    def ion(self) -> str:
        return GENE_ION[self.gene]

    def occupancy(self, conc_nM):
        """Fraction of the target engaged at ``conc_nM`` (Hill equation)."""
        c = np.asarray(conc_nM, float)
        with np.errstate(divide="ignore"):
            return 1.0 / (1.0 + (self.potency_nM / np.maximum(c, 1e-12)) ** self.hill)

    def conductance_factor(self, conc_nM):
        """Multiplier on this target's own conductance at ``conc_nM``.

        A blocker goes from 1 down toward 0; an opener from 1 up toward ``efficacy``.
        """
        f = self.occupancy(conc_nM)
        return (1.0 - f) if self.direction == BLOCK else (1.0 + f * (self.efficacy - 1.0))


@dataclass
class Drug:
    """A compound and every bioelectric target it is known to hit."""

    name: str
    actions: list[TargetAction] = field(default_factory=list)
    chembl_id: str = ""
    max_phase: float = 0.0
    atc: str = ""
    free_cmax_nM: float | None = None   # free (unbound) plasma Cmax, if the user supplies it
    note: str = ""

    @property
    def approved(self) -> bool:
        return self.max_phase >= 4

    @property
    def genes(self) -> list:
        return [a.gene for a in self.actions]

    @property
    def best_potency_nM(self) -> float:
        return min((a.potency_nM for a in self.actions), default=np.inf)

    def at(self, conc_nM) -> dict:
        """Conductance multiplier per gene at this concentration."""
        return {a.gene: float(a.conductance_factor(conc_nM)) for a in self.actions}

    def restrict(self, genes) -> "Drug":
        """Copy keeping only actions on ``genes`` (e.g. those a tissue expresses)."""
        keep = set(genes)
        return replace(self, actions=[a for a in self.actions if a.gene in keep])


def assign_direction(drug_name: str, gene: str, standard_type: str, description: str):
    """Return ``(direction, evidence)`` for one ChEMBL record.

    The curated table wins. Otherwise the description decides, read in two passes: the
    clause before "assessed as", which says what the compound does to the channel, and
    then the whole string. Within a pass, an explicit block beats an explicit
    activation ("antagonist of activation" is block), and both beat a bare decrease.

    Reading the clause first is what separates a channel opener from a blocker when the
    readout happens to fall: "Activation of BK channel-mediated vasorelaxation assessed
    as reduction in contractile tone" is an opener, though it contains "reduction".
    """
    key = (drug_name.lower().strip(), gene)
    if key in DIRECTION_OVERRIDES:
        d, why = DIRECTION_OVERRIDES[key]
        return d, f"curated: {why}"
    text = (description or "").lower()
    for part, where in ((READOUT_RE.split(text)[0], "on the target"), (text, "in the assay")):
        if BLOCK_RE.search(part):
            return BLOCK, f"block stated {where}"
        if OPEN_RE.search(part):
            return OPEN, f"activation stated {where}"
        if WEAK_BLOCK_RE.search(part):
            return BLOCK, f"decrease stated {where}"
    if (standard_type or "").upper() in ("IC50", "KI", "KD"):
        return BLOCK, f"{standard_type} implies inhibition or binding"
    return BLOCK, "assumed block (direction not stated)"
