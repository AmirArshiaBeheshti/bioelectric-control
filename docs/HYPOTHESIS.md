# Expression-gated bioelectric pharmacology

**A hypothesis, its test on public data, and the experiment that would settle it.**

## The question

Resting membrane potential (Vmem) instructs proliferation, differentiation and pattern
formation in non-excitable tissue. If that is so, then drugs that move Vmem are
candidate tools, and the pharmacopoeia already contains hundreds of compounds that act
on ion channels, pumps and gap junctions. Which of them can actually move the resting
potential of a given human tissue — and can that be predicted before the experiment?

## The hypothesis

> **What a drug does to a tissue's resting potential is set by the product of its
> occupancy of a target and that target's share of the tissue's conductance, not by its
> potency.** A nanomolar drug against a channel the tissue barely expresses does
> nothing; a micromolar drug against a dominant one dominates.

Formally, a drug changes the conductance of ion *i* by `1 + Σ_g s_g (f_g − 1)`, where
`s_g` is the fraction of that ion's conductance carried by gene *g* and `f_g` is the
Hill-determined factor on that gene. Four consequences follow, each falsifiable:

| | Prediction | Outcome |
|---|---|---|
| **H1** | Most approved channel drugs do nothing to a given tissue, because their targets are not the ones it expresses | **supported**: 456 of 469 drugs change Vmem by < 0.5 mV |
| **H2** | The hERG pharmacopoeia, the best-measured channel data in existence, is irrelevant here | **supported**: 360 hERG-only drugs, median 0.27 mV, none above 0.51 mV |
| **H3** | Weak gap-junction coupling (this project's v0.2 finding) means gap-junction drugs cannot reshape the pattern at any dose | **supported, against measured data** |
| **H4** | Weak coupling also means a single-cell calculation ranks drugs correctly, which makes the screen cheap | **supported**: Spearman ρ = 0.96 against the full 685-cell model |

## How it was tested

Everything below is public data; nothing was tuned to produce the result.

1. **What the tissue expresses.** scRNA-seq of 1118 WTC11 human iPSC
   ([Norfleet et al. 2024](https://doi.org/10.3390/cells13131136)) gives each gene's
   share of its ion's conductance. Channels of one ion are in parallel and share it in
   proportion to expression; a pump is not, so its shares are taken over the catalytic
   α-isoforms alone and the obligatory β subunits, which drugs do not bind, are excluded.

   | quantity | leading genes (share) |
   |---|---|
   | K⁺ | KCNQ2 0.21, KCNN2 0.14, KCNK6 0.11, KCNK12 0.09, KCNK1 0.07 |
   | Na⁺ / cation | SCNN1A 0.30, TRPM7 0.21, CACNA1A 0.14, SCN8A 0.07 |
   | Na⁺/K⁺-ATPase | ATP1A1 0.84 |
   | gap junctions | GJA1 0.83, GJC1 0.16 |
   | Cl⁻ | CLIC1 0.51, CLIC4 0.15, LRRC8A 0.09 |

   KCNH2 (hERG) is detected, but carries **2.8 %** of the K⁺ conductance.

2. **What the drugs do.** 30,083 ChEMBL potency records across 26 targets, reduced to
   **469 approved small molecules** with at least one expressed target. Direction of
   action comes from the assay description, or from a curated table for drug–target
   pairs whose pharmacology is textbook; each action records which.

3. **What that does to Vmem.** Hill occupancy → target conductance → ion conductance by
   expression share → full electrodiffusion model (Na⁺/K⁺/Cl⁻, GHK fluxes,
   Na⁺/K⁺-ATPase, connexin-gated junctions), integrated for a **30-minute exposure**
   rather than solved at infinite time.

4. **With uncertainty.** 120 paired samples per drug and concentration, varying the
   potency over the spread of its measurements, the efficacy of each opener, and the
   untreated tissue itself. Drug and control share each sampled tissue, so the reported
   change is within-sample.

## Results

![drug screen](drug_screen.png)

### Potency does not predict effect

Across 469 approved drugs at 10 µM there is no useful relation between measured potency
and predicted effect (panel b). The drugs with the most pharmacological data — the hERG
blockers — sit in a flat band near zero. **97 % of the pharmacopoeia is invisible to this
tissue.**

### The hits are the ones expression predicts

| drug | target (share) | ΔVmem at 10 µM | 95 % interval | evidence |
|---|---|---|---|---|
| Amiloride | SCNN1A (0.30 of Na⁺) | **−6.9 mV** | −11.0 to −2.8 | weak: one potency record |
| Ezogabine (retigabine) | KCNQ2 (0.21 of K⁺), opener | **−4.7 mV** | −13.9 to −0.4 | strong: 5 records |
| Tetracaine | Nav + hERG | −2.7 mV | −4.3 to −1.4 | weak |
| Mibefradil | Cav + Nav + hERG | −2.5 mV | −4.6 to −1.4 | weak |
| Digoxin | ATP1A1 (0.84 of pump) | +21 mV, **but see below** | +2.0 to +43.9 | strong: 6 records |

Both leading hits are micromolar. Both beat every nanomolar hERG blocker by more than
tenfold. **Ezogabine is the better-supported prediction**, because amiloride's potency
here rests on a single measurement.

### Cardiac glycosides depolarize by running the cell down, not by controlling it

Digoxin's large effect is a trap, and the model says so. Above 100 nM, intracellular Na⁺
and K⁺ leave the physiological band within the exposure: the pump has stopped and the
gradients are collapsing. That is cytotoxicity, not bioelectric control. At 100 nM,
where the cell is still viable, digoxin gives **+1.0 mV**. A screen scored at infinite
time, with no viability check, would have ranked gradient collapse as the best hit — and
this is the general failure mode of steady-state drug screening on bioelectric models.

### The negative control, against real measurements

The v0.2 validation concluded that gap-junction coupling in these colonies is weak. The
pharmacological consequence is that gap-junction drugs cannot reshape the pattern. The
model predicts Moran's I moving from 0.812 to 0.805 under 75 % inhibition — no change.
The published DiBAC measurements under 18β-glycyrrhetinic acid give 0.519 (control),
0.540 (10 µM) and 0.519 (60 µM) — also no change (panel f). The absolute values differ,
a known limitation of the correlated-field model, but the *response to the drug* is
null in both, at two doses.

### Combinations are additive, not synergistic

Ezogabine + amiloride is the strongest combination at −11.5 mV, and it is additive
(0.07 mV beyond the sum of its parts). That is expected: the two act on different ions.
Pairs that share a driving force are *sub*-additive. **No approved pair showed useful
synergy**, which is itself worth reporting.

## The experiment this predicts

On WTC11 hiPSC colonies, 30-minute exposure:

1. **Ezogabine, 10 µM** should hyperpolarize by about 5 mV. Dose-response should
   saturate between 10 and 30 µM. This is the primary test.
2. **Amiloride, 10 µM** should hyperpolarize by about 7 mV, with the caveat that its
   predicted potency rests on one record; measure the ENaC potency in these cells first
   if the prediction fails.
3. **Dofetilide or ibutilide, 1 µM** (nanomolar hERG blockers) should do **nothing**
   measurable. This is the discriminating control: conventional reasoning from potency
   predicts they should act.
4. **Carbenoxolone or 18β-GA** should change neither mean Vmem nor its spatial pattern —
   already observed, and offered as a positive control for the method rather than a new test.
5. **Digoxin** should depolarize at ≥300 nM *together with* loss of viability. A clean
   depolarization without gradient loss would falsify the viability model.

An absolute-Vmem readout (patch clamp, or a ratiometric voltage dye) is needed: the
predictions are in millivolts, and the published DiBAC protocol autoscales each image.

## What would falsify the hypothesis

- A nanomolar hERG blocker that measurably shifts hiPSC Vmem.
- Ezogabine failing to hyperpolarize while a potent drug against a low-share target succeeds.
- Gap-junction inhibition reshaping the pattern, which would also overturn the v0.2 finding.
- Single-cell and tissue predictions disagreeing in rank, which would mean coupling matters.

## Audit of the method itself

The hypothesis makes two predictions about the *method*, both of which can be checked
without any new experiment. Both were run against the released code; `tests/test_pharm.py`
keeps them honest.

**The effect must scale with conductance share.** Raising KCNH2's share of potassium
conductance from its measured 0.028, with the other potassium genes rescaled to
compensate, moves every hERG blocker in the panel monotonically:

| KCNH2 share | 0.028 | 0.05 | 0.10 | 0.20 | 0.35 | 0.50 |
|---|---|---|---|---|---|---|
| Dofetilide (hERG) | +0.50 | +0.91 | +1.88 | +4.04 | +7.99 | +13.20 |
| Ezogabine (KCNQ2) | −4.42 | −4.33 | −4.12 | −3.71 | −3.06 | −2.47 |
| Amiloride (SCNN1A) | −6.72 | −6.72 | −6.72 | −6.72 | −6.72 | −6.72 |

Amiloride is the control: it acts on sodium, and redistributing potassium shares leaves
it untouched to the last digit, so the sweep is not a global rescaling. Dofetilide
overtakes ezogabine in magnitude at a share near 0.2 — the ranking inverts inside the
range of shares real tissues span. That is the hypothesis, in the model's own terms.

**The ranking must not depend on the exposure time**, which is a modelling choice. From
5 min to 2 h the order of the viable hits is identical (Spearman ρ = 1.000 at every
time, same top hit). The *viability flag* is not invariant, and that asymmetry matters:
at 5 min digoxin reads as a viable +8.85 mV hit, and only by 30 min has its viable
fraction fallen to 0.47. A short-exposure screen would have promoted gradient collapse.

**A fault found in this audit.** Directions of action were assigned by substring search
over ChEMBL assay descriptions. Three collisions were found. `activat` matches
`inactivation`, which appears in nearly every sodium-channel patch-clamp protocol;
`agonist` matches `antagonist`; and `reduc` matches a *falling readout* of a channel
opener ("Activation of BK channel-mediated vasorelaxation assessed as reduction in
contractile tone"). Across all 23,675 drug-target pairs in the ChEMBL pull, 1,520 Nav1.7
pairs were labelled sodium-channel *openers* and 66 BK pairs were labelled blockers —
both sign errors. **None of the 567 actions in the published 469-drug table changed
direction**, because the majority vote over a pair's records absorbed every case, so the
results above stand unaltered. The rule now reads the clause before "assessed as", which
states what the compound does to the channel, and uses word boundaries.

## Limitations, stated plainly

- **mRNA is not protein.** Shares come from transcript abundance, ignoring translation,
  trafficking, and post-translational regulation. This is the weakest link in the chain.
- **Conductance share is a model, not a measurement.** It assumes conductance scales
  with transcript level within an ion's channels. Single-channel conductance and open
  probability differ between families by orders of magnitude.
- **Opener efficacy is a prior, not data.** A full opener is assumed to raise its
  target's conductance about threefold; this is varied in the uncertainty but not measured.
- **Most predictions rest on little data.** Of 469 drugs, 354 have a single potency
  record on some target (`evidence_tier = weak`), 77 moderate, 38 strong.
- **Free concentration is not modelled.** Results are at nominal bath concentrations,
  which is what a dish experiment delivers but not what a patient's tissue sees. No
  claim here is about clinical dosing.
- **No pharmacology beyond the channel.** Cytotoxicity, transcriptional effects and
  off-target biology are outside the model; the viability flag only tracks ion gradients.
- **One cell type.** Everything is hiPSC. The method transfers; these specific hits do not.
- **The model knows only the targets ChEMBL has measured.** Flupirtine is a Kv7 opener,
  but its only record on an expressed target here is hERG block, so the model sees the
  off-target and misses the drug. Riluzole is modelled as a sodium blocker, its SK
  activation absent. A drug whose principal action is unmeasured is modelled by whatever
  else it happens to touch.
- **Direction of action is inferred from prose**, except for the curated table. The
  audit above found and fixed three substring collisions; others may remain in wording
  no one has looked at.

**The output of this work is a ranked, uncertainty-aware shortlist for an experiment.
It is not evidence that any drug does anything in a patient.**

## Reproduce

```bash
python examples/drug_screen_hipsc.py --data path/to/BETSE-repo --scrna path/to/raw_feature_bc_matrix
```

Tables for every drug are in `docs/pharm/`.
