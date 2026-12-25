# Changelog

## 0.3.1

### Fixed

- `assign_direction` read ChEMBL assay descriptions by substring, which collided three
  ways: `activat` matched `inactivation` (in nearly every sodium-channel patch-clamp
  protocol), `agonist` matched `antagonist`, and `reduc` matched the falling readout of
  a channel *opener*. Across the full ChEMBL pull this mislabelled 1,520 Nav1.7 pairs as
  openers and 66 BK pairs as blockers. The rule now reads the clause before
  "assessed as", which states what the compound does to the channel, and uses word
  boundaries. No action in the published 469-drug table changes direction, so the v0.3.0
  results are unaffected.

### Added

- Tests that hold the package's own hypothesis to account: a blocker's effect must grow
  with its target's conductance share, a drug acting on another ion must not move when
  that share is redistributed, and the ranking must not depend on the exposure time.
- `docs/HYPOTHESIS.md` gains an audit section with the share sweep, the exposure-time
  check and this fault.

## 0.3.0

### Added
- `bioctrl.pharm`: approved drugs mapped onto the tissue model. ChEMBL potencies and approval
  status (`chembl`), Hill pharmacodynamics with a direction of action and its evidence
  (`library`), expression-weighted conductance mapping with uncertainty (`predict`), and
  two-tier screening with combination scoring (`screen`).
- Exposure-time screening: a drug is judged after a realistic incubation, not at infinite
  time, with a viability flag when intracellular ions leave a physiological band. Without
  this, a steady-state screen ranks gradient collapse as its best hit.
- `bioctrl.omics.conductance_shares`: transcript abundance to conductance share, with pump
  shares taken over catalytic alpha isoforms rather than diluted by accessory subunits.
- `solve_steady_state(..., independent=True)`: exact per-cell Newton for tissues with no gap
  junctions, vectorised over cells. 2000 parameter sets in 0.6 s, matching the dense solver
  to 1e-14 mV, which is what makes a screen with uncertainty affordable.
- `docs/HYPOTHESIS.md`, `examples/drug_screen_hipsc.py` and per-drug tables in `docs/pharm/`.

### Fixed
- `ControlProblem` success now requires both target and non-target cells to be correct.
  With a small target, leaving every cell polarized used to score above the threshold.


## 0.2.0

### Added
- `bioctrl.biophys`: differentiable full-physics engine (Na⁺, K⁺, Cl⁻, M⁻; GHK membrane and
  gap-junction electrodiffusion; BETSE Na⁺/K⁺-ATPase), channel library ported from BETSE
  (Kir2.1, HCN2, Kv3.1, Nav1.2, K2P leak, ChR2-like actuator), connexin gating from the
  literature (Cx43, Cx45, Cx40, Cx26, Cx32), Newton steady state with continuation fallback,
  cell-type presets, and calibration with uncertainty.
- `bioctrl.patterns`: arbitrary target patterns (regions, stripes, gradients, images, letters).
- `bioctrl.geometry`: tissues from label or flat-shaded images, 3-D lattices and spheroids, and
  cell division.
- `bioctrl.jaxmodel`: differentiable fast model and gradient-based per-cell control.
- `bioctrl.ai`: Bayesian optimization, NN-ensemble surrogate, learned feedback policy, and
  model-predictive control.
- `bioctrl.uq`: Sobol indices, basins of attraction, bifurcation, and hysteresis.
- `bioctrl.interop`: BETSE YAML import/export and SBML export.
- `bioctrl.omics`: scRNA-seq / spatial transcriptomics → parameter priors and model audit.
- `bioctrl.validation`: autoscale-invariant pattern statistics.
- Validation against hiPSC Vmem imaging and scRNA-seq (`docs/VALIDATION.md`).

### Changed
- Stimulation is now a conductance with reversal `E_stim` (0 mV) instead of an injected
  current, so voltages stay physiological. `stim_amp` is renamed `stim_g`.
- `Tissue` accepts 3-D positions and per-edge contact weights.
- Python ≥ 3.10; JAX and pandas are core dependencies.

## 0.1.0
- Fast bistable tissue model, control problem, CMA-ES / DE / random search, robust design,
  Monte Carlo and sensitivity analysis.
