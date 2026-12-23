# Changelog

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
