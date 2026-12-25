# bioctrl — AI-guided control of multicellular bioelectric patterns

[![tests](https://github.com/AmirArshiaBeheshti/bioelectric-control/actions/workflows/tests.yml/badge.svg)](https://github.com/AmirArshiaBeheshti/bioelectric-control/actions/workflows/tests.yml)

**bioctrl** designs, tests and validates ways to *control* membrane-potential (Vmem) patterns in
tissues: which ion channels, gap junctions and stimuli create a target pattern, keep it after the
stimulus is gone, and keep it when the biology varies from cell to cell.

* **Physics you can check.** Full electrodiffusion (Na⁺, K⁺, Cl⁻, GHK fluxes, Na⁺/K⁺-ATPase,
  gated channels, connexin-specific gap junctions) in physical units, ported channel-for-channel
  from BETSE and checked against Nernst/GHK limits and a reference ODE solver.
* **Differentiable.** Written in JAX: gradients with respect to any parameter or to a per-cell
  stimulus map; CPU or GPU.
* **Calibrated and validated on real data.** Calibration with uncertainty. Validation against
  701 DiBAC Vmem images of hiPSC colonies across 7 conditions, plus scRNA-seq of the same cells.
* **AI for control.** CMA-ES, differential evolution, Bayesian optimization, neural-network
  surrogates, backprop-designed stimulus maps, a learned feedback policy and model-predictive
  control.
* **Pharmacology, from public data.** Maps approved drugs onto the model through ChEMBL
  potencies and the tissue's own transcriptome, with uncertainty and a viability check, so a
  drug screen comes out as a ranked shortlist for an experiment rather than a point estimate.
* **Interoperable.** Reads and writes BETSE YAML, exports SBML (verified against libRoadRunner),
  reads AnnData, builds tissues from segmentation images and spatial transcriptomics.

![patterns](docs/patterns.png)

*Backpropagation through the simulator designs a stimulus for each of 600 cells. The letter,
stripes and gradient are written and persist 150 time units after the stimulus stops
(96 %, 100 % and 99 % of cells correct).*

## Install

```bash
git clone https://github.com/AmirArshiaBeheshti/bioelectric-control.git && cd bioelectric-control
pip install -e ".[all]"        # core needs only numpy, scipy, jax, pandas
pytest                          # 45 tests, ~1.5 min on a laptop
```

Extras: `plot`, `ml` (scikit-learn, SALib), `imaging` (scikit-image), `omics` (anndata, scanpy),
`interop` (pyyaml, libSBML), `dev` (all + pytest + libRoadRunner). For GPU: `pip install "jax[cuda12]"`.

## What's in the box

| Need | Module | Highlights |
|---|---|---|
| Physical units, cell-type presets, calibration | `bioctrl.biophys` (`presets`, `calibrate`) | hiPSC (Norfleet 2024 BETSE model), BETSE default, Xenopus starting point; weighted least squares in log space with Laplace uncertainty; reports non-identifiability honestly |
| Fuller physics | `bioctrl.biophys` | Na⁺/K⁺/Cl⁻/M⁻ concentrations, GHK flux, thermodynamic Na⁺/K⁺-ATPase, Kir2.1, HCN2, Kv3.1, Nav1.2, K2P leak, ChR2-like actuator, Cx43/Cx45/Cx40/Cx26/Cx32 gating; robust Newton + continuation steady state |
| Existing tools | `bioctrl.interop` | BETSE YAML in/out (unsupported features listed, never silently dropped); SBML L3V2 export |
| Omics | `bioctrl.omics` | channel/connexin/pump expression, model audit, connexin mix → per-junction types, Poisson-corrected cell-to-cell variability → robustness σ, tissue from spatial coordinates |
| Arbitrary targets | `bioctrl.patterns` | regions, masks, stripes, gradients, functions, images, letters |
| Real and 3-D geometry, growth | `bioctrl.geometry` | tissue from label images or flat-shaded CellProfiler output, HCP/cubic lattices, spheroids, cell division with state inheritance |
| Differentiable, scalable | `bioctrl.jaxmodel`, `bioctrl.biophys` | `jit` + `grad` + `vmap`; per-cell stimulus maps; per-junction coupling |
| More AI | `bioctrl.optimize`, `bioctrl.ai` | CMA-ES, DE, random search, robust design, GP Bayesian optimization, NN-ensemble surrogate, learned feedback policy (domain randomization), MPC |
| Uncertainty and stability | `bioctrl.robustness`, `bioctrl.uq` | Monte Carlo, one-at-a-time tolerance, Sobol S1/ST with CIs, basins of attraction, single-cell bifurcation, full-physics hysteresis sweeps |
| Validation | `bioctrl.validation` | autoscale-invariant pattern statistics (Moran's I, Geary's C, correlogram, correlation length, permutation null) |
| Drugs | `bioctrl.pharm` | ChEMBL potencies + approval status, Hill pharmacodynamics, expression-weighted conductance mapping, exposure-time screening with uncertainty, viability flag, combination scoring |

## Quick start

```python
import bioctrl as bc
from bioctrl.biophys import solve_steady_state
from bioctrl.biophys.presets import hipsc_wtc11
from bioctrl.biophys.calibrate import apply_condition

tissue = bc.Tissue.hexagonal(200)
bio = hipsc_wtc11(tissue)                              # published hiPSC model, physical units
rest, info = solve_steady_state(tissue, bio)           # Newton: 5 iterations
k20, _ = solve_steady_state(tissue, apply_condition(bio, env={"K": 20.0}), state=rest)
print(rest.V.mean(), k20.V.mean())                     # -33.8 mV -> -24.4 mV
```

```python
from bioctrl.patterns import TargetPattern
from bioctrl.jaxmodel import gradient_control

pattern = TargetPattern.letter(tissue, "A")            # or .stripes, .gradient, .from_image(...)
result = gradient_control(tissue, pattern, steps=250)  # per-cell stimulus map by backprop
print(result.accuracy)
```

```python
from bioctrl.omics import conductance_shares
from bioctrl.pharm import TissueContext, build_drug_table, screen

shares = conductance_shares(adata)                            # what this tissue expresses
drugs = build_drug_table(sorted(shares["gene"]))              # approved drugs from ChEMBL
hits = screen(TissueContext(bio, dict(zip(shares.gene, shares.share))), drugs)
print(hits.head())      # ranked change in Vmem, 95 % interval, viability
```

```python
from bioctrl.interop import read_betse_config, to_sbml
imported = read_betse_config("my_betse_sim.yaml", tissue)   # .bio, .profile_masks, .unsupported
```

Examples (all in `examples/`):

| Script | Time (2-core CPU) | Shows |
|---|---|---|
| `target_depolarization.py` | 2 min | nominal vs robust design of a depolarized spot |
| `full_physics_quickstart.py` | 1 min | presets, interventions, ChR2 pulse, calibration |
| `patterns_and_closed_loop.py` | 8 min | letter / stripes / gradient; open vs closed loop |
| `omics_hipsc.py <10x dir>` | 1 min | scRNA-seq → audit, connexin mix, variability |
| `validate_hipsc.py <BETSE-repo>` | 30 min | real-data validation (or `--plot-only`) |
| `drug_screen_hipsc.py` | 15 min | 469 approved drugs screened on hiPSC |

## Results

### Validation on real Vmem imaging

![validation](docs/validation_hipsc.png)

These are 701 DiBAC4(3) images of hiPSC colonies under 7 conditions (Norfleet et al. 2024). Models
were simulated on the real segmented colony geometry. The published model fits control and K⁺,
but it predicts that Vmem clustering vanishes when Cx43 is knocked down; in the images it does
not. scRNA-seq of the same cells shows Cx45 co-expression and no meaningful Kv3.1 expression
(4 % of cells). Only a model with spatially correlated channel expression and much weaker
coupling (H4) fits all conditions (RMSE 0.084 vs 0.234). Details, testable predictions and
limits: [docs/VALIDATION.md](docs/VALIDATION.md).

### Drug screening: potency does not predict effect

![drug screen](docs/drug_screen.png)

469 approved small-molecule drugs, from 30,083 ChEMBL potency records, screened against a
model built from the cells' own transcriptome. **456 of them change resting Vmem by less than
0.5 mV**, including all 360 drugs whose only expressed target is hERG — the best-measured
channel pharmacology in existence — because KCNH2 carries 2.8 % of these cells' K⁺ conductance.
The two leading hits are micromolar drugs against dominant targets: ezogabine (Kv7/KCNQ2,
−4.7 mV) and amiloride (ENaC/SCNN1A, −6.9 mV). Digoxin moves Vmem furthest but is flagged:
above 100 nM it does so by collapsing the ion gradients, which is cytotoxicity, not control.

The full hypothesis, the experiment that would settle it, and an explicit list of what not to
believe: [docs/HYPOTHESIS.md](docs/HYPOTHESIS.md). Per-drug tables: `docs/pharm/`.

### Robust design and closed-loop control

| Design (fast model, depolarized spot) | success at σ=0.5 cell-to-cell variability |
|---|---|
| nominal optimization | 5 % |
| robust optimization (`robust_samples=8`) | 100 % |

![closed loop](docs/closed_loop.png)

These are stripes on tissues with ±30 % variability. Feedback beats the best open-loop stimulus
(91 % and 89 % vs 76 % of cells correct), but no method reaches 95 % on this hard pattern.

### Optimizer benchmark (depolarized spot, 6 parameters)

On the nominal problem every method, random search included, finds a perfect design within 1–3
simulations, so the nominal problem cannot rank optimizers. On the robust problem, each method
gets 60 candidates, and each candidate is scored on 4 tissues with σ = 0.4 variability. The best
design is then tested on 100 new tissues (3 seeds per method):

| method | robust success (mean of 3 runs) |
|---|---|
| Bayesian optimization | 100 % |
| NN-ensemble surrogate | 100 % |
| CMA-ES | 100 % |
| differential evolution | 100 % |
| random search | 84 % (one run 53 %) |

Low-dimensional problems like this one do not separate the guided methods. Use Bayesian
optimization or the surrogate when each evaluation is expensive (full physics, wet lab), and
gradient control when there are hundreds of parameters (per-cell maps).

### Verification

| check | result |
|---|---|
| K⁺-only cell vs Nernst | exact (accounting for the charge moved) |
| Na/K/Cl cell vs GHK equation | 0.03 mV |
| Newton steady state vs 3×10⁵ s relaxation | 7×10⁻⁵ mV |
| channel kinetics vs BETSE source formulas | identical |
| BETSE YAML import vs hand-built preset | 0.0 mV |
| SBML export simulated in libRoadRunner | 1×10⁻⁴ mV |
| JAX vs NumPy fast model | 1×10⁻¹⁴ mV |
| fast per-cell solver vs the dense Newton solver | 1×10⁻¹⁴ mV |
| single-cell drug ranking vs the 685-cell colony | Spearman ρ = 0.96 |
| drug effect vs its target's conductance share (sweep) | monotonic; ×26 over an ×18 share range |
| drug ranking vs exposure time (5 min to 2 h) | Spearman ρ = 1.00 |
| autodiff gradient vs finite difference | < 10⁻⁴ relative |

## The two model levels

**Fast model** (`bioctrl.model`, `bioctrl.jaxmodel`): normalized bistable cells (polarizing
channel that closes on depolarization, depolarizing leak), voltage-gated gap junctions, and
conductance-based stimulation (E = 0 mV). It follows Cervera, Mafe and Levin (e.g.
[Riol et al. 2021](https://doi.org/10.3390/cancers13215300)). Use it for design exploration,
control, and 10⁴+ cells.

**Full model** (`bioctrl.biophys`): SI units. Vmem from `C_m dV/dt = −(I_mem + I_pump + I_gj/A) + I_stim`.
Per-cell concentrations change by GHK membrane flux, pump flux, and GHK flux through junctions of
area `gj_surface · A` and length `2t_m + spacing` (BETSE conventions,
[Pietak & Levin 2016](https://doi.org/10.3389/fbioe.2016.00055)). The integrator is exponential
Euler with the exact slope conductance from automatic differentiation. Steady states come from
Newton on all ion balances plus the conserved charge of each cell. Slow ions (M⁻ by default) can
be held fixed to obtain the multi-hour quasi-steady state.

## Limits

* mRNA → parameter priors are proxies (translation, trafficking and gating are not modelled).
* No cell volume regulation, Ca²⁺ dynamics, extracellular electrodiffusion or tight-junction
  currents (BETSE has some of these).
* Validation used autoscale-invariant statistics. Absolute Vmem was not available in the
  public images.
* Connexin gating curves are steady-state Boltzmann fits. For Cx26 and Cx32 the gating valence
  is assumed (z = 2).
* Drug predictions map transcript abundance to conductance share, which ignores translation,
  trafficking and single-channel differences; 354 of 469 drugs rest on a single potency record.
  They rank candidates for an experiment and say nothing about clinical dosing.

## Citation

Please cite this repository. Cite the data and model sources you use: Norfleet et al. 2024
(doi:10.3390/cells13131136), Pietak & Levin 2016 (BETSE), and the channel and connexin papers
listed in `bioctrl/biophys/library.py`.

## License

MIT. Channel kinetics are ported from BETSE (BSD-2-clause).

---

## خلاصه به فارسی

**bioctrl** کتابخانه‌ای برای طراحی، آزمون و اعتبارسنجی کنترل الگوهای پتانسیل غشا در بافت است. این
نسخه فیزیک کامل الکترودیفیوژن با واحدهای واقعی دارد و مشتق‌پذیر (JAX) است. با داده‌های تصویربرداری
واقعی Vmem و scRNA-seq سلول‌های hiPSC اعتبارسنجی شده و الگوریتم‌های بهینه‌سازی و کنترل حلقه‌بسته را
در خود دارد. با BETSE و SBML هم سازگار است.

نسخهٔ ۰٫۳ یک لایهٔ داروشناسی اضافه می‌کند: ۴۶۹ داروی تأییدشده از ChEMBL روی مدلی که از ترنسکریپتوم
همان سلول‌ها ساخته شده غربال می‌شوند. یافتهٔ اصلی این است که قدرت دارو اثرش را پیش‌بینی نمی‌کند؛ آنچه
تعیین‌کننده است سهم هدف از رسانایی همان بافت است. شرح کامل در `docs/HYPOTHESIS.md`.
