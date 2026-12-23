# Validation against hiPSC Vmem imaging

**Data.** Norfleet et al. 2024, *Cells* 13:1136 ([doi:10.3390/cells13131136](https://doi.org/10.3390/cells13131136));
images, CellProfiler pipeline, BETSE configuration and scRNA-seq in
[github.com/andre-norfleet/BETSE-repo](https://github.com/andre-norfleet/BETSE-repo).
WTC11 human iPSC colonies stained with DiBAC4(3) (brighter = more depolarized) under
control, K⁺ supplementation (10, 20 mM), 18β-glycyrrhetinic acid (10, 60 µM; ≈25 % and ≈75 %
gap-junction inhibition), CRISPRi knock-down of GJA1 (Cx43), and a 50:50 mosaic of wild-type and
knock-down cells. 701 distinct images were analysed (`experimental_stats.csv`).

**What can be compared.** CellProfiler filled each segmented cell with its mean intensity and
each image was autoscaled, so absolute Vmem is lost. We therefore compare statistics that are
invariant to any affine intensity map: Moran's I on the cell-contact graph (spatial clustering),
the graph correlation length, Geary's C and distribution skewness (`bioctrl.validation`).
Images were taken at two resolutions (512 and 2304 px), which changes cells per image and hence
these statistics, so experimental conditions are compared within a resolution.

**Simulation.** For each hypothesis the full electrodiffusion model (`bioctrl.biophys`) was solved
to steady state on the *real segmented geometry* of control colonies (Newton solver, every solve
converged), under every condition, with two random seeds per geometry.

| Hypothesis | control | K⁺10 | K⁺20 | βGA10 | βGA60 | GJA1 KD | mosaic | RMSE |
|---|---|---|---|---|---|---|---|---|
| **Experiment** (2304 px, median) | 0.519 | 0.474 | 0.429 | 0.540 | 0.519 | 0.418 | 0.434 | – |
| H1 published model (random 50 % cells with lower P_K + Kv3.1) | 0.563 | 0.549 | 0.529 | 0.532 | 0.390 | 0.009 | 0.008 | 0.234 |
| H2 heterogeneity correlated over ~1 cell | 0.825 | 0.822 | 0.819 | 0.819 | 0.777 | 0.518 | 0.518 | 0.275 |
| H3 omics-informed (σ_K = 0.67, Cx43:Cx45 = 84:16, no Kv3.1) | 0.644 | 0.638 | 0.630 | 0.613 | 0.443 | 0.118 | 0.135 | 0.197 |
| **H4 correlated (~1 cell) + 100× weaker gap-junction coupling** | 0.568 | 0.564 | 0.559 | 0.558 | 0.536 | 0.523 | 0.533 | **0.084** |

![validation](validation_hipsc.png)

## Findings

1. Resting Vmem in hiPSC colonies is strongly clustered: median Moran's I ≈ 0.42–0.54 per condition,
   with condition medians 8.6–20 SD above shuffled values (97 % of images above 3 SD).
2. The published model reproduces the control level and the direction of the K⁺ effect, but
   predicts that clustering disappears when Cx43 is knocked down (I ≈ 0.01). In the images it
   does not (0.42). It is falsified on that condition.
3. scRNA-seq of the same cells shows that (a) Cx45 (GJC1) is expressed in 69 % of cells beside
   Cx43 (91 %), so a GJA1 knock-down leaves residual coupling; (b) Kv3.1 (KCNC1), a component of
   the published model, is detected in only 4 % of cells; (c) K⁺-leak (K2P) channel expression
   varies strongly between cells (log-normal σ ≈ 0.67 after removing Poisson noise). An
   omics-informed model (H3) improves the fit but still fails the knock-down.
4. Only H4 explains the near-invariance of clustering to every gap-junction perturbation. In H4,
   the clustering comes from spatially correlated channel expression (≈1 cell), and gap-junction
   coupling in these colonies is much weaker than published.

## Predictions that would test H4

* Spatial transcriptomics (or immunostaining) of K2P channels should show autocorrelation over
  about one cell diameter, independent of gap-junction status.
* Absolute Vmem imaging (e.g. VoltageFluor FLIM) should show cell-to-cell Vmem spread that changes
  little with gap-junction block. The published model instead predicts that the spread grows from
  0.49 mV to 1.1 mV with 60 µM 18β-GA, and to 3.4 mV with GJA1 knock-down.
* Dye-coupling (e.g. scrape loading, FRAP) should be weak relative to the published gap-junction
  surface fraction.

## Limits

* Only scale-free statistics are tested; absolute Vmem and its spread are not.
* Model geometries come from 512 px control images, while the full experimental condition set
  exists at 2304 px.
* H4 under-predicts the K⁺-induced drop in clustering (0.559 vs 0.429 at 20 mM).
* Segmentation and optical blur can themselves create neighbour correlation. This alternative is
  not excluded and would act like H4's correlated component.

Reproduce: `python examples/validate_hipsc.py path/to/BETSE-repo` (≈30 min on 2 cores), or
`--plot-only` to redraw from the CSVs in this folder.
