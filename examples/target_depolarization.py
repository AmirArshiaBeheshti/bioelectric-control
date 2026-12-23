"""End-to-end demo: write a depolarized spot into a 200-cell tissue and keep it there.

1. Build a 200-cell hexagonal tissue and mark a round target region.
2. Let CMA-ES find channel, gap-junction and stimulus parameters (homogeneous
   tissue: every cell has the same channels, so the pattern must be *written*
   by the stimulus and *held* by bistability).
3. Repeat with robust design (each candidate scored on 8 perturbed tissues).
4. Stress-test both solutions with Monte Carlo perturbation + sensitivity analysis.

Run:  python examples/target_depolarization.py   (about 2-3 minutes on a laptop)
Figures are written to docs/.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import bioctrl as bc
from bioctrl.plotting import plot_tissue, plot_traces

OUT = Path(__file__).resolve().parents[1] / "docs"
OUT.mkdir(exist_ok=True)

tissue = bc.Tissue.hexagonal(200)
tissue.add_circle_region("target", radius=3.2)
problem = bc.ControlProblem(tissue, region="target", space=dict(bc.HOMOGENEOUS_TISSUE))
print(f"{tissue.n_cells} cells, {tissue.n_edges} gap junctions, "
      f"{tissue.regions['target'].sum()} target cells, {problem.dim} free parameters")

designs = {
    "nominal": bc.optimize(problem, "cma-es", seed=1, max_generations=40),
    "robust": bc.optimize(problem, "cma-es", seed=1, max_generations=40, robust_samples=8, sigma=0.3),
}

sigmas = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
reports = {}
for name, r in designs.items():
    vals = {k: float(v[0]) for k, v in problem.decode(r.x[None]).items()}
    print(f"\n[{name}] loss={r.loss:.4f} after {r.n_evals} simulations")
    print("  " + ", ".join(f"{k}={v:.3g}" for k, v in vals.items()))
    reports[name] = bc.monte_carlo(problem, r.x, sigmas=sigmas, n_samples=100, noise=0.5)
    print("  Monte Carlo (100 perturbed tissues per sigma, 0.5 mV membrane noise):")
    print("  " + reports[name].table().replace("\n", "\n  "))

# ---- Figure 1: the robust solution in action
r = designs["robust"]
vals = {k: float(v[0]) for k, v in problem.decode(r.x[None]).items()}
res = problem.run(r.x)
stim = (problem.t_pre, problem.t_pre + vals["stim_dur"])
fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.6]},
                         layout="constrained")
for ax, (time, label) in zip(axes[:3], [(0, "before"), (stim[1], "end of stimulus"), (problem.t_end, "end (stimulus long off)")]):
    pc = plot_tissue(tissue, res.at(time)[0], ax=ax, title=f"t={time:.0f}: {label}", colorbar=False)
fig.colorbar(pc, ax=axes[:3], shrink=0.8, label="Vmem (mV)")
plot_traces(res, tissue.regions["target"], ax=axes[3], stim=stim)
axes[3].set_title("target region switches and stays depolarized", fontsize=9)
fig.savefig(OUT / "robust_solution.png", dpi=150)

# ---- Figure 2: robustness of nominal vs robust design
fig, ax = plt.subplots(figsize=(4.5, 3.2))
for name, color in (("nominal", "#7f8c8d"), ("robust", "#c0392b")):
    ax.plot(reports[name].sigmas, 100 * reports[name].success_rate, "o-", color=color, label=f"{name} design")
ax.set_xlabel("parameter variability σ (log-normal)")
ax.set_ylabel("pattern created and held (%)")
ax.set_ylim(-5, 105)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "robustness.png", dpi=150)

# ---- Figure 3: one-at-a-time sensitivity of the robust design
sens = bc.sensitivity(problem, r.x)
fig, ax = plt.subplots(figsize=(5.5, 3.2))
im = ax.imshow(sens.accuracy, vmin=0.5, vmax=1, cmap="viridis", aspect="auto")
ax.set_xticks(range(len(sens.factors)), [f"×{f:g}" for f in sens.factors], fontsize=7)
ax.set_yticks(range(len(sens.names)), sens.names, fontsize=8)
ax.set_xlabel("parameter scaled by")
fig.colorbar(im, ax=ax, label="final pattern accuracy")
fig.tight_layout()
fig.savefig(OUT / "sensitivity.png", dpi=150)
print("\nTolerated range (accuracy >= 95%) per parameter, robust design:")
for k, (lo, hi) in sens.tolerance().items():
    print(f"  {k:10s} x{lo:g} .. x{hi:g}")
print(f"\nFigures saved to {OUT}")
