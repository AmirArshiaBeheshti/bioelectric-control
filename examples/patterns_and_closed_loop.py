"""Arbitrary patterns with gradient-based control, and open- vs closed-loop robustness.

    python examples/patterns_and_closed_loop.py      (~8 min on 2 CPU cores)

1. Backpropagation through the simulator designs a per-cell stimulus map (600 free
   parameters + gap-junction coupling) that writes a letter, stripes or a gradient into a
   600-cell tissue, such that the pattern persists 150 time units after the stimulus.
2. On tissues with +-30 % cell-to-cell variability, compares the best open-loop stimulus,
   a learned feedback policy (trained across randomized tissues) and model-predictive
   control (re-planning from noisy Vmem measurements).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import bioctrl as bc
from bioctrl.ai import evaluate_policy, mpc_control, train_feedback_policy
from bioctrl.jaxmodel import gradient_control
from bioctrl.model import ModelParams, simulate
from bioctrl.patterns import TargetPattern
from bioctrl.plotting import plot_tissue

OUT = Path(__file__).resolve().parents[1] / "docs"

# ---------------------------------------------------------------- 1. patterns
t = bc.Tissue.hexagonal(600)
pats = {"letter": TargetPattern.letter(t, "A"), "stripes": TargetPattern.stripes(t, period=8),
        "gradient": TargetPattern.gradient(t)}
fig, axes = plt.subplots(2, 3, figsize=(10, 6.2), layout="constrained")
for k, (name, pat) in enumerate(pats.items()):
    r = gradient_control(t, pat, steps=250, lr=0.15, optimize_channels=(name == "gradient"))
    print(f"{name:9s} accuracy {r.accuracy:.3f}")
    plot_tissue(t, pat.target, ax=axes[0, k], title=f"target: {name}", colorbar=False)
    pc = plot_tissue(t, r.V_final, ax=axes[1, k], colorbar=False,
                     title=f"achieved, 150 after stimulus off ({100 * r.accuracy:.0f}% cells)")
fig.colorbar(pc, ax=axes, shrink=0.6, label="Vmem (mV)")
fig.savefig(OUT / "patterns.png", dpi=150)

# ---------------------------------------------------------------- 2. closed loop
t = bc.Tissue.hexagonal(200)
pat = TargetPattern.stripes(t, period=6)
base = dict(g_pol=0.25, g_dep=0.07, g_gj=0.1, gj_v0=11.0)
rng = np.random.default_rng(123)


def plant():
    return ModelParams(base["g_pol"] * np.exp(0.3 * rng.standard_normal(t.n_cells)),
                       base["g_dep"] * np.exp(0.3 * rng.standard_normal(t.n_cells)),
                       base["g_gj"] * np.exp(0.3 * rng.standard_normal(t.n_edges)), base["gj_v0"])


open_loop = gradient_control(t, pat, steps=150, optimize_gj=False)
acc_open = []
for _ in range(30):
    p = plant()
    p.stim_g, p.stim_on, p.stim_off = open_loop.stim_g, 0.0, 20.0
    acc_open.append(pat.accuracy(simulate(t, p, 170).V_final)[0])
policy, _ = train_feedback_policy(t, pat, steps=100, n_tissues=6)
acc_pol = evaluate_policy(t, pat, policy, n=30)
acc_mpc = [mpc_control(t, pat, plant(), seed=i).accuracy for i in range(10)]
res = {"open loop\n(gradient-designed)": acc_open, "learned feedback\npolicy": acc_pol, "model-predictive\ncontrol": acc_mpc}
for k, v in res.items():
    print(f"{k.replace(chr(10), ' '):35s} mean accuracy {np.mean(v):.3f}  (n={len(v)})")

fig, ax = plt.subplots(figsize=(5, 3.2), layout="constrained")
for i, (k, v) in enumerate(res.items()):
    ax.scatter(np.full(len(v), i) + 0.08 * rng.standard_normal(len(v)), 100 * np.asarray(v), s=10, alpha=0.6,
               color=["#7f8c8d", "#2c6fbb", "#c0392b"][i])
    ax.hlines(100 * np.mean(v), i - 0.25, i + 0.25, color="k")
ax.set_xticks(range(3), list(res))
ax.set_ylabel("cells in target state (%)")
ax.set_title("Stripes on tissues with ±30% variability", fontsize=9)
fig.savefig(OUT / "closed_loop.png", dpi=150)
