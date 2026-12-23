"""Full-physics quick start (~1 min): ion concentrations, pumps, channels, connexins.

1. Load the published hiPSC colony model (or any BETSE YAML) on a 200-cell tissue.
2. Solve the resting state with Newton (ms-scale per solve, after compilation).
3. Apply interventions: K+-rich medium, gap-junction block, a channel.
4. Calibrate permeabilities to measurements, with uncertainty.
5. Differentiate a simulated Vmem with respect to a parameter.
"""
import jax
import numpy as np

import bioctrl as bc
from bioctrl.biophys import CHANNELS, CONNEXINS, simulate_biophys, solve_steady_state
from bioctrl.biophys.calibrate import Observation, apply_condition, calibrate
from bioctrl.biophys.presets import hipsc_wtc11

tissue = bc.Tissue.hexagonal(200)
bio = hipsc_wtc11(tissue)                 # or: bioctrl.interop.read_betse_config("my.yaml", tissue).bio
rest, info = solve_steady_state(tissue, bio)
print(f"rest: {np.mean(rest.V):.1f} mV (sd {np.std(rest.V):.2f}), "
      f"[K+]i {np.mean(rest.c[:, 1]):.1f} mM, Newton iterations {info['iterations']}")

for label, b in {"20 mM K+ medium": apply_condition(bio, env={"K": 20.0}),
                 "75 % gap-junction block": bio.replace(gj_block=0.25),
                 "+ Kir2.1 in all cells": bio.replace(channels={**bio.channels, "Kir2.1": 5e-16}),
                 "Cx45 instead of BETSE gating": bio.replace(connexin="Cx45")}.items():
    s, _ = solve_steady_state(tissue, b, state=rest)
    print(f"{label:30s} {np.mean(s.V):6.1f} mV  (sd {np.std(s.V):.2f})")

# a transient optogenetic-like depolarization of 20 cells (ChR2-like Na+/K+ permeability) and recovery
stim = np.where(np.arange(tissue.n_cells) < 20, 5e-8, 0.0)
r = simulate_biophys(tissue, bio, t_end=60.0, dt=0.01, state=rest, stim_permeability=stim, stim_window=(5, 15))
print(f"ChR2 pulse: stimulated cells peak {r.V[:, :20].mean(1).max():.1f} mV, back to {r.V[-1, :20].mean():.1f} mV")

# calibration: resting Vmem in two media + intracellular Na+ (illustrative values of the
# kind obtained by patch clamp / FLIM and ion-sensitive dyes). Vmem alone mostly fixes the
# Na/K permeability ratio; the concentration pins the absolute scale.
one = bc.Tissue.square(1, 1)
start = hipsc_wtc11(one, spot_fraction=0.0)
start = start.replace(Dm={**start.Dm, "K": 5e-18, "Na": 1e-17})        # deliberately wrong start
obs = [Observation("vmem", -36.8, sd=1.5), Observation("vmem", -25.0, sd=1.5, env={"K": 20.0}),
       Observation("conc:Na", 12.7, sd=1.0)]
fit = calibrate(start, obs, free={"Dm.K": (1e-19, 1e-15), "Dm.Na": (1e-20, 1e-16)}, tissue=one)
print(fit.summary())

print("channels:", ", ".join(f"{k} [{v.source.split('(')[0].strip()}]" for k, v in CHANNELS.items()))
print("connexins:", ", ".join(CONNEXINS))
