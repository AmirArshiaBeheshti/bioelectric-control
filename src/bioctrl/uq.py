"""Uncertainty quantification and stability analysis.

* :func:`sobol_indices` - variance-based global sensitivity (Saltelli sampling,
  first-order S1 and total-order ST indices, with bootstrap CIs) via SALib.
* :func:`basin_map` - which stimulus amplitudes x durations write a pattern that
  persists (the basin of attraction of the target state, as seen by the actuator).
* :func:`bifurcation_single_cell` - resting potentials (stable/unstable) of an
  isolated cell as a parameter varies, with fold (saddle-node) points.
* :func:`hysteresis_biophys` - full-physics steady states swept up and down in a
  parameter (e.g. extracellular K+), revealing bistability as two branches.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .control import ControlProblem
from .model import Constants, simulate, single_cell_fixed_points


@dataclass
class SobolReport:
    names: list
    S1: np.ndarray
    S1_conf: np.ndarray
    ST: np.ndarray
    ST_conf: np.ndarray
    output: str
    n_evals: int

    def table(self) -> str:
        rows = [f"{'parameter':16s}   S1 (95% CI)          ST (95% CI)     [{self.output}]"]
        for n, a, ac, b, bc in zip(self.names, self.S1, self.S1_conf, self.ST, self.ST_conf):
            rows.append(f"{n:16s}  {a:6.3f} ±{ac:5.3f}      {b:6.3f} ±{bc:5.3f}")
        return "\n".join(rows)


def sobol_indices(problem: ControlProblem, center=None, rel_range: float = 0.5, n_base: int = 256,
                  output: str = "accuracy", robust_sigma: float = 0.0, seed: int = 0, batch: int = 512) -> SobolReport:
    """Global sensitivity of the pattern outcome to each parameter.

    With ``center`` (a solution in the unit cube) each parameter varies within
    ``center x [1 - rel_range, 1 + rel_range]`` of its physical value (a
    neighbourhood of the design); without it, over the full search box.
    ``output`` is "accuracy" (final pattern accuracy) or "loss".
    """
    from SALib.analyze import sobol
    from SALib.sample import sobol as sobol_sample

    names = list(problem.names)
    if center is not None:
        phys = {k: float(v[0]) for k, v in problem.decode(np.asarray(center)[None]).items()}
        bounds = []
        for n in names:
            lo, hi = phys[n] * (1 - rel_range), phys[n] * (1 + rel_range)
            p = problem.space[n]
            lo, hi = max(lo, p.low), min(hi, p.high)
            if hi <= lo:
                hi = lo + 1e-9
            bounds.append([float(p.to_unit(lo)), float(p.to_unit(hi))])
    else:
        bounds = [[0.0, 1.0]] * len(names)
    spec = {"num_vars": len(names), "names": names, "bounds": bounds}
    X = sobol_sample.sample(spec, n_base, calc_second_order=False, seed=seed)
    Y = []
    rng = np.random.default_rng(seed)
    for s in range(0, len(X), batch):
        ev = problem.evaluate(X[s:s + batch], robust_samples=0) if not robust_sigma else \
            problem.evaluate(X[s:s + batch], robust_samples=4, sigma=robust_sigma, rng=rng)
        Y.append(ev.accuracy if output == "accuracy" else ev.loss)
    Y = np.concatenate(Y)
    if np.ptp(Y) == 0:
        z = np.zeros(len(names))
        return SobolReport(names, z, z, z, z, output, len(X))
    r = sobol.analyze(spec, Y, calc_second_order=False, seed=seed)
    return SobolReport(names, r["S1"], r["S1_conf"], r["ST"], r["ST_conf"], output, len(X))


@dataclass
class BasinMap:
    amplitudes: np.ndarray
    durations: np.ndarray
    accuracy: np.ndarray    # (n_amp, n_dur)
    success: np.ndarray     # bool, pattern created and held


def basin_map(problem: ControlProblem, x, amplitudes=None, durations=None) -> BasinMap:
    """Scan stimulus amplitude x duration around a solution ``x`` (others fixed)."""
    base = {k: float(v[0]) for k, v in problem.decode(np.asarray(x)[None]).items()}
    amp_key = "stim_g" if "stim_g" in problem.space or "stim_g" in base else "stim_amp"
    A = np.asarray(amplitudes if amplitudes is not None else np.linspace(0, problem.space[amp_key].high, 25))
    D = np.asarray(durations if durations is not None else np.linspace(0, problem.max_dur, 25))
    AA, DD = np.meshgrid(A, D, indexing="ij")
    vals = {k: np.full(AA.size, v) for k, v in base.items()}
    vals[amp_key] = AA.ravel()
    vals["stim_dur"] = DD.ravel()
    res = simulate(problem.tissue, problem.to_model(vals), problem.t_end, dt=problem.dt,
                   record_every=problem.t_hold / 10)
    _, acc, ok = problem.score(res, vals)
    return BasinMap(A, D, acc.reshape(AA.shape), ok.reshape(AA.shape))


@dataclass
class Bifurcation:
    param: np.ndarray
    stable: list      # list of arrays of stable fixed points per parameter value
    unstable: list
    folds: list       # parameter values where the number of fixed points changes


def bifurcation_single_cell(param: str = "g_dep", values=None, g_pol: float = 1.0, g_dep: float = 0.1,
                            constants: Constants | None = None) -> Bifurcation:
    """Fixed points of an isolated cell of the fast model while ``param`` ("g_dep" or "g_pol") varies.

    For a homogeneous tissue at a uniform state the gap-junction current vanishes, so
    these are also the uniform tissue states.
    """
    values = np.asarray(values if values is not None else np.linspace(0.01, 1.0, 300))
    st, un, counts = [], [], []
    for v in values:
        kw = dict(g_pol=g_pol, g_dep=g_dep)
        kw[param] = v
        s, u = single_cell_fixed_points(kw["g_pol"], kw["g_dep"], constants)
        st.append(np.array(s))
        un.append(np.array(u))
        counts.append(len(s) + len(u))
    counts = np.array(counts)
    folds = [float((values[k] + values[k + 1]) / 2) for k in np.where(np.diff(counts) != 0)[0]]
    return Bifurcation(values, st, un, folds)


@dataclass
class Hysteresis:
    values: np.ndarray
    up: np.ndarray     # mean Vmem sweeping upward
    down: np.ndarray   # sweeping downward
    bistable: np.ndarray


def hysteresis_biophys(tissue, bio, ion: str = "K", values=None, tol_mV: float = 1.0) -> Hysteresis:
    """Sweep an extracellular concentration up then down, continuing each steady state
    from the previous one; separated branches mean bistability."""
    from .biophys import solve_steady_state
    values = np.asarray(values if values is not None else np.linspace(bio.profile.env[ion], 40.0, 15))
    up, down = [], []
    s = None
    for v in values:
        s, _ = solve_steady_state(tissue, bio.replace(profile=bio.profile.with_env(**{ion: float(v)})), state=s)
        up.append(float(np.mean(s.V)))
    for v in values[::-1]:
        s, _ = solve_steady_state(tissue, bio.replace(profile=bio.profile.with_env(**{ion: float(v)})), state=s)
        down.append(float(np.mean(s.V)))
    up, down = np.array(up), np.array(down[::-1])
    return Hysteresis(values, up, down, np.abs(up - down) > tol_mV)
