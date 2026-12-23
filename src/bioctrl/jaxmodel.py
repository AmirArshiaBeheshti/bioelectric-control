"""Differentiable JAX version of the fast bistable model (:mod:`bioctrl.model`) and
gradient-based control of arbitrary patterns.

Because every step is differentiable, the stimulus can be a *map* with one free
value per cell (hundreds to tens of thousands of parameters), which black-box
optimizers cannot handle. Runs on CPU or GPU (install ``jax[cuda]``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .model import Constants
from .patterns import TargetPattern
from .tissue import Tissue

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnames=("n_steps", "n_cells"))
def _simulate(V0, g_pol, g_dep, g_gj, gj_v0, stim_g, stim_window, edges_i, edges_j, consts, dt, n_steps, n_cells):
    E_pol, E_dep, v_th, v_s, gj_s, E_stim, C = consts

    def step(V, k):
        t = (k + 0.5) * dt
        on = jnp.where((t >= stim_window[0]) & (t < stim_window[1]), 1.0, 0.0)
        Gp = g_pol / (1.0 + jnp.exp((V - v_th) / v_s))
        dV = V[edges_i] - V[edges_j]
        gate = (1.0 + jnp.exp(-gj_v0 / gj_s)) / (1.0 + jnp.exp((jnp.abs(dV) - gj_v0) / gj_s))
        w = g_gj * gate
        nb = jnp.zeros(n_cells).at[edges_i].add(w * V[edges_j]).at[edges_j].add(w * V[edges_i])
        ws = jnp.zeros(n_cells).at[edges_i].add(w).at[edges_j].add(w)
        gs = on * stim_g
        num = Gp * E_pol + g_dep * E_dep + gs * E_stim + nb
        den = jnp.maximum(Gp + g_dep + gs + ws, 1e-12)
        Vinf = num / den
        Vn = Vinf + (V - Vinf) * jnp.exp(-den * dt / C)
        return Vn, None

    V, _ = jax.lax.scan(step, V0, jnp.arange(n_steps))
    return V


@dataclass
class JaxTissueModel:
    """Fast bistable model in JAX on a given tissue (same equations as ``bioctrl.model``)."""

    tissue: Tissue
    constants: Constants = field(default_factory=Constants)
    dt: float = 0.1

    def __post_init__(self):
        self.ei = jnp.asarray(self.tissue.edges[:, 0])
        self.ej = jnp.asarray(self.tissue.edges[:, 1])
        c = self.constants
        self.consts = jnp.array([c.E_pol, c.E_dep, c.v_th, c.v_slope, c.gj_slope, c.E_stim, c.C])

    def run(self, t_end, V0=-50.0, g_pol=1.0, g_dep=0.1, g_gj=0.05, gj_v0=20.0, stim_g=0.0, stim_window=(0.0, 0.0)):
        N, E = self.tissue.n_cells, self.tissue.n_edges
        bc = lambda x, n: jnp.broadcast_to(jnp.asarray(x, float), (n,))
        return _simulate(bc(V0, N), bc(g_pol, N), bc(g_dep, N), bc(g_gj, E), bc(gj_v0, E), bc(stim_g, N),
                         jnp.asarray(stim_window, float), self.ei, self.ej, self.consts, self.dt,
                         int(round(t_end / self.dt)), N)


def adam(grad_fn, x0: dict, steps: int = 200, lr: float = 0.05, b1=0.9, b2=0.999, eps=1e-8, callback=None):
    """Minimal Adam optimizer over a dict of arrays. ``grad_fn(x) -> (loss, grads)``."""
    x = {k: jnp.asarray(v, float) for k, v in x0.items()}
    m = {k: jnp.zeros_like(v) for k, v in x.items()}
    v = {k: jnp.zeros_like(v) for k, v in x.items()}
    hist = []
    best = (np.inf, x)
    for t in range(1, steps + 1):
        loss, g = grad_fn(x)
        loss = float(loss)
        hist.append(loss)
        if loss < best[0]:
            best = (loss, dict(x))   # copy: x is rebound below, never mutated in place
        x = dict(x)
        for k in x:
            m[k] = b1 * m[k] + (1 - b1) * g[k]
            v[k] = b2 * v[k] + (1 - b2) * g[k] ** 2
            mh, vh = m[k] / (1 - b1 ** t), v[k] / (1 - b2 ** t)
            x[k] = x[k] - lr * mh / (jnp.sqrt(vh) + eps)
        if callback:
            callback(t, loss, x)
    return best[1], best[0], hist


@dataclass
class GradientControlResult:
    stim_g: np.ndarray       # per-cell stimulus conductance map
    params: dict             # other optimized parameters (physical values)
    loss: float
    accuracy: float
    V_final: np.ndarray
    history: list


def gradient_control(tissue: Tissue, pattern: TargetPattern, t_stim: float = 20.0, t_hold: float = 150.0,
                     g_pol=0.25, g_dep=0.07, g_gj=0.1, gj_v0=11.0, optimize_channels: bool = False,
                     optimize_gj: str | bool = "global", steps: int = 300, lr: float = 0.1, dose_weight: float = 1e-3,
                     dt: float = 0.1, seed: int = 0, init: str = "target", verbose: bool = False) -> GradientControlResult:
    """Design a per-cell stimulus map (and optionally per-cell channel levels and
    gap-junction coupling) so that ``pattern`` appears and *persists* ``t_hold``
    after the stimulus stops. Uses backpropagation through the simulation.

    Parameters are optimized in log space (always positive). The loss is the
    pattern error at the end of the hold plus a small penalty on stimulus dose.

    optimize_gj: "global" (one coupling + one gating voltage), "edge" (one
        coupling per gap junction: lets the optimizer seal pattern boundaries),
        or False.
    init: "target" starts the stimulus map from the pattern (strong where the
        target is depolarized), which avoids flat gradients of bistable switching;
        "uniform" starts everywhere equal.
    """
    model = JaxTissueModel(tissue, dt=dt)
    N = tissue.n_cells
    target = jnp.asarray(pattern.target)
    tol = jnp.asarray(pattern.tol)
    wts = jnp.asarray(pattern.weight)
    rng = np.random.default_rng(seed)
    if init == "target":
        hi = np.asarray(pattern.target) > np.mean([pattern.target.min(), pattern.target.max()])
        u = (np.asarray(pattern.target) - pattern.target.min()) / max(np.ptp(pattern.target), 1e-9)
        s0 = np.where(hi, 2.5, 0.05) if np.unique(np.round(u, 3)).size <= 2 else 0.05 + 2.5 * u
        x0 = {"log_stim": jnp.asarray(np.log(s0) + 0.05 * rng.standard_normal(N))}
    else:
        x0 = {"log_stim": jnp.asarray(np.log(0.5) + 0.1 * rng.standard_normal(N))}
    if optimize_channels:
        x0["log_g_pol"] = jnp.full(N, np.log(g_pol))
        x0["log_g_dep"] = jnp.full(N, np.log(g_dep))
    if optimize_gj == "edge":
        x0["log_g_gj"] = jnp.full(tissue.n_edges, np.log(g_gj))
        x0["log_gj_v0"] = jnp.array(np.log(gj_v0))
    elif optimize_gj:
        x0["log_g_gj"] = jnp.array(np.log(g_gj))
        x0["log_gj_v0"] = jnp.array(np.log(gj_v0))

    def unpack(x):
        return dict(
            stim_g=jnp.exp(x["log_stim"]),
            g_pol=jnp.exp(x["log_g_pol"]) if "log_g_pol" in x else g_pol,
            g_dep=jnp.exp(x["log_g_dep"]) if "log_g_dep" in x else g_dep,
            g_gj=jnp.exp(x["log_g_gj"]) if "log_g_gj" in x else g_gj,
            gj_v0=jnp.exp(x["log_gj_v0"]) if "log_gj_v0" in x else gj_v0,
        )

    def loss_fn(x):
        p = unpack(x)
        V = model.run(t_stim + t_hold, stim_window=(0.0, t_stim), **p)
        ex = jnp.maximum(jnp.abs(V - target) - tol, 0.0) / 10.0
        err = (wts * ex ** 2).sum() / wts.sum()
        dose = jnp.mean(p["stim_g"]) * t_stim / 100.0
        return err + dose_weight * dose

    vg = jax.jit(jax.value_and_grad(loss_fn))
    cb = (lambda t, l, x: print(f"step {t:4d} loss {l:.5f}") if t % 50 == 0 else None) if verbose else None
    x, loss, hist = adam(vg, x0, steps=steps, lr=lr, callback=cb)
    p = unpack(x)
    V = np.asarray(model.run(t_stim + t_hold, stim_window=(0.0, t_stim), **p))
    return GradientControlResult(np.asarray(p["stim_g"]), {k: np.asarray(v) for k, v in p.items() if k != "stim_g"},
                                 float(loss), float(pattern.accuracy(V)[0]), V, hist)
