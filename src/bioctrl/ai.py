"""More AI for bioelectric control.

* :func:`bayes_opt` - Gaussian-process Bayesian optimization (expected improvement),
  for expensive objectives such as full-physics or wet-lab evaluations.
* :func:`surrogate_optimize` - neural-network-ensemble surrogate with uncertainty;
  optimizes the cheap surrogate and spends true evaluations only on promising points.
* :func:`train_feedback_policy` - learns a closed-loop feedback controller (a policy
  mapping each cell's measured Vmem error to its stimulus) by backpropagating through
  the simulator over randomized tissues (differentiable policy optimization, i.e.
  model-based reinforcement learning with domain randomization).
* :func:`mpc_control` - model-predictive control: re-plans the stimulus map every
  control interval from noisy Vmem measurements of a plant whose parameters the
  controller does not know.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from .jaxmodel import JaxTissueModel, adam
from .model import ModelParams, simulate
from .optimize import OptimizeResult, cma_es
from .patterns import TargetPattern
from .tissue import Tissue


# ------------------------------------------------------------------ Bayesian optimization
def bayes_opt(f, dim: int, n_init: int = 10, n_iter: int = 40, batch: int = 1, n_candidates: int = 4000,
              xi: float = 0.01, seed: int | None = None) -> OptimizeResult:
    """Minimize ``f(U) -> losses`` on [0,1]^dim with a Matern-5/2 GP and expected improvement.

    ``batch > 1`` proposes several points per round with the constant-liar heuristic.
    """
    from scipy.stats import norm
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    import warnings
    from sklearn.exceptions import ConvergenceWarning

    rng = np.random.default_rng(seed)
    X = rng.random((n_init, dim))
    y = np.asarray(f(X), float)
    hist = [float(y.min())]
    warnings.filterwarnings("ignore", category=ConvergenceWarning, module="sklearn")
    kernel = ConstantKernel(1.0) * Matern(length_scale=np.full(dim, 0.3), nu=2.5) + WhiteKernel(1e-4)
    for _ in range(n_iter):
        gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=2,
                                      random_state=int(rng.integers(1 << 31)))
        Xl, yl, new = X.copy(), y.copy(), []
        for _b in range(batch):
            gp.fit(Xl, np.log1p(yl - yl.min() + 1e-9) if np.ptp(yl) > 0 else yl)
            best = Xl[np.argmin(yl)]
            C = np.vstack([rng.random((n_candidates // 2, dim)),
                           np.clip(best + 0.08 * rng.standard_normal((n_candidates // 2, dim)), 0, 1)])
            mu, sd = gp.predict(C, return_std=True)
            ybest = gp.predict(best[None])[0]
            z = (ybest - mu - xi) / np.maximum(sd, 1e-12)
            ei = (ybest - mu - xi) * norm.cdf(z) + sd * norm.pdf(z)
            x = C[np.argmax(ei)]
            new.append(x)
            Xl = np.vstack([Xl, x])
            yl = np.r_[yl, yl.min()]   # constant liar
        new = np.array(new)
        ynew = np.asarray(f(new), float)
        X, y = np.vstack([X, new]), np.r_[y, ynew]
        hist.append(float(y.min()))
    k = int(np.argmin(y))
    return OptimizeResult(X[k], float(y[k]), len(y), hist, "bayes-opt")


# ------------------------------------------------------------------ neural surrogate
def surrogate_optimize(f, dim: int, n_init: int = 64, rounds: int = 8, per_round: int = 16,
                       ensemble: int = 5, kappa: float = 1.0, seed: int | None = None) -> OptimizeResult:
    """Surrogate-assisted optimization with an ensemble of MLPs (mean - kappa * std acquisition)."""
    from sklearn.neural_network import MLPRegressor

    import warnings
    from sklearn.exceptions import ConvergenceWarning

    warnings.filterwarnings("ignore", category=ConvergenceWarning, module="sklearn")
    rng = np.random.default_rng(seed)
    X = rng.random((n_init, dim))
    y = np.asarray(f(X), float)
    hist = [float(y.min())]
    for r in range(rounds):
        yt = np.log1p(y - y.min())
        nets = [MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=2000, random_state=int(rng.integers(1 << 31)),
                             learning_rate_init=3e-3).fit(X, yt) for _ in range(ensemble)]

        def acq(U):
            P = np.stack([n.predict(U) for n in nets])
            return P.mean(0) - kappa * P.std(0)

        props = []
        for s in range(per_round):
            x0 = X[np.argsort(y)[s % min(len(y), 4)]]
            res = cma_es(acq, dim, x0=x0, sigma0=0.15, max_generations=30, seed=int(rng.integers(1 << 31)))
            props.append(res.x)
        props = np.array(props)
        yn = np.asarray(f(props), float)
        X, y = np.vstack([X, props]), np.r_[y, yn]
        hist.append(float(y.min()))
    k = int(np.argmin(y))
    return OptimizeResult(X[k], float(y[k]), len(y), hist, "nn-surrogate")


# ------------------------------------------------------------------ learned feedback policy
@dataclass
class FeedbackPolicy:
    """Per-cell feedback law applied during the control window:

    u_i = s_max * sigmoid(w0 + w1 * e_i + w2 * <e>_neighbours + w3 * z_i),
    e_i = (target_i - V_i) / 10 mV, z_i = target class (+1 depolarize / -1 keep polarized).
    """

    w: np.ndarray
    s_max: float = 5.0

    def __call__(self, V, target, nbr_mean_fn):
        e = (target - V) / 10.0
        z = jnp.where(target > -27.0, 1.0, -1.0)
        return self.s_max * jax.nn.sigmoid(self.w[0] + self.w[1] * e + self.w[2] * nbr_mean_fn(e) + self.w[3] * z)


def _closed_loop(model: JaxTissueModel, w, target, g_pol, g_dep, g_gj, gj_v0, t_ctrl, t_hold, s_max,
                 noise_key=None, meas_noise=0.0):
    tis = model.tissue
    N = tis.n_cells
    ei, ej = model.ei, model.ej
    deg = jnp.zeros(N).at[ei].add(1.0).at[ej].add(1.0)

    def nbr_mean(x):
        return (jnp.zeros(N).at[ei].add(x[ej]).at[ej].add(x[ei])) / jnp.maximum(deg, 1)

    E_pol, E_dep, v_th, v_s, gj_s, E_stim, C = model.consts
    dt = model.dt
    n_ctrl, n_hold = int(round(t_ctrl / dt)), int(round(t_hold / dt))

    def step(V, inp):
        k, on = inp
        Vm = V if noise_key is None else V + meas_noise * jax.random.normal(jax.random.fold_in(noise_key, k), V.shape)
        e = (target - Vm) / 10.0
        z = jnp.where(target > -27.0, 1.0, -1.0)
        u = on * s_max * jax.nn.sigmoid(w[0] + w[1] * e + w[2] * nbr_mean(e) + w[3] * z)
        Gp = g_pol / (1.0 + jnp.exp((V - v_th) / v_s))
        dV = V[ei] - V[ej]
        gate = (1.0 + jnp.exp(-gj_v0 / gj_s)) / (1.0 + jnp.exp((jnp.abs(dV) - gj_v0) / gj_s))
        wgt = g_gj * gate
        nb = jnp.zeros(N).at[ei].add(wgt * V[ej]).at[ej].add(wgt * V[ei])
        ws = jnp.zeros(N).at[ei].add(wgt).at[ej].add(wgt)
        num = Gp * E_pol + g_dep * E_dep + u * E_stim + nb
        den = Gp + g_dep + u + ws
        Vinf = num / den
        return Vinf + (V - Vinf) * jnp.exp(-den * dt / C), jnp.sum(u) * dt

    ks = jnp.arange(n_ctrl + n_hold)
    on = jnp.concatenate([jnp.ones(n_ctrl), jnp.zeros(n_hold)])
    V, dose = jax.lax.scan(step, jnp.full(N, -50.0), (ks, on))
    return V, dose.sum() / N


def train_feedback_policy(tissue: Tissue, pattern: TargetPattern, base=None, sigma: float = 0.3,
                          n_tissues: int = 8, steps: int = 150, lr: float = 0.1, t_ctrl: float = 20.0,
                          t_hold: float = 150.0, s_max: float = 5.0, meas_noise: float = 1.0,
                          seed: int = 0) -> tuple[FeedbackPolicy, list]:
    """Learn the 4-parameter feedback law of :class:`FeedbackPolicy` so that the pattern is
    written and then held, across randomly perturbed tissues (log-normal ``sigma`` on every
    conductance) and noisy Vmem measurements. Gradients flow through the closed loop."""
    base = base or dict(g_pol=0.25, g_dep=0.07, g_gj=0.1, gj_v0=11.0)
    model = JaxTissueModel(tissue)
    target = jnp.asarray(pattern.target)
    tol = jnp.asarray(pattern.tol)
    N, E = tissue.n_cells, tissue.n_edges
    key = jax.random.PRNGKey(seed)

    def loss(x, key):
        keys = jax.random.split(key, n_tissues)

        def one(k):
            k1, k2, k3, k4 = jax.random.split(k, 4)
            gp = base["g_pol"] * jnp.exp(sigma * jax.random.normal(k1, (N,)))
            gd = base["g_dep"] * jnp.exp(sigma * jax.random.normal(k2, (N,)))
            gg = base["g_gj"] * jnp.exp(sigma * jax.random.normal(k3, (E,)))
            V, dose = _closed_loop(model, x["w"], target, gp, gd, gg, base["gj_v0"], t_ctrl, t_hold, s_max,
                                   k4, meas_noise)
            ex = jnp.maximum(jnp.abs(V - target) - tol, 0.0) / 10.0
            return jnp.mean(ex ** 2) + 1e-3 * dose / t_ctrl

        return jnp.mean(jax.vmap(one)(keys))

    vg = jax.jit(jax.value_and_grad(loss))
    state = {"key": key}

    def grad_fn(x):
        state["key"], sub = jax.random.split(state["key"])
        return vg(x, sub)

    x, best, hist = adam(grad_fn, {"w": jnp.array([0.0, 1.0, 0.0, 1.0])}, steps=steps, lr=lr)
    return FeedbackPolicy(np.asarray(x["w"]), s_max), hist


def evaluate_policy(tissue, pattern, policy: FeedbackPolicy, base=None, sigma=0.3, n=50, t_ctrl=20.0,
                    t_hold=150.0, meas_noise=1.0, seed=123) -> np.ndarray:
    """Pattern accuracy of a feedback policy on ``n`` held-out perturbed tissues."""
    base = base or dict(g_pol=0.25, g_dep=0.07, g_gj=0.1, gj_v0=11.0)
    model = JaxTissueModel(tissue)
    rng = np.random.default_rng(seed)
    accs = []
    for i in range(n):
        g = lambda v, size: v * np.exp(sigma * rng.standard_normal(size))
        V, _ = _closed_loop(model, jnp.asarray(policy.w), jnp.asarray(pattern.target),
                            g(base["g_pol"], tissue.n_cells), g(base["g_dep"], tissue.n_cells),
                            g(base["g_gj"], tissue.n_edges), base["gj_v0"], t_ctrl, t_hold, policy.s_max,
                            jax.random.PRNGKey(seed + i), meas_noise)
        accs.append(float(pattern.accuracy(np.asarray(V))[0]))
    return np.array(accs)


# ------------------------------------------------------------------ model-predictive control
@dataclass
class MPCResult:
    V_trace: np.ndarray     # (n_intervals + 1, N) measured Vmem at each decision time
    stim_maps: np.ndarray   # (n_intervals, N)
    accuracy: float
    V_final: np.ndarray


def mpc_control(tissue: Tissue, pattern: TargetPattern, plant: ModelParams, model_params: dict | None = None,
                n_intervals: int = 4, interval: float = 5.0, horizon_hold: float = 60.0, t_hold: float = 150.0,
                plan_steps: int = 40, meas_noise: float = 1.0, seed: int = 0) -> MPCResult:
    """Receding-horizon control of a *plant* (true, unknown parameters) using the nominal model.

    Every ``interval`` the controller measures Vmem (with noise), optimizes a stimulus map
    for the next interval so that, in its model, the pattern holds ``horizon_hold`` after
    stimulation ends, applies it to the plant, and repeats. After ``n_intervals`` the
    stimulus stops and the plant evolves freely for ``t_hold``.
    """
    mp = model_params or dict(g_pol=0.25, g_dep=0.07, g_gj=0.1, gj_v0=11.0)
    model = JaxTissueModel(tissue)
    target = jnp.asarray(pattern.target)
    tol = jnp.asarray(pattern.tol)
    rng = np.random.default_rng(seed)
    N = tissue.n_cells

    def plan_loss(x, V0):
        u = jnp.exp(x["log_u"])
        V = model.run(interval + horizon_hold, V0=V0, stim_g=u, stim_window=(0.0, interval), **mp)
        ex = jnp.maximum(jnp.abs(V - target) - tol, 0.0) / 10.0
        return jnp.mean(ex ** 2) + 1e-4 * jnp.mean(u)

    vg = jax.jit(jax.value_and_grad(plan_loss))
    hi = np.asarray(pattern.target) > -27.0
    x = {"log_u": jnp.asarray(np.log(np.where(hi, 2.5, 0.05)))}
    V_true = np.full((1, N), -50.0)
    trace, maps = [], []
    pl = plant.broadcast(N, tissue.n_edges)
    for k in range(n_intervals):
        meas = V_true[0] + meas_noise * rng.standard_normal(N)
        trace.append(meas)
        x, _, _ = adam(lambda z: vg(z, jnp.asarray(meas)), x, steps=plan_steps, lr=0.15)
        u = np.asarray(jnp.exp(x["log_u"]))
        maps.append(u)
        step_p = ModelParams(pl.g_pol, pl.g_dep, pl.g_gj, pl.gj_v0, u[None, :], 0.0, interval, pl.constants)
        V_true = simulate(tissue, step_p, interval, V0=V_true).V_final
    trace.append(V_true[0] + meas_noise * rng.standard_normal(N))
    free = ModelParams(pl.g_pol, pl.g_dep, pl.g_gj, pl.gj_v0, 0.0, 0.0, 0.0, pl.constants)
    V_end = simulate(tissue, free, t_hold, V0=V_true).V_final[0]
    return MPCResult(np.array(trace), np.array(maps), float(pattern.accuracy(V_end)[0]), V_end)
