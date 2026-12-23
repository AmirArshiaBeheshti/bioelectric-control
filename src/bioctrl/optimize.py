"""Black-box optimizers working on the unit cube [0, 1]^d.

All optimizers call ``f(U)`` with a whole population ``U`` of shape (P, d) and
expect a loss vector of shape (P,), so simulations run batched.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

Objective = Callable[[np.ndarray], np.ndarray]


@dataclass
class OptimizeResult:
    x: np.ndarray                 # best point in the unit cube
    loss: float
    n_evals: int
    history: list[float] = field(default_factory=list)  # best loss per generation
    method: str = ""


def cma_es(
    f: Objective,
    dim: int,
    x0=None,
    sigma0: float = 0.3,
    popsize: int | None = None,
    max_generations: int = 60,
    tol: float = 1e-8,
    target_loss: float | None = None,
    seed: int | None = None,
    callback: Callable[[int, float, np.ndarray], None] | None = None,
) -> OptimizeResult:
    """Covariance Matrix Adaptation Evolution Strategy (Hansen 2016 tutorial).

    Bounds are handled by evaluating clipped points while the search
    distribution keeps the unclipped ones, plus a quadratic penalty.
    """
    rng = np.random.default_rng(seed)
    n = dim
    lam = popsize or 4 + int(3 * np.log(n))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1.0 / np.sum(w ** 2)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))

    m = np.full(n, 0.5) if x0 is None else np.asarray(x0, float).copy()
    sigma = sigma0
    pc = np.zeros(n)
    ps = np.zeros(n)
    C = np.eye(n)
    B = np.eye(n)
    D = np.ones(n)
    best_x, best_f = m.copy(), np.inf
    hist, evals = [], 0

    for g in range(max_generations):
        Z = rng.standard_normal((lam, n))
        Y = Z @ (B * D).T
        X = m + sigma * Y
        Xc = np.clip(X, 0, 1)
        fit = np.asarray(f(Xc), float) + 1e3 * np.sum((X - Xc) ** 2, axis=1)
        evals += lam
        order = np.argsort(fit)
        if fit[order[0]] < best_f:
            best_f, best_x = float(fit[order[0]]), Xc[order[0]].copy()
        hist.append(best_f)
        if callback:
            callback(g, best_f, best_x)
        if target_loss is not None and best_f <= target_loss:
            break

        y_w = w @ Y[order[:mu]]
        m = m + sigma * y_w
        invsqrtC = B @ np.diag(1 / D) @ B.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * invsqrtC @ y_w
        hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (g + 1))) / chiN < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * y_w
        Yk = Y[order[:mu]]
        C = ((1 - c1 - cmu) * C
             + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
             + cmu * (Yk.T * w) @ Yk)
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
        sigma = min(sigma, 1.0)
        C = np.triu(C) + np.triu(C, 1).T
        D2, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(D2, 1e-20))
        if sigma * D.max() < tol:
            break
    return OptimizeResult(best_x, best_f, evals, hist, "cma-es")


def differential_evolution(f: Objective, dim: int, max_generations: int = 60, popsize: int = 15,
                           seed: int | None = None, **kw) -> OptimizeResult:
    """SciPy's differential evolution, evaluated population-at-a-time."""
    from scipy.optimize import differential_evolution as _de

    hist, evals = [], [0]

    def fv(x):  # scipy passes (d, S) when vectorized=True
        X = np.atleast_2d(x.T) if x.ndim == 2 else x[None, :]
        evals[0] += X.shape[0]
        return f(X)

    def cb(intermediate_result):  # SciPy >= 1.12 passes the current best as an OptimizeResult
        hist.append(float(intermediate_result.fun))

    r = _de(fv, [(0, 1)] * dim, maxiter=max_generations, popsize=popsize, seed=seed,
            vectorized=True, updating="deferred", polish=False, callback=cb, **kw)
    return OptimizeResult(np.clip(r.x, 0, 1), float(r.fun), evals[0], hist, "differential-evolution")


def random_search(f: Objective, dim: int, n_samples: int = 500, batch: int = 50,
                  seed: int | None = None) -> OptimizeResult:
    """Baseline: uniform random sampling of the unit cube."""
    rng = np.random.default_rng(seed)
    best_x, best_f, hist = None, np.inf, []
    for start in range(0, n_samples, batch):
        X = rng.random((min(batch, n_samples - start), dim))
        fit = f(X)
        k = int(np.argmin(fit))
        if fit[k] < best_f:
            best_f, best_x = float(fit[k]), X[k]
        hist.append(best_f)
    return OptimizeResult(best_x, best_f, n_samples, hist, "random-search")


METHODS = {"cma-es": cma_es, "de": differential_evolution, "random": random_search}


def optimize(problem, method: str = "cma-es", robust_samples: int = 0, sigma: float = 0.2,
             seed: int | None = None, **kw) -> OptimizeResult:
    """Optimize a :class:`~bioctrl.control.ControlProblem`.

    ``robust_samples > 0`` turns on *robust design*: each candidate is scored
    as its mean loss over that many randomly perturbed tissues (log-normal
    conductance noise ``sigma``), so the optimizer prefers solutions that keep
    working when parameters drift.
    """
    rng = np.random.default_rng(seed)
    if robust_samples:
        f = lambda U: problem.evaluate(U, robust_samples=robust_samples, sigma=sigma, rng=rng).loss
    else:
        f = problem
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {list(METHODS)}")
    return METHODS[method](f, problem.dim, seed=seed, **kw)
