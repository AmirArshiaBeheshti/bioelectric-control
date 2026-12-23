"""Is the pattern robust? Monte Carlo perturbation and one-at-a-time sensitivity."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .control import ControlProblem, _repeat, perturb
from .model import simulate


@dataclass
class MonteCarloReport:
    sigmas: np.ndarray        # perturbation strengths tested
    success_rate: np.ndarray  # fraction of perturbed tissues whose pattern is created *and* held
    mean_accuracy: np.ndarray
    n_samples: int

    def table(self) -> str:
        rows = ["sigma  success  mean_acc"]
        rows += [f"{s:5.2f}  {p:7.1%}  {a:8.3f}"
                 for s, p, a in zip(self.sigmas, self.success_rate, self.mean_accuracy)]
        return "\n".join(rows)


def monte_carlo(problem: ControlProblem, x, sigmas=(0.0, 0.1, 0.2, 0.3, 0.5), n_samples: int = 100,
                noise: float = 0.0, batch: int = 100, seed: int | None = 0) -> MonteCarloReport:
    """Perturb every cell's conductances (log-normal, std ``sigma``) ``n_samples`` times.

    ``sigma = 0.2`` means each conductance is multiplied by e^(0.2 z), i.e.
    roughly +-20 % cell-to-cell variability.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    vals = problem.decode(x[None, :])
    base = problem.to_model(vals)
    succ, acc = [], []
    for s in sigmas:
        ok_all, acc_all = [], []
        for start in range(0, n_samples, batch):
            k = min(batch, n_samples - start)
            mp = perturb(_repeat(base, k, problem.tissue), s, rng)
            res = simulate(problem.tissue, mp, problem.t_end, dt=problem.dt, noise=noise, rng=rng,
                           record_every=problem.t_hold / 10)
            v = {kk: np.repeat(vv, k) for kk, vv in vals.items()}
            _, a, ok = problem.score(res, v)
            ok_all.append(ok)
            acc_all.append(a)
        succ.append(np.concatenate(ok_all).mean())
        acc.append(np.concatenate(acc_all).mean())
    return MonteCarloReport(np.asarray(sigmas, float), np.array(succ), np.array(acc), n_samples)


@dataclass
class SensitivityReport:
    names: list[str]
    factors: np.ndarray   # multiplicative changes applied
    accuracy: np.ndarray  # (n_params, n_factors)

    def tolerance(self, threshold: float = 0.95) -> dict[str, tuple[float, float]]:
        """For each parameter, the range of factors around 1 that keeps accuracy >= threshold."""
        out = {}
        i1 = int(np.argmin(np.abs(self.factors - 1.0)))
        for n, row in zip(self.names, self.accuracy):
            lo = hi = i1
            while lo > 0 and row[lo - 1] >= threshold:
                lo -= 1
            while hi < len(row) - 1 and row[hi + 1] >= threshold:
                hi += 1
            out[n] = (float(self.factors[lo]), float(self.factors[hi])) if row[i1] >= threshold else (np.nan, np.nan)
        return out


def sensitivity(problem: ControlProblem, x, factors=None) -> SensitivityReport:
    """Scale one parameter at a time (others fixed) and record final pattern accuracy."""
    if factors is None:
        factors = np.array([0.25, 0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 2.0, 4.0])
    factors = np.asarray(factors, float)
    x = np.asarray(x, float)
    base = {k: float(v[0]) for k, v in problem.decode(x[None, :]).items()}
    names = list(problem.names)
    acc = np.zeros((len(names), len(factors)))
    for i, n in enumerate(names):
        batch = {k: np.full(len(factors), v) for k, v in base.items()}
        batch[n] = base[n] * factors
        res = simulate(problem.tissue, problem.to_model(batch), problem.t_end, dt=problem.dt,
                       record_every=problem.t_hold / 10)
        _, a, _ = problem.score(res, batch)
        acc[i] = a
    return SensitivityReport(names, factors, acc)
