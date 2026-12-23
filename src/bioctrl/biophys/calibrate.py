"""Calibrate a :class:`Biophysics` model to measured resting potentials, concentrations and
responses to interventions, with parameter uncertainty.

Example
-------
>>> obs = [Observation("vmem", -38.0, sd=3.0),                       # control rest
...        Observation("vmem", -22.0, sd=3.0, env={"K": 20.0}),      # 20 mM K+ medium
...        Observation("conc:K", 100.0, sd=15.0)]                    # intracellular K+
>>> fit = calibrate(bio, obs, free={"Dm.K": (1e-19, 1e-15), "Dm.Na": (1e-20, 1e-16)})
>>> fit.bio, fit.params, fit.sd_log10
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from ..tissue import Tissue
from .engine import Biophysics, solve_steady_state
from .library import IONS


@dataclass
class Observation:
    """One measured quantity under one condition.

    quantity: "vmem" (mV), "conc:<ion>" (mM, intracellular), or "dvmem" (mV change
    relative to the control condition, i.e. the first observation with no changes).
    env: extracellular concentration changes for this condition, e.g. {"K": 20.0}.
    scale: multiplicative changes of parameters for this condition, e.g.
    {"gj_block": 0.25} or {"Dm.K": 0.5} (drug block, knock-down).
    """

    quantity: str
    value: float
    sd: float = 1.0
    env: dict = field(default_factory=dict)
    scale: dict = field(default_factory=dict)


def get_param(bio: Biophysics, path: str):
    if "." in path:
        group, key = path.split(".", 1)
        return getattr(bio, group)[key]
    return getattr(bio, path)


def set_param(bio: Biophysics, path: str, value) -> Biophysics:
    if "." in path:
        group, key = path.split(".", 1)
        d = dict(getattr(bio, group))
        d[key] = value
        return bio.replace(**{group: d})
    return bio.replace(**{path: value})


def apply_condition(bio: Biophysics, env: dict | None = None, scale: dict | None = None) -> Biophysics:
    if env:
        bio = bio.replace(profile=bio.profile.with_env(**env))
    for path, f in (scale or {}).items():
        bio = set_param(bio, path, np.asarray(get_param(bio, path)) * f)
    return bio


@dataclass
class CalibrationResult:
    bio: Biophysics
    params: dict            # fitted values
    sd_log10: dict          # 1-sd uncertainty in log10 units (Laplace approximation)
    residuals: np.ndarray   # (prediction - value) / sd
    predictions: list
    success: bool

    def summary(self) -> str:
        lines = ["parameter        value        x/÷ (1 sd)"]
        for k, v in self.params.items():
            f = 10 ** self.sd_log10[k] if np.isfinite(self.sd_log10[k]) else np.inf
            lines.append(f"{k:15s}  {v:10.3e}   {f:6.2f}")
        lines.append(f"chi2/n = {np.mean(self.residuals ** 2):.3f}")
        return "\n".join(lines)


def predict(bio: Biophysics, obs: list[Observation], tissue: Tissue | None = None) -> list[float]:
    tissue = tissue or Tissue.square(1, 1)
    out, ctrl = [], None
    cache = {}
    for o in obs:
        key = (tuple(sorted(o.env.items())), tuple(sorted(o.scale.items())))
        if key not in cache:
            b = apply_condition(bio, o.env, o.scale)
            s, info = solve_steady_state(tissue, b)
            cache[key] = s
        s = cache[key]
        if ctrl is None and not o.env and not o.scale:
            ctrl = float(np.mean(s.V))
        if o.quantity == "vmem":
            out.append(float(np.mean(s.V)))
        elif o.quantity == "dvmem":
            if ctrl is None:
                b = bio
                s0, _ = solve_steady_state(tissue, b)
                ctrl = float(np.mean(s0.V))
            out.append(float(np.mean(s.V)) - ctrl)
        elif o.quantity.startswith("conc:"):
            out.append(float(np.mean(s.c[:, IONS.index(o.quantity.split(":")[1])])))
        else:
            raise ValueError(f"unknown quantity {o.quantity!r}")
    return out


def calibrate(bio: Biophysics, observations: list[Observation], free: dict[str, tuple],
              tissue: Tissue | None = None, x0: dict | None = None) -> CalibrationResult:
    """Weighted least squares in log10 parameter space (bounded), with Laplace uncertainty."""
    names = list(free)
    lo = np.log10([free[n][0] for n in names])
    hi = np.log10([free[n][1] for n in names])
    start = []
    for n, a, b in zip(names, lo, hi):
        v = (x0 or {}).get(n, None)
        if v is None:
            cur = np.asarray(get_param(bio, n), float)
            v = float(np.mean(cur)) if np.all(cur > 0) else 10 ** ((a + b) / 2)
        start.append(np.clip(np.log10(v), a + 1e-9, b - 1e-9))
    vals = np.array([o.value for o in observations])
    sds = np.array([o.sd for o in observations])

    def build(x):
        b = bio
        for n, xi in zip(names, x):
            b = set_param(b, n, 10 ** xi)
        return b

    def resid(x):
        return (np.array(predict(build(x), observations, tissue)) - vals) / sds

    r = least_squares(resid, np.array(start), bounds=(lo, hi), diff_step=1e-3, x_scale=1.0)
    J = r.jac
    try:
        cov = np.linalg.inv(J.T @ J) * max(1.0, np.mean(r.fun ** 2))
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        sd = np.full(len(names), np.inf)
    fitted = build(r.x)
    return CalibrationResult(
        fitted, {n: float(10 ** x) for n, x in zip(names, r.x)}, {n: float(s) for n, s in zip(names, sd)},
        r.fun, predict(fitted, observations, tissue), bool(r.success),
    )
