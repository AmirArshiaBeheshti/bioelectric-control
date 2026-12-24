"""Turn "make region R depolarized and keep it that way" into an optimization problem."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import Constants, ModelParams, SimResult, simulate
from .tissue import Tissue


@dataclass(frozen=True)
class Param:
    """A tunable parameter with bounds. ``log=True`` searches on a log scale."""

    low: float
    high: float
    log: bool = False

    def from_unit(self, u):
        u = np.clip(u, 0.0, 1.0)
        if self.log:
            return np.exp(np.log(self.low) + u * (np.log(self.high) - np.log(self.low)))
        return self.low + u * (self.high - self.low)

    def to_unit(self, v):
        v = np.asarray(v, float)
        if self.log:
            return (np.log(v) - np.log(self.low)) / (np.log(self.high) - np.log(self.low))
        return (v - self.low) / (self.high - self.low)


#: Search space covering ion channels, gap junctions and stimulation.
FULL_DESIGN = {
    "g_pol_target": Param(0.05, 5.0, log=True),
    "g_pol_background": Param(0.05, 5.0, log=True),
    "g_dep_target": Param(0.01, 1.0, log=True),
    "g_dep_background": Param(0.01, 1.0, log=True),
    "g_gj_in": Param(1e-3, 1.0, log=True),
    "g_gj_out": Param(1e-3, 1.0, log=True),
    "g_gj_boundary": Param(1e-3, 1.0, log=True),
    "gj_v0": Param(5.0, 60.0),
    "stim_g": Param(0.0, 5.0),
    "stim_dur": Param(0.0, 50.0),
}

#: Same channels in every cell: the pattern must be *written* by stimulation and
#: *held* by bistability + gap-junction gating (bioelectric memory).
HOMOGENEOUS_TISSUE = {
    "g_pol": Param(0.05, 5.0, log=True),
    "g_dep": Param(0.01, 1.0, log=True),
    "g_gj": Param(1e-3, 1.0, log=True),
    "gj_v0": Param(5.0, 60.0),
    "stim_g": Param(0.0, 5.0),
    "stim_dur": Param(0.0, 50.0),
}

DEFAULTS = {
    "g_pol": 1.0, "g_dep": 0.1, "g_gj": 0.05, "gj_v0": 20.0,
    "stim_g": 0.0, "stim_dur": 0.0, "stim_g_background": 0.0,
}


@dataclass
class Evaluation:
    loss: np.ndarray        # (P,)
    accuracy: np.ndarray    # (P,) fraction of correctly set cells at the end
    maintained: np.ndarray  # (P,) bool: correct at mid-hold *and* end
    result: SimResult | None = None


@dataclass
class ControlProblem:
    """Find parameters that create a depolarized ``region`` and maintain it.

    The protocol is: rest -> stimulate (``t_pre`` .. ``t_pre + stim_dur``) ->
    stimulus off -> hold for ``t_hold``. The pattern is scored at the middle
    and the end of the hold period, so solutions that only work while the
    stimulus is on are penalised.
    """

    tissue: Tissue
    region: str = "target"
    space: dict[str, Param] = field(default_factory=lambda: dict(FULL_DESIGN))
    fixed: dict[str, float] = field(default_factory=dict)
    constants: Constants = field(default_factory=Constants)
    v_on: float = -25.0          # target cells must be above this (depolarized)
    v_off: float = -35.0         # other cells must stay below this (polarized)
    t_pre: float = 5.0
    t_hold: float = 150.0
    dt: float = 0.1
    energy_weight: float = 0.05  # penalty on stimulus "dose" (amp x duration)
    success_accuracy: float = 0.95

    def __post_init__(self):
        if self.region not in self.tissue.regions:
            raise KeyError(f"tissue has no region {self.region!r}; add one first")
        self.mask = self.tissue.regions[self.region]
        self.names = list(self.space)
        self.etype = self.tissue.edge_types(self.region)
        dur = self.space.get("stim_dur")
        self.max_dur = dur.high if dur else self.fixed.get("stim_dur", DEFAULTS["stim_dur"])
        self.t_end = self.t_pre + self.max_dur + self.t_hold
        self.t_mid = self.t_pre + self.max_dur + 0.5 * self.t_hold

    @property
    def dim(self) -> int:
        return len(self.names)

    # ------------------------------------------------------------ mapping
    def decode(self, U) -> dict[str, np.ndarray]:
        """Unit-cube points (P, d) -> dict of physical values, each (P,)."""
        U = np.atleast_2d(np.asarray(U, float))
        vals = {n: self.space[n].from_unit(U[:, k]) for k, n in enumerate(self.names)}
        P = U.shape[0]
        for k, v in self.fixed.items():
            vals.setdefault(k, np.full(P, float(v)))
        return vals

    def encode(self, values: dict[str, float]) -> np.ndarray:
        return np.array([float(self.space[n].to_unit(values[n])) for n in self.names])

    def to_model(self, vals: dict[str, np.ndarray]) -> ModelParams:
        P = len(next(iter(vals.values()))) if vals else 1
        m = self.mask

        def get(*keys):
            for k in keys:
                if k in vals:
                    return np.broadcast_to(vals[k], (P,)).astype(float)
            return np.full(P, DEFAULTS[keys[-1]])

        def cellwise(base):
            t = get(f"{base}_target", base)
            b = get(f"{base}_background", base)
            return np.where(m[None, :], t[:, None], b[:, None])

        def edgewise(base, default_key):
            out = np.empty((P, self.tissue.n_edges))
            for code, suffix in ((0, "_in"), (1, "_out"), (2, "_boundary")):
                out[:, self.etype == code] = get(base + suffix, default_key)[:, None]
            return out

        amp_t = get("stim_g")
        amp_b = get("stim_g_background")
        stim = np.where(m[None, :], amp_t[:, None], amp_b[:, None])
        dur = get("stim_dur")
        return ModelParams(
            g_pol=cellwise("g_pol"),
            g_dep=cellwise("g_dep"),
            g_gj=edgewise("g_gj", "g_gj"),
            gj_v0=edgewise("gj_v0", "gj_v0"),
            stim_g=stim,
            stim_on=np.full(P, self.t_pre),
            stim_off=self.t_pre + dur,
            constants=self.constants,
        )

    # ------------------------------------------------------------ scoring
    def score(self, res: SimResult, vals: dict[str, np.ndarray]):
        """Loss, balanced accuracy at the end of the hold, and success.

        Accuracy is *balanced*: the mean of the fraction of target cells that are
        depolarized and the fraction of other cells that stay polarized, so a small
        target cannot pass by being ignored. Success requires each of the two
        fractions to reach ``success_accuracy`` at both mid-hold and end-hold.
        """
        m = self.mask
        losses, accs, oks = [], [], []
        for t in (self.t_mid, self.t_end):
            V = res.at(t)
            under = np.maximum(self.v_on - V[:, m], 0.0) / 10.0
            over = np.maximum(V[:, ~m] - self.v_off, 0.0) / 10.0
            losses.append((under ** 2).mean(1) + (over ** 2).mean(1))
            acc_on = (V[:, m] > self.v_on).mean(1)
            acc_off = (V[:, ~m] < self.v_off).mean(1) if (~m).any() else np.ones(V.shape[0])
            accs.append(0.5 * (acc_on + acc_off))
            oks.append((acc_on >= self.success_accuracy) & (acc_off >= self.success_accuracy))
        drift = np.abs(res.at(self.t_end) - res.at(self.t_mid)).mean(1) / 10.0
        dose = self._dose(vals)
        loss = 0.5 * (losses[0] + losses[1]) + 0.1 * drift + self.energy_weight * dose
        maintained = oks[0] & oks[1]
        return loss, accs[1], maintained

    def _dose(self, vals):
        amp = np.abs(vals.get("stim_g", 0.0))
        dur = vals.get("stim_dur", 0.0)
        amax = self.space["stim_g"].high if "stim_g" in self.space else max(np.max(amp), 1.0)
        dmax = max(self.max_dur, 1e-9)
        return np.asarray(amp * dur / (amax * dmax), float)

    # ---------------------------------------------------------- evaluation
    def evaluate(
        self,
        U,
        robust_samples: int = 0,
        sigma: float = 0.2,
        noise: float = 0.0,
        rng=None,
        keep_result: bool = False,
    ) -> Evaluation:
        """Evaluate unit-cube points ``U`` (P, d).

        With ``robust_samples=K > 0`` each point is simulated K times with
        every conductance and the stimulus independently scaled by
        ``exp(sigma * z)`` (cell-to-cell variability); the returned loss is the
        mean over samples, accuracy the mean, and ``maintained`` the fraction
        of samples that succeed.
        """
        U = np.atleast_2d(U)
        vals = self.decode(U)
        mp = self.to_model(vals)
        if robust_samples:
            K = robust_samples
            mp = perturb(_repeat(mp, K, self.tissue), sigma, rng)
            vals = {k: np.repeat(v, K) for k, v in vals.items()}
        res = simulate(self.tissue, mp, self.t_end, dt=self.dt, noise=noise, rng=rng,
                       record_every=self.t_hold / 10)
        loss, acc, ok = self.score(res, vals)
        if robust_samples:
            P = U.shape[0]
            loss = loss.reshape(P, K).mean(1)
            acc = acc.reshape(P, K).mean(1)
            ok = ok.reshape(P, K).mean(1)
        return Evaluation(loss, acc, ok, res if keep_result else None)

    def __call__(self, U) -> np.ndarray:
        return self.evaluate(U).loss

    def run(self, values: dict[str, float] | np.ndarray, record_every: float = 1.0) -> SimResult:
        """Simulate one solution (dict of physical values or unit vector) with a fine time grid."""
        U = self.encode(values) if isinstance(values, dict) else np.asarray(values)
        mp = self.to_model(self.decode(U[None, :]))
        return simulate(self.tissue, mp, self.t_end, dt=self.dt, record_every=record_every)


def _repeat(mp: ModelParams, K: int, tissue: Tissue) -> ModelParams:
    b = mp.broadcast(tissue.n_cells, tissue.n_edges)
    rep = lambda a: np.repeat(a, K, axis=0)
    return ModelParams(rep(b.g_pol), rep(b.g_dep), rep(b.g_gj), rep(b.gj_v0), rep(b.stim_g),
                       rep(b.stim_on)[:, 0], rep(b.stim_off)[:, 0], b.constants)


def perturb(mp: ModelParams, sigma: float, rng=None) -> ModelParams:
    """Log-normal multiplicative noise on every cell/edge conductance and the stimulus."""
    rng = np.random.default_rng(rng)
    g = lambda a: np.asarray(a, float) * np.exp(sigma * rng.standard_normal(np.shape(a)))
    return ModelParams(g(mp.g_pol), g(mp.g_dep), g(mp.g_gj), mp.gj_v0, g(mp.stim_g),
                       mp.stim_on, mp.stim_off, mp.constants)
