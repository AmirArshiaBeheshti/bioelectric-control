"""Bioelectric model of non-excitable cells coupled by gap junctions.

Each cell *i* has a membrane potential ``V_i`` (mV) obeying::

    C dV_i/dt = - G_pol(V_i) (V_i - E_pol)          # polarizing (K+-like) channel
                - g_dep_i   (V_i - E_dep)            # depolarizing (Na+/Cl--like) leak
                - sum_j g_ij f(V_i - V_j) (V_i - V_j)  # gap junctions
                - s_i(t) (V_i - E_stim)              # stimulation (conductance)

with a voltage-gated polarizing channel that closes on depolarization,
``G_pol(V) = g_pol / (1 + exp((V - v_th) / v_slope))`` (inward-rectifier-like),
stimulation as a conductance ``s_i(t)`` with reversal ``E_stim`` (0 mV by
default, like channelrhodopsin or an ionophore) so it can depolarize a cell but
never push it past ``E_stim``,
and voltage-gated gap junctions that close when the voltage difference across
them is large, ``f(dV) = (1 + exp(-v0/s)) / (1 + exp((|dV| - v0)/s))``.

This is the minimal bistable model family used by Cervera, Mafe and Levin
(e.g. Riol et al. 2021, Cancers 13:5300; Cervera et al. 2016 Sci Rep 6:20403):
a single cell has a polarized (~-50 mV) and a depolarized (~-5 mV) stable state,
so a transient stimulus can switch a region and the pattern can persist.

Everything is vectorised over a batch of ``P`` parameter sets so that an
optimizer's whole population is simulated at once.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import sparse

from .tissue import Tissue


@dataclass(frozen=True)
class Constants:
    """Fixed biophysical constants (mV, arbitrary time units, C = 1)."""

    E_pol: float = -55.0   # reversal of the polarizing channel
    E_dep: float = -5.0    # reversal of the depolarizing channel
    v_th: float = -27.0    # half-activation of the polarizing channel
    v_slope: float = 3.0   # steepness of the polarizing channel gate
    E_stim: float = 0.0    # reversal of the stimulation conductance
    gj_slope: float = 5.0  # steepness of gap-junction voltage gating
    C: float = 1.0         # membrane capacitance


@dataclass
class ModelParams:
    """Parameters of the model; any field may carry a leading batch axis ``P``.

    Shapes after :meth:`broadcast`: ``g_pol, g_dep, stim_g`` -> (P, N);
    ``g_gj, gj_v0`` -> (P, E); ``stim_on, stim_off`` -> (P, 1).
    """

    g_pol: np.ndarray | float = 1.0
    g_dep: np.ndarray | float = 0.1
    g_gj: np.ndarray | float = 0.05
    gj_v0: np.ndarray | float = 20.0
    stim_g: np.ndarray | float = 0.0
    stim_on: np.ndarray | float = 0.0
    stim_off: np.ndarray | float = 0.0
    constants: Constants = field(default_factory=Constants)

    def batch_size(self) -> int:
        sizes = {1}
        for name in ("g_pol", "g_dep", "g_gj", "gj_v0", "stim_g", "stim_on", "stim_off"):
            a = np.asarray(getattr(self, name))
            if a.ndim == 2 or (a.ndim == 1 and name in ("stim_on", "stim_off")):
                sizes.add(a.shape[0])
        sizes.discard(1)
        if len(sizes) > 1:
            raise ValueError(f"inconsistent batch sizes {sizes}")
        return sizes.pop() if sizes else 1

    def broadcast(self, n_cells: int, n_edges: int) -> "ModelParams":
        P = self.batch_size()

        def per(a, width):
            a = np.asarray(a, float)
            if a.ndim == 0:
                return np.full((P, width), float(a))
            if a.ndim == 1:
                if a.shape[0] != width:
                    raise ValueError(f"expected length {width}, got {a.shape[0]}")
                return np.broadcast_to(a, (P, width)).copy()
            return np.broadcast_to(a, (P, width)).astype(float)

        def scal(a):
            a = np.asarray(a, float).reshape(-1)
            return np.broadcast_to(a, (P,)).reshape(P, 1).copy()

        return replace(
            self,
            g_pol=per(self.g_pol, n_cells),
            g_dep=per(self.g_dep, n_cells),
            g_gj=per(self.g_gj, n_edges),
            gj_v0=per(self.gj_v0, n_edges),
            stim_g=per(self.stim_g, n_cells),
            stim_on=scal(self.stim_on),
            stim_off=scal(self.stim_off),
        )


@dataclass
class SimResult:
    t: np.ndarray        # (T,) recorded times
    V: np.ndarray        # (P, T, N) recorded membrane potentials
    V_final: np.ndarray  # (P, N)

    def at(self, time: float) -> np.ndarray:
        """Recorded V (P, N) at the recorded time closest to ``time``."""
        return self.V[:, int(np.argmin(np.abs(self.t - time))), :]


def _incidence(tissue: Tissue):
    E, N = tissue.n_edges, tissue.n_cells
    rows = np.arange(E)
    Si = sparse.csr_matrix((np.ones(E), (rows, tissue.edges[:, 0])), shape=(E, N))
    Sj = sparse.csr_matrix((np.ones(E), (rows, tissue.edges[:, 1])), shape=(E, N))
    return Si, Sj


def channel_currents(V, g_pol, g_dep, c: Constants):
    """Total ionic current (outward positive) for membrane potentials ``V``."""
    Gp = g_pol / (1.0 + np.exp((V - c.v_th) / c.v_slope))
    return Gp * (V - c.E_pol) + g_dep * (V - c.E_dep)


def gj_gate(dV, v0, s):
    return (1.0 + np.exp(-v0 / s)) / (1.0 + np.exp((np.abs(dV) - v0) / s))


def simulate(
    tissue: Tissue,
    params: ModelParams,
    t_end: float,
    dt: float = 0.1,
    V0: np.ndarray | float | None = None,
    record_every: float | None = None,
    noise: float = 0.0,
    rng: np.random.Generator | int | None = None,
) -> SimResult:
    """Integrate the model for every parameter set in ``params``.

    Uses an exponential-Euler step in which each cell relaxes toward the
    conductance-weighted mean of its reversal potentials and neighbours; this
    is stable for any conductance size at the chosen ``dt``.

    Parameters
    ----------
    V0 : initial potentials, scalar, (N,) or (P, N). Default: all cells at the
        polarized resting state (-50 mV).
    record_every : save interval; default saves ~200 frames.
    noise : std of membrane noise (mV / sqrt(time)).
    """
    p = params.broadcast(tissue.n_cells, tissue.n_edges)
    c = p.constants
    P, N = p.g_pol.shape
    if V0 is None:
        V0 = -50.0
    V = np.broadcast_to(np.asarray(V0, float), (P, N)).copy()
    rng = np.random.default_rng(rng)

    Si, Sj = _incidence(tissue)
    ii, jj = tissue.edges[:, 0], tissue.edges[:, 1]
    n_steps = int(round(t_end / dt))
    if record_every is None:
        record_every = max(dt, t_end / 200)
    stride = max(1, int(round(record_every / dt)))
    ts, Vs = [0.0], [V.copy()]
    sqdt = np.sqrt(dt)

    for k in range(1, n_steps + 1):
        t = (k - 0.5) * dt
        Gp = p.g_pol / (1.0 + np.exp((V - c.v_th) / c.v_slope))
        if tissue.n_edges:
            Vi, Vj = V[:, ii], V[:, jj]
            w = p.g_gj * gj_gate(Vi - Vj, p.gj_v0, c.gj_slope)
            nb = (w * Vj) @ Si + (w * Vi) @ Sj
            wsum = w @ Si + w @ Sj
        else:
            nb = wsum = 0.0
        active = (t >= p.stim_on) & (t < p.stim_off)
        gs = np.where(active, p.stim_g, 0.0)
        num = Gp * c.E_pol + p.g_dep * c.E_dep + gs * c.E_stim + nb
        den = np.maximum(Gp + p.g_dep + gs + wsum, 1e-12)
        Vinf = num / den
        V = Vinf + (V - Vinf) * np.exp(-den * dt / c.C)
        if noise:
            V += noise * sqdt * rng.standard_normal(V.shape)
        if k % stride == 0 or k == n_steps:
            ts.append(k * dt)
            Vs.append(V.copy())

    return SimResult(np.array(ts), np.stack(Vs, axis=1), V)


def single_cell_fixed_points(g_pol: float, g_dep: float, constants: Constants | None = None,
                             v_range=(-80.0, 20.0), n=20001):
    """Return ``(stable, unstable)`` resting potentials of an isolated cell."""
    c = constants or Constants()
    V = np.linspace(*v_range, n)
    I = channel_currents(V, g_pol, g_dep, c)
    idx = np.where(np.diff(np.sign(I)) != 0)[0]
    stable, unstable = [], []
    for i in idx:
        v = V[i] - I[i] * (V[i + 1] - V[i]) / (I[i + 1] - I[i])
        (stable if I[i + 1] > I[i] else unstable).append(float(v))
    return stable, unstable
