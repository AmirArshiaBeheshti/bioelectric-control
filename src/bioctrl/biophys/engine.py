"""Differentiable electrodiffusion simulator for gap-junction-coupled tissues (JAX).

Physics (SI units internally; Vmem reported in mV):

* Membrane ion fluxes: Goldman-Hodgkin-Katz flux for Na+, K+, Cl- and the
  charge-balance anion M-, with permeability ``P = D_m / t_m`` (BETSE
  convention, membrane thickness ``t_m = 7.5 nm``) plus gated channels.
* Na+/K+-ATPase: BETSE's thermodynamic pump (3 Na+ out, 2 K+ in, reversible
  through the ATP free energy), so it stops at thermodynamic equilibrium.
* Gap junctions: GHK electrodiffusion of every ion between neighbouring
  cells through an area ``gj_surface * A_cell`` and length ``2 t_m + spacing``,
  times connexin-specific transjunctional voltage gating.
* Concentrations change by the net fluxes (extracellular bath held fixed).
* Vmem: ``C_m dV/dt = -(I_membrane + I_pump + I_gj / A) + I_stim``.

Integration uses exponential Euler for Vmem (linearised around the current
state with the exact local slope conductance from automatic differentiation),
the semi-implicit gate update used by BETSE, and forward Euler for
concentrations. Everything is ``jit``-compiled and differentiable with
``jax.grad`` with respect to any parameter.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ..tissue import Tissue
from .library import CHANNELS, CONNEXINS, D_FREE, F, IONS, ION_PROFILES, R, VALENCE, IonProfile

jax.config.update("jax_enable_x64", True)

T_MEMBRANE = 7.5e-9  # BETSE membrane thickness [m]
N_ION = len(IONS)
Z = np.array([VALENCE[i] for i in IONS], float)


@dataclass(frozen=True)
class Geometry:
    """Cells as prisms: lateral + apical + basal membrane area, cylinder volume."""

    radius: float = 5.0e-6   # m
    height: float = 10.0e-6  # m
    spacing: float = 26e-9   # cell-cell spacing [m] (BETSE default)

    @property
    def area(self):
        return 2 * np.pi * self.radius * self.height + 2 * np.pi * self.radius ** 2

    @property
    def volume(self):
        return np.pi * self.radius ** 2 * self.height

    @property
    def gj_length(self):
        return 2 * T_MEMBRANE + self.spacing


@dataclass
class Biophysics:
    """Everything that defines a tissue's bioelectric physiology.

    Per-cell arrays have shape (N,), per-edge arrays (E,). Scalars broadcast.

    Attributes
    ----------
    Dm : dict ion -> membrane diffusion constant [m^2/s] (BETSE's ``Dm_Na`` etc.)
    channels : dict channel name -> maximal membrane diffusion constant [m^2/s] when open
    connexin : connexin name (str) or per-edge list of names
    gj_surface : gap-junction area as fraction of cell membrane area (BETSE meaning)
    gj_block : per-edge multiplier 0..1 (pharmacological block, knock-down)
    alpha_NaK : Na/K-ATPase rate [BETSE units]; 0 disables the pump
    """

    profile: IonProfile = field(default_factory=lambda: ION_PROFILES["mammal"])
    Dm: dict = field(default_factory=lambda: {"Na": 1e-18, "K": 15e-18, "Cl": 2e-18, "M": 1e-18})
    channels: dict = field(default_factory=dict)
    connexin: str | list = "BETSE"
    gj_surface: float | np.ndarray = 5e-8
    gj_block: float | np.ndarray = 1.0
    alpha_NaK: float | np.ndarray = 1.0e-7
    Cm: float = 0.022          # F/m^2 (BETSE default)
    T: float = 310.0           # K
    geometry: Geometry = field(default_factory=Geometry)
    atp: tuple = (1.5, 0.1, 0.1)   # ATP, ADP, Pi [mM] (BETSE defaults)

    def replace(self, **kw) -> "Biophysics":
        return replace(self, **kw)


# --------------------------------------------------------------------- core
def _ghk(P, z, c_in, c_out, V, T):
    u = z * F * V / (R * T)
    small = jnp.abs(u) < 1e-7
    us = jnp.where(small, 1e-7, u)
    eu = jnp.exp(-us)
    full = P * us * (c_in - c_out * eu) / (1.0 - eu)
    lim = P * (c_in - c_out) + P * u * (c_in + c_out) / 2.0
    return jnp.where(small, lim, full)


def nernst(z, c_in, c_out, T=310.0):
    """Nernst potential in mV."""
    return 1e3 * R * T / (z * F) * np.log(c_out / c_in)


def ghk_voltage(P: dict, c_in: dict, c_out: dict, T=310.0):
    """GHK resting potential [mV] for monovalent ions (P in any common unit)."""
    num = sum(P[i] * (c_out[i] if VALENCE[i] > 0 else c_in[i]) for i in P)
    den = sum(P[i] * (c_in[i] if VALENCE[i] > 0 else c_out[i]) for i in P)
    return 1e3 * R * T / F * np.log(num / den)


@dataclass
class Compiled:
    """Arrays prepared from (Tissue, Biophysics); a JAX pytree."""

    P_mem: jnp.ndarray       # (N, n_ion) membrane permeability [m/s]
    P_ch: jnp.ndarray        # (N, n_ch) channel max permeability [m/s]
    sel: jnp.ndarray         # (n_ch, n_ion) relative selectivity
    P_gj: jnp.ndarray        # (E,) gap-junction area x D/L factor per unit D [m^3/s per (m^2/s)]
    gj_V0: jnp.ndarray       # (E,)
    gj_gmin: jnp.ndarray     # (E,)
    gj_A: jnp.ndarray        # (E,) per mV
    alpha: jnp.ndarray       # (N,)
    c_env: jnp.ndarray       # (n_ion,)
    stim_I: jnp.ndarray      # (N,) injected current density [A/m^2] during stimulation
    stim_P: jnp.ndarray      # (N,) extra open ChR2-like permeability [m/s] during stimulation

    def tree_flatten(self):
        return tuple(self.__dict__.values()), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


jax.tree_util.register_pytree_node(Compiled, Compiled.tree_flatten, Compiled.tree_unflatten)


@dataclass(frozen=True)
class Static:
    """Hashable, non-differentiable settings (shapes, constants, channel set)."""

    n_cells: int
    edges_i: tuple
    edges_j: tuple
    channel_names: tuple
    area: float
    volume: float
    Cm: float
    T: float
    D_free: tuple
    atp: tuple


def compile_model(tissue: Tissue, bio: Biophysics, stim_current=0.0, stim_permeability=0.0):
    """Turn a :class:`Tissue` and :class:`Biophysics` into arrays for the solver."""
    N, E = tissue.n_cells, tissue.n_edges
    g = bio.geometry

    def per_cell(x):
        return jnp.broadcast_to(jnp.asarray(x, float), (N,))

    def per_edge(x):
        return jnp.broadcast_to(jnp.asarray(x, float), (E,))

    P_mem = jnp.stack([per_cell(bio.Dm.get(i, 0.0)) / T_MEMBRANE for i in IONS], axis=1)
    names = tuple(bio.channels)
    if names:
        P_ch = jnp.stack([per_cell(bio.channels[n]) / T_MEMBRANE for n in names], axis=1)
        sel = jnp.array([[CHANNELS[n].selectivity.get(i, 0.0) for i in IONS] for n in names])
    else:
        P_ch, sel = jnp.zeros((N, 0)), jnp.zeros((0, N_ION))
    cx = bio.connexin if isinstance(bio.connexin, (list, tuple, np.ndarray)) else [bio.connexin] * E
    if len(cx) != E:
        raise ValueError("connexin list must have one entry per edge")
    cxs = [CONNEXINS[c] for c in cx]
    A = per_edge(bio.gj_surface) * g.area * per_edge(bio.gj_block) / g.gj_length
    comp = Compiled(
        P_mem=P_mem, P_ch=P_ch, sel=sel, P_gj=A,
        gj_V0=jnp.array([c.V0 for c in cxs]) if E else jnp.zeros(0),
        gj_gmin=jnp.array([c.g_min for c in cxs]) if E else jnp.zeros(0),
        gj_A=jnp.array([c.z * F / (R * bio.T) * 1e-3 for c in cxs]) if E else jnp.zeros(0),
        alpha=per_cell(bio.alpha_NaK),
        c_env=jnp.array([bio.profile.env[i] for i in IONS]),
        stim_I=per_cell(stim_current), stim_P=per_cell(stim_permeability),
    )
    st = Static(N, tuple(map(int, tissue.edges[:, 0])), tuple(map(int, tissue.edges[:, 1])), names,
                float(g.area), float(g.volume), float(bio.Cm), float(bio.T),
                tuple(D_FREE[i] for i in IONS), tuple(bio.atp))
    return comp, st


@dataclass
class State:
    V: jnp.ndarray   # (N,) mV
    c: jnp.ndarray   # (N, n_ion) mM
    m: jnp.ndarray   # (N, n_ch)
    h: jnp.ndarray   # (N, n_ch)

    def tree_flatten(self):
        return (self.V, self.c, self.m, self.h), None

    @classmethod
    def tree_unflatten(cls, aux, ch):
        return cls(*ch)


jax.tree_util.register_pytree_node(State, State.tree_flatten, State.tree_unflatten)


def initial_state(comp: Compiled, st: Static, bio: Biophysics, V0=-40.0) -> State:
    N = st.n_cells
    c = jnp.broadcast_to(jnp.array([bio.profile.cell[i] for i in IONS]), (N, N_ION))
    V = jnp.full(N, float(V0)) if np.ndim(V0) == 0 else jnp.asarray(V0, float)
    m, h = _gate_inf(st, V)
    return State(V, c, m, h)


def adapt_state(state: State, st: Static) -> State:
    """Make a state from another model usable here: if the channel set differs,
    gates are reset to their steady-state values at the current Vmem."""
    if state.m.shape[1] != len(st.channel_names) or state.V.shape[0] != st.n_cells:
        if state.V.shape[0] != st.n_cells:
            raise ValueError("state has a different number of cells than the tissue")
        m, h = _gate_inf(st, state.V)
        return State(state.V, state.c, m, h)
    return state


def _gate_inf(st: Static, V):
    if not st.channel_names:
        return jnp.zeros((st.n_cells, 0)), jnp.zeros((st.n_cells, 0))
    ms, hs = zip(*[CHANNELS[n].gates_inf(V) for n in st.channel_names])
    return jnp.stack(ms, 1), jnp.stack(hs, 1)


def _open_prob(st: Static, m, h):
    if not st.channel_names:
        return jnp.zeros((st.n_cells, 0))
    return jnp.stack([CHANNELS[n].open_prob(m[:, k], h[:, k]) for k, n in enumerate(st.channel_names)], 1)


def _pump(comp, st, c, V_volts):
    """BETSE Na/K-ATPase: returns outward Na flux, inward K flux [mol/m^2/s] (both >= 0 when forward)."""
    cATP, cADP, cPi = st.atp
    Nai, Ki = c[:, 0], c[:, 1]
    Nao, Ko = comp.c_env[0], comp.c_env[1]
    KmNa, KmK, KmATP = 12.0, 0.2, 0.5
    Q = (cADP * 1e-3) * (cPi * 1e-3) * (Nao * 1e-3) ** 3 * (Ki * 1e-3) ** 2 / (
        (cATP * 1e-3) * (Nai * 1e-3) ** 3 * (Ko * 1e-3) ** 2 + 1e-30)
    Keq = jnp.exp(37000.0 / (R * st.T) + F * V_volts / (R * st.T))
    fwd = ((Nai / KmNa) ** 3 * (Ko / KmK) ** 2 * (cATP / KmATP)) / (
        (1 + (Nai / KmNa) ** 3) * (1 + (Ko / KmK) ** 2) * (1 + cATP / KmATP))
    rate = comp.alpha * fwd * (1.0 - Q / Keq)
    return 3.0 * rate, 2.0 * rate


def membrane_fluxes(comp: Compiled, st: Static, V_mV, c, m, h, stim_on=0.0):
    """Outward fluxes per ion [mol/(m^2 s)] through leak + channels + pump (+ ChR2 actuator)."""
    Vv = V_mV * 1e-3
    P = comp.P_mem
    if st.channel_names:
        P = P + (comp.P_ch * _open_prob(st, m, h)) @ comp.sel
    P = P + stim_on * comp.stim_P[:, None] * jnp.array([1.0 if i in ("Na", "K") else 0.0 for i in IONS])
    J = _ghk(P, Z[None, :], c, comp.c_env[None, :], Vv[:, None], st.T)
    jNa, jK = _pump(comp, st, c, Vv)
    J = J.at[:, 0].add(jNa).at[:, 1].add(-jK)
    return J


def gj_fluxes(comp: Compiled, st: Static, V_mV, c):
    """Per-edge flux from cell i to cell j for each ion [mol/s], shape (E, n_ion)."""
    i, j = jnp.array(st.edges_i, dtype=int), jnp.array(st.edges_j, dtype=int)
    dV = V_mV[i] - V_mV[j]
    gate = comp.gj_gmin + (1 - comp.gj_gmin) / (1 + jnp.exp(comp.gj_A * (jnp.abs(dV) - comp.gj_V0)))
    D = jnp.array(st.D_free)
    P = (comp.P_gj * gate)[:, None] * D[None, :]   # m^3/s
    return _ghk(P, Z[None, :], c[i], c[j], (dV * 1e-3)[:, None], st.T)


def _net_current(comp, st, V, c, m, h, stim_on):
    """Net outward current density per cell [A/m^2] as a function of V (mV)."""
    Jm = membrane_fluxes(comp, st, V, c, m, h, stim_on)
    Im = F * (Jm @ Z)
    if st.edges_i:
        Jg = gj_fluxes(comp, st, V, c)
        Ie = F * (Jg @ Z)   # outward from i into j  [A]
        i, j = jnp.array(st.edges_i, dtype=int), jnp.array(st.edges_j, dtype=int)
        Ig = jnp.zeros(st.n_cells).at[i].add(Ie).at[j].add(-Ie) / st.area
    else:
        Ig = 0.0
    return Im + Ig - stim_on * comp.stim_I


def _step(comp: Compiled, st: Static, s: State, dt: float, stim_on):
    V, c, m, h = s.V, s.c, s.m, s.h
    # --- Vmem: exponential Euler with exact diagonal slope conductance
    f_mem = lambda v: F * (membrane_fluxes(comp, st, v, c, m, h, stim_on) @ Z)
    I_mem, G_mem = jax.jvp(f_mem, (V,), (jnp.ones_like(V),))
    if st.edges_i:
        i, j = jnp.array(st.edges_i, dtype=int), jnp.array(st.edges_j, dtype=int)
        dV = V[i] - V[j]

        def edge_I(dv):
            gate = comp.gj_gmin + (1 - comp.gj_gmin) / (1 + jnp.exp(comp.gj_A * (jnp.abs(dv) - comp.gj_V0)))
            P = (comp.P_gj * gate)[:, None] * jnp.array(st.D_free)[None, :]
            return F * (_ghk(P, Z[None, :], c[i], c[j], (dv * 1e-3)[:, None], st.T) @ Z)

        Ie, Ge = jax.jvp(edge_I, (dV,), (jnp.ones_like(dV),))
        I_gj = jnp.zeros(st.n_cells).at[i].add(Ie).at[j].add(-Ie) / st.area
        G_gj = jnp.zeros(st.n_cells).at[i].add(Ge).at[j].add(Ge) / st.area
        Jg = gj_fluxes(comp, st, V, c)
        dn_gj = jnp.zeros_like(c).at[i].add(-Jg).at[j].add(Jg)   # mol/s into each cell
    else:
        I_gj, G_gj, dn_gj = 0.0, 0.0, jnp.zeros_like(c)
    I_tot = I_mem + I_gj - stim_on * comp.stim_I          # A/m^2, outward
    G = jnp.maximum((G_mem + G_gj) * 1e3, 1e-9)            # slope conductance [S/m^2] (V was in mV)
    lam = G / st.Cm                                         # membrane rate constant [1/s]
    dVdt = -I_tot / st.Cm * 1e3                             # mV/s
    phi = (1.0 - jnp.exp(-lam * dt)) / lam
    V_new = V + dVdt * phi
    # --- concentrations (forward Euler, fluxes evaluated at old V)
    Jm = membrane_fluxes(comp, st, V, c, m, h, stim_on)
    dc = (-Jm * st.area + dn_gj) / st.volume              # mol/m^3/s
    c_new = jnp.maximum(c + dt * dc, 1e-9)
    # --- gates (BETSE semi-implicit update, tau in ms)
    if st.channel_names:
        mi, hi = _gate_inf(st, V_new)
        taus = [CHANNELS[n].taus(V_new) for n in st.channel_names]
        mt = jnp.stack([t[0] for t in taus], 1)
        ht = jnp.stack([t[1] for t in taus], 1)
        dtm = dt * 1e3
        m = (mt * m + dtm * mi) / (mt + dtm)
        h = (ht * h + dtm * hi) / (ht + dtm)
    return State(V_new, c_new, m, h)


@partial(jax.jit, static_argnames=("st", "n_steps", "record_every"))
def _run(comp, st, s0, dt, n_steps, t_on, t_off, record_every):
    def body(s, k):
        t = (k + 0.5) * dt
        on = jnp.where((t >= t_on) & (t < t_off), 1.0, 0.0)
        s = _step(comp, st, s, dt, on)
        return s, s.V

    s, Vs = jax.lax.scan(body, s0, jnp.arange(n_steps))
    return s, Vs[record_every - 1::record_every]


@dataclass
class BioResult:
    t: np.ndarray
    V: np.ndarray        # (T, N) mV
    final: State


def simulate_biophys(tissue: Tissue, bio: Biophysics, t_end: float, dt: float = 0.01, V0=-40.0,
                     state: State | None = None, stim_current=0.0, stim_permeability=0.0,
                     stim_window=(0.0, 0.0), record_every: int | None = None) -> BioResult:
    """Simulate ``t_end`` seconds. Stimulation (current density [A/m^2] and/or ChR2-like
    permeability [m/s] per cell) is applied during ``stim_window`` (seconds)."""
    comp, st = compile_model(tissue, bio, stim_current, stim_permeability)
    s0 = adapt_state(state, st) if state is not None else initial_state(comp, st, bio, V0)
    n = int(round(t_end / dt))
    rec = record_every or max(1, n // 200)
    s, Vs = _run(comp, st, s0, dt, n, stim_window[0], stim_window[1], rec)
    t = dt * rec * np.arange(1, Vs.shape[0] + 1)
    return BioResult(t, np.asarray(Vs), s)


def steady_state(tissue: Tissue, bio: Biophysics, V0=-40.0, dt: float = 0.05, t_max: float = 20000.0,
                 tol: float = 1e-6, chunk: float = 200.0, state: State | None = None):
    """Relax to steady state (rest) by integrating until Vmem and concentrations stop changing.

    Returns ``(state, info)`` where info has the residual rate [mV/s] and the time used.
    """
    comp, st = compile_model(tissue, bio)
    s = adapt_state(state, st) if state is not None else initial_state(comp, st, bio, V0)
    n = int(round(chunk / dt))
    t = 0.0
    while t < t_max:
        s_prev = s
        s, _ = _run(comp, st, s, dt, n, 0.0, 0.0, n)
        t += chunk
        rate = float(jnp.max(jnp.abs(s.V - s_prev.V))) / chunk
        crate = float(jnp.max(jnp.abs(s.c - s_prev.c) / (jnp.abs(s.c) + 1e-3))) / chunk
        if rate < tol and crate < tol:
            break
    return s, {"dVdt_max": rate, "dlnc_dt_max": crate, "t": t}


def resting_potentials(tissue, bio, **kw) -> np.ndarray:
    s, _ = steady_state(tissue, bio, **kw)
    return np.asarray(s.V)


# ------------------------------------------------------------ Newton steady state
def _residual_fn(st: Static, free_idx: tuple):
    """Residuals of the steady state in scaled units.

    Unknowns y = (V [mV], log c of the *free* ions [log mM]); frozen ions keep
    their concentrations ``c_fixed``.
    """
    N = st.n_cells
    nf = len(free_idx)
    fi = jnp.array(free_idx, dtype=int)

    def res(y, comp, K0, c_fixed):
        V = y[:N]
        c = c_fixed.at[:, fi].set(jnp.exp(y[N:].reshape(N, nf)))
        m, h = _gate_inf(st, V)
        Jm = membrane_fluxes(comp, st, V, c, m, h, 0.0)          # mol/m^2/s outward
        dn = -Jm * st.area                                        # mol/s into cell
        if st.edges_i:
            i, j = jnp.array(st.edges_i, dtype=int), jnp.array(st.edges_j, dtype=int)
            Jg = gj_fluxes(comp, st, V, c)
            dn = dn.at[i].add(-Jg).at[j].add(Jg)
        r_ion = dn[:, fi] / st.volume                             # mM/s
        q = st.Cm * st.area * V * 1e-3 - F * st.volume * (c @ Z)  # conserved charge combination [C]
        r_q = (q - K0) / (F * st.volume)                          # mM
        return jnp.concatenate([r_ion.ravel() * 1e3, r_q])
    return res


def solve_steady_state(tissue: Tissue, bio: Biophysics, state: State | None = None, V0=-40.0,
                       max_iter: int = 60, tol: float = 1e-10, relax_first: float = 0.0,
                       frozen: tuple = ("M",), fallback_rounds: int = 6, fallback_time: float = 2000.0,
                       independent: bool | None = None):
    """Robust steady state: damped Newton, and if it stalls, pseudo-transient continuation
    (integrate ``fallback_time`` seconds, doubling each round) followed by Newton again.
    See :func:`_newton_steady_state` for the meaning of the arguments.

    ``independent`` solves every cell on its own, which is exact when the tissue has no
    gap junctions and turns the one large Newton system into N small ones. It is what
    makes large parameter sweeps (e.g. drug screens) cheap: put one parameter set per
    cell in a tissue with no edges. Default: on when the tissue has no edges.
    """
    if independent is None:
        independent = tissue.n_edges == 0 and tissue.n_cells > 1
    if independent:
        if tissue.n_edges:
            raise ValueError("independent solving needs a tissue with no gap junctions")
        return _independent_steady_state(tissue, bio, state, V0, max_iter, tol, frozen)
    s, info = _newton_steady_state(tissue, bio, state, V0, max_iter, tol, relax_first, frozen)
    rounds = 0
    s_try = state
    T = fallback_time
    while not info["converged"] and rounds < fallback_rounds:
        comp, st = compile_model(tissue, bio)
        s_try = adapt_state(s_try, st) if s_try is not None else initial_state(comp, st, bio, V0)
        dt = 0.05
        n = int(T / dt)
        s_try, _ = _run(comp, st, s_try, dt, n, 0.0, 0.0, n)
        s, info = _newton_steady_state(tissue, bio, s_try, V0, max_iter, tol, 0.0, frozen)
        rounds += 1
        T *= 2
    info["fallback_rounds"] = rounds
    return s, info


def _newton_steady_state(tissue: Tissue, bio: Biophysics, state: State | None = None, V0=-40.0,
                         max_iter: int = 60, tol: float = 1e-10, relax_first: float = 0.0,
                         frozen: tuple = ("M",)):
    """Newton solve of the resting state (zero net flux of every ion in every cell).

    The conserved quantity ``C_m A V - F vol sum(z c)`` of each cell is held at its
    value in the starting state, exactly as in a time simulation. Starting from
    different states can land on different stable rests (bistability).
    Returns ``(state, info)``; ``info['converged']`` reports success.
    """
    comp, st = compile_model(tissue, bio)
    s = adapt_state(state, st) if state is not None else initial_state(comp, st, bio, V0)
    if relax_first:
        s, _ = _run(comp, st, s, 0.01, int(relax_first / 0.01), 0.0, 0.0, int(relax_first / 0.01))
    N = st.n_cells
    K0 = st.Cm * st.area * s.V * 1e-3 - F * st.volume * (s.c @ Z)
    free_idx = tuple(k for k, ion in enumerate(IONS) if ion not in frozen)
    res = _residual_fn(st, free_idx)
    f = jax.jit(res)
    jac = jax.jit(jax.jacfwd(res))
    c_fixed = s.c
    fi = jnp.array(free_idx, dtype=int)
    y = jnp.concatenate([s.V, jnp.log(s.c[:, fi]).ravel()])
    r = f(y, comp, K0, c_fixed)
    norm = float(jnp.linalg.norm(r))
    it = 0
    for it in range(1, max_iter + 1):
        Jm = jac(y, comp, K0, c_fixed)
        step = jnp.linalg.solve(Jm, -r)
        step = step.at[:N].set(jnp.clip(step[:N], -20.0, 20.0)).at[N:].set(jnp.clip(step[N:], -1.0, 1.0))
        lam = 1.0
        while lam > 1e-4:
            y_new = y + lam * step
            r_new = f(y_new, comp, K0, c_fixed)
            n_new = float(jnp.linalg.norm(r_new))
            if np.isfinite(n_new) and n_new < (1 - 1e-4 * lam) * norm:
                break
            lam *= 0.5
        y, r, norm = y_new, r_new, n_new
        if norm < tol:
            break
    V = y[:N]
    c = c_fixed.at[:, fi].set(jnp.exp(y[N:].reshape(N, len(free_idx))))
    m, h = _gate_inf(st, V)
    return State(V, c, m, h), {"residual": norm, "iterations": it, "converged": bool(norm < max(tol, 1e-6))}


def _independent_steady_state(tissue: Tissue, bio: Biophysics, state, V0, max_iter, tol, frozen):
    """Exact per-cell Newton for a tissue with no gap junctions, vectorised over cells.

    Each cell's unknowns are its Vmem and the log concentrations of the free ions, so the
    system is block diagonal; solving the blocks separately gives the same answer as the
    dense solver at a fraction of the cost.
    """
    import dataclasses

    comp, st = compile_model(tissue, bio)
    s = adapt_state(state, st) if state is not None else initial_state(comp, st, bio, V0)
    N = st.n_cells
    free_idx = tuple(k for k, ion in enumerate(IONS) if ion not in frozen)
    nf = len(free_idx)
    fi = jnp.array(free_idx, dtype=int)
    st1 = dataclasses.replace(st, n_cells=1, edges_i=(), edges_j=())
    res1 = _residual_fn(st1, free_idx)
    # give every per-cell array a leading cell axis over a kept length-1 cell axis, so
    # that each vmapped slice has exactly the shape the one-cell model expects
    percell = Compiled(P_mem=comp.P_mem[:, None, :], P_ch=comp.P_ch[:, None, :], sel=comp.sel,
                       P_gj=comp.P_gj, gj_V0=comp.gj_V0, gj_gmin=comp.gj_gmin, gj_A=comp.gj_A,
                       alpha=comp.alpha[:, None], c_env=comp.c_env,
                       stim_I=comp.stim_I[:, None], stim_P=comp.stim_P[:, None])
    in_axes = Compiled(P_mem=0, P_ch=0, sel=None, P_gj=None, gj_V0=None, gj_gmin=None, gj_A=None,
                       alpha=0, c_env=None, stim_I=0, stim_P=0)

    def one(y, cp, k0, cf):
        return res1(y, cp, k0, cf)

    f = jax.jit(jax.vmap(one, in_axes=(0, in_axes, 0, 0)))
    jac = jax.jit(jax.vmap(jax.jacfwd(one), in_axes=(0, in_axes, 0, 0)))

    K0 = (st.Cm * st.area * s.V * 1e-3 - F * st.volume * (s.c @ Z)).reshape(N, 1)
    c_fixed = s.c.reshape(N, 1, N_ION)
    y = jnp.concatenate([s.V.reshape(N, 1), jnp.log(s.c[:, fi])], axis=1)
    r = f(y, percell, K0, c_fixed)
    norm = jnp.linalg.norm(r, axis=1)
    it = 0
    for it in range(1, max_iter + 1):
        J = jac(y, percell, K0, c_fixed)
        step = jnp.linalg.solve(J, -r[:, :, None])[:, :, 0]
        step = step.at[:, 0].set(jnp.clip(step[:, 0], -20.0, 20.0))
        step = step.at[:, 1:].set(jnp.clip(step[:, 1:], -1.0, 1.0))
        lam = jnp.ones((N, 1))
        y_new, r_new, n_new = y + step, r, norm
        for _ in range(12):            # vectorised backtracking line search
            y_try = y + lam * step
            r_try = f(y_try, percell, K0, c_fixed)
            n_try = jnp.linalg.norm(r_try, axis=1)
            good = jnp.isfinite(n_try) & (n_try < (1 - 1e-4 * lam[:, 0]) * norm)
            y_new = jnp.where(good[:, None], y_try, y_new)
            r_new = jnp.where(good[:, None], r_try, r_new)
            n_new = jnp.where(good, n_try, n_new)
            if bool(jnp.all(good)):
                break
            lam = jnp.where(good[:, None], lam, lam * 0.5)
        y, r, norm = y_new, r_new, n_new
        if float(jnp.max(norm)) < tol:
            break
    V = y[:, 0]
    c = s.c.at[:, fi].set(jnp.exp(y[:, 1:]))
    m, h = _gate_inf(st, V)
    worst = float(jnp.max(norm))
    return State(V, c, m, h), {"residual": worst, "iterations": it,
                               "converged": bool(worst < max(tol, 1e-6)), "fallback_rounds": 0,
                               "per_cell_residual": np.asarray(norm)}
