import numpy as np
import pytest

import bioctrl as bc

ROBUST_SOLUTION = dict(g_pol=0.246, g_dep=0.068, g_gj=0.0972, gj_v0=11.2, stim_g=2.51, stim_dur=0.654)


@pytest.fixture(scope="module")
def tissue():
    t = bc.Tissue.hexagonal(200)
    t.add_circle_region("target", radius=3.2)
    return t


# ---------------------------------------------------------------- tissue
def test_hexagonal_tissue(tissue):
    assert tissue.n_cells == 200
    deg = tissue.degree()
    assert deg.max() == 6 and deg.min() >= 2
    assert np.all(tissue.edges[:, 0] < tissue.edges[:, 1])
    assert 20 < tissue.regions["target"].sum() < 60


def test_edge_types(tissue):
    et = tissue.edge_types("target")
    m = tissue.regions["target"]
    i, j = tissue.edges.T
    assert np.all(m[i[et == 0]] & m[j[et == 0]])
    assert np.all(m[i[et == 2]] != m[j[et == 2]])


def test_bad_mask_rejected(tissue):
    with pytest.raises(ValueError):
        tissue.add_region("bad", np.ones(5, bool))


# ----------------------------------------------------------------- model
def test_single_cell_is_bistable():
    stable, unstable = bc.single_cell_fixed_points(1.0, 0.1)
    assert len(stable) == 2 and len(unstable) == 1
    assert stable[0] < -45 and stable[1] > -10


def test_isolated_cells_stay_at_rest():
    t = bc.Tissue.square(3, 3)
    res = bc.simulate(t, bc.ModelParams(g_gj=0.0), t_end=50)
    assert np.allclose(res.V_final, -50.45, atol=0.1)


def test_transient_stimulus_is_remembered():
    """A brief pulse flips an isolated bistable cell, which then stays depolarized."""
    t = bc.Tissue.square(1, 2)
    amp = np.array([3.0, 0.0])
    res = bc.simulate(t, bc.ModelParams(g_gj=0.0, stim_g=amp, stim_on=1, stim_off=6), t_end=100)
    assert res.V_final[0, 0] > -10 and res.V_final[0, 1] < -45


def test_stronger_gap_junctions_equalize_more():
    t = bc.Tissue.square(1, 2)
    gaps = []
    for g in (0.5, 5.0, 50.0):
        p = bc.ModelParams(g_pol=np.array([1.0, 1.0]), g_dep=np.array([0.1, 1.0]), g_gj=g, gj_v0=1e3)
        V = bc.simulate(t, p, t_end=50).V_final[0]
        gaps.append(abs(V[0] - V[1]))
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 0.5


def test_matches_reference_ode_solver():
    """Exponential-Euler integrator agrees with SciPy's adaptive RK45 on a small tissue."""
    from scipy.integrate import solve_ivp

    from bioctrl.model import channel_currents, gj_gate

    t = bc.Tissue.hexagonal(12)
    rng = np.random.default_rng(3)
    gp, gd = rng.uniform(0.3, 1.5, 12), rng.uniform(0.05, 0.4, 12)
    gg = rng.uniform(0.01, 0.3, t.n_edges)
    amp = np.where(np.arange(12) < 4, 1.5, 0.0)
    c = bc.Constants()
    i, j = t.edges.T

    def rhs(time, V):
        I = -channel_currents(V, gp, gd, c) - (amp if 2 <= time < 12 else 0.0) * (V - c.E_stim)
        w = gg * gj_gate(V[i] - V[j], 20.0, c.gj_slope) * (V[i] - V[j])
        np.subtract.at(I, i, w)
        np.add.at(I, j, w)
        return I

    ref = solve_ivp(rhs, (0, 60), np.full(12, -50.0), rtol=1e-8, atol=1e-8, max_step=0.1).y[:, -1]
    ours = bc.simulate(t, bc.ModelParams(gp, gd, gg, 20.0, amp, 2.0, 12.0), t_end=60, dt=0.01).V_final[0]
    assert np.max(np.abs(ours - ref)) < 0.5


def test_batch_equals_individual(tissue):
    rng = np.random.default_rng(0)
    g = rng.uniform(0.05, 0.5, size=(3, tissue.n_cells))
    batch = bc.simulate(tissue, bc.ModelParams(g_dep=g, g_gj=0.05), t_end=20).V_final
    for k in range(3):
        one = bc.simulate(tissue, bc.ModelParams(g_dep=g[k], g_gj=0.05), t_end=20).V_final[0]
        assert np.allclose(batch[k], one)


def test_stable_for_large_conductances():
    t = bc.Tissue.hexagonal(50)
    res = bc.simulate(t, bc.ModelParams(g_pol=100.0, g_dep=50.0, g_gj=100.0), t_end=10, dt=0.5)
    assert np.all(np.isfinite(res.V)) and res.V.min() >= -56 and res.V.max() <= -4


def test_stimulus_cannot_overshoot_reversal():
    t = bc.Tissue.square(1, 1)
    res = bc.simulate(t, bc.ModelParams(g_gj=0.0, stim_g=1e3, stim_on=0, stim_off=50), t_end=40)
    assert res.V.max() <= 1e-6


# --------------------------------------------------------------- control
def test_param_roundtrip():
    for p in (bc.Param(0.01, 10, log=True), bc.Param(-5, 5)):
        v = p.from_unit(np.linspace(0, 1, 7))
        assert np.allclose(p.to_unit(v), np.linspace(0, 1, 7))


def test_known_solution_succeeds(tissue):
    prob = bc.ControlProblem(tissue, space=dict(bc.HOMOGENEOUS_TISSUE))
    ev = prob.evaluate(prob.encode(ROBUST_SOLUTION)[None])
    assert ev.accuracy[0] == 1.0 and ev.maintained[0]


def test_no_stimulus_means_no_pattern(tissue):
    prob = bc.ControlProblem(tissue, space=dict(bc.HOMOGENEOUS_TISSUE))
    ev = prob.evaluate(prob.encode({**ROBUST_SOLUTION, "stim_g": 0.0})[None])
    assert not ev.maintained[0]


def test_unknown_region_raises(tissue):
    with pytest.raises(KeyError):
        bc.ControlProblem(tissue, region="nope")


# ------------------------------------------------------------ optimizers
def test_cma_es_sphere():
    f = lambda X: np.sum((X - 0.3) ** 2, axis=1)
    r = bc.cma_es(f, dim=5, max_generations=150, seed=0)
    assert r.loss < 1e-6 and np.allclose(r.x, 0.3, atol=1e-3)


def test_differential_evolution_sphere():
    f = lambda X: np.sum((X - 0.7) ** 2, axis=1)
    r = bc.differential_evolution(f, dim=3, max_generations=80, seed=0)
    assert r.loss < 1e-4 and len(r.history) > 0


def test_optimize_solves_problem(tissue):
    prob = bc.ControlProblem(tissue, space=dict(bc.HOMOGENEOUS_TISSUE))
    r = bc.optimize(prob, "cma-es", seed=1, max_generations=15)
    assert prob.evaluate(r.x[None]).accuracy[0] >= 0.95


# ------------------------------------------------------------ robustness
def test_monte_carlo_and_sensitivity(tissue):
    prob = bc.ControlProblem(tissue, space=dict(bc.HOMOGENEOUS_TISSUE))
    x = prob.encode(ROBUST_SOLUTION)
    mc = bc.monte_carlo(prob, x, sigmas=(0.0, 0.2), n_samples=20)
    assert mc.success_rate[0] == 1.0 and mc.success_rate.shape == (2,)
    sens = bc.sensitivity(prob, x)
    assert sens.accuracy.shape == (prob.dim, len(sens.factors))
    tol = sens.tolerance()
    assert tol["g_pol"][0] <= 1.0 <= tol["g_pol"][1]


def test_small_target_cannot_pass_by_being_ignored():
    """With a tiny target, leaving every cell polarized must not count as success."""
    t = bc.Tissue.hexagonal(300)
    t.add_circle_region("target", radius=1.0)
    assert t.regions["target"].sum() < 0.05 * t.n_cells
    prob = bc.ControlProblem(t, space=dict(bc.HOMOGENEOUS_TISSUE))
    ev = prob.evaluate(prob.encode({**ROBUST_SOLUTION, "stim_g": 0.0})[None])
    assert not ev.maintained[0] and ev.accuracy[0] <= 0.55
