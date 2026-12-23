"""Tests for v0.2 modules: full physics, calibration, patterns, geometry, JAX, AI, UQ, interop, omics, validation."""
import numpy as np
import pytest

import bioctrl as bc
from bioctrl.biophys import (CHANNELS, CONNEXINS, ION_PROFILES, Biophysics, ghk_voltage, nernst,
                             simulate_biophys, solve_steady_state, steady_state)

ONE = bc.Tissue.square(1, 1)


# ------------------------------------------------------------------ physics
def test_single_permeant_ion_reaches_nernst():
    bio = Biophysics(Dm={"K": 1e-17}, alpha_NaK=0.0)
    s, info = solve_steady_state(ONE, bio, frozen=("Na", "Cl", "M"))
    p = bio.profile
    # K+ itself shifts by the tiny charge needed to polarize the membrane
    E = nernst(1, float(s.c[0, 1]), p.env["K"])
    assert info["converged"] and abs(float(s.V[0]) - E) < 0.01


def test_short_time_vmem_equals_ghk():
    D = {"Na": 1e-18, "K": 15e-18, "Cl": 2e-18}
    bio = Biophysics(Dm=D, alpha_NaK=0.0)
    r = simulate_biophys(ONE, bio, t_end=1.0, dt=1e-3)
    assert abs(r.V[-1, 0] - ghk_voltage(D, bio.profile.cell, bio.profile.env)) < 0.1


def test_integrator_independent_of_dt():
    bio = Biophysics(Dm={"Na": 1e-18, "K": 15e-18, "Cl": 2e-18})
    v = [simulate_biophys(ONE, bio, t_end=1.0, dt=dt).V[-1, 0] for dt in (1e-3, 1e-2, 1e-1)]
    assert np.ptp(v) < 0.05


def test_newton_matches_long_relaxation():
    bio = Biophysics(profile=ION_PROFILES["hipsc"], Dm={"Na": 4.478e-18, "K": 2.74e-17, "Cl": 1.97e-19, "M": 0.0},
                     alpha_NaK=1e-7, Cm=0.05)
    s1, info = solve_steady_state(ONE, bio)
    s2, _ = steady_state(ONE, bio, dt=0.05, chunk=500, t_max=400000, tol=1e-9)
    assert info["converged"] and abs(float(s1.V[0]) - float(s2.V[0])) < 1e-3


def test_gap_junctions_conserve_ions():
    t = bc.Tissue.square(1, 2)
    bio = Biophysics(Dm={"Na": 0.0, "K": 0.0, "Cl": 0.0, "M": 0.0}, alpha_NaK=0.0, gj_surface=1e-6, connexin="ungated")
    from bioctrl.biophys.engine import compile_model, initial_state
    comp, st = compile_model(t, bio)
    s0 = initial_state(comp, st, bio, V0=np.array([-60.0, -20.0]))
    r = simulate_biophys(t, bio, t_end=5.0, dt=1e-3, state=s0)
    assert np.allclose(np.asarray(r.final.c).sum(0), np.asarray(s0.c).sum(0), rtol=1e-9)
    assert abs(r.V[-1, 0] - r.V[-1, 1]) < abs(-60 + 20)


def test_pump_maintains_gradients_and_is_electrogenic():
    from bioctrl.biophys.engine import _pump, compile_model, initial_state
    bio = Biophysics(profile=ION_PROFILES["hipsc"], Dm={"Na": 4.478e-18, "K": 2.74e-17, "Cl": 1.97e-19, "M": 0.0},
                     alpha_NaK=1e-7, Cm=0.05)
    s_on, info = solve_steady_state(ONE, bio)
    assert info["converged"] and float(s_on.c[0, 0]) < 20 and float(s_on.c[0, 1]) > 50
    comp, st = compile_model(ONE, bio)
    s0 = initial_state(comp, st, bio)
    j_na, j_k = _pump(comp, st, s0.c, s0.V * 1e-3)
    assert float(j_na[0]) > 0 and np.isclose(float(j_na[0]) / float(j_k[0]), 1.5)   # 3 Na out : 2 K in
    # without the pump the cell runs down: Na+ accumulates
    r_off = simulate_biophys(ONE, bio.replace(alpha_NaK=0.0), t_end=3000.0, dt=0.1)
    assert float(r_off.final.c[0, 0]) > float(s_on.c[0, 0]) + 1.0


def test_channel_kinetics_match_betse_formulas():
    V = np.array([-90.0, -60.0, -30.0, 0.0, 20.0])
    Vs = V - 10
    am = 0.182 * (Vs + 35) / (1 - np.exp(-(Vs + 35) / 9))
    bm = 0.124 * (-Vs - 35) / (1 - np.exp(-(-Vs - 35) / 9))
    assert np.allclose(CHANNELS["Nav1.2"].gates_inf(V)[0], am / (am + bm))
    assert np.allclose(CHANNELS["HCN2"].gates_inf(V)[0], 1 / (1 + np.exp((Vs + 99) / 6.2)))
    assert np.allclose(CHANNELS["Kir2.1"].gates_inf(V)[1], 1 / (1 + np.exp((V + 168.28) / -44.13)))


def test_connexin_gating_shape():
    cx = CONNEXINS["Cx43"]
    assert abs(float(cx.gate(0.0)) - 1.0) < 0.01
    assert abs(float(cx.gate(cx.V0)) - (1 + cx.g_min) / 2) < 1e-9
    assert float(cx.gate(150.0)) < cx.g_min + 0.01


def test_gradient_through_full_physics():
    import jax
    import jax.numpy as jnp
    from bioctrl.biophys.engine import _run, compile_model, initial_state
    bio = Biophysics(Dm={"Na": 1e-18, "K": 15e-18, "Cl": 2e-18})
    comp, st = compile_model(ONE, bio)
    s0 = initial_state(comp, st, bio)

    def f(scale):
        c2 = comp.__class__(**{**comp.__dict__, "P_mem": comp.P_mem.at[:, 1].multiply(scale)})
        s, _ = _run(c2, st, s0, 0.01, 50, 0.0, 0.0, 50)
        return s.V[0]

    g = float(jax.grad(f)(1.0))
    fd = (float(f(1.0 + 1e-5)) - float(f(1.0 - 1e-5))) / 2e-5
    assert g < 0 and abs(g - fd) < 1e-4 * max(1, abs(fd))


def test_newton_falls_back_to_continuation():
    bio = Biophysics(Dm={"Na": 2e-18, "K": 1e-18, "Cl": 1e-18, "M": 0.0}, alpha_NaK=1e-7)
    s, info = solve_steady_state(ONE, bio)
    s2, _ = steady_state(ONE, bio, dt=0.05, chunk=500, t_max=300000, tol=1e-9)
    assert info["converged"] and abs(float(s.V[0]) - float(s2.V[0])) < 1e-3


def test_calibration_recovers_parameters():
    from bioctrl.biophys.calibrate import Observation, calibrate, predict
    truth = Biophysics(Dm={"Na": 3e-18, "K": 2e-17, "Cl": 1e-18, "M": 0.0}, alpha_NaK=1e-7, Cm=0.05)
    obs = [Observation("vmem", 0, 1.0), Observation("vmem", 0, 1.0, env={"K": 20.0}),
           Observation("vmem", 0, 1.0, env={"K": 50.0}), Observation("conc:Na", 0, 1.0)]
    for o, p in zip(obs, predict(truth, obs)):
        o.value = p
    start = truth.replace(Dm={"Na": 1e-18, "K": 1e-18, "Cl": 1e-18, "M": 0.0})
    free = {"Dm.Na": (1e-20, 1e-15), "Dm.K": (1e-20, 1e-15)}
    fit = calibrate(start, obs, free=free)
    assert abs(np.log10(fit.params["Dm.K"] / 2e-17)) < 0.02 and abs(np.log10(fit.params["Dm.Na"] / 3e-18)) < 0.02
    # Vmem alone mainly fixes the Na/K permeability ratio: the absolute scale is poorly
    # identified, and the reported uncertainty must say so.
    fit_v = calibrate(start, obs[:3], free=free)
    ratio = fit_v.params["Dm.Na"] / fit_v.params["Dm.K"]
    assert abs(np.log10(ratio / 0.15)) < 0.05
    assert max(fit_v.sd_log10.values()) > 3 * max(fit.sd_log10.values())


def test_hipsc_preset_rests_in_physiological_range():
    from bioctrl.biophys.presets import hipsc_wtc11
    t = bc.Tissue.hexagonal(40)
    s, info = solve_steady_state(t, hipsc_wtc11(t))
    assert info["converged"] and -60 < float(np.mean(s.V)) < -15


# ------------------------------------------------------------- patterns/geometry
def test_patterns():
    from bioctrl.patterns import TargetPattern
    t = bc.Tissue.hexagonal(300)
    s = TargetPattern.stripes(t, period=6)
    g = TargetPattern.gradient(t)
    a = TargetPattern.letter(t, "A")
    assert 0.3 < s.binarize().mean() < 0.7 and np.isclose(g.target.min(), -55) and 0.05 < a.binarize().mean() < 0.6
    assert s.accuracy(s.target)[0] == 1.0 and s.error(s.target)[0] == 0.0


def test_tissue_from_flat_image():
    from bioctrl.geometry import cells_from_flat_image
    img = np.zeros((60, 90), np.uint8)
    vals = [40, 120, 200]
    for k, v in enumerate(vals):
        img[:, 30 * k:30 * (k + 1)] = v
    t, values, lab = cells_from_flat_image(img, min_area=10)
    assert t.n_cells == 3 and t.n_edges == 2 and np.allclose(np.sort(values) * 255, vals, atol=1)


def test_3d_and_division():
    from bioctrl.geometry import divide, lattice3d, spheroid
    assert lattice3d(4, 4, 4, "cubic").degree().max() == 6
    assert lattice3d(5, 5, 5, "hcp").degree().max() == 12
    sp = spheroid(200)
    assert sp.n_cells == 200 and sp.positions.shape[1] == 3
    t = bc.Tissue.hexagonal(60)
    t.add_circle_region("c", radius=2)
    t2, parent = divide(t, [0, 10], rng=0)
    assert t2.n_cells == 62 and list(parent[-2:]) == [0, 10] and t2.regions["c"].shape == (62,)


def test_biophys_runs_in_3d():
    from bioctrl.geometry import lattice3d
    t = lattice3d(3, 3, 3, "cubic")
    s, info = solve_steady_state(t, Biophysics())
    assert info["converged"]


# ------------------------------------------------------------------ JAX / AI
def test_jax_model_equals_numpy_model():
    from bioctrl.jaxmodel import JaxTissueModel
    t = bc.Tissue.hexagonal(80)
    stim = np.where(np.arange(80) < 15, 2.5, 0.0)
    Vn = bc.simulate(t, bc.ModelParams(0.25, 0.07, 0.1, 11.0, stim, 0, 5), t_end=60).V_final[0]
    Vj = np.asarray(JaxTissueModel(t).run(60, g_pol=0.25, g_dep=0.07, g_gj=0.1, gj_v0=11.0, stim_g=stim,
                                          stim_window=(0, 5)))
    assert np.abs(Vn - Vj).max() < 1e-9


def test_gradient_control_writes_stripes():
    from bioctrl.jaxmodel import gradient_control
    from bioctrl.patterns import TargetPattern
    t = bc.Tissue.hexagonal(150)
    r = gradient_control(t, TargetPattern.stripes(t, period=6), steps=60, t_hold=80)
    assert r.accuracy >= 0.95


def test_bayes_opt_and_surrogate():
    from bioctrl.ai import bayes_opt, surrogate_optimize
    f = lambda X: np.sum((X - 0.3) ** 2, axis=1)
    assert bayes_opt(f, 2, n_init=6, n_iter=15, seed=0).loss < 5e-3
    assert surrogate_optimize(f, 2, n_init=20, rounds=2, per_round=4, seed=0).loss < 5e-3


def test_feedback_policy_trains():
    from bioctrl.ai import evaluate_policy, train_feedback_policy
    from bioctrl.patterns import TargetPattern
    t = bc.Tissue.hexagonal(60)
    t.add_circle_region("c", radius=2)
    pat = TargetPattern.from_mask(t.regions["c"])
    pol, hist = train_feedback_policy(t, pat, steps=20, n_tissues=2, t_hold=60)
    assert hist[-1] <= hist[0] and evaluate_policy(t, pat, pol, n=5, t_hold=60).mean() > 0.8


# ------------------------------------------------------------------ UQ
def test_bifurcation_and_basin():
    from bioctrl.uq import basin_map, bifurcation_single_cell
    b = bifurcation_single_cell("g_dep", np.linspace(0.005, 0.6, 200), g_pol=1.0)
    assert len(b.folds) >= 1 and any(len(s) == 2 for s in b.stable)
    t = bc.Tissue.hexagonal(80)
    t.add_circle_region("target", radius=2)
    p = bc.ControlProblem(t, space=dict(bc.HOMOGENEOUS_TISSUE), t_hold=60)
    x = p.encode(dict(g_pol=0.246, g_dep=0.068, g_gj=0.0972, gj_v0=11.2, stim_g=2.51, stim_dur=0.654))
    bm = basin_map(p, x, amplitudes=np.linspace(0, 5, 6), durations=np.linspace(0, 5, 6))
    assert not bm.success[0].any() and bm.success.any()


def test_sobol_runs():
    from bioctrl.uq import sobol_indices
    t = bc.Tissue.hexagonal(60)
    t.add_circle_region("target", radius=2)
    p = bc.ControlProblem(t, space=dict(bc.HOMOGENEOUS_TISSUE), t_hold=40)
    r = sobol_indices(p, n_base=16)
    assert r.ST.shape == (p.dim,)


# ------------------------------------------------------------------ interop
def test_sbml_export_valid_and_roundtrip():
    pytest.importorskip("libsbml")
    from bioctrl.interop import to_sbml
    t = bc.Tissue.hexagonal(8)
    p = bc.ModelParams(0.25, 0.07, 0.1, 11.0, np.where(np.arange(8) < 3, 2.5, 0.0), 1.0, 6.0)
    sb = to_sbml(t, p)
    assert "rateRule" in sb
    rr_mod = pytest.importorskip("roadrunner")
    rr = rr_mod.RoadRunner(sb)
    rr.integrator.setValue("maximum_time_step", 0.05)
    out = rr.simulate(0, 60, 601)
    V = np.array([out[f"V{i}"] for i in range(8)])[:, -1]
    assert np.abs(V - bc.simulate(t, p, 60, dt=0.01).V_final[0]).max() < 0.01


def test_betse_yaml_roundtrip(tmp_path):
    yaml = pytest.importorskip("yaml")
    from bioctrl.interop import read_betse_config, write_betse_config
    cfg = {"general options": {"ion profile": "mammal"},
           "world options": {"cell radius": 5e-6, "cell height": 10e-6, "cell spacing": 26e-9},
           "tissue profile definition": {"profiles enabled": True, "tissue": {
               "default": {"name": "base", "diffusion constants": {"Dm_Na": 2e-18, "Dm_K": 1e-17, "Dm_Cl": 1e-18, "Dm_M": 1e-18}},
               "profiles": [{"name": "spot", "insular": False, "diffusion constants": {"Dm_K": 5e-18},
                             "cell targets": {"type": "indices", "indices": [0, 1, 2]}}]}},
           "variable settings": {"temperature": 310, "gap junctions": {
               "gap junction surface area": 5e-8, "voltage sensitive gj": True, "gj voltage threshold": 20,
               "gj voltage window": 10, "gj minimum": 0.1}},
           "internal parameters": {"alpha_NaK": 1e-7, "membrane capacitance": 0.05},
           "general network": {"implement network": True, "channels": [
               {"channel class": "K", "channel type": "Kir2p1", "max conductivity": 1e-16, "apply to": ["spot"]}]}}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    t = bc.Tissue.hexagonal(20)
    imp = read_betse_config(path, t)
    assert imp.bio.Dm["K"][0] == 5e-18 and imp.bio.Dm["K"][5] == 1e-17
    assert imp.bio.channels["Kir2.1"][1] == 1e-16 and imp.bio.channels["Kir2.1"][7] == 0
    out = tmp_path / "out.yaml"
    write_betse_config(imp.bio, path, out)
    assert read_betse_config(out, t).bio.Cm == 0.05


# ------------------------------------------------------------------ omics
def _fake_adata():
    ad = pytest.importorskip("anndata")
    from scipy import sparse
    rng = np.random.default_rng(0)
    genes = ["GJA1", "GJC1", "KCNK1", "KCNC1", "ATP1A1", "ACTB"]
    n = 400
    lam = np.array([5.0, 1.0, 2.0, 0.01, 3.0, 50.0])
    X = rng.poisson(lam * np.exp(0.5 * rng.standard_normal((n, 1)) * [0, 0, 1, 0, 0, 0]), size=(n, 6))
    a = ad.AnnData(sparse.csr_matrix(X.astype(float)))
    a.var_names = genes
    a.obs["type"] = np.where(np.arange(n) < 200, "A", "B")
    return a


def test_omics_audit_composition_sigma():
    from bioctrl.biophys.presets import hipsc_wtc11
    from bioctrl.omics import audit_model, biological_log_sd, channel_expression, connexin_composition
    a = _fake_adata()
    df = channel_expression(a)
    assert set(df.gene) >= {"GJA1", "KCNK1"}
    aud = audit_model(hipsc_wtc11(bc.Tissue.hexagonal(10)), a)
    assert (aud.set_index("component").loc["Kv3.1", "verdict"]).startswith("NOT")
    comp = connexin_composition(a)
    assert comp["Cx43"] > comp["Cx45"] and abs(sum(comp.values()) - 1) < 1e-9
    assert 0.3 < biological_log_sd(a, "K_leak") < 0.7     # true sigma 0.5
    assert np.isnan(biological_log_sd(a, "Kv"))            # too low to judge


# ------------------------------------------------------------------ validation stats
def test_spatial_statistics():
    from bioctrl.validation import gearys_c, morans_i, permutation_null
    t = bc.Tissue.hexagonal(400)
    smooth = t.positions[:, 0]
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(400)
    assert morans_i(smooth, t) > 0.8 and abs(morans_i(noise, t)) < 0.1
    assert gearys_c(smooth, t) < 0.2
    assert morans_i(2.5 * smooth + 7, t) == pytest.approx(morans_i(smooth, t))   # affine invariance
    assert abs(permutation_null(smooth, t, 50).mean()) < 0.05
