"""Tests for the pharmacology layer and the fast per-cell steady-state solver."""
import numpy as np
import pytest

import bioctrl as bc
from bioctrl.biophys import Biophysics, ION_PROFILES, solve_steady_state
from bioctrl.pharm import (BLOCK, OPEN, Drug, TargetAction, TissueContext, apply_multipliers,
                           assign_direction, ion_multipliers, predict_effect, screen)
from bioctrl.pharm.predict import sample_actions


def _free(n):
    return bc.Tissue(np.c_[np.arange(n, dtype=float), np.zeros(n)], np.zeros((0, 2), dtype=int))


HIPSC = Biophysics(profile=ION_PROFILES["hipsc"],
                   Dm={"Na": 4.478e-18, "K": 2.74384e-17, "Cl": 1.973e-19, "M": 0.0},
                   alpha_NaK=1e-7, Cm=0.05)
SHARES = {"KCNQ2": 0.21, "KCNH2": 0.03, "SCNN1A": 0.30, "ATP1A1": 0.28, "GJA1": 0.83}
CTX = TissueContext(HIPSC, SHARES)


# ------------------------------------------------- fast independent solver
def test_independent_solver_matches_dense_solver():
    rng = np.random.default_rng(0)
    n = 60
    bio = HIPSC.replace(Dm={"Na": 4.478e-18 * np.exp(0.6 * rng.standard_normal(n)),
                            "K": 2.74384e-17 * np.exp(0.6 * rng.standard_normal(n)),
                            "Cl": 1.973e-19 * np.exp(0.6 * rng.standard_normal(n)), "M": 0.0},
                        alpha_NaK=1e-7 * np.exp(0.3 * rng.standard_normal(n)))
    t = _free(n)
    fast, i_fast = solve_steady_state(t, bio)
    dense, i_dense = solve_steady_state(t, bio, independent=False)
    assert i_fast["converged"] and i_dense["converged"]
    assert np.max(np.abs(np.asarray(fast.V) - np.asarray(dense.V))) < 1e-6
    assert np.ptp(np.asarray(fast.V)) > 5     # the parameter sets really do differ


def test_independent_solver_refuses_a_coupled_tissue():
    with pytest.raises(ValueError):
        solve_steady_state(bc.Tissue.hexagonal(9), HIPSC, independent=True)


# ------------------------------------------------- pharmacodynamics
def test_hill_occupancy_and_direction():
    block = TargetAction("KCNQ2", 1000.0, BLOCK)
    opener = TargetAction("KCNQ2", 1000.0, OPEN, efficacy=3.0)
    assert float(block.occupancy(1000.0)) == pytest.approx(0.5)
    assert float(block.conductance_factor(1000.0)) == pytest.approx(0.5)
    assert float(opener.conductance_factor(1000.0)) == pytest.approx(2.0)
    assert float(block.conductance_factor(1e-6)) == pytest.approx(1.0, abs=1e-6)   # no drug, no effect
    assert float(block.conductance_factor(1e9)) == pytest.approx(0.0, abs=1e-6)    # saturating block
    assert float(opener.conductance_factor(1e9)) == pytest.approx(3.0, abs=1e-5)


def test_expression_share_gates_the_effect():
    """A target the tissue barely expresses cannot matter, however complete the block."""
    big = ion_multipliers({"KCNQ2": 0.0}, SHARES)["K"]
    small = ion_multipliers({"KCNH2": 0.0}, SHARES)["K"]
    assert big == pytest.approx(0.79) and small == pytest.approx(0.97)
    assert ion_multipliers({"UNEXPRESSED": 0.0}, SHARES)["K"] == 1.0


def test_direction_assignment_sources():
    assert assign_direction("ezogabine", "KCNQ2", "EC50", "")[0] == OPEN
    assert assign_direction("whatever", "KCNQ2", "EC50", "activation of current")[0] == OPEN
    assert assign_direction("whatever", "KCNQ2", "EC50", "inhibition of current")[0] == BLOCK
    assert assign_direction("whatever", "KCNQ2", "IC50", "")[0] == BLOCK
    assert "curated" in assign_direction("digoxin", "ATP1A1", "IC50", "")[1]


def test_multipliers_change_the_model_and_never_go_negative():
    out = apply_multipliers(HIPSC, {"K": 0.5, "pump": 0.0, "gj": 1.0})
    assert float(np.mean(out.Dm["K"])) == pytest.approx(0.5 * 2.74384e-17)
    assert float(np.mean(out.alpha_NaK)) == 0.0
    assert ion_multipliers({"KCNQ2": 0.0, "SCNN1A": 0.0}, {"KCNQ2": 3.0, "SCNN1A": 0.5})["K"] == 0.0


# ------------------------------------------------- predictions
def test_blocking_potassium_depolarizes_and_opening_hyperpolarizes():
    blocker = Drug("blocker", [TargetAction("KCNQ2", 1000.0, BLOCK, log10_sd=0.2)], max_phase=4)
    opener = Drug("opener", [TargetAction("KCNQ2", 1000.0, OPEN, log10_sd=0.2)], max_phase=4)
    b = predict_effect(CTX, blocker, 10000.0, n_samples=40, rng=0).summary()
    o = predict_effect(CTX, opener, 10000.0, n_samples=40, rng=0).summary()
    assert b["delta_mV"] > 1 and b["sign_confidence"] > 0.9
    assert o["delta_mV"] < -1 and o["sign_confidence"] > 0.9


def test_partial_pump_block_depolarizes_and_stays_viable():
    """Half-occupying the only pump isoform is a real but modest depolarization."""
    pump = Drug("pump blocker", [TargetAction("ATP1A1", 10000.0, BLOCK, log10_sd=0.15)], max_phase=4)
    ctx = TissueContext(HIPSC, {"ATP1A1": 1.0})
    s = predict_effect(ctx, pump, 10000.0, n_samples=30, rng=1).summary()
    assert 1 < s["delta_mV"] < 15 and s["viable_fraction"] > 0.9


def test_accessory_pump_subunits_do_not_dilute_the_share():
    """The catalytic alpha subunit carries the pump; beta subunits are not parallel units."""
    from bioctrl.omics import ACCESSORY_SUBUNITS
    assert {"ATP1B1", "ATP1B3"} <= ACCESSORY_SUBUNITS and "ATP1A1" not in ACCESSORY_SUBUNITS


def test_complete_pump_block_is_flagged_as_run_down_not_control():
    """Abolishing the pump moves Vmem a long way, but only by emptying the gradients."""
    full = Drug("total pump block", [TargetAction("ATP1A1", 1.0, BLOCK, log10_sd=0.15)], max_phase=4)
    ctx = TissueContext(HIPSC, {"ATP1A1": 1.0})
    e = predict_effect(ctx, full, 1e6, n_samples=20, rng=1, exposure_s=3600.0)
    assert e.summary()["delta_mV"] > 20 and e.summary()["viable_fraction"] < 0.2


def test_effect_vanishes_far_below_the_potency():
    """Sign confidence says which way, never how much: a negligible effect can be certain."""
    d = Drug("weak", [TargetAction("KCNQ2", 1e7, BLOCK, log10_sd=0.2)], max_phase=4)
    s = predict_effect(CTX, d, 1.0, n_samples=30, rng=2).summary()
    assert abs(s["delta_mV"]) < 0.05


def test_channel_effects_are_complete_within_the_exposure():
    d = Drug("opener", [TargetAction("KCNQ2", 1000.0, OPEN, log10_sd=0.15)], max_phase=4)
    short = predict_effect(CTX, d, 10000.0, n_samples=20, rng=4, exposure_s=600.0).summary()["delta_mV"]
    long_ = predict_effect(CTX, d, 10000.0, n_samples=20, rng=4, exposure_s=3600.0).summary()["delta_mV"]
    assert short < -1 and abs(short - long_) < 0.5 * abs(short)


def test_matched_pairs_remove_tissue_variance():
    """The control of each pair sees the same sampled tissue, so a null drug gives ~0."""
    null = Drug("null", [TargetAction("KCNH2", 1e9, BLOCK)], max_phase=4)
    e = predict_effect(CTX, null, 1000.0, n_samples=40, rng=3)
    assert np.allclose(e.delta, 0, atol=1e-5)
    assert np.ptp(e.control) > 1.0            # tissues really were varied


def test_sampling_spreads_potency_and_efficacy():
    rng = np.random.default_rng(0)
    d = Drug("d", [TargetAction("KCNQ2", 1000.0, OPEN, log10_sd=0.5, efficacy=3.0)])
    pots = [sample_actions(d, rng).actions[0].potency_nM for _ in range(300)]
    effs = [sample_actions(d, rng).actions[0].efficacy for _ in range(300)]
    assert 0.3 < np.std(np.log10(pots)) < 0.8 and np.median(pots) == pytest.approx(1000, rel=0.2)
    assert min(effs) >= 1.0 and np.median(effs) == pytest.approx(3.0, rel=0.2)


# ------------------------------------------------- screening
def test_screen_ranks_by_effect_and_reports_uncertainty():
    drugs = [Drug("strong", [TargetAction("SCNN1A", 500.0, BLOCK, log10_sd=0.2)], max_phase=4),
             Drug("weak", [TargetAction("KCNH2", 500.0, BLOCK, log10_sd=0.2)], max_phase=4),
             Drug("none", [TargetAction("KCNH2", 1e9, BLOCK, log10_sd=0.2)], max_phase=4)]
    tab = screen(CTX, drugs, concentrations=(10000.0,), n_samples=30, rng=0)
    assert list(tab.drug)[0] == "strong"
    assert set(tab.columns) >= {"delta_mV", "lo_mV", "hi_mV", "sign_confidence", "p_hyperpolarizing",
                                "viable_fraction", "exposure_s"}
    assert tab.set_index("drug").loc["none", "abs_delta_mV"] < 0.01
    assert (tab.lo_mV <= tab.delta_mV).all() and (tab.delta_mV <= tab.hi_mV).all()


def test_screen_handles_combinations_of_drugs():
    a = Drug("A", [TargetAction("KCNQ2", 1000.0, BLOCK, log10_sd=0.2)], max_phase=4)
    b = Drug("B", [TargetAction("SCNN1A", 1000.0, BLOCK, log10_sd=0.2)], max_phase=4)
    tab = screen(CTX, [a, b, (a, b)], concentrations=(10000.0,), n_samples=25, rng=0).set_index("drug")
    assert "A + B" in tab.index
    # the two act on opposite ions, so together they land between the single effects
    assert tab.loc["B", "delta_mV"] < tab.loc["A + B", "delta_mV"] < tab.loc["A", "delta_mV"]


def test_annotate_grades_the_evidence():
    from bioctrl.pharm import annotate
    drugs = [Drug("well measured", [TargetAction("KCNQ2", 500.0, BLOCK, n_measurements=12)], max_phase=4),
             Drug("one record", [TargetAction("KCNQ2", 500.0, BLOCK, n_measurements=1)], max_phase=4)]
    tab = annotate(screen(CTX, drugs, concentrations=(10000.0,), n_samples=12, rng=0), drugs)
    tiers = dict(zip(tab.drug, tab.evidence_tier))
    assert tiers["well measured"] == "strong" and tiers["one record"] == "weak"


def test_pair_excess_is_signed_by_direction():
    """Beyond-additive is positive when a pair outdoes its parts, whichever way it moves."""
    from bioctrl.pharm import screen_pairs
    a = Drug("A", [TargetAction("KCNQ2", 1000.0, OPEN, log10_sd=0.15)], max_phase=4)
    b = Drug("B", [TargetAction("SCNN1A", 1000.0, BLOCK, log10_sd=0.15)], max_phase=4)
    singles = screen(CTX, [a, b], concentrations=(10000.0,), n_samples=30, rng=0)
    pairs = screen_pairs(CTX, [a, b], 10000.0, singles, n_samples=30, rng=0)
    r = pairs.iloc[0]
    assert r.delta_mV < 0 and np.isfinite(r.expected_mV)
    assert np.isclose(r.beyond_additive_mV, -(r.delta_mV - r.expected_mV))   # both drugs hyperpolarize


# ------------------------------------------------- direction of action, read from wording
@pytest.mark.parametrize("desc,want", [
    # The readout falls while the channel opens. Reading only for "reduction" calls this
    # BK-channel opener a blocker and flips the sign of its predicted Vmem change.
    ("Activation of BK channel-mediated vasorelaxation activity assessed as "
     "reduction in KCl-induced contractile tone", OPEN),
    # "inactivation" contains "activat". Nearly every sodium-channel patch-clamp
    # protocol says it, and none of them describes an opener.
    ("In Vitro PX Assay: HEK293 cells stably transfected with human Nav1.7 were "
     "recorded in whole cell voltage clamp, steady-state inactivation protocol", BLOCK),
    ("Binding affinity to inactivated human sodium channel Nav1.7 in HEK293 cells", BLOCK),
    # "antagonist" contains "agonist".
    ("Antagonist activity against T-type calcium channel subunit alpha-1H assessed "
     "as inactivation of channel current by patch clamp", BLOCK),
    ("Inhibition of human ERG activation expressed in CHO cells by rubidium efflux", BLOCK),
    ("Activation of human KCNQ2 channel expressed in CHO cells", OPEN),
])
def test_direction_is_read_from_what_happens_to_the_channel(desc, want):
    assert assign_direction("", "X", "IC50", desc)[0] == want


def test_curated_direction_overrides_the_wording():
    d, why = assign_direction("Ezogabine", "KCNQ2", "IC50", "Inhibition of something")
    assert d == OPEN and why.startswith("curated")


# ------------------------------------------------- the hypothesis the package is built on
def test_effect_grows_with_the_targets_conductance_share():
    """A blocker's effect on Vmem should scale with how much of the ion's conductance
    its target carries. This is the claim in docs/HYPOTHESIS.md; if it fails, either
    the claim or the model is wrong."""
    blocker = Drug("blocker", [TargetAction("KCNH2", 100.0, BLOCK, n_measurements=5)])
    deltas = []
    for share in (0.03, 0.10, 0.30):
        sh = dict(SHARES, KCNH2=share, KCNQ2=0.24 - share)
        t = screen(TissueContext(HIPSC, sh), [blocker], concentrations=(10000.0,),
                   n_samples=12, rng=0)
        deltas.append(float(t.delta_mV.iloc[0]))
    assert deltas[0] < deltas[1] < deltas[2], deltas
    assert deltas[2] > 3 * deltas[0]


def test_a_drug_is_untouched_by_a_share_it_does_not_act_on():
    """Control for the test above: redistributing potassium shares must not move a
    drug that acts only on sodium."""
    na = Drug("na blocker", [TargetAction("SCNN1A", 500.0, BLOCK, n_measurements=3)])
    out = []
    for share in (0.03, 0.30):
        sh = dict(SHARES, KCNH2=share, KCNQ2=0.24 - share)
        t = screen(TissueContext(HIPSC, sh), [na], concentrations=(10000.0,),
                   n_samples=12, rng=0)
        out.append(float(t.delta_mV.iloc[0]))
    assert abs(out[0] - out[1]) < 1e-9, out


def test_ranking_does_not_depend_on_the_exposure_time():
    """The 30 min default is a modelling choice; the order of the hits must not be."""
    ds = [Drug("strong", [TargetAction("KCNQ2", 500.0, BLOCK, n_measurements=4)]),
          Drug("middling", [TargetAction("SCNN1A", 2000.0, BLOCK, n_measurements=4)]),
          Drug("weak", [TargetAction("KCNH2", 500.0, BLOCK, n_measurements=4)])]
    order = []
    for secs in (300.0, 1800.0, 7200.0):
        t = screen(CTX, ds, concentrations=(10000.0,), n_samples=12, rng=0,
                   exposure_s=secs)
        order.append(list(t.sort_values("delta_mV").drug))
    assert order[0] == order[1] == order[2], order
