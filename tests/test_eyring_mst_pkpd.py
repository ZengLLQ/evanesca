"""Tests for Eyring transition-state kinetics, MST Morrison, and residence-time PK/PD."""

from __future__ import annotations

import numpy as np

from evanesca.eyring_mst import (
    analyze_transition_state_landscape,
    eyring_rate,
    fit_eyring_branch,
    fit_mst_morrison,
    simulate_mst_dose_response,
    simulate_mst_tjump_trace,
    smoluchowski_diffusion_limit,
)
from evanesca.target_engagement import (
    PKConfig,
    TargetParams,
    evaluate_kinetic_selectivity,
    simulate_target_engagement,
)


def test_eyring_linear_dcp_and_thermodynamic_consistency() -> None:
    temps = np.array([283.15, 288.15, 293.15, 298.15, 303.15, 308.15])
    ka = eyring_rate(temps, 28000.0, -40.0)
    kd = eyring_rate(temps, 68000.0, -70.0)
    ls = analyze_transition_state_landscape(temps, ka, kd)
    assert abs(ls.dh_eq_j_mol - (-40000.0)) < 10.0
    assert abs(ls.ds_eq_j_mol_k - 30.0) < 0.1
    assert ls.smoluchowski_kdiff_m_inv_s_inv > 1e9

    # Heat-capacity curvature recovery
    k_curv = eyring_rate(temps, 35000.0, -50.0, dcp_act_j_mol_k=-1800.0)
    br = fit_eyring_branch(temps, k_curv, include_dcp=True)
    assert abs(br.dcp_act_j_mol_k - (-1800.0)) < 50.0
    assert smoluchowski_diffusion_limit(298.15) > 5e9


def test_mst_morrison_tight_binding_and_tjump() -> None:
    ligs = np.logspace(-10, -5, 18)
    f_obs = simulate_mst_dose_response(ligs, target_conc_m=2e-8, kd_m=1.2e-8, noise_std=0.0)
    fit = fit_mst_morrison(ligs, f_obs, target_conc_m=2e-8)
    assert abs(fit.kd_m - 1.2e-8) / 1.2e-8 < 0.01
    assert fit.r_squared > 0.9999
    assert abs(fit.soret_unbound_k_inv - 0.014) < 1e-4
    assert abs(fit.soret_bound_k_inv - 0.026) < 1e-4

    t_tj = np.linspace(0.0, 30.0, 151)
    trace = simulate_mst_tjump_trace(t_tj)
    assert trace[0] == 1000.0
    assert trace[100] < trace[0]
    assert trace[-1] > trace[100]


def test_target_engagement_mass_balance_residence_time_and_selectivity() -> None:
    pk_oral = PKConfig(dose_mg=25.0, cl_l_h=18.0, vd_l=40.0, route="oral", n_doses=3, dose_interval_h=24.0)
    pk_iv_2c = PKConfig(dose_mg=20.0, route="iv", q_l_h=10.0, vp_l=30.0, n_doses=2)
    slow_off = TargetParams(ka_m_inv_s_inv=1e6, kd_s_inv=2.0e-5, target_half_life_h=48.0)
    fast_off = TargetParams(ka_m_inv_s_inv=1e6, kd_s_inv=2.0e-2, target_half_life_h=48.0)

    res_slow = simulate_target_engagement(pk_oral, slow_off)
    res_fast = simulate_target_engagement(pk_oral, fast_off)
    res_iv = simulate_target_engagement(pk_iv_2c, slow_off)

    assert res_slow.pk_mass_balance_rel_err < 1e-6
    assert res_iv.pk_mass_balance_rel_err < 1e-6
    # Long residence time delivers sustained open-system occupancy beyond plasma washout
    assert res_slow.residence_time_gain_ratio > 1.08
    assert res_slow.trough_occupancy_last_dose > res_fast.trough_occupancy_last_dose + 0.3
    assert res_slow.hysteresis_loop_area > 0.0

    # Fast target resynthesis caps effective complex lifetime
    short_hl = TargetParams(ka_m_inv_s_inv=1e6, kd_s_inv=2.0e-5, target_half_life_h=2.0)
    res_short = simulate_target_engagement(pk_oral, short_hl)
    assert res_short.effective_complex_tau_h < res_slow.effective_complex_tau_h

    sel = evaluate_kinetic_selectivity(pk_oral, slow_off, fast_off)
    assert abs(sel.ksi_ratio - 1000.0) < 1e-6
    assert sel.selectivity_index_auc > 1.5
