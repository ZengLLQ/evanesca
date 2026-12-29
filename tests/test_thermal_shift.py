"""Tests for Gibbs-Helmholtz stability, nanoDSF, Brandts-Lin, LEM, and Chevron plots."""

from __future__ import annotations

import numpy as np

from evanesca.thermal_shift import (
    analyze_protein_stability_curve,
    brandts_lin_tm,
    fit_brandts_lin_tm_shift,
    fit_chemical_denaturation_lem,
    fit_chevron_plot,
    gibbs_helmholtz_dg,
    simulate_chemical_denaturation_lem,
    simulate_chevron_ln_kobs,
    simulate_nanodsf_three_state,
    simulate_nanodsf_two_state,
)


def test_gibbs_helmholtz_stability_and_cold_denaturation() -> None:
    assert abs(float(gibbs_helmholtz_dg(335.15, 335.15, 420000.0, 12000.0))) < 1e-9
    stab = analyze_protein_stability_curve(tm_hot_k=335.15, dh_m_j_mol=420000.0, dcp_j_mol_k=14000.0)
    assert stab.dg_max_j_mol > 15000.0
    assert stab.tm_cold_k is not None and stab.tm_cold_k < stab.t_max_stability_k < stab.tm_hot_k
    assert abs(float(gibbs_helmholtz_dg(stab.tm_cold_k, 335.15, 420000.0, 14000.0))) < 1e-3


def test_nanodsf_two_and_three_state_melting() -> None:
    temps = np.linspace(305.0, 365.0, 121)
    c2 = simulate_nanodsf_two_state(temps, tm_k=334.0, dh_m_j_mol=420000.0)
    assert abs(c2.tm_derivative_k - 334.0) < 1.5
    c3 = simulate_nanodsf_three_state(temps, tm1_k=323.0, dh1_j_mol=280000.0, tm2_k=345.0, dh2_j_mol=350000.0)
    assert c3.unfolded_fraction[-1] > 0.95 and c3.unfolded_fraction[0] < 0.05


def test_brandts_lin_recovers_tight_kd_298k() -> None:
    ligs = np.array([0.0, 1e-6, 5e-6, 2e-5, 1e-4, 5e-4, 2e-3])
    kd_true = 4.0e-9
    tms = [brandts_lin_tm(float(c), 5e-6, 333.15, 420000.0, 8500.0, kd_true, -35000.0) for c in ligs]
    assert tms[-1] > tms[0] + 5.0
    fit = fit_brandts_lin_tm_shift(ligs, tms, 5e-6, 333.15, 420000.0, 8500.0, -35000.0)
    assert abs(np.log10(fit.kd_at_tref_m / kd_true)) < 0.05
    assert fit.r_squared > 0.9999


def test_lem_and_chevron_kinetics_and_rollover_flag() -> None:
    den = np.linspace(0.0, 8.0, 25)
    sig = simulate_chemical_denaturation_lem(den, 31000.0, 6800.0)
    lem = fit_chemical_denaturation_lem(den, sig)
    assert abs(lem.dg_zero_j_mol - 31000.0) < 100.0
    assert abs(lem.m_value_j_mol_per_m - 6800.0) < 50.0
    assert abs(lem.cm_m - (31000.0 / 6800.0)) < 0.05

    y_ch = simulate_chevron_ln_kobs(den, 180.0, 0.0012, 4200.0, 2800.0)
    fit_ch = fit_chevron_plot(den, y_ch)
    assert abs(fit_ch.kf_zero_s_inv - 180.0) / 180.0 < 0.02
    assert abs(fit_ch.tanford_beta_t - (4200.0 / 7000.0)) < 0.01
    assert not fit_ch.rollover_detected

    # Inject strong low-[D] intermediate rollover
    y_roll = y_ch.copy()
    y_roll[:4] -= 1.2
    fit_roll = fit_chevron_plot(den, y_roll)
    assert fit_roll.rollover_detected
