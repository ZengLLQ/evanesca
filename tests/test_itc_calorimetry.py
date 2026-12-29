"""Tests for ITC calorimetry, Tian deconvolution, competitive displacement, and linkage."""

from __future__ import annotations

import numpy as np

from evanesca.itc_calorimetry import (
    ITCProtocol,
    analyze_heat_capacity_series,
    analyze_protonation_linkage,
    fit_itc_competitive,
    fit_itc_single_site,
    krug_compensation_test,
    simulate_and_deconvolve_thermogram,
    simulate_itc_competitive,
    simulate_itc_sequential_2site,
    simulate_itc_single_site,
    simulate_itc_two_independent_sites,
)


def test_wiseman_single_site_fit_and_dilution_conservation() -> None:
    proto = ITCProtocol(n_injections=19, inj_volume_l=2e-6, cell_conc_m=2e-5, syringe_conc_m=2e-4)
    iso = simulate_itc_single_site(
        proto, stoichiometry_n=1.05, kd_m=2.5e-7, dh_j_mol=-42000.0, q_dilution_j_mol=1500.0
    )
    assert 50.0 < iso.wiseman_c < 120.0
    assert np.all(np.diff(iso.molar_ratio) > 0.0)
    assert np.all(np.diff(iso.cell_concs_m) < 0.0)

    fit = fit_itc_single_site(proto, iso.heat_per_mol_j, ligand_heavy_atoms=28)
    assert abs(fit.stoichiometry_n - 1.05) < 0.01
    assert abs(fit.kd_m - 2.5e-7) / 2.5e-7 < 0.02
    assert abs(fit.dh_j_mol - (-42000.0)) < 250.0
    assert fit.c_status == "optimal_sigmoid"
    assert fit.ligand_efficiency_kcal_ha is not None and fit.ligand_efficiency_kcal_ha > 0.25


def test_two_site_sequential_and_competitive_displacement_10pm() -> None:
    proto = ITCProtocol(n_injections=20, inj_volume_l=2e-6, cell_conc_m=1.5e-5, syringe_conc_m=2.5e-4)
    two = simulate_itc_two_independent_sites(proto, 1.0, 5e-8, -45000.0, 1.0, 5e-6, -20000.0)
    seq = simulate_itc_sequential_2site(proto, 2e-7, -30000.0, 5e-8, -42000.0)
    assert two.heat_per_mol_j.shape == (20,)
    assert seq.heat_per_mol_j.shape == (20,)
    # Cooperativity/two-step produces distinct biphasic heat profile
    assert float(np.std(two.heat_per_mol_j)) > 5000.0

    p_comp = ITCProtocol(n_injections=20, cell_conc_m=1e-5, syringe_conc_m=1e-4, inj_volume_l=2e-6)
    iso_c = simulate_itc_competitive(p_comp, 1e-3, 1e-5, -18000.0, 1.0e-11, -48000.0)
    kd_fit, dh_fit, rmse = fit_itc_competitive(p_comp, 1e-3, 1e-5, -18000.0, iso_c.heat_per_mol_j)
    assert abs(np.log10(kd_fit) - np.log10(1.0e-11)) < 0.08
    assert abs(dh_fit - (-48000.0)) < 500.0
    assert rmse < 300.0


def test_tian_rc_deconvolution_recovers_pulse_integrals() -> None:
    proto = ITCProtocol(n_injections=12, inj_volume_l=2e-6, cell_conc_m=2e-5, syringe_conc_m=2e-4)
    iso = simulate_itc_single_site(proto, 1.0, 2e-7, -39000.0, 0.0)
    therm = simulate_and_deconvolve_thermogram(proto, iso, tau_calorimeter_s=12.0, noise_uw=0.005, seed=7)
    assert therm.recovery_rel_err < 0.04
    assert therm.integrated_heats_uj.shape == (12,)


def test_protonation_linkage_heat_capacity_and_krug() -> None:
    ion_h = [3600.0, 11200.0, 20400.0, 47400.0]
    dh_obs = [-35000.0 + 0.65 * x for x in ion_h]
    lk = analyze_protonation_linkage(["Phos", "PIPES", "HEPES", "Tris"], ion_h, dh_obs)
    assert abs(lk.n_protons - 0.65) < 1e-6
    assert abs(lk.dh_intrinsic_j_mol - (-35000.0)) < 1.0
    assert "uptake" in lk.interpretation

    temps = [283.15, 290.15, 298.15, 305.15, 312.15]
    dhs = [-40000.0 - 1600.0 * (t - 298.15) for t in temps]
    kds = [1.5e-7, 1.8e-7, 2.2e-7, 2.9e-7, 4.0e-7]
    hc = analyze_heat_capacity_series(temps, dhs, kds)
    assert abs(hc.dcp_j_mol_k - (-1600.0)) < 1e-6
    assert hc.est_buried_apolar_sasa_a2 > 1000.0

    # Artifactual compensation where slope ~= T_hm (~298 K)
    ds_vals = np.linspace(-80.0, 80.0, 6)
    dh_art = 298.15 * ds_vals - 30000.0
    krug_art = krug_compensation_test(dh_art, 298.15 * ds_vals, [298.15] * 6)
    assert not krug_art["likely_genuine"]
