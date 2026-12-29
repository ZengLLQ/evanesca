"""High-level end-to-end biophysical simulation and analysis workflows."""

from __future__ import annotations

from typing import Any

import numpy as np

from .binding_models import MechanismName, build_mck_injections
from .candidate_triage import build_benchmark_candidate_panel, triage_candidate_panel
from .constants import T_REF_K
from .eyring_mst import (
    analyze_transition_state_landscape,
    eyring_rate,
    fit_mst_morrison,
    simulate_mst_dose_response,
)
from .global_fitting import (
    ModelComparisonReport,
    ProfileLikelihoodCurve,
    compare_binding_models,
    compute_profile_likelihood,
)
from .itc_calorimetry import (
    ITCProtocol,
    analyze_heat_capacity_series,
    analyze_protonation_linkage,
    fit_itc_competitive,
    fit_itc_single_site,
    krug_compensation_test,
    simulate_and_deconvolve_thermogram,
    simulate_itc_competitive,
    simulate_itc_single_site,
)
from .microfluidics import FlowCellConfig, MicrofluidicResult, simulate_microfluidic_flow_cell
from .optimal_design import DesignComparisonResult, optimize_itc_schedule, optimize_spr_design
from .sensitivity_uq import (
    CycleClosureReport,
    SobolResult,
    compute_sobol_jansen,
    propagate_uncertainty_mc,
    verify_thermodynamic_cycle_closure,
)
from .sensorgram_dsp import (
    ArtifactConfig,
    despike_hampel,
    double_reference,
    synthesize_noisy_sensorgrams,
)
from .target_engagement import (
    PKConfig,
    TargetParams,
    evaluate_kinetic_selectivity,
    simulate_target_engagement,
)
from .thermal_shift import (
    analyze_protein_stability_curve,
    brandts_lin_tm,
    fit_brandts_lin_tm_shift,
    fit_chemical_denaturation_lem,
    fit_chevron_plot,
    simulate_chemical_denaturation_lem,
    simulate_chevron_ln_kobs,
    simulate_nanodsf_two_state,
)
from .wave_optics import (
    BLIInterferogram,
    SPRAngularSpectrum,
    build_kretschmann_stack,
    compute_bulk_ri_sensitivity,
    ru_to_adlayer_thickness_nm,
    simulate_bli_interferogram,
    simulate_spr_angular_scan,
)


def run_optics_study(
    wavelength_nm: float = 760.0, num_points: int = 241, protein_ru: float = 2500.0
) -> dict[str, Any]:
    """Run Kretschmann SPR angular shift, bulk RI sensitivity, and BLI interferometry."""
    base_stack = build_kretschmann_stack(wavelength_nm=wavelength_nm, protein_nm=0.0)
    prot_nm = ru_to_adlayer_thickness_nm(protein_ru)
    bound_stack = build_kretschmann_stack(wavelength_nm=wavelength_nm, protein_nm=prot_nm)
    s_base: SPRAngularSpectrum = simulate_spr_angular_scan(
        wavelength_nm=wavelength_nm, num_points=num_points, layers=base_stack
    )
    s_bound: SPRAngularSpectrum = simulate_spr_angular_scan(
        wavelength_nm=wavelength_nm, num_points=num_points, layers=bound_stack
    )
    sens_riu, shift_1000 = compute_bulk_ri_sensitivity(wavelength_nm=wavelength_nm)
    bli: BLIInterferogram = simulate_bli_interferogram(protein_thickness_nm=max(prot_nm, 2.0))
    return {
        "baseline": s_base,
        "bound": s_bound,
        "protein_thickness_nm": prot_nm,
        "sensitivity_deg_per_riu": sens_riu,
        "shift_deg_per_1000_ru": shift_1000,
        "bli": bli,
    }


def run_microfluidics_study(
    nx: int = 24,
    ny: int = 18,
    flow_rate_ul_min: float = 30.0,
    ka_m_inv_s_inv: float = 2.0e6,
    t_end_s: float = 24.0,
) -> MicrofluidicResult:
    """Solve 2D Poiseuille microfluidic flow-cell depletion and MTL benchmark."""
    cfg = FlowCellConfig(
        nx=nx,
        ny=ny,
        flow_rate_ul_min=flow_rate_ul_min,
        ka_m_inv_s_inv=ka_m_inv_s_inv,
    )
    return simulate_microfluidic_flow_cell(
        cfg, t_assoc_s=0.6 * t_end_s, t_dissoc_s=0.4 * t_end_s, dt_s=0.5
    )


def run_spr_fitting_workflow(
    mechanism: MechanismName = "two_state",
    seed: int = 42,
    run_profile: bool = True,
) -> dict[str, Any]:
    """Generate noisy MCK traces, double-reference, despike, compare models, and profile."""
    if mechanism == "langmuir_1to1":
        concs = [5e-9, 2e-8, 8e-8, 3.2e-7]
        true_params = [6.0e5, 3.0e-3, 110.0]
        cands: tuple[MechanismName, ...] = ("langmuir_1to1", "langmuir_mtl", "two_state")
    elif mechanism == "two_state":
        concs = [1e-8, 4e-8, 1.6e-7, 6.4e-7]
        true_params = [5.0e5, 6.0e-3, 2.5e-2, 1.5e-3, 100.0]
        cands = ("langmuir_1to1", "langmuir_mtl", "two_state")
    else:
        concs = [5e-9, 2e-8, 8e-8, 3.2e-7]
        true_params = [1.5e6, 2.0e-3, 100.0, 2.0e8]
        cands = ("langmuir_1to1", "langmuir_mtl", "two_state")

    times, steps = build_mck_injections(concs, t_assoc_s=110.0, t_dissoc_s=160.0, n_points=120)
    raw, blank = synthesize_noisy_sensorgrams(
        mechanism,
        true_params,
        times,
        steps,
        ArtifactConfig(
            white_noise_ru=0.22, pink_noise_ru=0.10, spike_count=2, spike_amplitude_ru=22.0, seed=seed
        ),
    )
    cleaned = double_reference(raw, blank)
    total_spikes = 0
    despiked = []
    from .binding_models import SensorgramTrace

    for tr in cleaned:
        y_clean, n_sp = despike_hampel(tr.response_ru)
        total_spikes += n_sp
        despiked.append(
            SensorgramTrace(tr.label, tr.times_s, y_clean, tr.injections, tr.concentration_m)
        )

    comparison: ModelComparisonReport = compare_binding_models(
        despiked, mechanisms=cands, n_starts=3, seed=seed
    )
    best_fit = comparison.fits[comparison.best_mechanism]
    profile: ProfileLikelihoodCurve | None = None
    if run_profile:
        profile = compute_profile_likelihood(despiked, best_fit, best_fit.param_names[0], n_grid=13)

    return {
        "traces": despiked,
        "spikes_removed": total_spikes,
        "comparison": comparison,
        "profile": profile,
    }


def run_itc_workflow(mode: str = "single_site", seed: int = 42) -> dict[str, Any]:
    """Run ITC Wiseman/competitive fitting, Tian deconvolution, linkage, and dCp."""
    rng = np.random.default_rng(seed)
    proto = ITCProtocol(n_injections=19, inj_volume_l=2e-6, cell_conc_m=2e-5, syringe_conc_m=2e-4)
    if mode == "competitive":
        p_comp = ITCProtocol(n_injections=20, cell_conc_m=1e-5, syringe_conc_m=1e-4, inj_volume_l=2e-6)
        iso = simulate_itc_competitive(p_comp, 1e-3, 1e-5, -18000.0, 2.5e-11, -46000.0)
        noisy_q = iso.heat_per_mol_j + rng.normal(0.0, 350.0, size=len(iso.heat_per_mol_j))
        kd_c, dh_c, rmse_c = fit_itc_competitive(p_comp, 1e-3, 1e-5, -18000.0, noisy_q)
        return {
            "mode": mode,
            "isotherm": iso,
            "thermogram": None,
            "competitive_fit": {"kd_m": kd_c, "dh_j_mol": dh_c, "rmse_j_mol": rmse_c},
        }

    iso = simulate_itc_single_site(proto, 1.0, 1.8e-7, -41000.0, 1100.0)
    therm = simulate_and_deconvolve_thermogram(proto, iso, tau_calorimeter_s=11.0, noise_uw=0.008, seed=seed)
    noisy_q = iso.heat_per_mol_j + rng.normal(0.0, 400.0, size=len(iso.heat_per_mol_j))
    fit = fit_itc_single_site(proto, noisy_q, ligand_heavy_atoms=30)
    linkage = analyze_protonation_linkage(
        ["Phosphate", "PIPES", "HEPES", "Tris"],
        [3600.0, 11200.0, 20400.0, 47400.0],
        [-38000.0 + 0.42 * x for x in (3600.0, 11200.0, 20400.0, 47400.0)],
    )
    dcp = analyze_heat_capacity_series(
        [283.15, 290.15, 298.15, 305.15, 312.15],
        [-41000.0 - 1450.0 * (t - 298.15) for t in (283.15, 290.15, 298.15, 305.15, 312.15)],
        [1.1e-7, 1.4e-7, 1.8e-7, 2.5e-7, 3.6e-7],
    )
    krug = krug_compensation_test(
        [-22000.0, -34000.0, -45000.0, -56000.0, -18000.0],
        [24000.0, 12000.0, 3000.0, -9000.0, 27000.0],
        [298.15, 298.15, 298.15, 298.15, 298.15],
    )
    return {
        "mode": mode,
        "isotherm": iso,
        "thermogram": therm,
        "fit": fit,
        "linkage": linkage,
        "dcp": dcp,
        "krug": krug,
    }


def run_dsf_workflow(mode: str = "brandts_lin", seed: int = 42) -> dict[str, Any]:
    """Run Gibbs-Helmholtz stability, nanoDSF melting, Brandts-Lin, LEM, and Chevron."""
    temps = np.linspace(305.0, 365.0, 121)
    apo = simulate_nanodsf_two_state(temps, tm_k=333.15, noise_std=0.002, seed=seed)
    bound = simulate_nanodsf_two_state(temps, tm_k=342.4, noise_std=0.002, seed=seed + 1)
    stab = analyze_protein_stability_curve(tm_hot_k=333.15, dh_m_j_mol=420000.0, dcp_j_mol_k=12500.0)

    ligs = np.array([0.0, 1e-6, 5e-6, 2e-5, 1e-4, 5e-4, 2e-3])
    tms = [brandts_lin_tm(float(c), 5e-6, 333.15, 420000.0, 8500.0, 8e-9, -36000.0) for c in ligs]
    bl_fit = fit_brandts_lin_tm_shift(ligs, tms, 5e-6, 333.15, 420000.0, 8500.0, -36000.0)

    den = np.linspace(0.0, 8.0, 21)
    lem_sig = simulate_chemical_denaturation_lem(den, 31000.0, 6800.0)
    lem_fit = fit_chemical_denaturation_lem(den, lem_sig)
    chev_y = simulate_chevron_ln_kobs(den, 180.0, 0.0015, 4200.0, 2900.0)
    chev_fit = fit_chevron_plot(den, chev_y)
    return {
        "mode": mode,
        "apo_curve": apo,
        "bound_curve": bound,
        "stability": stab,
        "brandts_lin": bl_fit,
        "lem": lem_fit,
        "chevron": chev_fit,
    }


def run_pkpd_workflow(seed: int = 42) -> dict[str, Any]:
    """Run Eyring barrier analysis, MST binding, and residence-time PK/PD engagement."""
    temps = np.array([288.15, 293.15, 298.15, 303.15, 308.15])
    ka_t = eyring_rate(temps, 26000.0, -45.0)
    kd_t = eyring_rate(temps, 66000.0, -78.0)
    landscape = analyze_transition_state_landscape(temps, ka_t, kd_t)

    lig_mst = np.logspace(-10, -5, 16)
    f_mst = simulate_mst_dose_response(lig_mst, target_conc_m=2e-8, kd_m=2.4e-8, noise_std=1.2, seed=seed)
    mst_fit = fit_mst_morrison(lig_mst, f_mst, target_conc_m=2e-8)

    pk = PKConfig(dose_mg=25.0, cl_l_h=14.0, vd_l=45.0, n_doses=3, dose_interval_h=24.0)
    on_t = TargetParams(ka_m_inv_s_inv=9e5, kd_s_inv=2.5e-5, target_half_life_h=30.0)
    off_t = TargetParams(ka_m_inv_s_inv=9e5, kd_s_inv=1.5e-2, target_half_life_h=30.0)
    te_res = simulate_target_engagement(pk, on_t)
    sel_res = evaluate_kinetic_selectivity(pk, on_t, off_t)
    return {
        "landscape": landscape,
        "mst": mst_fit,
        "target_engagement": te_res,
        "selectivity": sel_res,
    }


def run_design_and_uq_workflow(assay: str = "spr", seed: int = 42) -> dict[str, Any]:
    """Run D-optimal SPR/ITC design comparison and Sobol sensitivity on trough occupancy."""
    spr_design: DesignComparisonResult = optimize_spr_design(seed=seed)
    itc_proto, ld_uni, ld_opt = optimize_itc_schedule()

    def _to_surrogate(x: np.ndarray) -> np.ndarray:
        # Vectorized quasi-steady residence-time target-occupancy surrogate over 24 h
        ka = 10.0 ** x[:, 0]
        kd = 10.0 ** x[:, 1]
        kdeg = np.log(2.0) / x[:, 2]
        cu_peak = x[:, 3]
        to_eq = (ka * cu_peak) / (ka * cu_peak + kd)
        decay = np.exp(-(kd * 3600.0 + kdeg) * 18.0)
        return np.asarray(to_eq * decay, dtype=np.float64)

    sobol: SobolResult = compute_sobol_jansen(
        _to_surrogate,
        [(4.5, 7.0), (-5.5, -2.5), (4.0, 48.0), (5e-9, 1e-7)],
        ["log10_ka", "log10_kd", "t_half_target_h", "Cu_peak_M"],
        n_base_power_of_2=512,
        seed=seed,
    )
    mc_band = propagate_uncertainty_mc(
        log10_mean=np.array([np.log10(9e5), np.log10(3e-5)]),
        log10_cov=np.array([[0.015, 0.008], [0.008, 0.020]]),
        metric_fn=lambda p: float((1.0 / p[1]) / 3600.0),
        metric_name="residence_time_h",
        n_samples=250,
        seed=seed,
    )
    return {
        "assay": assay,
        "spr_design": spr_design,
        "itc_optimal_protocol": itc_proto,
        "itc_logdet_uniform": ld_uni,
        "itc_logdet_clustered": ld_opt,
        "sobol": sobol,
        "mc_tau": mc_band,
    }


def run_campaign_workflow(seed: int = 42) -> dict[str, Any]:
    """Run full multi-assay candidate prioritization and cross-assay cycle closure."""
    del seed
    panel = build_benchmark_candidate_panel()
    scored = triage_candidate_panel(panel)
    closure: CycleClosureReport = verify_thermodynamic_cycle_closure(
        kd_spr_kinetic_m=2.3e-11,
        kd_itc_m=3.1e-11,
        kd_dsf_m=3.6e-11,
        kd_mst_m=2.8e-11,
        dh_eyring_eq_j_mol=-44500.0,
        dh_itc_j_mol=-46000.0,
    )
    return {"scored": scored, "cycle_closure": closure, "t_ref_k": T_REF_K}
