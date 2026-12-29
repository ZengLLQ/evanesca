"""Quantitative physics, numerical convergence, and accuracy benchmark suite."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .binding_models import (
    MECHANISM_PARAM_NAMES,
    MechanismName,
    binding_rhs_and_jac,
    build_mck_injections,
    simulate_langmuir_1to1_analytical,
    simulate_mechanism,
    solve_ternary_equilibrium,
)
from .eyring_mst import analyze_transition_state_landscape, eyring_rate
from .global_fitting import compare_binding_models, fit_global_kinetics
from .itc_calorimetry import (
    ITCProtocol,
    fit_itc_competitive,
    fit_itc_single_site,
    simulate_and_deconvolve_thermogram,
    simulate_itc_competitive,
    simulate_itc_single_site,
)
from .microfluidics import FlowCellConfig, leveque_mass_transfer_coeff, simulate_microfluidic_flow_cell
from .optimal_design import optimize_spr_design
from .sensitivity_uq import compute_sobol_jansen, ishigami_exact_sobol, ishigami_function
from .sensorgram_dsp import ArtifactConfig, double_reference, synthesize_noisy_sensorgrams
from .thermal_shift import brandts_lin_tm, fit_brandts_lin_tm_shift
from .wave_optics import abeles_transfer_matrix, fresnel_single_interface, simulate_spr_angular_scan


@dataclass(frozen=True)
class BenchmarkItem:
    """Result record for one quantitative verification benchmark."""

    name: str
    metric: str
    value: float
    threshold: str
    passed: bool


def _jacobian_fd_check() -> float:
    """Verify exact analytical ODE Jacobians against central finite differences."""
    cases: dict[MechanismName, tuple[list[float], np.ndarray, float]] = {
        "langmuir_1to1": ([5e5, 1e-3, 100.0], np.array([25.0]), 5e-8),
        "langmuir_mtl": ([5e5, 1e-3, 100.0, 1e8], np.array([3e-8, 25.0]), 5e-8),
        "two_state": ([4e5, 3e-3, 2e-2, 2e-3, 100.0], np.array([15.0, 12.0]), 1e-7),
        "heterogeneous": ([8e5, 1e-3, 5e4, 2e-2, 60.0, 40.0], np.array([20.0, 8.0]), 1e-7),
        "bivalent": ([2e5, 4e-3, 2e-4, 5e-4, 100.0], np.array([18.0, 10.0]), 5e-8),
    }
    worst = 0.0
    for mech, (params, state, conc) in cases.items():
        _ = MECHANISM_PARAM_NAMES[mech]
        _, jac_ana = binding_rhs_and_jac(mech, params, conc, state)
        jac_fd = np.zeros_like(jac_ana)
        for j in range(len(state)):
            h = max(abs(float(state[j])) * 1e-6, 1e-11)
            sp = state.copy()
            sm = state.copy()
            sp[j] += h
            sm[j] -= h
            fp = binding_rhs_and_jac(mech, params, conc, sp)[0]
            fm = binding_rhs_and_jac(mech, params, conc, sm)[0]
            jac_fd[:, j] = (fp - fm) / (2.0 * h)
        rel = float(np.linalg.norm(jac_ana - jac_fd)) / max(float(np.linalg.norm(jac_fd)), 1e-12)
        worst = max(worst, rel)
    return worst


def run_all_benchmarks() -> list[BenchmarkItem]:
    """Execute all 12 quantitative Evanesca verification benchmarks."""
    items: list[BenchmarkItem] = []

    # 1. Abeles TMM vs Fresnel analytical single interface
    r_fres = fresnel_single_interface(62.0, 1.515, complex(0.18, 4.9), "p")[1]
    r_tmm, t_tmm, a_tmm, _ = abeles_transfer_matrix(760.0, 62.0, 1.515, [], complex(0.18, 4.9), "p")
    opt_err = max(abs(r_fres - r_tmm), abs(r_tmm + t_tmm + a_tmm - 1.0))
    items.append(BenchmarkItem("01_tmm_fresnel_parity", "max_err", opt_err, "< 1e-12", opt_err < 1e-12))

    # 2. Kretschmann SPR energy conservation & sharp resonance dip
    spr = simulate_spr_angular_scan(wavelength_nm=760.0, num_points=181)
    items.append(BenchmarkItem("02_spr_resonance_dip", "R_min", spr.r_min, "< 0.15", spr.r_min < 0.15))

    # 3. 2D microfluidic PDE mass balance & Leveque scaling
    mf_cfg = FlowCellConfig(nx=20, ny=16, flow_rate_ul_min=30.0)
    mf_res = simulate_microfluidic_flow_cell(mf_cfg, t_assoc_s=10.0, t_dissoc_s=8.0, dt_s=0.5)
    km1 = leveque_mass_transfer_coeff(1e-10, 0.01, 4e-5, 1e-3)
    km8 = leveque_mass_transfer_coeff(1e-10, 0.08, 4e-5, 1e-3)
    lev_ratio_err = abs((km8 / km1) - 2.0)
    items.append(
        BenchmarkItem(
            "03_microfluidic_mass_bal",
            "rel_err",
            mf_res.mass_balance_rel_err,
            "< 1e-3 & lev<1e-12",
            mf_res.mass_balance_rel_err < 1e-3 and lev_ratio_err < 1e-12,
        )
    )

    # 4. Closed-form 1:1 Langmuir vs stiff Radau ODE
    t_grid, mck_steps = build_mck_injections([2e-8], t_assoc_s=80.0, t_dissoc_s=120.0, n_points=160)
    y_ana = simulate_langmuir_1to1_analytical(t_grid, mck_steps[0], 5e5, 2e-3, 100.0)
    y_ode = simulate_mechanism(
        "langmuir_1to1", t_grid, mck_steps[0], [5e5, 2e-3, 100.0], use_analytical_1to1=False
    )
    ode_err = float(np.max(np.abs(y_ana - y_ode)) / 100.0)
    items.append(BenchmarkItem("04_langmuir_ana_vs_ode", "rel_err", ode_err, "< 1e-7", ode_err < 1e-7))

    # 5. Analytical vs finite-difference Jacobians across all 5 mechanisms
    jac_err = _jacobian_fd_check()
    items.append(BenchmarkItem("05_ode_jacobian_parity", "max_rel_err", jac_err, "< 1e-6", jac_err < 1e-6))

    # 6. Global fit parameter recovery after double referencing
    concs = [5e-9, 2e-8, 8e-8, 3.2e-7]
    tg, stps = build_mck_injections(concs, t_assoc_s=100.0, t_dissoc_s=150.0, n_points=140)
    raw, blank = synthesize_noisy_sensorgrams(
        "langmuir_1to1",
        [6.0e5, 3.0e-3, 120.0],
        tg,
        stps,
        ArtifactConfig(white_noise_ru=0.25, pink_noise_ru=0.1, seed=11),
    )
    clean = double_reference(raw, blank)
    fit = fit_global_kinetics(clean, "langmuir_1to1", n_starts=3, seed=11)
    kd_true = 3.0e-3 / 6.0e5
    kd_rel = abs(fit.summary.kd_m - kd_true) / kd_true
    items.append(BenchmarkItem("06_global_fit_recovery", "kd_rel_err", kd_rel, "< 0.08", kd_rel < 0.08))

    # 7. Automated AICc model selection identifies two-state over 1:1
    tg2, stps2 = build_mck_injections(
        [1e-8, 5e-8, 2.5e-7, 1e-6], t_assoc_s=120.0, t_dissoc_s=180.0, n_points=120
    )
    raw2, bl2 = synthesize_noisy_sensorgrams(
        "two_state",
        [5e5, 5e-3, 3e-2, 1.5e-3, 100.0],
        tg2,
        stps2,
        ArtifactConfig(white_noise_ru=0.15, pink_noise_ru=0.0, seed=19),
    )
    rep2 = compare_binding_models(
        double_reference(raw2, bl2), ("langmuir_1to1", "two_state"), n_starts=3, seed=19
    )
    items.append(
        BenchmarkItem(
            "07_aicc_model_selection",
            "w_two_state",
            rep2.akaike_weights["two_state"],
            "> 0.90",
            rep2.best_mechanism == "two_state" and rep2.akaike_weights["two_state"] > 0.90,
        )
    )

    # 8. Ternary PROTAC detailed-balance cycle closure & hook effect
    protac = np.logspace(-11, -4, 60)
    tern = solve_ternary_equilibrium(protac, 1e-7, 1e-7, 5e-8, 8e-8, alpha_cooperativity=12.0)
    hook_ok = tern.peak_ternary_m > 0.0 and tern.ternary_conc_m[-1] < 0.2 * tern.peak_ternary_m
    items.append(
        BenchmarkItem(
            "08_ternary_cycle_hook",
            "cycle_err",
            tern.cycle_closure_rel_err,
            "< 1e-12",
            tern.cycle_closure_rel_err < 1e-12 and hook_ok,
        )
    )

    # 9. ITC Tian RC deconvolution + Wiseman fit recovery
    proto = ITCProtocol(n_injections=19, inj_volume_l=2e-6, cell_conc_m=2e-5, syringe_conc_m=2e-4)
    iso = simulate_itc_single_site(proto, 1.0, 2.0e-7, -40000.0, 1000.0)
    therm = simulate_and_deconvolve_thermogram(proto, iso, tau_calorimeter_s=10.0, noise_uw=0.005, seed=5)
    itc_fit = fit_itc_single_site(proto, iso.heat_per_mol_j)
    itc_err = max(therm.recovery_rel_err, abs(itc_fit.kd_m - 2e-7) / 2e-7)
    items.append(BenchmarkItem("09_itc_tian_wiseman", "max_rel_err", itc_err, "< 0.06", itc_err < 0.06))

    # 10. Competitive displacement ITC recovers 10 pM affinity
    p_comp = ITCProtocol(n_injections=20, cell_conc_m=1e-5, syringe_conc_m=1e-4, inj_volume_l=2e-6)
    iso_c = simulate_itc_competitive(p_comp, 1e-3, 1e-5, -18000.0, 1e-11, -48000.0)
    kd_c, _, _ = fit_itc_competitive(p_comp, 1e-3, 1e-5, -18000.0, iso_c.heat_per_mol_j)
    comp_log_err = float(abs(np.log10(kd_c) - np.log10(1e-11)))
    items.append(
        BenchmarkItem(
            "10_itc_displacement_10pM", "log10_kd_err", comp_log_err, "< 0.10", comp_log_err < 0.10
        )
    )

    # 11. Brandts-Lin nanoDSF Tm-shift + Eyring consistency
    ligs = np.array([0.0, 1e-6, 5e-6, 2e-5, 1e-4, 5e-4, 2e-3])
    tms = [brandts_lin_tm(float(c), 5e-6, 333.15, 420000.0, 8500.0, 5e-9, -35000.0) for c in ligs]
    bl_fit = fit_brandts_lin_tm_shift(ligs, tms, 5e-6, 333.15, 420000.0, 8500.0, -35000.0)
    temps_e = np.array([288.15, 293.15, 298.15, 303.15, 308.15])
    ka_e = eyring_rate(temps_e, 28000.0, -40.0)
    kd_e = eyring_rate(temps_e, 68000.0, -70.0)
    ts_land = analyze_transition_state_landscape(temps_e, ka_e, kd_e)
    dsf_err = max(abs(np.log10(bl_fit.kd_at_tref_m / 5e-9)), abs(ts_land.dh_eq_j_mol - (-40000.0)) / 40000.0)
    items.append(
        BenchmarkItem("11_brandts_lin_eyring", "combined_err", float(dsf_err), "< 0.08", dsf_err < 0.08)
    )

    # 12. D-optimal FIM boost & Ishigami Saltelli-Sobol exact check
    des = optimize_spr_design(seed=7)
    sob = compute_sobol_jansen(
        ishigami_function, [(-np.pi, np.pi)] * 3, ["x1", "x2", "x3"], n_base_power_of_2=512, seed=7
    )
    s1_ex, st_ex = ishigami_exact_sobol()
    sob_err = float(max(np.max(np.abs(sob.s1 - s1_ex)), np.max(np.abs(sob.st - st_ex))))
    items.append(
        BenchmarkItem(
            "12_d_opt_and_sobol",
            "sobol_max_err",
            sob_err,
            "< 0.12 & D_eff>1",
            sob_err < 0.12 and des.d_efficiency_ratio > 1.0,
        )
    )
    return items


def format_benchmark_table(items: list[BenchmarkItem]) -> str:
    """Format benchmark results into a strict 7-bit ASCII table."""
    lines = [
        "Benchmark                    Metric         Value        Threshold            Status",
        "-" * 86,
    ]
    for it in items:
        st = "PASS" if it.passed else "FAIL"
        lines.append(f"{it.name:<28} {it.metric:<14} {it.value:<12.3e} {it.threshold:<20} {st}")
    passed = sum(1 for x in items if x.passed)
    lines.append("-" * 86)
    lines.append(f"Summary: {passed}/{len(items)} benchmarks PASSED")
    return "\n".join(lines)
