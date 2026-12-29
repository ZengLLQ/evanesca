"""Example 04: End-to-end lead optimization campaign, D-optimal design, and PK/PD."""

from __future__ import annotations

import numpy as np

from evanesca.ascii_viz import plot_isoaffinity_map, plot_pareto_table, plot_sobol_bars, plot_target_occupancy
from evanesca.candidate_triage import build_benchmark_candidate_panel, triage_candidate_panel
from evanesca.optimal_design import optimize_spr_design
from evanesca.sensitivity_uq import compute_sobol_jansen, verify_thermodynamic_cycle_closure
from evanesca.target_engagement import (
    PKConfig,
    TargetParams,
    evaluate_kinetic_selectivity,
    simulate_target_engagement,
)


def main() -> None:
    des = optimize_spr_design(ka_nom=9.5e5, kd_nom=2.2e-5, r_max_nom=90.0, seed=7)
    print(des.recommendation)
    print()

    pk = PKConfig(dose_mg=25.0, cl_l_h=14.0, vd_l=45.0, n_doses=3, dose_interval_h=24.0)
    on_t = TargetParams(ka_m_inv_s_inv=9.5e5, kd_s_inv=2.2e-5, target_half_life_h=30.0)
    off_t = TargetParams(ka_m_inv_s_inv=9.5e5, kd_s_inv=1.8e-2, target_half_life_h=30.0)
    te = simulate_target_engagement(pk, on_t)
    sel = evaluate_kinetic_selectivity(pk, on_t, off_t)
    print(plot_target_occupancy(te))
    print(
        f"PK mass_err={te.pk_mass_balance_rel_err:.2e} | KSI={sel.ksi_ratio:.1f} | "
        f"hysteresis_area={te.hysteresis_loop_area:.3f}\n"
    )

    sobol = compute_sobol_jansen(
        lambda x: np.asarray(
            ((10.0 ** x[:, 0]) * x[:, 3] / ((10.0 ** x[:, 0]) * x[:, 3] + 10.0 ** x[:, 1]))
            * np.exp(-(10.0 ** x[:, 1] * 3600.0 + np.log(2.0) / x[:, 2]) * 18.0),
            dtype=np.float64,
        ),
        [(4.5, 7.0), (-5.5, -2.5), (4.0, 48.0), (5e-9, 1e-7)],
        ["log10_ka", "log10_kd", "t_half_target_h", "Cu_peak_M"],
        n_base_power_of_2=512,
        seed=7,
    )
    print(plot_sobol_bars(sobol))
    print()

    panel = build_benchmark_candidate_panel()
    scored = triage_candidate_panel(panel)
    print(plot_isoaffinity_map(scored))
    print()
    print(plot_pareto_table(scored))

    closure = verify_thermodynamic_cycle_closure(
        kd_spr_kinetic_m=2.3e-11,
        kd_itc_m=3.1e-11,
        kd_dsf_m=3.6e-11,
        kd_mst_m=2.8e-11,
        dh_eyring_eq_j_mol=-44500.0,
        dh_itc_j_mol=-46000.0,
    )
    print(
        f"\nThermodynamic cycle closure passed={closure.all_passed} "
        f"(spread={closure.max_dg_spread_kj_mol:.2f} kJ/mol)"
    )


if __name__ == "__main__":
    main()
