"""Example 03: ITC Tian deconvolution, 10 pM displacement, nanoDSF, and Eyring barriers."""

from __future__ import annotations

import numpy as np

from evanesca.ascii_viz import plot_itc_thermogram, plot_thermal_shift
from evanesca.constants import format_concentration, j_to_kcal
from evanesca.eyring_mst import (
    analyze_transition_state_landscape,
    eyring_rate,
    fit_mst_morrison,
    simulate_mst_dose_response,
)
from evanesca.itc_calorimetry import (
    ITCProtocol,
    analyze_heat_capacity_series,
    analyze_protonation_linkage,
    fit_itc_competitive,
    fit_itc_single_site,
    simulate_and_deconvolve_thermogram,
    simulate_itc_competitive,
    simulate_itc_single_site,
)
from evanesca.thermal_shift import (
    analyze_protein_stability_curve,
    brandts_lin_tm,
    fit_brandts_lin_tm_shift,
    simulate_nanodsf_two_state,
)


def main() -> None:
    proto = ITCProtocol(n_injections=19, inj_volume_l=2e-6, cell_conc_m=2e-5, syringe_conc_m=2e-4)
    iso = simulate_itc_single_site(proto, 1.0, 2.0e-7, -41000.0, 1100.0)
    therm = simulate_and_deconvolve_thermogram(proto, iso, tau_calorimeter_s=11.0, noise_uw=0.008, seed=7)
    fit = fit_itc_single_site(proto, iso.heat_per_mol_j, ligand_heavy_atoms=30)
    print(plot_itc_thermogram(iso, therm))
    print(
        f"ITC Fit: n={fit.stoichiometry_n:.3f}, Kd={format_concentration(fit.kd_m)}, "
        f"dH={j_to_kcal(fit.dh_j_mol):.2f} kcal/mol, -TdS={j_to_kcal(-fit.tds_j_mol):.2f} kcal/mol, "
        f"LE={fit.ligand_efficiency_kcal_ha:.3f} kcal/mol/HA"
    )

    p_c = ITCProtocol(n_injections=20, cell_conc_m=1e-5, syringe_conc_m=1e-4, inj_volume_l=2e-6)
    iso_c = simulate_itc_competitive(p_c, 1e-3, 1e-5, -18000.0, 1.0e-11, -48000.0)
    kd_c, dh_c, _ = fit_itc_competitive(p_c, 1e-3, 1e-5, -18000.0, iso_c.heat_per_mol_j)
    print(
        f"Competitive ITC 10 pM recovery: Kd={format_concentration(kd_c)}, "
        f"dH={j_to_kcal(dh_c):.2f} kcal/mol"
    )

    lk = analyze_protonation_linkage(
        ["Phosphate", "PIPES", "HEPES", "Tris"],
        [3600.0, 11200.0, 20400.0, 47400.0],
        [-38000.0 + 0.42 * x for x in (3600.0, 11200.0, 20400.0, 47400.0)],
    )
    hc = analyze_heat_capacity_series(
        [283.15, 290.15, 298.15, 305.15, 312.15],
        [-41000.0 - 1500.0 * (t - 298.15) for t in (283.15, 290.15, 298.15, 305.15, 312.15)],
        [1.1e-7, 1.4e-7, 2.0e-7, 2.8e-7, 4.1e-7],
    )
    print(
        f"Buffer linkage: n_H={lk.n_protons:+.2f} | "
        f"dCp={hc.dcp_j_mol_k:.1f} J/(mol*K) (~{hc.est_buried_apolar_sasa_a2:.0f} A^2)\n"
    )

    temps = np.linspace(305.0, 365.0, 121)
    apo = simulate_nanodsf_two_state(temps, tm_k=333.15)
    bound = simulate_nanodsf_two_state(temps, tm_k=342.8)
    print(plot_thermal_shift(apo, bound))
    stab = analyze_protein_stability_curve(333.15, 420000.0, 12500.0)
    ligs = np.array([0.0, 1e-6, 5e-6, 2e-5, 1e-4, 5e-4, 2e-3])
    tms = [brandts_lin_tm(float(c), 5e-6, 333.15, 420000.0, 8500.0, 5e-9, -35000.0) for c in ligs]
    bl = fit_brandts_lin_tm_shift(ligs, tms, 5e-6, 333.15, 420000.0, 8500.0, -35000.0)
    print(
        f"Brandts-Lin Kd(298 K)={format_concentration(bl.kd_at_tref_m)} | "
        f"Ts={stab.t_max_stability_k - 273.15:.1f} C | "
        f"Tc={stab.tm_cold_k - 273.15 if stab.tm_cold_k else 0:.1f} C"
    )

    t_e = np.array([288.15, 293.15, 298.15, 303.15, 308.15])
    ls = analyze_transition_state_landscape(
        t_e, eyring_rate(t_e, 26000.0, -45.0), eyring_rate(t_e, 66000.0, -78.0)
    )
    lig_m = np.logspace(-10, -5, 16)
    mst = fit_mst_morrison(lig_m, simulate_mst_dose_response(lig_m, 2e-8, 1.8e-8), target_conc_m=2e-8)
    print(
        f"Eyring dH_eq={j_to_kcal(ls.dh_eq_j_mol):.2f} kcal/mol | "
        f"MST Kd={format_concentration(mst.kd_m)}"
    )


if __name__ == "__main__":
    main()
