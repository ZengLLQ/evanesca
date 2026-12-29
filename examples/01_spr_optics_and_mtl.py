"""Example 01: Kretschmann gold SPR optics, BLI fringes, and 2D microfluidic MTL."""

from __future__ import annotations

from evanesca.ascii_viz import plot_depletion_heatmap, plot_spr_angular_dip
from evanesca.microfluidics import FlowCellConfig, simulate_microfluidic_flow_cell
from evanesca.wave_optics import (
    build_kretschmann_stack,
    compute_bulk_ri_sensitivity,
    ru_to_adlayer_thickness_nm,
    simulate_bli_interferogram,
    simulate_spr_angular_scan,
)


def main() -> None:
    base_stack = build_kretschmann_stack(wavelength_nm=760.0, gold_thickness_nm=50.0, protein_nm=0.0)
    prot_nm = ru_to_adlayer_thickness_nm(3200.0)
    bound_stack = build_kretschmann_stack(wavelength_nm=760.0, gold_thickness_nm=50.0, protein_nm=prot_nm)

    s_base = simulate_spr_angular_scan(wavelength_nm=760.0, num_points=241, layers=base_stack)
    s_bound = simulate_spr_angular_scan(wavelength_nm=760.0, num_points=241, layers=bound_stack)
    sens, shift_1k = compute_bulk_ri_sensitivity(wavelength_nm=760.0)
    bli = simulate_bli_interferogram(protein_thickness_nm=prot_nm)

    print(plot_spr_angular_dip(s_base, overlay_spec=s_bound))
    shift_deg = s_bound.spr_angle_deg - s_base.spr_angle_deg
    print(
        f"SPR shift for 3200 RU ({prot_nm:.2f} nm): {shift_deg:+.4f} deg | "
        f"S_theta={sens:.1f} deg/RIU | 1000 RU={shift_1k:.4f} deg"
    )
    print(f"BLI spectral shift: {bli.peak_shift_nm:+.2f} nm (est {bli.estimated_ru:.0f} RU)")
    print()

    cfg = FlowCellConfig(
        nx=24, ny=18, flow_rate_ul_min=15.0, ka_m_inv_s_inv=4.0e6, analyte_conc_m=1.2e-7
    )
    mf = simulate_microfluidic_flow_cell(cfg, t_assoc_s=15.0, t_dissoc_s=10.0, dt_s=0.5)
    print(plot_depletion_heatmap(mf))
    print(
        f"Re={mf.numbers.reynolds:.3f}, Pe_H={mf.numbers.peclet_height:.1f}, "
        f"Da={mf.numbers.damkohler:.2f} ({mf.numbers.regime}), mass_err={mf.mass_balance_rel_err:.2e}"
    )


if __name__ == "__main__":
    main()
