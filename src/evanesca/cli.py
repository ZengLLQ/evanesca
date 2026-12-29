"""Headless argparse CLI for Evanesca (strict 7-bit ASCII output)."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from .ascii_viz import (
    plot_depletion_heatmap,
    plot_isoaffinity_map,
    plot_itc_thermogram,
    plot_pareto_table,
    plot_profile_likelihood,
    plot_sensorgrams,
    plot_sobol_bars,
    plot_spr_angular_dip,
    plot_target_occupancy,
    plot_thermal_shift,
)
from .benchmarks import format_benchmark_table, run_all_benchmarks
from .constants import format_concentration, format_duration, j_to_kcal
from .io_formats import write_json_report
from .workflows import (
    run_campaign_workflow,
    run_design_and_uq_workflow,
    run_dsf_workflow,
    run_itc_workflow,
    run_microfluidics_study,
    run_optics_study,
    run_pkpd_workflow,
    run_spr_fitting_workflow,
)


def _emit(text: str) -> None:
    """Print strictly 7-bit ASCII to stdout regardless of OS locale."""
    print(text.encode("ascii", errors="replace").decode("ascii"))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evanesca",
        description="Label-free biophysical drug discovery simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_opt = sub.add_parser("optics", help="Kretschmann SPR Abeles TMM & BLI interferometry.")
    p_opt.add_argument("--wavelength", type=float, default=760.0)
    p_opt.add_argument("--points", type=int, default=241)
    p_opt.add_argument("--protein-ru", type=float, default=2500.0)
    p_opt.add_argument("--json-out", type=str, default=None)

    p_mf = sub.add_parser("microfluidics", help="2D Poiseuille laminar flow-cell PDE solver.")
    p_mf.add_argument("--nx", type=int, default=24)
    p_mf.add_argument("--ny", type=int, default=18)
    p_mf.add_argument("--flow-rate", type=float, default=30.0)
    p_mf.add_argument("--ka", type=float, default=2.0e6)
    p_mf.add_argument("--t-end", type=float, default=24.0)
    p_mf.add_argument("--json-out", type=str, default=None)

    p_fit = sub.add_parser("fit", help="Global sensorgram fitting, model selection, and profile likelihood.")
    p_fit.add_argument(
        "--mechanism", choices=["langmuir_1to1", "langmuir_mtl", "two_state"], default="two_state"
    )
    p_fit.add_argument("--seed", type=int, default=42)
    p_fit.add_argument("--no-profile", action="store_true")
    p_fit.add_argument("--json-out", type=str, default=None)

    p_itc = sub.add_parser("itc", help="ITC Tian deconvolution, Wiseman/competitive fit, linkage, and dCp.")
    p_itc.add_argument("--mode", choices=["single_site", "competitive"], default="single_site")
    p_itc.add_argument("--seed", type=int, default=42)
    p_itc.add_argument("--json-out", type=str, default=None)

    p_dsf = sub.add_parser("dsf", help="nanoDSF melting, Brandts-Lin Tm-shift, LEM, and Chevron kinetics.")
    p_dsf.add_argument("--mode", choices=["brandts_lin", "chevron"], default="brandts_lin")
    p_dsf.add_argument("--seed", type=int, default=42)
    p_dsf.add_argument("--json-out", type=str, default=None)

    p_pk = sub.add_parser("pkpd", help="Eyring transition-state barriers, MST, and residence-time PK/PD.")
    p_pk.add_argument("--seed", type=int, default=42)
    p_pk.add_argument("--json-out", type=str, default=None)

    p_des = sub.add_parser("design", help="D-optimal SPR/ITC assay design and Sobol UQ.")
    p_des.add_argument("--assay", choices=["spr", "itc"], default="spr")
    p_des.add_argument("--seed", type=int, default=42)
    p_des.add_argument("--json-out", type=str, default=None)

    p_cmp = sub.add_parser("campaign", help="Multi-assay candidate triage & cycle closure.")
    p_cmp.add_argument("--seed", type=int, default=42)
    p_cmp.add_argument("--json-out", type=str, default=None)

    p_bm = sub.add_parser("benchmark", help="Run all 12 quantitative verification benchmarks.")
    p_bm.add_argument("--json-out", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit status code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    cmd = str(args.command)

    if cmd == "optics":
        out = run_optics_study(args.wavelength, args.points, args.protein_ru)
        _emit(plot_spr_angular_dip(out["baseline"], overlay_spec=out["bound"]))
        _emit(
            f"Bulk sensitivity: {out['sensitivity_deg_per_riu']:.2f} deg/RIU | "
            f"1000 RU shift: {out['shift_deg_per_1000_ru']:.4f} deg | "
            f"l_p={out['baseline'].penetration_depth_nm:.1f} nm | "
            f"BLI dLambda={out['bli'].peak_shift_nm:.2f} nm"
        )
        if args.json_out:
            write_json_report(
                args.json_out,
                {
                    "spr_angle_baseline_deg": out["baseline"].spr_angle_deg,
                    "spr_angle_bound_deg": out["bound"].spr_angle_deg,
                    "fwhm_deg": out["baseline"].fwhm_deg,
                    "sensitivity_deg_per_riu": out["sensitivity_deg_per_riu"],
                    "bli_peak_shift_nm": out["bli"].peak_shift_nm,
                },
            )
        return 0

    if cmd == "microfluidics":
        res = run_microfluidics_study(args.nx, args.ny, args.flow_rate, args.ka, args.t_end)
        _emit(plot_depletion_heatmap(res))
        _emit(
            f"Re={res.numbers.reynolds:.3f} | Pe_H={res.numbers.peclet_height:.1f} | "
            f"Da={res.numbers.damkohler:.3f} ({res.numbers.regime}) | "
            f"k_m={res.numbers.leveque_km_m_s:.3e} m/s | "
            f"mass_bal_err={res.mass_balance_rel_err:.2e}"
        )
        if args.json_out:
            write_json_report(
                args.json_out,
                {
                    "damkohler": res.numbers.damkohler,
                    "regime": res.numbers.regime,
                    "mass_balance_rel_err": res.mass_balance_rel_err,
                    "final_ru": float(res.sensorgram_ru[-1]),
                },
            )
        return 0

    if cmd == "fit":
        out = run_spr_fitting_workflow(args.mechanism, args.seed, run_profile=not args.no_profile)
        comp = out["comparison"]
        best = comp.fits[comp.best_mechanism]
        _emit(
            plot_sensorgrams(
                out["traces"][0].times_s,
                [t.response_ru for t in out["traces"]],
                fit_result=best,
                labels=[t.label for t in out["traces"]],
            )
        )
        w_str = {k: round(v, 3) for k, v in comp.akaike_weights.items()}
        _emit(
            f"Selected: {comp.best_mechanism} | spikes_removed={out['spikes_removed']} | "
            f"Kd={format_concentration(best.summary.kd_m)} | "
            f"tau={format_duration(best.summary.residence_time_s)} | "
            f"AICc weights={w_str}"
        )
        _emit(f"Recommendation: {comp.recommendation}")
        if out["profile"] is not None:
            _emit(plot_profile_likelihood(out["profile"]))
        if args.json_out:
            write_json_report(
                args.json_out,
                {
                    "best_mechanism": comp.best_mechanism,
                    "akaike_weights": comp.akaike_weights,
                    "params": best.params,
                    "kd_m": best.summary.kd_m,
                    "residence_time_s": best.summary.residence_time_s,
                },
            )
        return 0

    if cmd == "itc":
        out = run_itc_workflow(args.mode, args.seed)
        _emit(plot_itc_thermogram(out["isotherm"], out.get("thermogram")))
        if args.mode == "competitive":
            cf = out["competitive_fit"]
            _emit(
                f"Competitive displacement recovery: Kd={format_concentration(cf['kd_m'])} | "
                f"dH={j_to_kcal(cf['dh_j_mol']):.2f} kcal/mol | RMSE={cf['rmse_j_mol']:.1f} J/mol"
            )
            payload = cf
        else:
            fit = out["fit"]
            lk = out["linkage"]
            dcp = out["dcp"]
            _emit(
                f"Wiseman fit: n={fit.stoichiometry_n:.3f} | Kd={format_concentration(fit.kd_m)} "
                f"(c={fit.wiseman_c:.1f}, {fit.c_status}) | dH={j_to_kcal(fit.dh_j_mol):.2f} kcal/mol | "
                f"LE={fit.ligand_efficiency_kcal_ha:.3f} kcal/mol/HA"
            )
            _emit(
                f"Proton linkage: n_H={lk.n_protons:+.2f} ({lk.interpretation}) | "
                f"dCp={dcp.dcp_j_mol_k:.1f} J/(mol*K) (~{dcp.est_buried_apolar_sasa_a2:.0f} A^2 apolar SASA)"
            )
            payload = {
                "kd_m": fit.kd_m,
                "dh_j_mol": fit.dh_j_mol,
                "n_protons": lk.n_protons,
                "dcp": dcp.dcp_j_mol_k,
            }
        if args.json_out:
            write_json_report(args.json_out, payload)
        return 0

    if cmd == "dsf":
        out = run_dsf_workflow(args.mode, args.seed)
        _emit(plot_thermal_shift(out["apo_curve"], out["bound_curve"]))
        bl = out["brandts_lin"]
        st = out["stability"]
        ch = out["chevron"]
        _emit(
            f"Brandts-Lin Kd(298 K)={format_concentration(bl.kd_at_tref_m)} | "
            f"Ts={st.t_max_stability_k - 273.15:.1f} C | "
            f"Tc={st.tm_cold_k - 273.15 if st.tm_cold_k else float('nan'):.1f} C"
        )
        _emit(
            f"LEM dG0={j_to_kcal(out['lem'].dg_zero_j_mol):.2f} kcal/mol (Cm={out['lem'].cm_m:.2f} M) | "
            f"Chevron beta_T={ch.tanford_beta_t:.3f} (rollover={ch.rollover_detected})"
        )
        if args.json_out:
            write_json_report(
                args.json_out,
                {"kd_298k_m": bl.kd_at_tref_m, "cm_m": out["lem"].cm_m, "beta_t": ch.tanford_beta_t},
            )
        return 0

    if cmd == "pkpd":
        out = run_pkpd_workflow(args.seed)
        te = out["target_engagement"]
        ls = out["landscape"]
        mst = out["mst"]
        sel = out["selectivity"]
        _emit(plot_target_occupancy(te))
        _emit(
            f"Eyring dH_eq={j_to_kcal(ls.dh_eq_j_mol):.2f} kcal/mol | "
            f"MST Kd={format_concentration(mst.kd_m)} (SNR={mst.signal_to_noise:.1f}) | "
            f"KSI={sel.ksi_ratio:.1f} | PK mass err={te.pk_mass_balance_rel_err:.2e}"
        )
        if args.json_out:
            write_json_report(
                args.json_out,
                {
                    "residence_time_gain": te.residence_time_gain_ratio,
                    "trough_to_last": te.trough_occupancy_last_dose,
                    "ksi_ratio": sel.ksi_ratio,
                    "mst_kd_m": mst.kd_m,
                },
            )
        return 0

    if cmd == "design":
        out = run_design_and_uq_workflow(args.assay, args.seed)
        _emit(out["spr_design"].recommendation)
        _emit(
            f"ITC logdet(FIM): uniform={out['itc_logdet_uniform']:.2f} -> "
            f"clustered={out['itc_logdet_clustered']:.2f}"
        )
        _emit(plot_sobol_bars(out["sobol"]))
        mc = out["mc_tau"]
        _emit(f"MC tau 90% CI: [{mc.q05:.2f}, {mc.q50:.2f}, {mc.q95:.2f}] h")
        if args.json_out:
            write_json_report(
                args.json_out,
                {
                    "d_efficiency_ratio": out["spr_design"].d_efficiency_ratio,
                    "itc_logdet_gain": out["itc_logdet_clustered"] - out["itc_logdet_uniform"],
                    "sobol_s1": out["sobol"].s1,
                    "sobol_st": out["sobol"].st,
                },
            )
        return 0

    if cmd == "campaign":
        out = run_campaign_workflow(args.seed)
        _emit(plot_isoaffinity_map(out["scored"]))
        _emit("")
        _emit(plot_pareto_table(out["scored"]))
        cl = out["cycle_closure"]
        _emit(
            f"Cycle closure all_passed={cl.all_passed} | max_dG_spread={cl.max_dg_spread_kj_mol:.2f} kJ/mol"
        )
        if args.json_out:
            write_json_report(
                args.json_out,
                {
                    "top_candidate": out["scored"][0].profile.name,
                    "cycle_closure_passed": cl.all_passed,
                    "max_dg_spread_kj_mol": cl.max_dg_spread_kj_mol,
                },
            )
        return 0

    if cmd == "benchmark":
        items = run_all_benchmarks()
        _emit(format_benchmark_table(items))
        if args.json_out:
            write_json_report(
                args.json_out,
                {"benchmarks": [it.__dict__ for it in items]},
            )
        return 0 if all(it.passed for it in items) else 1

    parser.error(f"Unhandled command: {cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
