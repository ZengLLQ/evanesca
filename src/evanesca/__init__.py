"""Evanesca: Label-free biophysical drug discovery simulation suite."""

from .binding_models import (
    InjectionStep,
    SensorgramTrace,
    build_mck_injections,
    build_sck_injections,
    simulate_langmuir_1to1_analytical,
    simulate_mechanism,
    simulate_motulsky_mahan_competitive,
    solve_ternary_equilibrium,
)
from .candidate_triage import build_benchmark_candidate_panel, triage_candidate_panel
from .constants import BiophysicalConditions, T_REF_K
from .eyring_mst import analyze_transition_state_landscape, fit_mst_morrison
from .global_fitting import compare_binding_models, compute_profile_likelihood, fit_global_kinetics
from .itc_calorimetry import (
    ITCProtocol,
    analyze_heat_capacity_series,
    analyze_protonation_linkage,
    fit_itc_competitive,
    fit_itc_single_site,
    simulate_itc_competitive,
    simulate_itc_single_site,
)
from .microfluidics import FlowCellConfig, simulate_microfluidic_flow_cell
from .optimal_design import optimize_itc_schedule, optimize_spr_design
from .sensitivity_uq import compute_sobol_jansen, verify_thermodynamic_cycle_closure
from .sensorgram_dsp import ArtifactConfig, double_reference, synthesize_noisy_sensorgrams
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
    fit_chevron_plot,
)
from .wave_optics import simulate_bli_interferogram, simulate_spr_angular_scan

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ArtifactConfig",
    "BiophysicalConditions",
    "FlowCellConfig",
    "ITCProtocol",
    "InjectionStep",
    "PKConfig",
    "SensorgramTrace",
    "T_REF_K",
    "TargetParams",
    "analyze_heat_capacity_series",
    "analyze_protein_stability_curve",
    "analyze_protonation_linkage",
    "analyze_transition_state_landscape",
    "brandts_lin_tm",
    "build_benchmark_candidate_panel",
    "build_mck_injections",
    "build_sck_injections",
    "compare_binding_models",
    "compute_profile_likelihood",
    "compute_sobol_jansen",
    "double_reference",
    "evaluate_kinetic_selectivity",
    "fit_brandts_lin_tm_shift",
    "fit_chevron_plot",
    "fit_global_kinetics",
    "fit_itc_competitive",
    "fit_itc_single_site",
    "fit_mst_morrison",
    "optimize_itc_schedule",
    "optimize_spr_design",
    "simulate_bli_interferogram",
    "simulate_itc_competitive",
    "simulate_itc_single_site",
    "simulate_langmuir_1to1_analytical",
    "simulate_mechanism",
    "simulate_microfluidic_flow_cell",
    "simulate_motulsky_mahan_competitive",
    "simulate_spr_angular_scan",
    "simulate_target_engagement",
    "solve_ternary_equilibrium",
    "synthesize_noisy_sensorgrams",
    "triage_candidate_panel",
    "verify_thermodynamic_cycle_closure",
]
