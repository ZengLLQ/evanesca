"""Example 02: Global sensorgram fitting, AICc model selection, and profile likelihood."""

from __future__ import annotations

from evanesca.ascii_viz import plot_profile_likelihood, plot_sensorgrams
from evanesca.binding_models import SensorgramTrace, build_mck_injections, solve_ternary_equilibrium
from evanesca.constants import format_concentration, format_duration
from evanesca.global_fitting import compare_binding_models, compute_profile_likelihood
from evanesca.sensorgram_dsp import (
    ArtifactConfig,
    despike_hampel,
    double_reference,
    synthesize_noisy_sensorgrams,
)

import numpy as np


def main() -> None:
    concs = [1e-8, 4e-8, 1.6e-7, 6.4e-7]
    times, steps = build_mck_injections(concs, t_assoc_s=120.0, t_dissoc_s=180.0, n_points=130)
    raw, blank = synthesize_noisy_sensorgrams(
        "two_state",
        [5.0e5, 6.0e-3, 2.5e-2, 1.5e-3, 100.0],
        times,
        steps,
        ArtifactConfig(
            white_noise_ru=0.2, pink_noise_ru=0.08, spike_count=2, spike_amplitude_ru=25.0, seed=42
        ),
    )
    cleaned = double_reference(raw, blank)
    despiked = []
    removed = 0
    for tr in cleaned:
        yc, n_sp = despike_hampel(tr.response_ru)
        removed += n_sp
        despiked.append(SensorgramTrace(tr.label, tr.times_s, yc, tr.injections, tr.concentration_m))

    rep = compare_binding_models(
        despiked, ("langmuir_1to1", "langmuir_mtl", "two_state"), n_starts=3, seed=42
    )
    best = rep.fits[rep.best_mechanism]
    print(plot_sensorgrams(times, [t.response_ru for t in despiked], best, [t.label for t in despiked]))
    print(
        f"Spikes removed: {removed} | Winner: {rep.best_mechanism} "
        f"(w={rep.akaike_weights[rep.best_mechanism]:.4f}) | "
        f"Kd={format_concentration(best.summary.kd_m)} | tau={format_duration(best.summary.residence_time_s)}"
    )
    print(f"Recommendation: {rep.recommendation}")
    prof = compute_profile_likelihood(despiked, best, "ka1" if "ka1" in best.param_names else "ka", n_grid=13)
    print(plot_profile_likelihood(prof))

    # Also illustrate PROTAC ternary cooperativity & hook effect
    protac = np.logspace(-11, -4, 70)
    tern = solve_ternary_equilibrium(protac, 1e-7, 1e-7, 5e-8, 8e-8, alpha_cooperativity=14.0)
    print(
        f"\nPROTAC ternary peak={tern.peak_ternary_m * 1e9:.2f} nM at "
        f"{format_concentration(tern.peak_protac_m)} | "
        f"cycle_err={tern.cycle_closure_rel_err:.2e}"
    )


if __name__ == "__main__":
    main()
