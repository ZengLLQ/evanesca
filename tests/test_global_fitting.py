"""Tests for global nonlinear fitting, FIM stats, model selection, and profile likelihood."""

from __future__ import annotations

import numpy as np

from evanesca.binding_models import SensorgramTrace, build_mck_injections, build_sck_injections
from evanesca.global_fitting import compare_binding_models, compute_profile_likelihood, fit_global_kinetics
from evanesca.sensorgram_dsp import ArtifactConfig, double_reference, synthesize_noisy_sensorgrams


def test_global_fit_recovers_1to1_mck_and_sck() -> None:
    times, steps = build_mck_injections(
        [5e-9, 2e-8, 8e-8, 3.2e-7], t_assoc_s=100.0, t_dissoc_s=150.0, n_points=130
    )
    raw, blank = synthesize_noisy_sensorgrams(
        "langmuir_1to1",
        [6.0e5, 3.0e-3, 120.0],
        times,
        steps,
        ArtifactConfig(white_noise_ru=0.2, pink_noise_ru=0.05, seed=21),
    )
    clean = double_reference(raw, blank)
    fit = fit_global_kinetics(clean, "langmuir_1to1", n_starts=3, seed=21)
    assert fit.success
    assert abs(fit.params["ka"] - 6.0e5) / 6.0e5 < 0.06
    assert abs(fit.params["kd"] - 3.0e-3) / 3.0e-3 < 0.06
    assert abs(fit.params["r_max"] - 120.0) / 120.0 < 0.04
    assert fit.diagnostics.r_squared > 0.998
    assert 1.3 < fit.diagnostics.durbin_watson < 2.7
    assert fit.fim_condition_number < 1e4

    # Single-Cycle Kinetics (SCK) recovery
    t_sck, st_sck = build_sck_injections(
        [5e-9, 2e-8, 8e-8, 3.2e-7], t_assoc_s=70.0, t_final_dissoc_s=180.0, dt_s=2.0
    )
    raw_s, bl_s = synthesize_noisy_sensorgrams(
        "langmuir_1to1",
        [5.0e5, 2.5e-3, 100.0],
        t_sck,
        [st_sck],
        ArtifactConfig(white_noise_ru=0.2, pink_noise_ru=0.0, seed=5),
    )
    fit_sck = fit_global_kinetics(double_reference(raw_s, bl_s), "langmuir_1to1", n_starts=3, seed=5)
    assert abs(fit_sck.params["ka"] - 5.0e5) / 5.0e5 < 0.08
    assert abs(fit_sck.params["kd"] - 2.5e-3) / 2.5e-3 < 0.08


def test_model_selection_prefers_two_state_and_detects_mtl() -> None:
    times, steps = build_mck_injections(
        [1e-8, 4e-8, 1.6e-7, 6.4e-7], t_assoc_s=120.0, t_dissoc_s=180.0, n_points=110
    )
    raw, blank = synthesize_noisy_sensorgrams(
        "two_state",
        [5e5, 5e-3, 3e-2, 1.5e-3, 100.0],
        times,
        steps,
        ArtifactConfig(white_noise_ru=0.15, pink_noise_ru=0.0, seed=9),
    )
    rep = compare_binding_models(
        double_reference(raw, blank), ("langmuir_1to1", "two_state"), n_starts=3, seed=9
    )
    assert rep.best_mechanism == "two_state"
    assert rep.akaike_weights["two_state"] > 0.95

    raw_m, bl_m = synthesize_noisy_sensorgrams(
        "langmuir_mtl",
        [2e6, 2e-3, 120.0, 5e6],
        times,
        steps,
        ArtifactConfig(white_noise_ru=0.12, pink_noise_ru=0.0, seed=14),
    )
    rep_m = compare_binding_models(
        double_reference(raw_m, bl_m), ("langmuir_1to1", "langmuir_mtl"), n_starts=3, seed=14
    )
    assert rep_m.best_mechanism == "langmuir_mtl"
    assert rep_m.mtl_f_test_pvalue is not None and rep_m.mtl_f_test_pvalue < 1e-4


def test_profile_likelihood_identifiable_vs_non_identifiable() -> None:
    times, steps = build_mck_injections([1e-8, 4e-8, 1.6e-7], t_assoc_s=90.0, t_dissoc_s=120.0, n_points=100)
    raw, blank = synthesize_noisy_sensorgrams(
        "langmuir_1to1",
        [5e5, 3e-3, 100.0],
        times,
        steps,
        ArtifactConfig(white_noise_ru=0.25, pink_noise_ru=0.0, seed=17),
    )
    clean = double_reference(raw, blank)
    fit = fit_global_kinetics(clean, "langmuir_1to1", sigma_ru=0.25, n_starts=3, seed=17)
    prof = compute_profile_likelihood(clean, fit, "ka", span_decades=0.15, n_grid=11)
    assert prof.status == "identifiable"
    assert prof.ci95_low is not None and prof.ci95_high is not None
    assert prof.ci95_low < fit.params["ka"] < prof.ci95_high

    # Flat zero-signal trace makes ka practically/structurally non-identifiable
    zero_trace = [
        SensorgramTrace(
            "z", times, np.random.default_rng(1).normal(0.0, 0.5, len(times)), steps[0], 1e-8
        )
    ]
    fit_z = fit_global_kinetics(zero_trace, "langmuir_1to1", sigma_ru=0.5, n_starts=2, seed=1)
    prof_z = compute_profile_likelihood(zero_trace, fit_z, "ka", span_decades=0.4, n_grid=9)
    assert prof_z.status in ("practically_non_identifiable", "structurally_non_identifiable")
