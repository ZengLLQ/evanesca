"""Tests for sensorgram DSP, double referencing, despiking, and steady-state checks."""

from __future__ import annotations

import numpy as np

from evanesca.binding_models import build_mck_injections, simulate_langmuir_1to1_analytical
from evanesca.sensorgram_dsp import (
    ArtifactConfig,
    analyze_kobs_linearity,
    apply_solvent_correction,
    despike_hampel,
    detrend_baseline,
    double_reference,
    fit_steady_state_isotherm,
    smooth_savitzky_golay,
    synthesize_noisy_sensorgrams,
)


def test_double_referencing_removes_bulk_nsb_and_drift() -> None:
    concs = [1e-8, 5e-8, 2e-7]
    times, steps = build_mck_injections(concs, t_assoc_s=100.0, t_dissoc_s=100.0, n_points=120)
    raw, blank = synthesize_noisy_sensorgrams(
        "langmuir_1to1",
        [5e5, 2e-3, 100.0],
        times,
        steps,
        ArtifactConfig(
            white_noise_ru=0.0,
            pink_noise_ru=0.0,
            drift_ru_per_s=0.05,
            bulk_offset_ru=45.0,
            bulk_jump_ru_per_uM=20.0,
            nsb_ru_per_uM=15.0,
            seed=3,
        ),
    )
    cleaned = double_reference(raw, blank)
    truth = simulate_langmuir_1to1_analytical(times, steps[1], 5e5, 2e-3, 100.0)
    assert float(np.max(np.abs(cleaned[1].response_ru - truth))) < 1e-10


def test_hampel_despiking_savgol_detrend_and_solvent_correction() -> None:
    t = np.linspace(0.0, 100.0, 101)
    y = 2.0 + 0.05 * t + np.sin(0.1 * t)
    y_spiky = y.copy()
    y_spiky[[20, 55, 80]] += np.array([40.0, -35.0, 50.0])
    y_clean, n_rep = despike_hampel(y_spiky, window_half=4, n_sigma=4.0)
    assert n_rep >= 3
    assert float(np.max(np.abs(y_clean - y))) < 1.0

    ys = smooth_savitzky_golay(np.sin(t * 0.1), window_length=11, polyorder=3, deriv=1, delta=1.0)
    assert abs(float(ys[50]) - 0.1 * np.cos(5.0)) < 5e-4

    lin_drift = 0.04 * t + 3.0
    detr, slope, intercept = detrend_baseline(t, lin_drift, pre_inj_end_s=20.0, post_dissoc_start_s=80.0)
    assert abs(slope - 0.04) < 1e-10 and abs(intercept - 3.0) < 1e-10
    assert float(np.max(np.abs(detr))) < 1e-10

    ref_cal = np.array([100.0, 200.0, 300.0, 400.0])
    diff_cal = 0.05 * ref_cal + 1e-4 * (ref_cal**2)
    sample_obs = 50.0 + diff_cal
    corr = apply_solvent_correction(sample_obs, ref_cal, diff_cal, ref_cal)
    assert float(np.max(np.abs(corr - 50.0))) < 1e-10


def test_steady_state_isotherm_and_kobs_linearity() -> None:
    concs = np.array([2e-9, 8e-9, 3.2e-8, 1.28e-7, 5.12e-7])
    kd_true = 4.0e-8
    req = 120.0 * concs / (kd_true + concs)
    ss = fit_steady_state_isotherm(concs, req)
    assert abs(ss.kd_langmuir_m - kd_true) / kd_true < 1e-4
    assert abs(ss.hill_slope - 1.0) < 1e-3
    assert ss.r_squared > 0.9999

    times, steps = build_mck_injections(
        [1e-8, 3e-8, 9e-8, 2.7e-7], t_assoc_s=150.0, t_dissoc_s=60.0, n_points=180
    )
    raw, blank = synthesize_noisy_sensorgrams(
        "langmuir_1to1",
        [5e5, 3e-3, 100.0],
        times,
        steps,
        ArtifactConfig(
            white_noise_ru=0.05,
            pink_noise_ru=0.0,
            drift_ru_per_s=0.0,
            bulk_offset_ru=0.0,
            nsb_ru_per_uM=0.0,
        ),
    )
    kres = analyze_kobs_linearity(double_reference(raw, blank))
    assert kres.r_squared > 0.999
    assert abs(kres.ka_est - 5e5) / 5e5 < 0.03
    assert abs(kres.kd_est - 3e-3) / 3e-3 < 0.05
