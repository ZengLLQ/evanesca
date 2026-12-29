"""Sensorgram signal processing, synthetic artifact injection, and double referencing.

Implements the standard Biacore/Octet preprocessing pipeline required before
global nonlinear regression:

1. Realistic instrument artifact synthesis (DMSO bulk refractive-index mismatch,
   linear/exponential baseline drift, Taylor-Aris injection mixing lag, non-specific
   binding to reference dextran, white + 1/f pink noise, and air-bubble spikes).
2. Double referencing (reference flow-cell subtraction + blank-buffer subtraction).
3. Hampel/MAD spike rejection, Savitzky-Golay smoothing and derivatives, and
   automatic baseline-drift correction.
4. Diagnostic equilibrium steady-state Langmuir/Hill isotherm fitting and
   linearized ``k_obs`` vs ``[A]`` slope/intercept cross-validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from .binding_models import (
    InjectionStep,
    MechanismName,
    SensorgramTrace,
    simulate_mechanism,
)
from .constants import EPS_SAFE, ValidationError, require_finite_array, require_positive


@dataclass(frozen=True)
class ArtifactConfig:
    """Instrument noise and physical artifact configuration for synthetic telemetry."""

    white_noise_ru: float = 0.25
    pink_noise_ru: float = 0.15
    drift_ru_per_s: float = 0.008
    bulk_jump_ru_per_uM: float = 0.0
    bulk_offset_ru: float = 12.0
    nsb_ru_per_uM: float = 8.0
    mixing_lag_s: float = 0.0
    spike_count: int = 0
    spike_amplitude_ru: float = 25.0
    seed: int = 42


@dataclass(frozen=True)
class SteadyStateResult:
    """Equilibrium affinity and Hill-slope diagnostic from plateau responses."""

    concentrations_m: np.ndarray
    r_eq_ru: np.ndarray
    kd_langmuir_m: float
    r_max_ru: float
    hill_slope: float
    r_squared: float


@dataclass(frozen=True)
class KobsLinearResult:
    """Pseudo-first-order ``k_obs = k_a [A] + k_d`` diagnostic regression."""

    concentrations_m: np.ndarray
    k_obs_s_inv: np.ndarray
    ka_est: float
    kd_est: float
    kd_eq_est_m: float
    r_squared: float


def _generate_pink_noise(n_points: int, rms_ru: float, rng: np.random.Generator) -> np.ndarray:
    """Generate 1/f spectral noise scaled to exact target RMS amplitude."""
    if rms_ru <= 0.0 or n_points < 4:
        return np.zeros(n_points, dtype=np.float64)
    white = rng.normal(0.0, 1.0, size=n_points)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_points)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(np.maximum(freqs[1:], 1e-6))
    scale[0] = 0.0
    colored = np.fft.irfft(spec * scale, n=n_points)
    std = float(np.std(colored))
    if std < EPS_SAFE:
        return np.zeros(n_points, dtype=np.float64)
    return np.asarray((colored / std) * rms_ru, dtype=np.float64)


def _apply_mixing_lag(times_s: np.ndarray, signal: np.ndarray, tau_s: float) -> np.ndarray:
    """Apply first-order Taylor-Aris flow-cell mixing filter with time constant ``tau_s``."""
    if tau_s <= 1e-6:
        return signal.copy()
    out = np.empty_like(signal)
    out[0] = signal[0]
    for i in range(1, len(times_s)):
        dt = float(times_s[i] - times_s[i - 1])
        alpha = float(1.0 - np.exp(-dt / tau_s))
        out[i] = out[i - 1] + alpha * (signal[i] - out[i - 1])
    return out


def synthesize_noisy_sensorgrams(
    mechanism: MechanismName,
    params: Sequence[float],
    times_s: np.ndarray,
    injections_per_cycle: Sequence[tuple[InjectionStep, ...]],
    artifacts: ArtifactConfig | None = None,
    include_blank: bool = True,
) -> tuple[list[SensorgramTrace], SensorgramTrace | None]:
    """Generate realistic multi-cycle (or single-cycle) raw active + reference traces.

    Both the active flow cell and reference flow cell receive identical bulk
    solvent jumps, shared non-specific binding (NSB), and instrument baseline
    drift, plus independent noise and optional air-bubble spike glitches so
    downstream double referencing can be tested end-to-end.
    """
    cfg = ArtifactConfig() if artifacts is None else artifacts
    rng = np.random.default_rng(cfg.seed)
    traces: list[SensorgramTrace] = []

    def _make_trace(label: str, steps: tuple[InjectionStep, ...], conc_meta: float) -> SensorgramTrace:
        clean = simulate_mechanism(mechanism, times_s, steps, params)
        # Compute bulk jump & NSB proportional to instantaneous analyte concentration
        c_profile = np.array([sum(s.conc_m for s in steps if s.t_start_s <= t < s.t_end_s) for t in times_s])
        inj_mask = (c_profile > 0.0).astype(np.float64)
        bulk = cfg.bulk_offset_ru * inj_mask + cfg.bulk_jump_ru_per_uM * (c_profile * 1e6)
        nsb = cfg.nsb_ru_per_uM * (c_profile * 1e6)
        drift = cfg.drift_ru_per_s * (times_s - times_s[0])

        clean_lag = _apply_mixing_lag(times_s, clean, cfg.mixing_lag_s)
        bulk_lag = _apply_mixing_lag(times_s, bulk, cfg.mixing_lag_s)
        active = (
            clean_lag
            + bulk_lag
            + nsb
            + drift
            + rng.normal(0.0, cfg.white_noise_ru, size=len(times_s))
            + _generate_pink_noise(len(times_s), cfg.pink_noise_ru, rng)
        )
        reference = (
            bulk_lag
            + nsb
            + drift
            + rng.normal(0.0, 0.5 * cfg.white_noise_ru, size=len(times_s))
            + _generate_pink_noise(len(times_s), 0.5 * cfg.pink_noise_ru, rng)
        )
        if cfg.spike_count > 0 and len(times_s) > 10:
            pool = np.arange(3, len(times_s) - 3)
            k_sp = min(cfg.spike_count, len(times_s) - 6)
            idxs = rng.choice(pool, size=k_sp, replace=False)
            signs = rng.choice(np.array([-1.0, 1.0]), size=len(idxs))
            active[idxs] += signs * cfg.spike_amplitude_ru

        return SensorgramTrace(
            label=label,
            times_s=times_s.copy(),
            response_ru=active,
            injections=steps,
            concentration_m=conc_meta,
            reference_ru=reference,
        )

    for idx, steps in enumerate(injections_per_cycle):
        c_max = max((s.conc_m for s in steps), default=0.0)
        lbl = f"cycle_{idx + 1}_{c_max * 1e9:.3g}nM"
        traces.append(_make_trace(lbl, steps, c_max))

    blank_trace: SensorgramTrace | None = None
    if include_blank and len(injections_per_cycle) > 0:
        template_steps = tuple(InjectionStep(0.0, s.t_start_s, s.t_end_s) for s in injections_per_cycle[0])
        blank_trace = _make_trace("blank_buffer", template_steps, 0.0)
    return traces, blank_trace


def double_reference(
    traces: Sequence[SensorgramTrace],
    blank_trace: SensorgramTrace | None = None,
) -> list[SensorgramTrace]:
    """Perform Biacore-standard double referencing on raw sensorgram traces.

    Step 1 subtracts the reference channel (eliminating bulk RI shift and NSB).
    Step 2 subtracts the reference-subtracted blank buffer cycle (eliminating
    systematic injection valve transients and residual baseline drift).
    """
    blank_sub: np.ndarray | None = None
    if blank_trace is not None:
        blank_sub = (
            blank_trace.response_ru - blank_trace.reference_ru
            if blank_trace.reference_ru is not None
            else blank_trace.response_ru
        )

    cleaned: list[SensorgramTrace] = []
    for tr in traces:
        y = tr.response_ru - tr.reference_ru if tr.reference_ru is not None else tr.response_ru.copy()
        if blank_sub is not None:
            if blank_sub.shape != y.shape:
                y = y - np.interp(tr.times_s, blank_trace.times_s, blank_sub)  # type: ignore[union-attr]
            else:
                y = y - blank_sub
        cleaned.append(
            SensorgramTrace(
                label=tr.label,
                times_s=tr.times_s.copy(),
                response_ru=y,
                injections=tr.injections,
                concentration_m=tr.concentration_m,
                reference_ru=None,
            )
        )
    return cleaned


def despike_hampel(signal: np.ndarray, window_half: int = 4, n_sigma: float = 4.5) -> tuple[np.ndarray, int]:
    """Detect and replace transient air-bubble spikes using a rolling Hampel MAD filter."""
    y = require_finite_array(signal, "signal", min_len=3).copy()
    if window_half < 1:
        raise ValidationError("window_half must be >= 1.")
    require_positive(n_sigma, "n_sigma")

    n = len(y)
    replaced = 0
    k_mad = 1.4826
    raw = signal.copy()
    for i in range(n):
        lo = max(0, i - window_half)
        hi = min(n, i + window_half + 1)
        med = float(np.median(raw[lo:hi]))
        mad = k_mad * float(np.median(np.abs(raw[lo:hi] - med)))
        if mad < EPS_SAFE:
            # Fallback to local trimmed deviation when neighbors are nearly flat
            neigh = np.delete(raw[lo:hi], i - lo)
            mad = max(float(np.std(neigh)), 0.1)
        if abs(raw[i] - med) > n_sigma * mad:
            y[i] = med
            replaced += 1
    return y, replaced


def smooth_savitzky_golay(
    signal: np.ndarray,
    window_length: int = 11,
    polyorder: int = 3,
    deriv: int = 0,
    delta: float = 1.0,
) -> np.ndarray:
    """Apply Savitzky-Golay polynomial smoothing or derivative estimation."""
    y = require_finite_array(signal, "signal", min_len=5)
    wl = int(window_length)
    if wl % 2 == 0:
        wl += 1
    wl = min(wl, len(y) if len(y) % 2 == 1 else len(y) - 1)
    if wl <= polyorder:
        raise ValidationError(f"window_length ({wl}) must exceed polyorder ({polyorder}).")
    return np.asarray(savgol_filter(y, wl, polyorder, deriv=deriv, delta=delta), dtype=np.float64)


def detrend_baseline(
    times_s: np.ndarray,
    response_ru: np.ndarray,
    pre_inj_end_s: float,
    post_dissoc_start_s: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Subtract linear baseline drift estimated from pre-injection (and optional tail) windows."""
    t = require_finite_array(times_s, "times_s", min_len=4)
    y = require_finite_array(response_ru, "response_ru", min_len=4)
    mask = t <= pre_inj_end_s
    if post_dissoc_start_s is not None:
        mask = mask | (t >= post_dissoc_start_s)
    if int(np.sum(mask)) < 2:
        offset = float(y[0])
        return y - offset, 0.0, offset
    coeffs = np.polyfit(t[mask] - t[0], y[mask], deg=1)
    slope = float(coeffs[0])
    intercept = float(coeffs[1])
    corrected = y - (slope * (t - t[0]) + intercept)
    return corrected, slope, intercept


def apply_solvent_correction(
    sample_ru: np.ndarray,
    calibration_dmso_ref_ru: np.ndarray,
    calibration_diff_ru: np.ndarray,
    measured_ref_shift_ru: np.ndarray,
) -> np.ndarray:
    """Correct bulk DMSO refractive-index mismatch via quadratic calibration curve.

    Follows the standard Biacore solvent-correction method: calibrants span
    e.g. 0.5-1.5% DMSO to map reference-channel shift onto active-minus-reference
    excluded-volume residual offset.
    """
    y = require_finite_array(sample_ru, "sample_ru", min_len=2)
    rx = require_finite_array(calibration_dmso_ref_ru, "calibration_dmso_ref_ru", min_len=3)
    ry = require_finite_array(calibration_diff_ru, "calibration_diff_ru", min_len=3)
    m_ref = require_finite_array(measured_ref_shift_ru, "measured_ref_shift_ru", min_len=2)
    if rx.shape != ry.shape or m_ref.shape != y.shape:
        raise ValidationError("Solvent correction array shapes are inconsistent.")
    deg = min(2, len(rx) - 1)
    poly = np.polyfit(rx, ry, deg=deg)
    return np.asarray(y - np.polyval(poly, m_ref), dtype=np.float64)


def fit_steady_state_isotherm(
    concentrations_m: np.ndarray,
    equilibrium_ru: np.ndarray,
) -> SteadyStateResult:
    """Fit steady-state equilibrium Langmuir and Hill isotherms to plateau responses."""
    concs = require_finite_array(concentrations_m, "concentrations_m", min_len=3)
    req = require_finite_array(equilibrium_ru, "equilibrium_ru", min_len=3)
    if concs.shape != req.shape:
        raise ValidationError("concentrations_m and equilibrium_ru must have equal lengths.")
    pos_mask = concs > 0.0
    c_pos = concs[pos_mask]
    r_pos = req[pos_mask]
    if c_pos.size < 3:
        raise ValidationError("Need at least 3 positive concentrations for steady-state fit.")

    kd0 = float(np.median(c_pos))
    rmax0 = float(max(np.max(r_pos) * 1.15, 1.0))

    def _res_lang(theta: np.ndarray) -> np.ndarray:
        rmax, log_kd = float(theta[0]), float(theta[1])
        kd = 10.0**log_kd
        return np.asarray((rmax * c_pos / (kd + c_pos)) - r_pos, dtype=np.float64)

    sol_l = least_squares(
        _res_lang,
        x0=np.array([rmax0, np.log10(kd0)]),
        bounds=([1e-3, -15.0], [1e7, 0.0]),
    )
    rmax_fit = float(sol_l.x[0])
    kd_fit = float(10.0 ** sol_l.x[1])
    pred_l = rmax_fit * c_pos / (kd_fit + c_pos)
    ss_res = float(np.sum((r_pos - pred_l) ** 2))
    ss_tot = float(np.sum((r_pos - np.mean(r_pos)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, EPS_SAFE)

    def _res_hill(theta: np.ndarray) -> np.ndarray:
        rmax, log_kd, n_h = float(theta[0]), float(theta[1]), float(theta[2])
        kd = 10.0**log_kd
        return np.asarray((rmax * (c_pos**n_h) / (kd**n_h + c_pos**n_h)) - r_pos, dtype=np.float64)

    sol_h = least_squares(
        _res_hill,
        x0=np.array([rmax_fit, np.log10(kd_fit), 1.0]),
        bounds=([1e-3, -15.0, 0.2], [1e7, 0.0, 5.0]),
    )
    hill_slope = float(sol_h.x[2])

    return SteadyStateResult(
        concentrations_m=c_pos,
        r_eq_ru=r_pos,
        kd_langmuir_m=kd_fit,
        r_max_ru=rmax_fit,
        hill_slope=hill_slope,
        r_squared=float(r2),
    )


def analyze_kobs_linearity(traces: Sequence[SensorgramTrace]) -> KobsLinearResult:
    """Fit single exponentials to each association phase and regress k_obs vs [A].

    Strong linearity (``R^2 > 0.99``) supports simple 1:1 Langmuir binding;
    hyperbolic downward curvature indicates conformational selection or MTL,
    while upward curvature suggests induced fit or positive cooperativity.
    """
    concs: list[float] = []
    kobs_list: list[float] = []

    for tr in traces:
        if len(tr.injections) != 1 or tr.injections[0].conc_m <= 0.0:
            continue
        inj = tr.injections[0]
        mask = (tr.times_s >= inj.t_start_s) & (tr.times_s <= inj.t_end_s)
        t_seg = tr.times_s[mask] - inj.t_start_s
        y_seg = tr.response_ru[mask]
        if t_seg.size < 8:
            continue
        y_span = float(max(y_seg[-1] - y_seg[0], 1e-3))

        def _exp_res(theta: np.ndarray) -> np.ndarray:
            r0_v, r_eq, log_k = float(theta[0]), float(theta[1]), float(theta[2])
            k_val = 10.0**log_k
            return np.asarray(r0_v + (r_eq - r0_v) * (1.0 - np.exp(-k_val * t_seg)) - y_seg, dtype=np.float64)

        k0 = 2.0 / max(float(t_seg[-1]), 1.0)
        lo_y = min(float(np.min(y_seg)), 0.0) - 1e4
        hi_y = max(float(np.max(y_seg)), 1.0) * 10.0 + 1e3
        sol = least_squares(
            _exp_res,
            x0=np.array([float(y_seg[0]), float(y_seg[-1] + 0.1 * y_span), np.log10(k0)]),
            bounds=([lo_y, lo_y, -6.0], [hi_y, hi_y, 2.0]),
        )
        concs.append(inj.conc_m)
        kobs_list.append(float(10.0 ** sol.x[2]))

    if len(concs) < 2:
        raise ValidationError("Need at least 2 single-injection traces for k_obs analysis.")
    c_arr = np.asarray(concs, dtype=np.float64)
    k_arr = np.asarray(kobs_list, dtype=np.float64)
    coeffs = np.polyfit(c_arr, k_arr, deg=1)
    ka_est = float(max(coeffs[0], EPS_SAFE))
    kd_est = float(max(coeffs[1], EPS_SAFE))
    pred = ka_est * c_arr + kd_est
    ss_res = float(np.sum((k_arr - pred) ** 2))
    ss_tot = float(np.sum((k_arr - np.mean(k_arr)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, EPS_SAFE)
    return KobsLinearResult(
        concentrations_m=c_arr,
        k_obs_s_inv=k_arr,
        ka_est=ka_est,
        kd_est=kd_est,
        kd_eq_est_m=kd_est / ka_est,
        r_squared=float(r2),
    )
