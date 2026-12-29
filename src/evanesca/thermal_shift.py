"""nanoDSF / DSF thermal-shift stability, Brandts-Lin Kd solver, and Chevron kinetics.

Implements rigorous equilibrium and kinetic protein-stability models used in
early-stage drug discovery and formulation screening:

1. **Gibbs-Helmholtz stability curve** ``dG_u(T)``, locating temperature of
   maximum stability ``T_s`` and cold-denaturation temperature ``T_c``.
2. **Two-state (``N <-> U``)** and **three-state (``N <-> I <-> U``)** thermal
   melting fluorescence curves with linear baselines and Savitzky-Golay first-
   derivative ``T_m`` extraction.
3. **Exact Brandts-Lin (1990) isothermal ligand-binding ``T_m`` shift solver**:
   extracts tight (sub-nanomolar) ``K_D(T_m)`` and extrapolates ``K_D(298 K)``
   from a dose-response panel of thermal denaturation ramps.
4. **Chemical denaturation (Linear Extrapolation Method, LEM)**: extracts
   ``dG_u^0``, ``m``-value, and midpoint ``C_m`` across Urea/GdmCl titrations.
5. **Chevron folding/unfolding kinetics**: extracts ``k_f^0``, ``k_u^0``,
   ``m_f``, ``m_u``, Tanford ``beta_T``, and flags intermediate rollover.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.signal import savgol_filter

from .constants import (
    EPS_SAFE,
    GAS_CONSTANT_J_MOL_K,
    LOG_EXP_CLIP,
    T_REF_K,
    ValidationError,
    require_finite_array,
    require_nonnegative,
    require_positive,
)


@dataclass(frozen=True)
class StabilityCurveResult:
    """Gibbs-Helmholtz protein folding stability summary across temperature."""

    temps_k: np.ndarray
    dg_unfold_j_mol: np.ndarray
    tm_hot_k: float
    t_max_stability_k: float
    dg_max_j_mol: float
    tm_cold_k: float | None


@dataclass(frozen=True)
class MeltingCurveResult:
    """Simulated or observed nanoDSF fluorescence ramp and derivative peak."""

    temps_k: np.ndarray
    signal: np.ndarray
    d_signal_dt: np.ndarray
    tm_derivative_k: float
    unfolded_fraction: np.ndarray


@dataclass(frozen=True)
class BrandtsLinFitResult:
    """Tight-binding affinity recovered from dose-dependent ``T_m`` shifts."""

    ligand_concs_m: np.ndarray
    observed_tm_k: np.ndarray
    fitted_tm_k: np.ndarray
    kd_at_tm0_m: float
    kd_at_tref_m: float
    dh_bind_j_mol: float
    rmse_k: float
    r_squared: float


@dataclass(frozen=True)
class ChemicalDenatResult:
    """Urea/GdmCl Linear Extrapolation Method (LEM) unfolding parameters."""

    dg_zero_j_mol: float
    m_value_j_mol_per_m: float
    cm_m: float
    r_squared: float
    fitted_signal: np.ndarray


@dataclass(frozen=True)
class ChevronFitResult:
    """Two-state Chevron kinetic folding/unfolding fit and Tanford beta_T."""

    kf_zero_s_inv: float
    ku_zero_s_inv: float
    mf_j_mol_per_m: float
    mu_j_mol_per_m: float
    tanford_beta_t: float
    dg_kinetic_j_mol: float
    rollover_detected: bool
    fitted_ln_kobs: np.ndarray
    rmse: float


def gibbs_helmholtz_dg(
    temp_k: np.ndarray | float,
    tm_k: float,
    dh_m_j_mol: float,
    dcp_j_mol_k: float,
) -> np.ndarray:
    """Compute exact Gibbs-Helmholtz unfolding free energy ``dG_u(T)`` (J/mol).

    .. math::

        \\Delta G_u(T) = \\Delta H_m \\left(1 - \\frac{T}{T_m}\\right)
        - \\Delta C_p \\left[(T_m - T) + T \\ln\\left(\\frac{T}{T_m}\\right)\\right]
    """
    t = np.asarray(temp_k, dtype=np.float64)
    require_positive(tm_k, "tm_k")
    require_positive(dh_m_j_mol, "dh_m_j_mol")
    require_nonnegative(dcp_j_mol_k, "dcp_j_mol_k")
    t_safe = np.maximum(t, 1.0)
    dg = dh_m_j_mol * (1.0 - t_safe / tm_k) - dcp_j_mol_k * (
        (tm_k - t_safe) + t_safe * np.log(t_safe / tm_k)
    )
    return np.asarray(dg, dtype=np.float64)


def analyze_protein_stability_curve(
    tm_hot_k: float = 335.15,
    dh_m_j_mol: float = 420000.0,
    dcp_j_mol_k: float = 12000.0,
    t_min_k: float = 240.0,
    t_max_k: float = 355.0,
    n_points: int = 231,
) -> StabilityCurveResult:
    """Compute stability curve, max-stability ``T_s``, and cold-denaturation ``T_c``."""
    temps = np.linspace(t_min_k, t_max_k, n_points)
    dg = gibbs_helmholtz_dg(temps, tm_hot_k, dh_m_j_mol, dcp_j_mol_k)
    # Exact temperature of maximum stability: d(dG)/dT = 0 -> ln(T_s/T_m) = -dH_m/(T_m*dCp)
    if dcp_j_mol_k > EPS_SAFE:
        ts = float(tm_hot_k * np.exp(-dh_m_j_mol / (tm_hot_k * dcp_j_mol_k)))
    else:
        ts = float(t_min_k)
    dg_max = float(gibbs_helmholtz_dg(ts, tm_hot_k, dh_m_j_mol, dcp_j_mol_k))

    tc: float | None = None
    if dcp_j_mol_k > EPS_SAFE and dg_max > 0.0:
        lo_search = max(180.0, 0.35 * ts)
        f_lo = float(gibbs_helmholtz_dg(lo_search, tm_hot_k, dh_m_j_mol, dcp_j_mol_k))
        if f_lo < 0.0 < dg_max:
            tc = float(
                brentq(
                    lambda x: float(gibbs_helmholtz_dg(x, tm_hot_k, dh_m_j_mol, dcp_j_mol_k)),
                    lo_search,
                    ts,
                )
            )

    return StabilityCurveResult(
        temps_k=temps,
        dg_unfold_j_mol=dg,
        tm_hot_k=tm_hot_k,
        t_max_stability_k=ts,
        dg_max_j_mol=dg_max,
        tm_cold_k=tc,
    )


def simulate_nanodsf_two_state(
    temps_k: np.ndarray,
    tm_k: float,
    dh_m_j_mol: float = 420000.0,
    dcp_j_mol_k: float = 8500.0,
    f_native: float = 0.62,
    f_unfolded: float = 0.94,
    slope_n: float = 0.0005,
    slope_u: float = -0.0004,
    noise_std: float = 0.0,
    seed: int = 42,
) -> MeltingCurveResult:
    """Simulate a two-state nanoDSF intrinsic tryptophan F350/F330 melting ramp."""
    t = require_finite_array(temps_k, "temps_k", min_len=11)
    dg = gibbs_helmholtz_dg(t, tm_k, dh_m_j_mol, dcp_j_mol_k)
    ku = np.exp(np.clip(-dg / (GAS_CONSTANT_J_MOL_K * t), -LOG_EXP_CLIP, LOG_EXP_CLIP))
    f_u = ku / (1.0 + ku)
    yn = f_native + slope_n * (t - tm_k)
    yu = f_unfolded + slope_u * (t - tm_k)
    sig = (1.0 - f_u) * yn + f_u * yu
    if noise_std > 0.0:
        sig = sig + np.random.default_rng(seed).normal(0.0, noise_std, size=len(t))

    dt = float(np.median(np.diff(t)))
    wl = min(11, len(t) if len(t) % 2 == 1 else len(t) - 1)
    deriv = np.asarray(savgol_filter(sig, window_length=wl, polyorder=3, deriv=1, delta=dt), dtype=np.float64)
    # Peak of |dF/dT| locates the unfolding transition midpoint T_m
    idx_peak = int(np.argmax(np.abs(deriv)))
    return MeltingCurveResult(
        temps_k=t,
        signal=sig,
        d_signal_dt=deriv,
        tm_derivative_k=float(t[idx_peak]),
        unfolded_fraction=f_u,
    )


def simulate_nanodsf_three_state(
    temps_k: np.ndarray,
    tm1_k: float,
    dh1_j_mol: float,
    tm2_k: float,
    dh2_j_mol: float,
    f_native: float = 0.60,
    f_inter: float = 0.78,
    f_unfolded: float = 0.96,
) -> MeltingCurveResult:
    """Simulate a three-state ``N <-> I <-> U`` multidomain thermal unfolding curve."""
    t = require_finite_array(temps_k, "temps_k", min_len=11)
    e1 = np.clip(-(dh1_j_mol * (1.0 - t / tm1_k)) / (GAS_CONSTANT_J_MOL_K * t), -LOG_EXP_CLIP, LOG_EXP_CLIP)
    e2 = np.clip(-(dh2_j_mol * (1.0 - t / tm2_k)) / (GAS_CONSTANT_J_MOL_K * t), -LOG_EXP_CLIP, LOG_EXP_CLIP)
    k1 = np.exp(e1)
    k2 = np.exp(e2)
    z = 1.0 + k1 + k1 * k2
    fn = 1.0 / z
    fi = k1 / z
    fu = (k1 * k2) / z
    sig = fn * f_native + fi * f_inter + fu * f_unfolded
    dt = float(np.median(np.diff(t)))
    wl = min(11, len(t) if len(t) % 2 == 1 else len(t) - 1)
    deriv = np.asarray(savgol_filter(sig, window_length=wl, polyorder=3, deriv=1, delta=dt), dtype=np.float64)
    return MeltingCurveResult(
        temps_k=t,
        signal=sig,
        d_signal_dt=deriv,
        tm_derivative_k=float(t[int(np.argmax(np.abs(deriv)))]),
        unfolded_fraction=fu,
    )


def brandts_lin_kd_at_temp(
    temp_k: float,
    tm0_k: float,
    kd_at_tref_m: float,
    dh_bind_tref_j_mol: float,
    dcp_bind_j_mol_k: float = -1200.0,
    t_ref_k: float = T_REF_K,
) -> float:
    """Extrapolate binding ``K_D(T)`` using integrated van 't Hoff with constant ``dCp_b``."""
    del tm0_k
    t = require_positive(temp_k, "temp_k")
    require_positive(kd_at_tref_m, "kd_at_tref_m")
    # d(ln Kd)/dT = -dH(T)/(R T^2) integrated from T_ref to T
    ln_ratio = (
        ((dh_bind_tref_j_mol - t_ref_k * dcp_bind_j_mol_k) / GAS_CONSTANT_J_MOL_K)
        * (1.0 / t - 1.0 / t_ref_k)
        - (dcp_bind_j_mol_k / GAS_CONSTANT_J_MOL_K) * np.log(t / t_ref_k)
    )
    ln_kd = float(np.clip(np.log(kd_at_tref_m) + ln_ratio, -40.0, 20.0))
    return float(np.exp(ln_kd))


def brandts_lin_tm(
    ligand_conc_m: float,
    protein_conc_m: float,
    tm0_k: float,
    dh_unfold_j_mol: float,
    dcp_unfold_j_mol_k: float,
    kd_at_tref_m: float,
    dh_bind_tref_j_mol: float = -35000.0,
    dcp_bind_j_mol_k: float = -1200.0,
    t_ref_k: float = T_REF_K,
) -> float:
    """Exact Brandts-Lin (1990) shifted melting temperature ``T_m([L]_0)``.

    At midpoint ``[U] = [N] + [NL] = [P]_0 / 2``, exact ligand conservation gives
    ``[L]`` from the quadratic ``L_0 = L + 0.5 * P_0 * (L * Kb) / (1 + L * Kb)``,
    and ``T_m`` satisfies ``K_u(T_m) = 1 + [L] * K_b(T_m)``.
    """
    require_nonnegative(ligand_conc_m, "ligand_conc_m")
    require_positive(protein_conc_m, "protein_conc_m")
    if ligand_conc_m == 0.0:
        return float(tm0_k)

    def _tm_residual(temp_k: float) -> float:
        dg_u = float(gibbs_helmholtz_dg(temp_k, tm0_k, dh_unfold_j_mol, dcp_unfold_j_mol_k))
        ln_ku = float(np.clip(-dg_u / (GAS_CONSTANT_J_MOL_K * temp_k), -LOG_EXP_CLIP, LOG_EXP_CLIP))
        kd_t = brandts_lin_kd_at_temp(
            temp_k, tm0_k, kd_at_tref_m, dh_bind_tref_j_mol, dcp_bind_j_mol_k, t_ref_k
        )
        kb = 1.0 / kd_t
        # Exact quadratic for free [L] at half-unfolded midpoint
        half_p = 0.5 * protein_conc_m
        qb = half_p + kd_t - ligand_conc_m
        l_free = 0.5 * (-qb + np.sqrt(max(qb * qb + 4.0 * kd_t * ligand_conc_m, 0.0)))
        rhs = float(np.log1p(max(l_free * kb, 0.0)))
        return ln_ku - rhs

    lo = max(tm0_k - 10.0, 275.0)
    hi = min(tm0_k + 60.0, 410.0)
    f_lo = _tm_residual(lo)
    f_hi = _tm_residual(hi)
    if f_lo * f_hi > 0.0:
        # Expand upper bracket if ultra-tight ligand stabilizes > 60 K
        hi = 460.0
        f_hi = _tm_residual(hi)
    if f_lo * f_hi > 0.0:
        return float(tm0_k)
    return float(brentq(_tm_residual, lo, hi, xtol=1e-6))


def fit_brandts_lin_tm_shift(
    ligand_concs_m: Sequence[float] | np.ndarray,
    observed_tm_k: Sequence[float] | np.ndarray,
    protein_conc_m: float,
    tm0_k: float,
    dh_unfold_j_mol: float,
    dcp_unfold_j_mol_k: float = 8500.0,
    dh_bind_tref_j_mol: float = -35000.0,
    dcp_bind_j_mol_k: float = -1200.0,
    t_ref_k: float = T_REF_K,
) -> BrandtsLinFitResult:
    """Invert a thermal-shift ``T_m([L])`` dose-response curve to recover ``K_D(298 K)``."""
    concs = require_finite_array(np.asarray(ligand_concs_m), "ligand_concs_m", min_len=4)
    tms = require_finite_array(np.asarray(observed_tm_k), "observed_tm_k", min_len=4)
    if concs.shape != tms.shape:
        raise ValidationError("ligand_concs_m and observed_tm_k must share equal lengths.")

    best_sol = None
    for seed_log_kd in (-11.0, -9.0, -7.0, -5.0):
        def _res(theta: np.ndarray) -> np.ndarray:
            kd_ref = float(10.0 ** theta[0])
            preds = np.array(
                [
                    brandts_lin_tm(
                        float(c),
                        protein_conc_m,
                        tm0_k,
                        dh_unfold_j_mol,
                        dcp_unfold_j_mol_k,
                        kd_ref,
                        dh_bind_tref_j_mol,
                        dcp_bind_j_mol_k,
                        t_ref_k,
                    )
                    for c in concs
                ],
                dtype=np.float64,
            )
            return np.asarray(preds - tms, dtype=np.float64)

        sol = least_squares(_res, x0=np.array([seed_log_kd]), bounds=([-14.0], [-1.0]), method="trf")
        if best_sol is None or sol.cost < best_sol.cost:
            best_sol = sol

    assert best_sol is not None
    kd_ref_fit = float(10.0 ** best_sol.x[0])
    kd_tm0 = brandts_lin_kd_at_temp(tm0_k, tm0_k, kd_ref_fit, dh_bind_tref_j_mol, dcp_bind_j_mol_k, t_ref_k)
    fitted = np.array(
        [
            brandts_lin_tm(
                float(c), protein_conc_m, tm0_k, dh_unfold_j_mol, dcp_unfold_j_mol_k,
                kd_ref_fit, dh_bind_tref_j_mol, dcp_bind_j_mol_k, t_ref_k
            )
            for c in concs
        ],
        dtype=np.float64,
    )
    rss = float(np.sum((fitted - tms) ** 2))
    ss_tot = float(np.sum((tms - np.mean(tms)) ** 2))
    r2 = 1.0 - rss / max(ss_tot, EPS_SAFE)
    return BrandtsLinFitResult(
        ligand_concs_m=concs,
        observed_tm_k=tms,
        fitted_tm_k=fitted,
        kd_at_tm0_m=kd_tm0,
        kd_at_tref_m=kd_ref_fit,
        dh_bind_j_mol=dh_bind_tref_j_mol,
        rmse_k=float(np.sqrt(rss / len(tms))),
        r_squared=float(r2),
    )


def simulate_chemical_denaturation_lem(
    denaturant_m: np.ndarray,
    dg_zero_j_mol: float = 30000.0,
    m_value_j_mol_per_m: float = 6500.0,
    temp_k: float = T_REF_K,
    y_native: float = 1.0,
    y_unfolded: float = 2.4,
) -> np.ndarray:
    """Linear Extrapolation Method (LEM) two-state equilibrium denaturation curve."""
    d = require_finite_array(denaturant_m, "denaturant_m", min_len=3)
    dg = dg_zero_j_mol - m_value_j_mol_per_m * d
    ku = np.exp(np.clip(-dg / (GAS_CONSTANT_J_MOL_K * temp_k), -LOG_EXP_CLIP, LOG_EXP_CLIP))
    fu = ku / (1.0 + ku)
    return np.asarray((1.0 - fu) * y_native + fu * y_unfolded, dtype=np.float64)


def fit_chemical_denaturation_lem(
    denaturant_m: Sequence[float] | np.ndarray,
    observed_signal: Sequence[float] | np.ndarray,
    temp_k: float = T_REF_K,
) -> ChemicalDenatResult:
    """Fit Urea/GdmCl chemical denaturation ``(dG_0, m, C_m)`` from signal curve."""
    d = require_finite_array(np.asarray(denaturant_m), "denaturant_m", min_len=5)
    y = require_finite_array(np.asarray(observed_signal), "observed_signal", min_len=5)
    yn0, yu0 = float(y[0]), float(y[-1])
    cm0 = float(np.median(d))
    m0 = 6000.0

    def _res(theta: np.ndarray) -> np.ndarray:
        dg0, m_val, yn, yu = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3])
        return np.asarray(
            simulate_chemical_denaturation_lem(d, dg0, m_val, temp_k, yn, yu) - y,
            dtype=np.float64,
        )

    sol = least_squares(
        _res,
        x0=np.array([m0 * cm0, m0, yn0, yu0]),
        bounds=([1000.0, 500.0, -1e4, -1e4], [150000.0, 40000.0, 1e4, 1e4]),
    )
    dg_fit, m_fit, yn_fit, yu_fit = [float(v) for v in sol.x]
    pred = simulate_chemical_denaturation_lem(d, dg_fit, m_fit, temp_k, yn_fit, yu_fit)
    ss_res = float(np.sum((pred - y) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return ChemicalDenatResult(
        dg_zero_j_mol=dg_fit,
        m_value_j_mol_per_m=m_fit,
        cm_m=dg_fit / max(m_fit, EPS_SAFE),
        r_squared=float(1.0 - ss_res / max(ss_tot, EPS_SAFE)),
        fitted_signal=pred,
    )


def simulate_chevron_ln_kobs(
    denaturant_m: np.ndarray,
    kf_zero_s_inv: float,
    ku_zero_s_inv: float,
    mf_j_mol_per_m: float,
    mu_j_mol_per_m: float,
    temp_k: float = T_REF_K,
) -> np.ndarray:
    """Two-state Chevron kinetic law ``ln(k_obs([D])) = ln(k_f([D]) + k_u([D]))``."""
    d = require_finite_array(denaturant_m, "denaturant_m", min_len=3)
    rt = GAS_CONSTANT_J_MOL_K * temp_k
    ln_kf = np.log(kf_zero_s_inv) - (mf_j_mol_per_m / rt) * d
    ln_ku = np.log(ku_zero_s_inv) + (mu_j_mol_per_m / rt) * d
    return np.asarray(np.logaddexp(ln_kf, ln_ku), dtype=np.float64)


def fit_chevron_plot(
    denaturant_m: Sequence[float] | np.ndarray,
    observed_ln_kobs: Sequence[float] | np.ndarray,
    temp_k: float = T_REF_K,
) -> ChevronFitResult:
    """Fit Chevron folding/unfolding kinetics, Tanford ``beta_T``, and detect rollover."""
    d = require_finite_array(np.asarray(denaturant_m), "denaturant_m", min_len=6)
    y = require_finite_array(np.asarray(observed_ln_kobs), "observed_ln_kobs", min_len=6)
    rt = GAS_CONSTANT_J_MOL_K * temp_k

    idx_min = int(np.argmin(y))
    x0 = np.array([float(y[0] + 0.5), float(y[-1] - 4.0), 4000.0, 2500.0])

    def _res(theta: np.ndarray) -> np.ndarray:
        kf = float(np.exp(np.clip(theta[0], -25.0, 25.0)))
        ku = float(np.exp(np.clip(theta[1], -25.0, 25.0)))
        return np.asarray(
            simulate_chevron_ln_kobs(d, kf, ku, float(theta[2]), float(theta[3]), temp_k) - y,
            dtype=np.float64,
        )

    sol = least_squares(
        _res,
        x0=x0,
        bounds=([-20.0, -25.0, 200.0, 200.0], [20.0, 15.0, 30000.0, 30000.0]),
    )
    kf_fit = float(np.exp(sol.x[0]))
    ku_fit = float(np.exp(sol.x[1]))
    mf_fit = float(sol.x[2])
    mu_fit = float(sol.x[3])
    pred = simulate_chevron_ln_kobs(d, kf_fit, ku_fit, mf_fit, mu_fit, temp_k)
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))

    # Rollover diagnostic: negative downward bend on low-[D] folding arm
    fold_n = max(idx_min, 4)
    fold_res = y[:fold_n] - pred[:fold_n]
    quad_bend = 0.0
    if fold_n >= 4:
        q_coeff = np.polyfit(d[:fold_n], y[:fold_n], deg=2)
        quad_bend = float(q_coeff[0])
    rollover = bool(
        rmse > 0.12 and fold_res.size >= 3 and (float(fold_res[0]) < -0.20 or quad_bend < -0.05)
    )
    beta_t = mf_fit / max(mf_fit + mu_fit, EPS_SAFE)
    dg_kin = float(rt * np.log(max(kf_fit / max(ku_fit, EPS_SAFE), EPS_SAFE)))

    return ChevronFitResult(
        kf_zero_s_inv=kf_fit,
        ku_zero_s_inv=ku_fit,
        mf_j_mol_per_m=mf_fit,
        mu_j_mol_per_m=mu_fit,
        tanford_beta_t=float(beta_t),
        dg_kinetic_j_mol=dg_kin,
        rollover_detected=rollover,
        fitted_ln_kobs=pred,
        rmse=rmse,
    )
