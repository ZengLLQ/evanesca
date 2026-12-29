"""Eyring transition-state temperature kinetics and MicroScale Thermophoresis (MST).

Bridges kinetic rates across temperature directly to the binding free-energy
landscape and adds solution-phase immobilized-free MST equilibrium assays:

1. **Eyring-Polanyi activation regression** (linear & nonlinear ``dCp*``):
   Extracts ``dH_a*``, ``dS_a*``, ``dG_a*``, ``dH_d*``, ``dS_d*``, ``dG_d*``,
   Arrhenius activation energies ``E_a``, and Smoluchowski diffusion-limit ratio.
2. **Exact transition-state thermodynamic consistency verification**:
   ``dH_a* - dH_d* = dH_eq`` and ``dG_a* - dG_d* = dG_eq``.
3. **MicroScale Thermophoresis (MST)**:
   Steady-state Soret depletion coefficient ``S_T = D_T / D``, IR-laser T-jump
   exponential relaxation, and exact quadratic **Morrison tight-binding**
   isotherm fitting when receptor concentration ``[P]_0`` approaches ``K_D``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import least_squares

from .constants import (
    BOLTZMANN_J_K,
    EPS_SAFE,
    GAS_CONSTANT_J_MOL_K,
    PLANCK_J_S,
    T_REF_K,
    ValidationError,
    require_finite_array,
    require_positive,
    water_viscosity_pa_s,
)


@dataclass(frozen=True)
class EyringBranchResult:
    """Eyring-Polanyi activation parameters for one rate constant (k_a or k_d)."""

    label: str
    temps_k: np.ndarray
    rates: np.ndarray
    dh_act_j_mol: float
    ds_act_j_mol_k: float
    dg_act_tref_j_mol: float
    arrhenius_ea_j_mol: float
    dcp_act_j_mol_k: float
    r_squared: float
    fitted_rates: np.ndarray


@dataclass(frozen=True)
class TransitionStateLandscape:
    """Complete activation barrier profile and thermodynamic consistency check."""

    assoc: EyringBranchResult
    dissoc: EyringBranchResult
    dh_eq_j_mol: float
    ds_eq_j_mol_k: float
    dg_eq_tref_j_mol: float
    kd_tref_m: float
    smoluchowski_kdiff_m_inv_s_inv: float
    diffusion_limited_fraction: float


@dataclass(frozen=True)
class MSTFitResult:
    """MST Morrison tight-binding fit and Soret thermophoresis diagnostics."""

    ligand_concs_m: np.ndarray
    f_norm_obs: np.ndarray
    f_norm_fit: np.ndarray
    kd_m: float
    f_unbound: float
    f_bound: float
    soret_unbound_k_inv: float
    soret_bound_k_inv: float
    signal_to_noise: float
    rmse: float
    r_squared: float


def smoluchowski_diffusion_limit(temp_k: float = T_REF_K, viscosity_pa_s: float | None = None) -> float:
    """Diffusion-controlled bimolecular encounter limit ``k_diff = 8 R T / (3 eta)`` (M^-1 s^-1)."""
    require_positive(temp_k, "temp_k")
    eta = water_viscosity_pa_s(temp_k) if viscosity_pa_s is None else float(viscosity_pa_s)
    # 8 * R * T / (3 * eta) in m^3 / (mol * s), multiply by 1000 for L / (mol * s)
    return float((8.0 * GAS_CONSTANT_J_MOL_K * temp_k / (3.0 * eta)) * 1000.0)


def eyring_rate(
    temp_k: np.ndarray | float,
    dh_act_j_mol: float,
    ds_act_j_mol_k: float,
    dcp_act_j_mol_k: float = 0.0,
    t_ref_k: float = T_REF_K,
    kappa: float = 1.0,
) -> np.ndarray:
    """Evaluate Eyring-Polanyi rate constant with optional ``dCp*`` curvature."""
    t = np.asarray(temp_k, dtype=np.float64)
    pref = np.log((kappa * BOLTZMANN_J_K * t) / PLANCK_J_S)
    dh_t = dh_act_j_mol + dcp_act_j_mol_k * (t - t_ref_k)
    ds_t = ds_act_j_mol_k + dcp_act_j_mol_k * np.log(t / t_ref_k)
    ln_k = pref + ds_t / GAS_CONSTANT_J_MOL_K - dh_t / (GAS_CONSTANT_J_MOL_K * t)
    return np.asarray(np.exp(np.clip(ln_k, -80.0, 80.0)), dtype=np.float64)


def fit_eyring_branch(
    temps_k: Sequence[float] | np.ndarray,
    rates: Sequence[float] | np.ndarray,
    label: str = "k",
    include_dcp: bool = False,
    t_ref_k: float = T_REF_K,
) -> EyringBranchResult:
    """Fit linear (or nonlinear ``dCp*``) Eyring-Polanyi model to rate vs temperature."""
    t = require_finite_array(np.asarray(temps_k), "temps_k", min_len=3)
    k = require_finite_array(np.asarray(rates), "rates", min_len=3)
    if t.shape != k.shape or np.any(k <= 0.0) or np.any(t <= 0.0):
        raise ValidationError("temps_k and rates must match in shape and be strictly positive.")

    y_eyr = np.log((k * PLANCK_J_S) / (BOLTZMANN_J_K * t))
    x_inv = 1.0 / t
    # Linear fit: y_eyr = ds*/R - (dh*/R) * (1/T)
    coeffs = np.polyfit(x_inv, y_eyr, deg=1)
    dh_lin = float(-coeffs[0] * GAS_CONSTANT_J_MOL_K)
    ds_lin = float(coeffs[1] * GAS_CONSTANT_J_MOL_K)
    dcp_fit = 0.0
    dh_fit, ds_fit = dh_lin, ds_lin

    if include_dcp and len(t) >= 4:
        def _res(theta: np.ndarray) -> np.ndarray:
            pred_k = eyring_rate(t, float(theta[0]), float(theta[1]), float(theta[2]), t_ref_k)
            return np.asarray(np.log(pred_k) - np.log(k), dtype=np.float64)

        sol = least_squares(
            _res,
            x0=np.array([dh_lin, ds_lin, 0.0]),
            bounds=([-250000.0, -1500.0, -15000.0], [250000.0, 1500.0, 15000.0]),
        )
        dh_fit, ds_fit, dcp_fit = [float(v) for v in sol.x]

    pred_rates = eyring_rate(t, dh_fit, ds_fit, dcp_fit, t_ref_k)
    ss_res = float(np.sum((np.log(pred_rates) - np.log(k)) ** 2))
    ss_tot = float(np.sum((np.log(k) - np.mean(np.log(k))) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, EPS_SAFE)
    dg_ref = dh_fit - t_ref_k * ds_fit
    ea = dh_fit + GAS_CONSTANT_J_MOL_K * t_ref_k

    return EyringBranchResult(
        label=label,
        temps_k=t,
        rates=k,
        dh_act_j_mol=dh_fit,
        ds_act_j_mol_k=ds_fit,
        dg_act_tref_j_mol=float(dg_ref),
        arrhenius_ea_j_mol=float(ea),
        dcp_act_j_mol_k=dcp_fit,
        r_squared=float(r2),
        fitted_rates=pred_rates,
    )


def analyze_transition_state_landscape(
    temps_k: Sequence[float] | np.ndarray,
    ka_rates: Sequence[float] | np.ndarray,
    kd_rates: Sequence[float] | np.ndarray,
    include_dcp: bool = False,
    t_ref_k: float = T_REF_K,
) -> TransitionStateLandscape:
    """Simultaneously dissect association and dissociation Eyring activation barriers."""
    assoc = fit_eyring_branch(temps_k, ka_rates, label="ka", include_dcp=include_dcp, t_ref_k=t_ref_k)
    dissoc = fit_eyring_branch(temps_k, kd_rates, label="kd", include_dcp=include_dcp, t_ref_k=t_ref_k)

    # Exact transition-state cycle identity: equilibrium = assoc barrier - dissoc barrier
    dh_eq = assoc.dh_act_j_mol - dissoc.dh_act_j_mol
    ds_eq = assoc.ds_act_j_mol_k - dissoc.ds_act_j_mol_k
    dg_eq = assoc.dg_act_tref_j_mol - dissoc.dg_act_tref_j_mol
    # Note: Ka = ka/kd = exp(-dG_eq / RT), Kd = kd/ka = exp(+dG_eq / RT)
    kd_ref = float(np.exp(np.clip(dg_eq / (GAS_CONSTANT_J_MOL_K * t_ref_k), -50.0, 20.0)))
    k_diff = smoluchowski_diffusion_limit(t_ref_k)
    ka_ref = float(
        eyring_rate(t_ref_k, assoc.dh_act_j_mol, assoc.ds_act_j_mol_k, assoc.dcp_act_j_mol_k, t_ref_k)
    )
    return TransitionStateLandscape(
        assoc=assoc,
        dissoc=dissoc,
        dh_eq_j_mol=float(dh_eq),
        ds_eq_j_mol_k=float(ds_eq),
        dg_eq_tref_j_mol=float(dg_eq),
        kd_tref_m=kd_ref,
        smoluchowski_kdiff_m_inv_s_inv=k_diff,
        diffusion_limited_fraction=float(ka_ref / max(k_diff, EPS_SAFE)),
    )


def mst_morrison_fraction(ligand_concs_m: np.ndarray, target_conc_m: float, kd_m: float) -> np.ndarray:
    """Exact quadratic Morrison fractional binding occupancy for MST tight binding."""
    l_tot = np.asarray(ligand_concs_m, dtype=np.float64)
    p = require_positive(target_conc_m, "target_conc_m")
    kd = require_positive(kd_m, "kd_m")
    b = l_tot + p + kd
    disc = np.maximum(b * b - 4.0 * p * l_tot, 0.0)
    return np.asarray((b - np.sqrt(disc)) / (2.0 * p), dtype=np.float64)


def simulate_mst_dose_response(
    ligand_concs_m: np.ndarray,
    target_conc_m: float = 2.0e-8,
    kd_m: float = 1.5e-8,
    soret_unbound_k_inv: float = 0.014,
    soret_bound_k_inv: float = 0.026,
    delta_t_k: float = 4.0,
    noise_std: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """Simulate normalized MST fluorescence ``F_norm = 1000 * exp(-S_T * dT)`` (per-mille)."""
    l_tot = require_finite_array(ligand_concs_m, "ligand_concs_m", min_len=4)
    fb = mst_morrison_fraction(l_tot, target_conc_m, kd_m)
    f_un = 1000.0 * float(np.exp(-soret_unbound_k_inv * delta_t_k))
    f_bd = 1000.0 * float(np.exp(-soret_bound_k_inv * delta_t_k))
    sig = f_un + (f_bd - f_un) * fb
    if noise_std > 0.0:
        sig = sig + np.random.default_rng(seed).normal(0.0, noise_std, size=len(l_tot))
    return np.asarray(sig, dtype=np.float64)


def simulate_mst_tjump_trace(
    times_s: np.ndarray,
    tau_tjump_s: float = 0.35,
    soret_k_inv: float = 0.02,
    delta_t_k: float = 4.0,
    t_laser_on_s: float = 3.0,
    t_laser_off_s: float = 23.0,
    tau_diffusion_s: float = 5.5,
) -> np.ndarray:
    """Simulate a single MST capillary fluorescence time trace (T-jump + Soret drift)."""
    t = require_finite_array(times_s, "times_s", min_len=10)
    amp_therm = 1.0 - float(np.exp(-soret_k_inv * delta_t_k))
    amp_tj = 0.035
    out = np.ones_like(t)
    for i, ts in enumerate(t):
        if ts < t_laser_on_s:
            out[i] = 1.0
        elif ts < t_laser_off_s:
            dt = float(ts - t_laser_on_s)
            out[i] = (
                1.0
                - amp_tj * (1.0 - np.exp(-dt / tau_tjump_s))
                - amp_therm * (1.0 - np.exp(-dt / tau_diffusion_s))
            )
        else:
            dt_on = float(t_laser_off_s - t_laser_on_s)
            y_off = 1.0 - amp_tj * (1.0 - np.exp(-dt_on / tau_tjump_s)) - amp_therm * (
                1.0 - np.exp(-dt_on / tau_diffusion_s)
            )
            dt_rec = float(ts - t_laser_off_s)
            out[i] = 1.0 + (y_off - 1.0) * np.exp(-dt_rec / tau_diffusion_s)
    return np.asarray(out * 1000.0, dtype=np.float64)


def fit_mst_morrison(
    ligand_concs_m: Sequence[float] | np.ndarray,
    f_norm_obs: Sequence[float] | np.ndarray,
    target_conc_m: float,
    delta_t_k: float = 4.0,
) -> MSTFitResult:
    """Fit exact quadratic Morrison isotherm to MST ``F_norm`` binding data."""
    l_tot = require_finite_array(np.asarray(ligand_concs_m), "ligand_concs_m", min_len=5)
    y = require_finite_array(np.asarray(f_norm_obs), "f_norm_obs", min_len=5)
    if l_tot.shape != y.shape:
        raise ValidationError("ligand_concs_m and f_norm_obs must match in shape.")

    f_un0, f_bd0 = float(y[0]), float(y[-1])
    best_sol = None

    def _res(theta: np.ndarray) -> np.ndarray:
        kd_v = float(10.0 ** theta[0])
        fu, fb = float(theta[1]), float(theta[2])
        return np.asarray(
            fu + (fb - fu) * mst_morrison_fraction(l_tot, target_conc_m, kd_v) - y,
            dtype=np.float64,
        )

    for seed_log_kd in (-10.5, -8.5, -7.0, -5.5, -4.0):
        sol = least_squares(
            _res,
            x0=np.array([seed_log_kd, f_un0, f_bd0]),
            bounds=([-13.0, 100.0, 100.0], [-1.0, 1500.0, 1500.0]),
        )
        if best_sol is None or sol.cost < best_sol.cost:
            best_sol = sol

    assert best_sol is not None
    kd_fit = float(10.0 ** best_sol.x[0])
    fu_fit = float(best_sol.x[1])
    fb_fit = float(best_sol.x[2])
    pred = fu_fit + (fb_fit - fu_fit) * mst_morrison_fraction(l_tot, target_conc_m, kd_fit)
    res_vec = pred - y
    rmse = float(np.sqrt(np.mean(res_vec**2)))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum(res_vec**2)) / max(ss_tot, EPS_SAFE)
    s_un = float(-np.log(max(fu_fit / 1000.0, EPS_SAFE)) / delta_t_k)
    s_bd = float(-np.log(max(fb_fit / 1000.0, EPS_SAFE)) / delta_t_k)
    snr = float(abs(fb_fit - fu_fit) / max(rmse, EPS_SAFE))

    return MSTFitResult(
        ligand_concs_m=l_tot,
        f_norm_obs=y,
        f_norm_fit=pred,
        kd_m=kd_fit,
        f_unbound=fu_fit,
        f_bound=fb_fit,
        soret_unbound_k_inv=s_un,
        soret_bound_k_inv=s_bd,
        signal_to_noise=snr,
        rmse=rmse,
        r_squared=float(r2),
    )
