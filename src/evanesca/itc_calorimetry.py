"""Isothermal Titration Calorimetry (ITC), Tian deconvolution, and buffer linkage.

Implements exact MicroCal/TA-style calorimetric forward modeling and inverse
thermodynamic analysis:

1. **Wiseman single-site binding isotherm** with exact cell-volume overflow
   dilution correction and Wiseman ``c = n * [M]_0 * K_a`` diagnostic.
2. **Two-independent-site** and **sequential 2-site cooperative Adair** models.
3. **Competitive displacement ITC** (Sigurskjold 2000) via globally convergent
   monotone root finding over free macromolecule ``[M]`` to recover picomolar
   affinities beyond direct ITC saturation (``c >> 1000``).
4. **Calorimeter RC differential power ``DP(t)`` synthesis & Tian deconvolution**
   (``P_true(t) = DP(t) + tau_c * d(DP)/dt``) with regularized derivative
   smoothing, automatic pre/post baseline estimation, and peak integration.
5. **Buffer protonation-linkage regression**
   (``dH_obs = dH_int + n_H * dH_ion``), **van 't Hoff / dCp temperature series**,
   and **Krug harmonic-mean enthalpy-entropy compensation test**.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import brentq, least_squares
from scipy.signal import savgol_filter

from .constants import (
    EPS_SAFE,
    T_REF_K,
    ValidationError,
    j_to_kcal,
    kd_to_dg,
    require_finite_array,
    require_positive,
)


@dataclass(frozen=True)
class ITCProtocol:
    """Calorimeter cell, syringe, and injection schedule."""

    cell_volume_l: float = 2.0e-4  # 200 uL PEAQ-ITC standard cell
    cell_conc_m: float = 2.0e-5  # 20 uM macromolecule
    syringe_conc_m: float = 2.0e-4  # 200 uM ligand
    injection_volumes_l: np.ndarray | None = None
    n_injections: int = 19
    inj_volume_l: float = 2.0e-6  # 2.0 uL per injection
    first_inj_volume_l: float = 0.4e-6  # typical sacrificial first injection
    spacing_s: float = 150.0
    temperature_k: float = T_REF_K

    def volumes_array(self) -> np.ndarray:
        """Return 1D injection volume vector in liters."""
        if self.injection_volumes_l is not None:
            return require_finite_array(self.injection_volumes_l, "injection_volumes_l", min_len=3)
        vols = np.full(self.n_injections, self.inj_volume_l, dtype=np.float64)
        vols[0] = self.first_inj_volume_l
        return vols


@dataclass(frozen=True)
class ITCIsotherm:
    """Integrated injection-by-injection ITC binding isotherm."""

    molar_ratio: np.ndarray
    heat_per_mol_j: np.ndarray
    cumulative_heat_j: np.ndarray
    cell_concs_m: np.ndarray
    ligand_concs_m: np.ndarray
    injection_volumes_l: np.ndarray
    wiseman_c: float
    temperature_k: float


@dataclass(frozen=True)
class ITCThermogram:
    """Continuous differential-power DP(t) trace and Tian-deconvolved output."""

    times_s: np.ndarray
    raw_dp_uw: np.ndarray
    deconvolved_power_uw: np.ndarray
    peak_starts_s: np.ndarray
    peak_ends_s: np.ndarray
    integrated_heats_uj: np.ndarray
    true_heats_uj: np.ndarray
    recovery_rel_err: float


@dataclass(frozen=True)
class ITCFitResult:
    """Fitted Wiseman single-site thermodynamic parameters and efficiencies."""

    stoichiometry_n: float
    ka_m_inv: float
    kd_m: float
    dh_j_mol: float
    dg_j_mol: float
    tds_j_mol: float
    q_dilution_j_mol: float
    wiseman_c: float
    c_status: str
    se_n: float
    se_log10_kd: float
    se_dh_j_mol: float
    rmse_j_mol: float
    r_squared: float
    fitted_heat_per_mol_j: np.ndarray
    ligand_efficiency_kcal_ha: float | None = None


@dataclass(frozen=True)
class ProtonationLinkageResult:
    """Buffer-dependent enthalpy dissection for binding-coupled proton transfer."""

    buffer_names: tuple[str, ...]
    dh_ion_j_mol: np.ndarray
    dh_obs_j_mol: np.ndarray
    dh_intrinsic_j_mol: float
    n_protons: float
    r_squared: float
    interpretation: str


@dataclass(frozen=True)
class HeatCapacityResult:
    """Temperature-dependent ITC / van 't Hoff heat capacity (dCp) regression."""

    temps_k: np.ndarray
    dh_obs_j_mol: np.ndarray
    dg_obs_j_mol: np.ndarray
    dcp_j_mol_k: float
    dh_ref_j_mol: float
    ds_ref_j_mol_k: float
    t_h_zero_k: float
    t_s_zero_k: float
    est_buried_apolar_sasa_a2: float
    r_squared: float


def _microcal_concentrations(protocol: ITCProtocol) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact MicroCal displaced-cell macromolecule and ligand totals.

    Follows the MicroCal VP-ITC/PEAQ-ITC fixed-volume overflow equations:
    ``M_i = M_0 * (1 - dV_cum / (2 V_0)) / (1 + dV_cum / (2 V_0))`` and
    ``L_i = L_syr * (dV_cum / V_0) * (1 - dV_cum / (2 V_0))``.
    """
    vols = protocol.volumes_array()
    v0 = protocol.cell_volume_l
    v_cum = np.cumsum(vols)
    ratio = v_cum / (2.0 * v0)
    if np.any(ratio >= 0.95):
        raise ValidationError("Cumulative injection volume approaches or exceeds working cell volume.")
    m_tot = protocol.cell_conc_m * (1.0 - ratio) / (1.0 + ratio)
    l_tot = protocol.syringe_conc_m * (v_cum / v0) * (1.0 - ratio)
    return vols, m_tot, l_tot


def _single_site_bound(m_tot: float, l_tot: float, n_sites: float, ka: float) -> float:
    """Exact quadratic bound-ligand concentration [ML] for 1-set-of-sites model."""
    nm = n_sites * m_tot
    if nm <= 0.0 or l_tot <= 0.0:
        return 0.0
    b = 1.0 + l_tot / nm + 1.0 / (ka * nm)
    disc = max(b * b - 4.0 * l_tot / nm, 0.0)
    theta = 0.5 * (b - np.sqrt(disc))
    return float(np.clip(theta * nm, 0.0, min(nm, l_tot)))


def simulate_itc_single_site(
    protocol: ITCProtocol,
    stoichiometry_n: float = 1.0,
    kd_m: float = 2.0e-7,
    dh_j_mol: float = -38000.0,
    q_dilution_j_mol: float = 1200.0,
) -> ITCIsotherm:
    """Simulate an exact Wiseman single-site ITC isotherm with overflow dilution."""
    require_positive(stoichiometry_n, "stoichiometry_n")
    require_positive(kd_m, "kd_m")
    ka = 1.0 / kd_m
    vols, m_tot, l_tot = _microcal_concentrations(protocol)
    v0 = protocol.cell_volume_l

    q_cum = np.empty(len(vols), dtype=np.float64)
    q_inj = np.empty(len(vols), dtype=np.float64)
    q_prev = 0.0
    for i in range(len(vols)):
        ml = _single_site_bound(float(m_tot[i]), float(l_tot[i]), stoichiometry_n, ka)
        q_cur = ml * v0 * dh_j_mol
        # Exact MicroCal displacement correction for displaced liquid volume dV_i
        dq = q_cur + (vols[i] / v0) * (0.5 * (q_cur + q_prev)) - q_prev
        q_cum[i] = q_cur
        q_inj[i] = dq / (vols[i] * protocol.syringe_conc_m) + q_dilution_j_mol
        q_prev = q_cur

    molar_ratio = l_tot / np.maximum(m_tot, EPS_SAFE)
    c_val = stoichiometry_n * protocol.cell_conc_m * ka
    return ITCIsotherm(
        molar_ratio=molar_ratio,
        heat_per_mol_j=q_inj,
        cumulative_heat_j=q_cum,
        cell_concs_m=m_tot,
        ligand_concs_m=l_tot,
        injection_volumes_l=vols,
        wiseman_c=float(c_val),
        temperature_k=protocol.temperature_k,
    )


def simulate_itc_two_independent_sites(
    protocol: ITCProtocol,
    n1: float,
    kd1_m: float,
    dh1_j_mol: float,
    n2: float,
    kd2_m: float,
    dh2_j_mol: float,
    q_dilution_j_mol: float = 0.0,
) -> ITCIsotherm:
    """Simulate ITC titration for two independent non-identical binding site classes."""
    vols, m_tot, l_tot = _microcal_concentrations(protocol)
    v0 = protocol.cell_volume_l
    ka1, ka2 = 1.0 / kd1_m, 1.0 / kd2_m

    q_cum = np.empty(len(vols), dtype=np.float64)
    q_inj = np.empty(len(vols), dtype=np.float64)
    q_prev = 0.0
    for i in range(len(vols)):
        mt, lt = float(m_tot[i]), float(l_tot[i])

        def _mass_res(l_free: float) -> float:
            b1 = n1 * mt * (ka1 * l_free) / (1.0 + ka1 * l_free)
            b2 = n2 * mt * (ka2 * l_free) / (1.0 + ka2 * l_free)
            return l_free + b1 + b2 - lt

        l_sol = float(brentq(_mass_res, 0.0, lt, xtol=1e-18, rtol=1e-12)) if lt > 0.0 else 0.0
        b1 = n1 * mt * (ka1 * l_sol) / (1.0 + ka1 * l_sol)
        b2 = n2 * mt * (ka2 * l_sol) / (1.0 + ka2 * l_sol)
        q_cur = v0 * (b1 * dh1_j_mol + b2 * dh2_j_mol)
        dq = q_cur + (vols[i] / v0) * (0.5 * (q_cur + q_prev)) - q_prev
        q_cum[i] = q_cur
        q_inj[i] = dq / (vols[i] * protocol.syringe_conc_m) + q_dilution_j_mol
        q_prev = q_cur

    return ITCIsotherm(
        molar_ratio=l_tot / np.maximum(m_tot, EPS_SAFE),
        heat_per_mol_j=q_inj,
        cumulative_heat_j=q_cum,
        cell_concs_m=m_tot,
        ligand_concs_m=l_tot,
        injection_volumes_l=vols,
        wiseman_c=float((n1 * ka1 + n2 * ka2) * protocol.cell_conc_m),
        temperature_k=protocol.temperature_k,
    )


def simulate_itc_sequential_2site(
    protocol: ITCProtocol,
    kd1_m: float,
    dh1_j_mol: float,
    kd2_m: float,
    dh2_j_mol: float,
    q_dilution_j_mol: float = 0.0,
) -> ITCIsotherm:
    """Simulate sequential 2-site Adair cooperative binding ITC isotherm.

    Microscopic/macroscopic association constants ``K1 = 1/kd1``, ``K2 = 1/kd2``;
    ``dh2`` is the stepwise enthalpy of binding the second ligand.
    """
    vols, m_tot, l_tot = _microcal_concentrations(protocol)
    v0 = protocol.cell_volume_l
    k1, k2 = 1.0 / kd1_m, 1.0 / kd2_m

    q_cum = np.empty(len(vols), dtype=np.float64)
    q_inj = np.empty(len(vols), dtype=np.float64)
    q_prev = 0.0
    for i in range(len(vols)):
        mt, lt = float(m_tot[i]), float(l_tot[i])

        def _res(lf: float) -> float:
            denom = 1.0 + k1 * lf + k1 * k2 * lf * lf
            return lf + mt * (k1 * lf + 2.0 * k1 * k2 * lf * lf) / denom - lt

        lf_sol = float(brentq(_res, 0.0, lt, xtol=1e-18, rtol=1e-12)) if lt > 0.0 else 0.0
        denom = 1.0 + k1 * lf_sol + k1 * k2 * lf_sol * lf_sol
        f1 = (k1 * lf_sol) / denom
        f2 = (k1 * k2 * lf_sol * lf_sol) / denom
        q_cur = v0 * mt * (f1 * dh1_j_mol + f2 * (dh1_j_mol + dh2_j_mol))
        dq = q_cur + (vols[i] / v0) * (0.5 * (q_cur + q_prev)) - q_prev
        q_cum[i] = q_cur
        q_inj[i] = dq / (vols[i] * protocol.syringe_conc_m) + q_dilution_j_mol
        q_prev = q_cur

    return ITCIsotherm(
        molar_ratio=l_tot / np.maximum(m_tot, EPS_SAFE),
        heat_per_mol_j=q_inj,
        cumulative_heat_j=q_cum,
        cell_concs_m=m_tot,
        ligand_concs_m=l_tot,
        injection_volumes_l=vols,
        wiseman_c=float(k1 * protocol.cell_conc_m),
        temperature_k=protocol.temperature_k,
    )


def simulate_itc_competitive(
    protocol: ITCProtocol,
    weak_ligand_cell_m: float,
    kd_weak_m: float,
    dh_weak_j_mol: float,
    kd_tight_m: float,
    dh_tight_j_mol: float,
    stoichiometry_n: float = 1.0,
    q_dilution_j_mol: float = 0.0,
) -> ITCIsotherm:
    """Exact Sigurskjold (2000) competitive displacement ITC model.

    Titrating a tight (e.g. 10 pM) inhibitor ``A`` from the syringe into cell
    containing macromolecule ``M`` pre-saturated with weak reporter ``B`` shifts
    the apparent ``c``-value down into the measurable Wiseman window.
    Solves the strictly monotonic free-``[M]`` mass balance via Brent's method
    (avoiding cubic cancellation errors down to sub-picomolar ``K_D``).
    """
    require_positive(weak_ligand_cell_m, "weak_ligand_cell_m")
    require_positive(kd_weak_m, "kd_weak_m")
    require_positive(kd_tight_m, "kd_tight_m")

    vols, m_tot, a_tot = _microcal_concentrations(protocol)
    v0 = protocol.cell_volume_l
    v_cum = np.cumsum(vols)
    ratio = v_cum / (2.0 * v0)
    b_tot = weak_ligand_cell_m * (1.0 - ratio) / (1.0 + ratio)
    ka, kb = 1.0 / kd_tight_m, 1.0 / kd_weak_m

    # Initial bound state BEFORE injection 1 (used for baseline Q_0)
    def _solve_state(m_s: float, a_t: float, b_t: float) -> tuple[float, float]:
        if m_s <= 0.0:
            return 0.0, 0.0

        def _res(m_f: float) -> float:
            ma = m_f * (ka * a_t) / (1.0 + ka * m_f)
            mb = m_f * (kb * b_t) / (1.0 + kb * m_f)
            return m_f + ma + mb - m_s

        m_sol = float(brentq(_res, 0.0, m_s, xtol=1e-18, rtol=1e-12))
        ma = m_sol * (ka * a_t) / (1.0 + ka * m_sol)
        mb = m_sol * (kb * b_t) / (1.0 + kb * m_sol)
        return float(ma), float(mb)

    ma0, mb0 = _solve_state(stoichiometry_n * protocol.cell_conc_m, 0.0, weak_ligand_cell_m)
    q_prev = v0 * (ma0 * dh_tight_j_mol + mb0 * dh_weak_j_mol)
    q_cum = np.empty(len(vols), dtype=np.float64)
    q_inj = np.empty(len(vols), dtype=np.float64)
    for i in range(len(vols)):
        ma, mb = _solve_state(stoichiometry_n * float(m_tot[i]), float(a_tot[i]), float(b_tot[i]))
        q_cur = v0 * (ma * dh_tight_j_mol + mb * dh_weak_j_mol)
        dq = q_cur + (vols[i] / v0) * (0.5 * (q_cur + q_prev)) - q_prev
        q_cum[i] = q_cur - v0 * (ma0 * dh_tight_j_mol + mb0 * dh_weak_j_mol)
        q_inj[i] = dq / (vols[i] * protocol.syringe_conc_m) + q_dilution_j_mol
        q_prev = q_cur

    k_app = ka / (1.0 + kb * weak_ligand_cell_m)
    return ITCIsotherm(
        molar_ratio=a_tot / np.maximum(m_tot, EPS_SAFE),
        heat_per_mol_j=q_inj,
        cumulative_heat_j=q_cum,
        cell_concs_m=m_tot,
        ligand_concs_m=a_tot,
        injection_volumes_l=vols,
        wiseman_c=float(stoichiometry_n * protocol.cell_conc_m * k_app),
        temperature_k=protocol.temperature_k,
    )


def fit_itc_single_site(
    protocol: ITCProtocol,
    observed_heat_per_mol_j: np.ndarray,
    fit_dilution: bool = True,
    ligand_heavy_atoms: int | None = None,
) -> ITCFitResult:
    """Fit Wiseman single-site parameters ``(n, K_D, dH, q_dil)`` to an ITC isotherm."""
    q_obs = require_finite_array(observed_heat_per_mol_j, "observed_heat_per_mol_j", min_len=5)
    vols = protocol.volumes_array()
    if q_obs.shape != vols.shape:
        raise ValidationError(f"Expected {len(vols)} injection heats, got {len(q_obs)}.")

    dh0 = float(q_obs[1] - q_obs[-1]) if abs(q_obs[1] - q_obs[-1]) > 500.0 else -30000.0
    q_dil0 = float(q_obs[-1]) if fit_dilution else 0.0
    scale_dh = max(abs(dh0), 10000.0)
    # Multi-start over log10(Kd) spanning pM to mM
    kd_seeds = [-10.0, -8.5, -7.0, -5.5, -4.0]
    best_sol = None

    for log_kd0 in kd_seeds:
        if fit_dilution:
            x0 = np.array([1.0, log_kd0, dh0 / scale_dh, q_dil0 / scale_dh])
            lb = np.array([0.2, -13.0, -25.0, -10.0])
            ub = np.array([5.0, -1.0, 25.0, 10.0])
        else:
            x0 = np.array([1.0, log_kd0, dh0 / scale_dh])
            lb = np.array([0.2, -13.0, -25.0])
            ub = np.array([5.0, -1.0, 25.0])

        def _res(theta: np.ndarray) -> np.ndarray:
            n_val = float(theta[0])
            kd_val = float(10.0 ** theta[1])
            dh_val = float(theta[2] * scale_dh)
            qd_val = float(theta[3] * scale_dh) if fit_dilution else 0.0
            sim = simulate_itc_single_site(protocol, n_val, kd_val, dh_val, qd_val)
            return np.asarray(sim.heat_per_mol_j - q_obs, dtype=np.float64)

        sol = least_squares(_res, x0=x0, bounds=(lb, ub), method="trf", ftol=1e-10, xtol=1e-10)
        if best_sol is None or sol.cost < best_sol.cost:
            best_sol = sol

    assert best_sol is not None
    n_fit = float(best_sol.x[0])
    log_kd_fit = float(best_sol.x[1])
    kd_fit = float(10.0**log_kd_fit)
    dh_fit = float(best_sol.x[2] * scale_dh)
    qd_fit = float(best_sol.x[3] * scale_dh) if fit_dilution else 0.0

    pred = simulate_itc_single_site(protocol, n_fit, kd_fit, dh_fit, qd_fit)
    res_vec = pred.heat_per_mol_j - q_obs
    rss = float(np.sum(res_vec**2))
    dof = max(len(q_obs) - len(best_sol.x), 1)
    s2 = rss / dof
    cov = s2 * np.linalg.pinv(best_sol.jac.T @ best_sol.jac, rcond=1e-12)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))

    ss_tot = float(np.sum((q_obs - np.mean(q_obs)) ** 2))
    r2 = 1.0 - rss / max(ss_tot, EPS_SAFE)
    dg = kd_to_dg(kd_fit, temp_k=protocol.temperature_k)
    tds = dh_fit - dg
    c_val = n_fit * protocol.cell_conc_m / kd_fit
    if c_val < 5.0:
        c_status = "low_c_hyperbolic"
    elif c_val <= 500.0:
        c_status = "optimal_sigmoid"
    elif c_val <= 1000.0:
        c_status = "high_c_steep"
    else:
        c_status = "saturated_use_displacement"

    le_val: float | None = None
    if ligand_heavy_atoms is not None and ligand_heavy_atoms > 0:
        le_val = float(-j_to_kcal(dg) / ligand_heavy_atoms)

    return ITCFitResult(
        stoichiometry_n=n_fit,
        ka_m_inv=1.0 / kd_fit,
        kd_m=kd_fit,
        dh_j_mol=dh_fit,
        dg_j_mol=dg,
        tds_j_mol=tds,
        q_dilution_j_mol=qd_fit,
        wiseman_c=float(c_val),
        c_status=c_status,
        se_n=float(se[0]),
        se_log10_kd=float(se[1]),
        se_dh_j_mol=float(se[2] * scale_dh),
        rmse_j_mol=float(np.sqrt(rss / len(q_obs))),
        r_squared=float(r2),
        fitted_heat_per_mol_j=pred.heat_per_mol_j,
        ligand_efficiency_kcal_ha=le_val,
    )


def fit_itc_competitive(
    protocol: ITCProtocol,
    weak_ligand_cell_m: float,
    kd_weak_m: float,
    dh_weak_j_mol: float,
    observed_heat_per_mol_j: np.ndarray,
    stoichiometry_n: float = 1.0,
) -> tuple[float, float, float]:
    """Recover tight-binder ``(K_D, dH, RMSE)`` from competitive displacement ITC."""
    q_obs = require_finite_array(observed_heat_per_mol_j, "observed_heat_per_mol_j", min_len=5)
    dh0 = float(q_obs[1] - q_obs[-1])
    scale = max(abs(dh0), 15000.0)
    best_sol = None
    for log_kd0 in (-12.5, -11.0, -9.5, -8.0):
        def _res(theta: np.ndarray) -> np.ndarray:
            kd_t = float(10.0 ** theta[0])
            dh_t = float(theta[1] * scale)
            sim = simulate_itc_competitive(
                protocol, weak_ligand_cell_m, kd_weak_m, dh_weak_j_mol, kd_t, dh_t, stoichiometry_n
            )
            return np.asarray(sim.heat_per_mol_j - q_obs, dtype=np.float64)

        sol = least_squares(
            _res,
            x0=np.array([log_kd0, dh0 / scale]),
            bounds=([-14.0, -30.0], [-4.0, 30.0]),
            method="trf",
        )
        if best_sol is None or sol.cost < best_sol.cost:
            best_sol = sol

    assert best_sol is not None
    kd_fit = float(10.0 ** best_sol.x[0])
    dh_fit = float(best_sol.x[1] * scale)
    rmse = float(np.sqrt(np.mean(best_sol.fun**2)))
    return kd_fit, dh_fit, rmse


def simulate_and_deconvolve_thermogram(
    protocol: ITCProtocol,
    isotherm: ITCIsotherm,
    tau_calorimeter_s: float = 12.0,
    dt_s: float = 1.0,
    noise_uw: float = 0.015,
    baseline_dp_uw: float = 5.0,
    seed: int = 42,
) -> ITCThermogram:
    """Convolve discrete injection heats with calorimeter RC lag and apply Tian deconvolution.

    Forward model: ``tau_c * d(DP)/dt + DP = baseline + P_inj(t)``.
    Inverse (Tian 1923): ``P_true(t) = DP(t) + tau_c * d(DP)/dt`` using
    Savitzky-Golay regularized differentiation to suppress high-frequency noise.
    """
    require_positive(tau_calorimeter_s, "tau_calorimeter_s")
    require_positive(dt_s, "dt_s")
    vols = protocol.volumes_array()
    n_inj = len(vols)
    t_pre = 60.0
    t_end = t_pre + n_inj * protocol.spacing_s + 60.0
    n_pts = int(np.ceil(t_end / dt_s)) + 1
    times = np.linspace(0.0, t_end, n_pts)
    dt = float(times[1] - times[0])

    # True heat pulse integrals in microjoules (1 uW * 1 s = 1 uJ)
    true_heats_uj = isotherm.heat_per_mol_j * vols * protocol.syringe_conc_m * 1e6
    p_true = np.zeros(n_pts, dtype=np.float64)
    starts = np.empty(n_inj, dtype=np.float64)
    ends = np.empty(n_inj, dtype=np.float64)
    inj_dur = 4.0
    for i in range(n_inj):
        t0 = t_pre + i * protocol.spacing_s
        starts[i] = t0
        ends[i] = t0 + protocol.spacing_s - 5.0
        # Smooth Gaussian-shaped heat pulse conserving exact integral area
        sigma_p = 0.5 * inj_dur
        g_pulse = np.exp(-0.5 * ((times - (t0 + 2.0 * sigma_p)) / sigma_p) ** 2)
        area = float(trapezoid(g_pulse, times))
        if area > EPS_SAFE:
            p_true += g_pulse * (true_heats_uj[i] / area)

    # Exact exponential RC convolution
    dp = np.full(n_pts, baseline_dp_uw, dtype=np.float64)
    alpha = float(1.0 - np.exp(-dt / tau_calorimeter_s))
    for k in range(1, n_pts):
        dp[k] = dp[k - 1] + alpha * (baseline_dp_uw + p_true[k] - dp[k - 1])

    rng = np.random.default_rng(seed)
    raw_dp = dp + rng.normal(0.0, noise_uw, size=n_pts)

    # Tian deconvolution with regularized Savitzky-Golay derivative
    dp_smooth = savgol_filter(raw_dp, window_length=7, polyorder=3, deriv=0)
    ddp_dt = savgol_filter(raw_dp, window_length=9, polyorder=3, deriv=1, delta=dt)
    p_deconv = dp_smooth + tau_calorimeter_s * ddp_dt

    # Estimate global baseline from pre- and post-titration flat segments
    base_mask = (times < t_pre - 10.0) | (times > t_end - 30.0)
    b_level = float(np.median(p_deconv[base_mask]))
    p_corr = p_deconv - b_level

    int_heats = np.empty(n_inj, dtype=np.float64)
    for i in range(n_inj):
        mask = (times >= starts[i] - 2.0) & (times <= ends[i])
        int_heats[i] = float(trapezoid(p_corr[mask], times[mask]))

    denom = max(float(np.linalg.norm(true_heats_uj)), EPS_SAFE)
    rel_err = float(np.linalg.norm(int_heats - true_heats_uj) / denom)
    return ITCThermogram(
        times_s=times,
        raw_dp_uw=raw_dp,
        deconvolved_power_uw=p_corr,
        peak_starts_s=starts,
        peak_ends_s=ends,
        integrated_heats_uj=int_heats,
        true_heats_uj=true_heats_uj,
        recovery_rel_err=rel_err,
    )


def analyze_protonation_linkage(
    buffer_names: Sequence[str],
    dh_ion_j_mol: Sequence[float],
    dh_obs_j_mol: Sequence[float],
) -> ProtonationLinkageResult:
    """Regress ``dH_obs = dH_int + n_H * dH_ion`` across buffers of distinct ionization heat."""
    ion = require_finite_array(np.asarray(dh_ion_j_mol), "dh_ion_j_mol", min_len=3)
    obs = require_finite_array(np.asarray(dh_obs_j_mol), "dh_obs_j_mol", min_len=3)
    if len(buffer_names) != len(ion) or ion.shape != obs.shape:
        raise ValidationError("buffer_names, dh_ion_j_mol, and dh_obs_j_mol must have equal lengths.")
    coeffs = np.polyfit(ion, obs, deg=1)
    n_h = float(coeffs[0])
    dh_int = float(coeffs[1])
    pred = dh_int + n_h * ion
    ss_res = float(np.sum((obs - pred) ** 2))
    ss_tot = float(np.sum((obs - np.mean(obs)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, EPS_SAFE)

    if abs(n_h) < 0.15:
        interp = "negligible proton transfer upon binding"
    elif n_h > 0.0:
        interp = f"net uptake of {n_h:.2f} protons from buffer by complex"
    else:
        interp = f"net release of {abs(n_h):.2f} protons to buffer upon binding"

    return ProtonationLinkageResult(
        buffer_names=tuple(buffer_names),
        dh_ion_j_mol=ion,
        dh_obs_j_mol=obs,
        dh_intrinsic_j_mol=dh_int,
        n_protons=n_h,
        r_squared=float(r2),
        interpretation=interp,
    )


def analyze_heat_capacity_series(
    temps_k: Sequence[float],
    dh_obs_j_mol: Sequence[float],
    kd_obs_m: Sequence[float],
    t_ref_k: float = T_REF_K,
) -> HeatCapacityResult:
    """Fit ``dCp`` from temperature-series ITC enthalpies and estimate buried apolar SASA.

    Uses ``dH(T) = dH(T_ref) + dCp * (T - T_ref)`` and the Spolar-Record empirical
    relation ``dCp [cal/(mol*K)] ~= -0.32 * dASA_apolar + 0.14 * dASA_polar``
    (approx. ``-1.34 J/(mol*K*A^2)`` for purely hydrophobic burial estimate).
    """
    t = require_finite_array(np.asarray(temps_k), "temps_k", min_len=3)
    dh = require_finite_array(np.asarray(dh_obs_j_mol), "dh_obs_j_mol", min_len=3)
    kds = require_finite_array(np.asarray(kd_obs_m), "kd_obs_m", min_len=3)
    if not (t.shape == dh.shape == kds.shape):
        raise ValidationError("Temperature series arrays must share equal lengths.")

    dg = np.array([kd_to_dg(float(k), temp_k=float(tk)) for k, tk in zip(kds, t)])
    coeffs = np.polyfit(t - t_ref_k, dh, deg=1)
    dcp = float(coeffs[0])
    dh_ref = float(coeffs[1])
    dg_ref = float(np.interp(t_ref_k, t, dg)) if (t.min() <= t_ref_k <= t.max()) else float(dg[len(dg) // 2])
    ds_ref = (dh_ref - dg_ref) / t_ref_k

    pred = dh_ref + dcp * (t - t_ref_k)
    ss_res = float(np.sum((dh - pred) ** 2))
    ss_tot = float(np.sum((dh - np.mean(dh)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, EPS_SAFE)

    t_h0 = float(t_ref_k - dh_ref / dcp) if abs(dcp) > EPS_SAFE else float("nan")
    t_s0 = float(t_ref_k * np.exp(-ds_ref / dcp)) if abs(dcp) > EPS_SAFE else float("nan")
    # Convert dCp < 0 to approximate buried hydrophobic surface area (A^2)
    buried_sasa = float(max(-dcp / 1.34, 0.0))

    return HeatCapacityResult(
        temps_k=t,
        dh_obs_j_mol=dh,
        dg_obs_j_mol=dg,
        dcp_j_mol_k=dcp,
        dh_ref_j_mol=dh_ref,
        ds_ref_j_mol_k=ds_ref,
        t_h_zero_k=t_h0,
        t_s_zero_k=t_s0,
        est_buried_apolar_sasa_a2=buried_sasa,
        r_squared=float(r2),
    )


def krug_compensation_test(
    dh_list_j_mol: Sequence[float],
    tds_list_j_mol: Sequence[float],
    temps_k: Sequence[float],
) -> dict[str, float | bool]:
    """Krug et al. (1976) diagnostic testing real vs spurious dH-TdS compensation.

    Computes the harmonic mean temperature ``T_hm = N / sum(1/T_i)`` and compares
    the fitted slope ``beta = d(dH)/d(dS)`` against ``T_hm``. Compensation is flagged
    as potentially artifactual if ``beta`` falls inside the 95% confidence band of ``T_hm``.
    """
    dh = require_finite_array(np.asarray(dh_list_j_mol), "dh_list_j_mol", min_len=4)
    tds = require_finite_array(np.asarray(tds_list_j_mol), "tds_list_j_mol", min_len=4)
    t = require_finite_array(np.asarray(temps_k), "temps_k", min_len=4)
    ds = tds / t
    t_hm = float(len(t) / np.sum(1.0 / t))
    coeffs = np.polyfit(ds, dh, deg=1)
    beta = float(coeffs[0])
    intercept = float(coeffs[1])
    pred = beta * ds + intercept
    dof = max(len(dh) - 2, 1)
    s_res = float(np.sqrt(np.sum((dh - pred) ** 2) / dof))
    s_x = float(np.sqrt(np.sum((ds - np.mean(ds)) ** 2)))
    se_beta = s_res / max(s_x, EPS_SAFE)
    t_stat_vs_thm = abs(beta - t_hm) / max(se_beta, EPS_SAFE)
    r_val = float(np.corrcoef(dh, tds)[0, 1])
    return {
        "harmonic_mean_temp_k": t_hm,
        "compensation_temp_k": beta,
        "se_slope_k": se_beta,
        "correlation_r": r_val,
        "t_stat_vs_thm": float(t_stat_vs_thm),
        "likely_genuine": bool(t_stat_vs_thm > 2.5 and abs(beta - t_hm) > 15.0),
    }
