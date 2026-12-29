"""Residence-time driven in-vivo target engagement PK/PD and kinetic selectivity.

Connects measured biophysical rates (``k_on``, ``k_off``, ``tau = 1/k_off``)
directly to open-system multi-dose pharmacokinetics and target turnover:

.. math::

    \\frac{dC_u}{dt} &= \\text{PK}(t) - k_{el} C_u \\\\
    \\frac{dT}{dt} &= k_{syn} - k_{deg} T - k_{on} C_u T + k_{off} [CT] \\\\
    \\frac{d[CT]}{dt} &= k_{on} C_u T - (k_{off} + k_{int}) [CT] \\\\
    \\frac{dB}{dt} &= k_{in} \\left(1 - E_{\\max} \\operatorname{TO}(t)\\right) - k_{out} B

Compares dynamic *open-system* occupancy ``TO(t)`` against instantaneous
*closed-equilibrium* occupancy ``C_u(t) / (C_u(t) + K_D)`` to quantify the true
in-vivo residence-time durability advantage (limited by target resynthesis
``k_deg`` / internalization ``k_int``), computes counter-clockwise hysteresis
loop area, and evaluates Kinetic Selectivity Index (KSI) against off-targets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp, trapezoid

from .constants import (
    EPS_SAFE,
    ConvergenceError,
    ValidationError,
    require_nonnegative,
    require_positive,
)


@dataclass(frozen=True)
class PKConfig:
    """1- or 2-compartment oral/IV pharmacokinetic dosing schedule."""

    dose_mg: float = 30.0
    mw_g_mol: float = 450.0
    bioavailability: float = 0.70
    fu_plasma: float = 0.12
    vd_l: float = 45.0
    cl_l_h: float = 12.0
    ka_oral_h_inv: float = 1.4
    route: str = "oral"  # "oral" or "iv"
    # Optional 2-compartment peripheral distribution (set q_l_h > 0 to enable)
    q_l_h: float = 0.0
    vp_l: float = 35.0
    dose_interval_h: float = 24.0
    n_doses: int = 3

    def __post_init__(self) -> None:
        require_positive(self.dose_mg, "dose_mg")
        require_positive(self.mw_g_mol, "mw_g_mol")
        if not (0.0 < self.bioavailability <= 1.0):
            raise ValidationError("bioavailability must lie in (0, 1].")
        if not (0.0 < self.fu_plasma <= 1.0):
            raise ValidationError("fu_plasma must lie in (0, 1].")
        require_positive(self.vd_l, "vd_l")
        require_positive(self.cl_l_h, "cl_l_h")
        require_positive(self.dose_interval_h, "dose_interval_h")
        if self.route not in ("oral", "iv"):
            raise ValidationError(f"route must be 'oral' or 'iv'; got '{self.route}'.")
        if self.n_doses < 1:
            raise ValidationError("n_doses must be >= 1.")


@dataclass(frozen=True)
class TargetParams:
    """Target binding kinetics and cellular turnover rates."""

    ka_m_inv_s_inv: float = 8.0e5
    kd_s_inv: float = 3.0e-5  # tau ~ 9.26 h
    target_conc_m: float = 1.0e-9
    target_half_life_h: float = 24.0
    complex_half_life_h: float | None = None  # defaults to target_half_life_h
    emax: float = 0.95
    biomarker_half_life_h: float = 8.0

    def __post_init__(self) -> None:
        require_positive(self.ka_m_inv_s_inv, "ka_m_inv_s_inv")
        require_positive(self.kd_s_inv, "kd_s_inv")
        require_positive(self.target_conc_m, "target_conc_m")
        require_positive(self.target_half_life_h, "target_half_life_h")
        require_nonnegative(self.emax, "emax")
        require_positive(self.biomarker_half_life_h, "biomarker_half_life_h")

    @property
    def kd_eq_m(self) -> float:
        return self.kd_s_inv / self.ka_m_inv_s_inv

    @property
    def residence_time_h(self) -> float:
        return (1.0 / self.kd_s_inv) / 3600.0


@dataclass(frozen=True)
class TargetEngagementResult:
    """Full simulated time course and durability metrics for target engagement."""

    times_h: np.ndarray
    cu_plasma_m: np.ndarray
    free_target_m: np.ndarray
    complex_m: np.ndarray
    occupancy_open: np.ndarray
    occupancy_closed_eq: np.ndarray
    biomarker_frac: np.ndarray
    pk_mass_balance_rel_err: float
    auo_open_h: float
    auo_closed_h: float
    residence_time_gain_ratio: float
    time_above_80pct_h: float
    trough_occupancy_last_dose: float
    peak_occupancy_last_dose: float
    hysteresis_loop_area: float
    effective_complex_tau_h: float


@dataclass(frozen=True)
class SelectivityWindowResult:
    """Kinetic selectivity comparing on-target vs off-target engagement over time."""

    times_h: np.ndarray
    to_on_target: np.ndarray
    to_off_target: np.ndarray
    ksi_ratio: float
    selectivity_index_auc: float
    mean_window_gap: float


def _dose_mol(pk: PKConfig) -> float:
    return float((pk.dose_mg * 1e-3 / pk.mw_g_mol) * (pk.bioavailability if pk.route == "oral" else 1.0))


def simulate_target_engagement(
    pk: PKConfig,
    target: TargetParams,
    t_end_h: float | None = None,
    n_points: int = 361,
) -> TargetEngagementResult:
    """Simulate coupled multi-dose PK, dynamic target engagement, and PD biomarker."""
    total_h = float(pk.n_doses * pk.dose_interval_h) if t_end_h is None else float(t_end_h)
    require_positive(total_h, "t_end_h")
    times = np.linspace(0.0, total_h, max(50, n_points))

    # Convert biophysical rates to hour^-1 units for numerical conditioning
    k_on_h = target.ka_m_inv_s_inv * 3600.0
    k_off_h = target.kd_s_inv * 3600.0
    k_deg = float(np.log(2.0) / target.target_half_life_h)
    k_int = k_deg if target.complex_half_life_h is None else float(np.log(2.0) / target.complex_half_life_h)
    k_syn = k_deg * target.target_conc_m
    k_out = float(np.log(2.0) / target.biomarker_half_life_h)
    k_in = k_out * 1.0  # normalized baseline biomarker = 1.0

    k_el = pk.cl_l_h / pk.vd_l
    k12 = pk.q_l_h / pk.vd_l if pk.q_l_h > 0.0 else 0.0
    k21 = pk.q_l_h / pk.vp_l if pk.q_l_h > 0.0 else 0.0
    d_mol = _dose_mol(pk)

    # State: [A_gut (mol), A_central (mol), A_periph (mol), T (M), CT (M), B (norm), A_elim (mol)]
    y = np.array([0.0, 0.0, 0.0, target.target_conc_m, 0.0, 1.0, 0.0], dtype=np.float64)
    dose_times = [i * pk.dose_interval_h for i in range(pk.n_doses) if i * pk.dose_interval_h < total_h]
    breaks = sorted({0.0, total_h, *dose_times})

    out_states = np.empty((len(y), len(times)), dtype=np.float64)
    total_dosed_mol = 0.0

    def _rhs(_t: float, s: np.ndarray) -> np.ndarray:
        a_gut, a_cen, a_per, t_free, ct, bm, _a_elim = [float(v) for v in s]
        a_gut = max(a_gut, 0.0)
        a_cen = max(a_cen, 0.0)
        a_per = max(a_per, 0.0)
        t_free = max(t_free, 0.0)
        ct = max(ct, 0.0)
        cu = (a_cen / pk.vd_l) * pk.fu_plasma

        d_gut = -pk.ka_oral_h_inv * a_gut if pk.route == "oral" else 0.0
        abs_rate = pk.ka_oral_h_inv * a_gut if pk.route == "oral" else 0.0
        elim_rate = k_el * a_cen
        d_cen = abs_rate - elim_rate - k12 * a_cen + k21 * a_per
        d_per = k12 * a_cen - k21 * a_per
        bind = k_on_h * cu * t_free
        unbind = k_off_h * ct
        d_t = k_syn - k_deg * t_free - bind + unbind
        d_ct = bind - (k_off_h + k_int) * ct
        to = ct / max(t_free + ct, EPS_SAFE)
        d_bm = k_in * (1.0 - target.emax * to) - k_out * bm
        return np.array([d_gut, d_cen, d_per, d_t, d_ct, d_bm, elim_rate], dtype=np.float64)

    for seg_idx in range(len(breaks) - 1):
        t_a, t_b = breaks[seg_idx], breaks[seg_idx + 1]
        if any(abs(t_a - dt_val) < 1e-12 for dt_val in dose_times):
            if pk.route == "oral":
                y[0] += d_mol
            else:
                y[1] += d_mol
            total_dosed_mol += d_mol

        if seg_idx == len(breaks) - 2:
            mask = (times >= t_a) & (times <= t_b)
        else:
            mask = (times >= t_a) & (times < t_b)
        t_eval = times[mask]
        eval_end = (
            np.unique(np.concatenate([t_eval, np.array([t_b])]))
            if t_eval.size > 0
            else np.array([t_b])
        )
        sol = solve_ivp(_rhs, (t_a, t_b), y, method="Radau", t_eval=eval_end, rtol=1e-8, atol=1e-12)
        if not sol.success:
            raise ConvergenceError(f"PK/PD Radau integration failed on [{t_a}, {t_b}]: {sol.message}")
        y = sol.y[:, -1].copy()
        if t_eval.size > 0:
            idx_map = np.searchsorted(sol.t, t_eval)
            out_states[:, mask] = sol.y[:, idx_map]

    a_gut_arr, a_cen_arr, a_per_arr, t_arr, ct_arr, bm_arr, elim_arr = out_states
    cu_arr = np.maximum((a_cen_arr / pk.vd_l) * pk.fu_plasma, 0.0)
    t_arr = np.maximum(t_arr, 0.0)
    ct_arr = np.maximum(ct_arr, 0.0)
    to_open = ct_arr / np.maximum(t_arr + ct_arr, EPS_SAFE)
    to_closed = cu_arr / (cu_arr + target.kd_eq_m)

    # PK mass balance conservation: remaining compartments + eliminated == total dosed
    pk_total_end = float(a_gut_arr[-1] + a_cen_arr[-1] + a_per_arr[-1] + elim_arr[-1])
    pk_err = abs(pk_total_end - total_dosed_mol) / max(total_dosed_mol, EPS_SAFE)

    auo_open = float(trapezoid(to_open, times))
    auo_closed = float(trapezoid(to_closed, times))
    gain = auo_open / max(auo_closed, EPS_SAFE)
    dt_step = float(times[1] - times[0])
    t_above_80 = float(np.sum(to_open >= 0.80) * dt_step)

    last_start = (pk.n_doses - 1) * pk.dose_interval_h
    last_mask = times >= last_start
    trough_last = float(to_open[last_mask][-1]) if np.any(last_mask) else float(to_open[-1])
    peak_last = float(np.max(to_open[last_mask])) if np.any(last_mask) else float(np.max(to_open))

    # Signed shoelace hysteresis area in (log10(Cu), TO) plane over final dose interval
    cu_last = np.log10(np.maximum(cu_arr[last_mask], 1e-15))
    to_last = to_open[last_mask]
    hyst_area = (
        0.5
        * abs(float(np.dot(cu_last[:-1], to_last[1:]) - np.dot(cu_last[1:], to_last[:-1])))
        if len(cu_last) > 3
        else 0.0
    )

    # Effective complex lifetime accounts for both dissociation and turnover
    tau_eff_h = 1.0 / max(k_off_h + k_int, EPS_SAFE)

    return TargetEngagementResult(
        times_h=times,
        cu_plasma_m=cu_arr,
        free_target_m=t_arr,
        complex_m=ct_arr,
        occupancy_open=to_open,
        occupancy_closed_eq=to_closed,
        biomarker_frac=bm_arr,
        pk_mass_balance_rel_err=float(pk_err),
        auo_open_h=auo_open,
        auo_closed_h=auo_closed,
        residence_time_gain_ratio=float(gain),
        time_above_80pct_h=t_above_80,
        trough_occupancy_last_dose=trough_last,
        peak_occupancy_last_dose=peak_last,
        hysteresis_loop_area=float(hyst_area),
        effective_complex_tau_h=float(tau_eff_h),
    )


def evaluate_kinetic_selectivity(
    pk: PKConfig,
    on_target: TargetParams,
    off_target: TargetParams,
) -> SelectivityWindowResult:
    """Compare dynamic on-target vs off-target occupancy over the dosing interval."""
    res_on = simulate_target_engagement(pk, on_target)
    res_off = simulate_target_engagement(pk, off_target)
    ksi = off_target.kd_s_inv / max(on_target.kd_s_inv, EPS_SAFE)
    auc_sel = res_on.auo_open_h / max(res_off.auo_open_h, EPS_SAFE)
    gap = float(np.mean(res_on.occupancy_open - res_off.occupancy_open))
    return SelectivityWindowResult(
        times_h=res_on.times_h,
        to_on_target=res_on.occupancy_open,
        to_off_target=res_off.occupancy_open,
        ksi_ratio=float(ksi),
        selectivity_index_auc=float(auc_sel),
        mean_window_gap=gap,
    )
