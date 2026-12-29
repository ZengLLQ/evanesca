"""Multi-mechanism label-free binding kinetics engine with analytical Jacobians.

Supports both Multi-Cycle Kinetics (MCK) and Single-Cycle Kinetics (SCK)
across seven mechanistic drug-target interaction models:

1. ``langmuir_1to1``: Exact closed-form piecewise solution and ODE reference.
2. ``langmuir_mtl``: Two-compartment mass-transport limited kinetics with ``k_t``.
3. ``two_state``: Induced-fit conformational change ``A + B <-> AB <-> AB*``.
4. ``heterogeneous``: Two independent parallel immobilized ligand populations.
5. ``bivalent``: Avidity-driven divalent analyte binding ``A + B <-> AB, AB + B <-> AB2``.
6. ``ternary_protac``: Three-body PROTAC/molecular-glue cooperativity & hook effect
   with explicit detailed-balance thermodynamic cycle verification.
7. ``competitive``: Motulsky-Mahan competitive probe/inhibitor kinetics plus
   Calibration-Free Concentration Analysis (CFCA) under strong MTL.

All stiff ODE systems are integrated using SciPy's implicit ``Radau`` solver
with exact analytical Jacobians for machine-precision speed and stability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

from .constants import (
    EPS_SAFE,
    LOG_EXP_CLIP,
    T_REF_K,
    ConvergenceError,
    PhysicalInvariantError,
    ValidationError,
    kd_to_dg,
    require_finite_array,
    require_nonnegative,
    require_positive,
)

MechanismName = Literal[
    "langmuir_1to1",
    "langmuir_mtl",
    "two_state",
    "heterogeneous",
    "bivalent",
]

MECHANISM_PARAM_NAMES: dict[MechanismName, tuple[str, ...]] = {
    "langmuir_1to1": ("ka", "kd", "r_max"),
    "langmuir_mtl": ("ka", "kd", "r_max", "kt"),
    "two_state": ("ka1", "kd1", "ka2", "kd2", "r_max"),
    "heterogeneous": ("ka1", "kd1", "ka2", "kd2", "r_max1", "r_max2"),
    "bivalent": ("ka1", "kd1", "ka2_ru", "kd2", "r_max"),
}


@dataclass(frozen=True)
class InjectionStep:
    """Single analyte injection segment inside an MCK or SCK protocol."""

    conc_m: float
    t_start_s: float
    t_end_s: float

    def __post_init__(self) -> None:
        require_nonnegative(self.conc_m, "conc_m")
        if self.t_end_s <= self.t_start_s:
            raise ValidationError("InjectionStep requires t_end_s > t_start_s.")


@dataclass(frozen=True)
class SensorgramTrace:
    """One recorded or simulated SPR/BLI sensorgram curve (MCK or SCK)."""

    label: str
    times_s: np.ndarray
    response_ru: np.ndarray
    injections: tuple[InjectionStep, ...]
    concentration_m: float = 0.0
    reference_ru: np.ndarray | None = None

    def __post_init__(self) -> None:
        t = require_finite_array(self.times_s, "times_s", min_len=2)
        r = require_finite_array(self.response_ru, "response_ru", min_len=2)
        if t.shape != r.shape:
            raise ValidationError(f"times_s shape {t.shape} != response_ru shape {r.shape}.")
        if np.any(np.diff(t) <= 0.0):
            raise ValidationError(f"Sensorgram '{self.label}' times_s must be strictly increasing.")
        if self.reference_ru is not None:
            ref = require_finite_array(self.reference_ru, "reference_ru", min_len=2)
            if ref.shape != t.shape:
                raise ValidationError("reference_ru shape must match times_s.")

    def concentration_at(self, t_s: float) -> float:
        """Piecewise-constant bulk analyte concentration (M) at time ``t_s``."""
        for step in self.injections:
            if step.t_start_s <= t_s < step.t_end_s:
                return step.conc_m
        return 0.0


@dataclass(frozen=True)
class KineticSummary:
    """Derived binding affinity, residence time, and energetics summary."""

    mechanism: str
    kd_m: float
    dg_j_mol: float
    residence_time_s: float
    half_life_s: float
    ka_eff: float
    kd_eff: float
    r_eq_at_kd_ru: float


@dataclass(frozen=True)
class TernaryEquilibriumResult:
    """PROTAC / molecular-glue three-body equilibrium curve and cooperativity metrics."""

    protac_concs_m: np.ndarray
    ternary_conc_m: np.ndarray
    pd_conc_m: np.ndarray
    ed_conc_m: np.ndarray
    ternary_fraction_limiting: np.ndarray
    alpha_cooperativity: float
    peak_ternary_m: float
    peak_protac_m: float
    tf50_low_m: float | None
    hook_ic50_high_m: float | None
    cycle_closure_rel_err: float


def build_mck_injections(
    concentrations_m: Sequence[float],
    t_assoc_s: float = 120.0,
    t_dissoc_s: float = 240.0,
    t_baseline_s: float = 10.0,
    n_points: int = 360,
) -> tuple[np.ndarray, list[tuple[InjectionStep, ...]]]:
    """Construct a standard Multi-Cycle Kinetics (MCK) time grid and step list."""
    if len(concentrations_m) == 0:
        raise ValidationError("concentrations_m cannot be empty.")
    require_positive(t_assoc_s, "t_assoc_s")
    require_nonnegative(t_dissoc_s, "t_dissoc_s")
    require_nonnegative(t_baseline_s, "t_baseline_s")
    t_end = t_baseline_s + t_assoc_s + t_dissoc_s
    times = np.linspace(0.0, t_end, max(20, n_points))
    steps_list: list[tuple[InjectionStep, ...]] = []
    for c in concentrations_m:
        steps_list.append((InjectionStep(float(c), t_baseline_s, t_baseline_s + t_assoc_s),))
    return times, steps_list


def build_sck_injections(
    concentrations_m: Sequence[float],
    t_assoc_s: float = 90.0,
    t_gap_s: float = 10.0,
    t_final_dissoc_s: float = 300.0,
    t_baseline_s: float = 10.0,
    dt_s: float = 1.0,
) -> tuple[np.ndarray, tuple[InjectionStep, ...]]:
    """Construct a Single-Cycle Kinetics (SCK) escalating injection protocol."""
    if len(concentrations_m) < 2:
        raise ValidationError("SCK protocol requires at least 2 escalating concentrations.")
    require_positive(t_assoc_s, "t_assoc_s")
    require_nonnegative(t_gap_s, "t_gap_s")
    require_positive(t_final_dissoc_s, "t_final_dissoc_s")
    require_positive(dt_s, "dt_s")

    steps: list[InjectionStep] = []
    cur = t_baseline_s
    for idx, c in enumerate(concentrations_m):
        steps.append(InjectionStep(float(c), cur, cur + t_assoc_s))
        cur += t_assoc_s + (t_gap_s if idx < len(concentrations_m) - 1 else 0.0)
    t_end = cur + t_final_dissoc_s
    n_pts = max(50, int(np.ceil(t_end / dt_s)) + 1)
    times = np.linspace(0.0, t_end, n_pts)
    return times, tuple(steps)


def simulate_langmuir_1to1_analytical(
    times_s: np.ndarray,
    injections: Sequence[InjectionStep],
    ka: float,
    kd: float,
    r_max: float,
    r0: float = 0.0,
) -> np.ndarray:
    """Exact piecewise closed-form solution for 1:1 Langmuir binding kinetics.

    Over any constant-concentration interval ``[t_a, t_b]`` with analyte ``C``:
    ``k_obs = ka * C + kd``, ``R_eq = R_max * ka * C / k_obs``, and
    ``R(t) = R_eq + (R(t_a) - R_eq) * exp(-k_obs * (t - t_a))``.
    """
    t = require_finite_array(times_s, "times_s", min_len=2)
    require_positive(ka, "ka")
    require_nonnegative(kd, "kd")
    require_positive(r_max, "r_max")

    sorted_inj = sorted(injections, key=lambda s: s.t_start_s)
    # Collect exact transition breakpoints inside [t[0], t[-1]]
    breaks = sorted(
        {
            float(t[0]),
            float(t[-1]),
            *[
                float(x)
                for s in sorted_inj
                for x in (s.t_start_s, s.t_end_s)
                if t[0] < x < t[-1]
            ],
        }
    )

    def _conc(t_mid: float) -> float:
        for s in sorted_inj:
            if s.t_start_s <= t_mid < s.t_end_s:
                return s.conc_m
        return 0.0

    response = np.empty_like(t)
    r_cur = float(r0)
    for seg_idx in range(len(breaks) - 1):
        t_a, t_b = breaks[seg_idx], breaks[seg_idx + 1]
        conc = _conc(0.5 * (t_a + t_b))
        k_obs = ka * conc + kd
        r_eq = (r_max * ka * conc / k_obs) if k_obs > EPS_SAFE else r_cur
        if seg_idx == len(breaks) - 2:
            mask = (t >= t_a) & (t <= t_b)
        else:
            mask = (t >= t_a) & (t < t_b)
        if np.any(mask):
            dt_vec = t[mask] - t_a
            response[mask] = r_eq + (r_cur - r_eq) * np.exp(-np.clip(k_obs * dt_vec, 0.0, LOG_EXP_CLIP))
        r_cur = float(r_eq + (r_cur - r_eq) * np.exp(-np.clip(k_obs * (t_b - t_a), 0.0, LOG_EXP_CLIP)))
    return response


def _integrate_piecewise_ode(
    times_s: np.ndarray,
    injections: Sequence[InjectionStep],
    y0: np.ndarray,
    rhs_fn: Callable[[float, np.ndarray, float], np.ndarray],
    jac_fn: Callable[[float, np.ndarray, float], np.ndarray],
    obs_fn: Callable[[np.ndarray], np.ndarray],
    rtol: float = 1e-9,
    atol: float = 1e-11,
) -> np.ndarray:
    """Integrate a piecewise-smooth stiff ODE cleanly across injection discontinuities.

    Splitting at exact injection start/stop times guarantees zero step-rejection
    smearing at sharp square-wave concentration transitions.
    """
    t = require_finite_array(times_s, "times_s", min_len=2)
    sorted_inj = sorted(injections, key=lambda s: s.t_start_s)
    breaks = sorted(
        {
            float(t[0]),
            float(t[-1]),
            *[
                float(x)
                for s in sorted_inj
                for x in (s.t_start_s, s.t_end_s)
                if t[0] < x < t[-1]
            ],
        }
    )

    def _conc(t_mid: float) -> float:
        for s in sorted_inj:
            if s.t_start_s <= t_mid < s.t_end_s:
                return s.conc_m
        return 0.0

    states = np.empty((len(y0), len(t)), dtype=np.float64)
    y_cur = np.array(y0, dtype=np.float64)

    for seg_idx in range(len(breaks) - 1):
        t_a, t_b = breaks[seg_idx], breaks[seg_idx + 1]
        conc = _conc(0.5 * (t_a + t_b))
        if seg_idx == len(breaks) - 2:
            mask = (t >= t_a) & (t <= t_b)
        else:
            mask = (t >= t_a) & (t < t_b)
        t_eval = t[mask]
        if t_eval.size == 0:
            # Advance endpoint state only
            sol = solve_ivp(
                fun=lambda ts, ys, c=conc: rhs_fn(ts, ys, c),
                t_span=(t_a, t_b),
                y0=y_cur,
                method="Radau",
                jac=lambda ts, ys, c=conc: jac_fn(ts, ys, c),
                rtol=rtol,
                atol=atol,
            )
            if not sol.success:
                raise ConvergenceError(f"Radau ODE solver failed: {sol.message}")
            y_cur = sol.y[:, -1]
            continue

        # Ensure solver reaches segment endpoint t_b
        eval_with_end = np.unique(np.concatenate([t_eval, np.array([t_b])]))
        sol = solve_ivp(
            fun=lambda ts, ys, c=conc: rhs_fn(ts, ys, c),
            t_span=(t_a, t_b),
            y0=y_cur,
            method="Radau",
            t_eval=eval_with_end,
            jac=lambda ts, ys, c=conc: jac_fn(ts, ys, c),
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise ConvergenceError(f"Radau ODE solver failed on [{t_a}, {t_b}]: {sol.message}")
        y_cur = sol.y[:, -1]
        # Map back exact indices matching t_eval
        idx_map = np.searchsorted(sol.t, t_eval)
        states[:, mask] = sol.y[:, idx_map]

    return obs_fn(states)


def binding_rhs_and_jac(
    mechanism: MechanismName,
    params: Sequence[float],
    conc_m: float,
    state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(dy/dt, analytical_jacobian)`` for any supported binding ODE model."""
    y = np.asarray(state, dtype=np.float64)
    if mechanism == "langmuir_1to1":
        ka, kd, r_max = params
        r_val = float(y[0])
        dy = np.array([ka * conc_m * (r_max - r_val) - kd * r_val], dtype=np.float64)
        jac = np.array([[-(ka * conc_m + kd)]], dtype=np.float64)
        return dy, jac

    if mechanism == "langmuir_mtl":
        ka, kd, r_max, kt = params
        a_s, r_val = float(y[0]), float(y[1])
        flux_bind = ka * a_s * (r_max - r_val) - kd * r_val
        # Surface compartment scaled in RU: dAs/dt = kt*(C - As) - flux_bind
        dy = np.array([kt * (conc_m - a_s) - flux_bind, flux_bind], dtype=np.float64)
        jac = np.array(
            [
                [-kt - ka * (r_max - r_val), ka * a_s + kd],
                [ka * (r_max - r_val), -ka * a_s - kd],
            ],
            dtype=np.float64,
        )
        return dy, jac

    if mechanism == "two_state":
        ka1, kd1, ka2, kd2, r_max = params
        ab, ab_star = float(y[0]), float(y[1])
        free_b = r_max - ab - ab_star
        dab = ka1 * conc_m * free_b - kd1 * ab - ka2 * ab + kd2 * ab_star
        dab_star = ka2 * ab - kd2 * ab_star
        dy = np.array([dab, dab_star], dtype=np.float64)
        jac = np.array(
            [
                [-ka1 * conc_m - kd1 - ka2, -ka1 * conc_m + kd2],
                [ka2, -kd2],
            ],
            dtype=np.float64,
        )
        return dy, jac

    if mechanism == "heterogeneous":
        ka1, kd1, ka2, kd2, r_max1, r_max2 = params
        r1, r2 = float(y[0]), float(y[1])
        dy = np.array(
            [ka1 * conc_m * (r_max1 - r1) - kd1 * r1, ka2 * conc_m * (r_max2 - r2) - kd2 * r2],
            dtype=np.float64,
        )
        jac = np.array(
            [[-(ka1 * conc_m + kd1), 0.0], [0.0, -(ka2 * conc_m + kd2)]],
            dtype=np.float64,
        )
        return dy, jac

    if mechanism == "bivalent":
        ka1, kd1, ka2_ru, kd2, r_max = params
        ab, ab2 = float(y[0]), float(y[1])
        b_free = r_max - ab - 2.0 * ab2
        # Stoichiometric factors: 2*ka1 on first capture, 2*kd2 on avidity release
        r_1_fwd = 2.0 * ka1 * conc_m * b_free
        r_1_rev = kd1 * ab
        r_2_fwd = ka2_ru * ab * b_free
        r_2_rev = 2.0 * kd2 * ab2
        dab = r_1_fwd - r_1_rev - r_2_fwd + r_2_rev
        dab2 = r_2_fwd - r_2_rev
        dy = np.array([dab, dab2], dtype=np.float64)
        k_eq_jac = [
            -2.0 * ka1 * conc_m - kd1 - ka2_ru * (b_free - ab),
            -4.0 * ka1 * conc_m + 2.0 * ka2_ru * ab + 2.0 * kd2,
        ]
        jac = np.array(
            [
                k_eq_jac,
                [ka2_ru * (b_free - ab), -2.0 * ka2_ru * ab - 2.0 * kd2],
            ],
            dtype=np.float64,
        )
        return dy, jac

    raise ValidationError(f"Unsupported binding mechanism '{mechanism}'.")


def _simulate_linear_2x2_exact(
    times_s: np.ndarray,
    injections: Sequence[InjectionStep],
    y0: np.ndarray,
    mat_and_rhs_fn: Callable[[float], tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Exact vectorized 2x2 matrix-exponential solver for piecewise-constant linear ODEs.

    Computes ``y(t) = y_eq + exp(M * dt) @ (y(t_a) - y_eq)`` with negative-exponent
    eigenvalue form so there is zero overflow even for extreme stiffness ratios.
    """
    t = require_finite_array(times_s, "times_s", min_len=2)
    sorted_inj = sorted(injections, key=lambda s: s.t_start_s)
    breaks = sorted(
        {
            float(t[0]),
            float(t[-1]),
            *[
                float(x)
                for s in sorted_inj
                for x in (s.t_start_s, s.t_end_s)
                if t[0] < x < t[-1]
            ],
        }
    )

    def _conc(t_mid: float) -> float:
        for s in sorted_inj:
            if s.t_start_s <= t_mid < s.t_end_s:
                return s.conc_m
        return 0.0

    def _propagate_2x2(m: np.ndarray, v: np.ndarray, dt_arr: np.ndarray) -> np.ndarray:
        tr = float(m[0, 0] + m[1, 1])
        det = float(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0])
        disc = max(0.25 * tr * tr - det, 0.0)
        rad = float(np.sqrt(disc))
        lam1 = 0.5 * tr + rad
        lam2 = 0.5 * tr - rad
        mv = m @ v
        if rad > 1e-12 * max(abs(tr), 1.0):
            e1 = np.exp(np.clip(lam1 * dt_arr, -LOG_EXP_CLIP, 50.0))
            e2 = np.exp(np.clip(lam2 * dt_arr, -LOG_EXP_CLIP, 50.0))
            inv_gap = 1.0 / (lam1 - lam2)
            c0 = (lam1 * e2 - lam2 * e1) * inv_gap
            c1 = (e1 - e2) * inv_gap
        else:
            em = np.exp(np.clip(0.5 * tr * dt_arr, -LOG_EXP_CLIP, 50.0))
            c0 = em * (1.0 - 0.5 * tr * dt_arr)
            c1 = em * dt_arr
        return np.asarray(c0[:, None] * v[None, :] + c1[:, None] * mv[None, :], dtype=np.float64)

    out = np.empty(len(t), dtype=np.float64)
    y_cur = np.array(y0, dtype=np.float64)
    for seg_idx in range(len(breaks) - 1):
        t_a, t_b = breaks[seg_idx], breaks[seg_idx + 1]
        conc = _conc(0.5 * (t_a + t_b))
        mat, rhs = mat_and_rhs_fn(conc)
        det = float(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0])
        if abs(det) > 1e-24:
            inv_m = np.array([[mat[1, 1], -mat[0, 1]], [-mat[1, 0], mat[0, 0]]], dtype=np.float64) / det
            y_eq = -inv_m @ rhs
        else:
            y_eq = np.zeros(2, dtype=np.float64)
        diff = y_cur - y_eq
        if seg_idx == len(breaks) - 2:
            mask = (t >= t_a) & (t <= t_b)
        else:
            mask = (t >= t_a) & (t < t_b)
        if np.any(mask):
            ys = y_eq[None, :] + _propagate_2x2(mat, diff, t[mask] - t_a)
            out[mask] = ys[:, 0] + ys[:, 1]
        y_end = y_eq + _propagate_2x2(mat, diff, np.array([t_b - t_a], dtype=np.float64))[0]
        y_cur = y_end
    return out


def simulate_mechanism(
    mechanism: MechanismName,
    times_s: np.ndarray,
    injections: Sequence[InjectionStep],
    params: Sequence[float],
    use_analytical_1to1: bool = True,
    rtol: float = 1e-9,
    atol: float = 1e-11,
) -> np.ndarray:
    """Simulate a binding sensorgram (in RU) for any mechanistic model."""
    expected = len(MECHANISM_PARAM_NAMES[mechanism])
    if len(params) != expected:
        raise ValidationError(f"Mechanism '{mechanism}' expects {expected} parameters, got {len(params)}.")
    for name, val in zip(MECHANISM_PARAM_NAMES[mechanism], params):
        require_nonnegative(val, name)

    if mechanism == "langmuir_1to1" and use_analytical_1to1:
        ka, kd, r_max = params
        return simulate_langmuir_1to1_analytical(times_s, injections, ka, kd, r_max)

    if mechanism == "heterogeneous" and use_analytical_1to1:
        ka1, kd1, ka2, kd2, rm1, rm2 = params
        return np.asarray(
            simulate_langmuir_1to1_analytical(times_s, injections, ka1, kd1, rm1)
            + simulate_langmuir_1to1_analytical(times_s, injections, ka2, kd2, rm2),
            dtype=np.float64,
        )

    if mechanism == "two_state" and use_analytical_1to1:
        ka1, kd1, ka2, kd2, r_max = [float(v) for v in params]

        def _mat_rhs(c: float) -> tuple[np.ndarray, np.ndarray]:
            mat = np.array(
                [[-ka1 * c - kd1 - ka2, -ka1 * c + kd2], [ka2, -kd2]],
                dtype=np.float64,
            )
            rhs = np.array([ka1 * c * r_max, 0.0], dtype=np.float64)
            return mat, rhs

        return _simulate_linear_2x2_exact(times_s, injections, np.zeros(2, dtype=np.float64), _mat_rhs)

    if mechanism == "langmuir_1to1":
        y0 = np.zeros(1, dtype=np.float64)
        obs = lambda s: s[0]  # noqa: E731
    elif mechanism == "langmuir_mtl":
        y0 = np.zeros(2, dtype=np.float64)
        obs = lambda s: s[1]  # noqa: E731
    elif mechanism in ("two_state", "heterogeneous", "bivalent"):
        y0 = np.zeros(2, dtype=np.float64)
        obs = lambda s: s[0] + s[1]  # noqa: E731
    else:
        raise ValidationError(f"Unknown mechanism '{mechanism}'.")

    return _integrate_piecewise_ode(
        times_s=times_s,
        injections=injections,
        y0=y0,
        rhs_fn=lambda _t, y, c: binding_rhs_and_jac(mechanism, params, c, y)[0],
        jac_fn=lambda _t, y, c: binding_rhs_and_jac(mechanism, params, c, y)[1],
        obs_fn=obs,
        rtol=rtol,
        atol=atol,
    )


def summarize_kinetics(
    mechanism: MechanismName,
    params: Sequence[float],
    temp_k: float = T_REF_K,
) -> KineticSummary:
    """Compute effective affinity K_D, dG, residence time tau, and half-life."""
    if mechanism in ("langmuir_1to1", "langmuir_mtl"):
        ka, kd, r_max = float(params[0]), float(params[1]), float(params[2])
        kd_eq = kd / max(ka, EPS_SAFE)
        tau = 1.0 / max(kd, EPS_SAFE)
        ka_eff, kd_eff = ka, kd
    elif mechanism == "two_state":
        ka1, kd1, ka2, kd2, r_max = [float(x) for x in params]
        # Exact thermodynamic equilibrium: Kd_app = (kd1/ka1) * (kd2 / (ka2 + kd2))
        k_isom = ka2 / max(kd2, EPS_SAFE)
        kd_eq = (kd1 / max(ka1, EPS_SAFE)) / (1.0 + k_isom)
        # Mean residence time from first-passage time of AB <-> AB* -> A + B
        # Exact MFPT starting in AB* = 1/kd2 + (1 + ka2/kd2)/kd1
        tau = (1.0 / max(kd2, EPS_SAFE)) + (1.0 + k_isom) / max(kd1, EPS_SAFE)
        ka_eff = ka1
        kd_eff = 1.0 / max(tau, EPS_SAFE)
    elif mechanism == "heterogeneous":
        ka1, kd1, ka2, kd2, r_max1, r_max2 = [float(x) for x in params]
        kd_eq = 0.5 * (kd1 / max(ka1, EPS_SAFE) + kd2 / max(ka2, EPS_SAFE))
        w1 = r_max1 / max(r_max1 + r_max2, EPS_SAFE)
        tau = w1 / max(kd1, EPS_SAFE) + (1.0 - w1) / max(kd2, EPS_SAFE)
        ka_eff = w1 * ka1 + (1.0 - w1) * ka2
        kd_eff = 1.0 / max(tau, EPS_SAFE)
        r_max = r_max1 + r_max2
    elif mechanism == "bivalent":
        ka1, kd1, _ka2_ru, _kd2, r_max = [float(x) for x in params]
        kd_eq = kd1 / max(2.0 * ka1, EPS_SAFE)
        tau = 1.0 / max(kd1, EPS_SAFE)
        ka_eff, kd_eff = ka1, kd1
    else:
        raise ValidationError(f"Unknown mechanism '{mechanism}'.")

    dg = kd_to_dg(max(kd_eq, 1e-18), temp_k=temp_k)
    return KineticSummary(
        mechanism=mechanism,
        kd_m=float(kd_eq),
        dg_j_mol=float(dg),
        residence_time_s=float(tau),
        half_life_s=float(np.log(2.0) * tau),
        ka_eff=float(ka_eff),
        kd_eff=float(kd_eff),
        r_eq_at_kd_ru=float(0.5 * r_max),
    )


def solve_ternary_equilibrium(
    protac_concs_m: np.ndarray,
    protein_total_m: float,
    e3_total_m: float,
    kd_pd_m: float,
    kd_ed_m: float,
    alpha_cooperativity: float = 1.0,
) -> TernaryEquilibriumResult:
    """Solve exact 3-body PROTAC / molecular-glue equilibrium & hook effect.

    Enforces detailed balance ``K1 * K4 = K2 * K3`` where ``K3 = kd_pd / alpha``
    and ``K4 = kd_ed / alpha``. Uses exact mass-conservation fixed-point / Brent
    root solving over free degrader ``[D]``.
    """
    concs = require_finite_array(protac_concs_m, "protac_concs_m", min_len=2)
    require_positive(protein_total_m, "protein_total_m")
    require_positive(e3_total_m, "e3_total_m")
    require_positive(kd_pd_m, "kd_pd_m")
    require_positive(kd_ed_m, "kd_ed_m")
    require_positive(alpha_cooperativity, "alpha_cooperativity")

    k1 = kd_pd_m
    k2 = kd_ed_m
    k3 = kd_pd_m / alpha_cooperativity
    k4 = kd_ed_m / alpha_cooperativity
    cycle_err = abs(k1 * k4 - k2 * k3) / max(k1 * k4, EPS_SAFE)
    if cycle_err > 1e-12:
        raise PhysicalInvariantError("Ternary thermodynamic cycle closure failed.")

    ternary = np.zeros_like(concs)
    pd_arr = np.zeros_like(concs)
    ed_arr = np.zeros_like(concs)
    limiting = min(protein_total_m, e3_total_m)

    for idx, d_tot in enumerate(concs):
        if d_tot <= 0.0:
            continue
        # Given free [D], free [P] and [E] satisfy a coupled 2x2 bilinear system:
        #   P_tot = P * (1 + D/K1) + alpha * P * E * D / (K1 * K2)
        #   E_tot = E * (1 + D/K2) + alpha * P * E * D / (K1 * K2)

        def _free_pe(d_free: float) -> tuple[float, float, float]:
            a_p = 1.0 + d_free / k1
            a_e = 1.0 + d_free / k2
            c_t = alpha_cooperativity * d_free / (k1 * k2)
            if c_t <= 0.0:
                return protein_total_m / a_p, e3_total_m / a_e, 0.0
            # Solve quadratic for P: c_t*a_p * P^2 + (a_p*a_e + c_t*(E_tot - P_tot))*P - a_e*P_tot = 0
            qa = c_t * a_p
            qb = a_p * a_e + c_t * (e3_total_m - protein_total_m)
            qc = -a_e * protein_total_m
            disc = max(qb * qb - 4.0 * qa * qc, 0.0)
            p_free = (-qb + np.sqrt(disc)) / (2.0 * qa)
            e_free = e3_total_m / (a_e + c_t * p_free)
            pde = c_t * p_free * e_free
            return float(p_free), float(e_free), float(pde)

        def _residual(d_free: float) -> float:
            p_f, e_f, pde = _free_pe(d_free)
            return float(d_free + p_f * d_free / k1 + e_f * d_free / k2 + pde - d_tot)

        d_sol = float(brentq(_residual, 0.0, float(d_tot), xtol=1e-18, rtol=1e-12))
        p_f, e_f, pde = _free_pe(d_sol)
        pd_arr[idx] = p_f * d_sol / k1
        ed_arr[idx] = e_f * d_sol / k2
        ternary[idx] = pde

    idx_peak = int(np.argmax(ternary))
    peak_t = float(ternary[idx_peak])
    peak_d = float(concs[idx_peak])
    half_peak = 0.5 * peak_t

    tf50_low: float | None = None
    hook_high: float | None = None
    if peak_t > 0.0:
        for i in range(idx_peak):
            if ternary[i] <= half_peak <= ternary[i + 1]:
                frac = (half_peak - ternary[i]) / max(ternary[i + 1] - ternary[i], EPS_SAFE)
                tf50_low = float(concs[i] * ((concs[i + 1] / max(concs[i], EPS_SAFE)) ** frac))
                break
        for i in range(idx_peak, len(concs) - 1):
            if ternary[i] >= half_peak >= ternary[i + 1]:
                frac = (ternary[i] - half_peak) / max(ternary[i] - ternary[i + 1], EPS_SAFE)
                hook_high = float(concs[i] * ((concs[i + 1] / max(concs[i], EPS_SAFE)) ** frac))
                break

    return TernaryEquilibriumResult(
        protac_concs_m=concs,
        ternary_conc_m=ternary,
        pd_conc_m=pd_arr,
        ed_conc_m=ed_arr,
        ternary_fraction_limiting=ternary / max(limiting, EPS_SAFE),
        alpha_cooperativity=alpha_cooperativity,
        peak_ternary_m=peak_t,
        peak_protac_m=peak_d,
        tf50_low_m=tf50_low,
        hook_ic50_high_m=hook_high,
        cycle_closure_rel_err=float(cycle_err),
    )


def simulate_motulsky_mahan_competitive(
    times_s: np.ndarray,
    probe_conc_m: float,
    comp_conc_m: float,
    ka_probe: float,
    kd_probe: float,
    ka_comp: float,
    kd_comp: float,
    r_max: float,
) -> np.ndarray:
    """Exact Motulsky-Mahan analytical solution for competitive binding kinetics.

    Models a labeled/SPR probe ``L`` competing with an unlabeled inhibitor ``I``
    for the same receptor ``R``. Matches the exact 2-state linear eigenvalue
    closed form from Motulsky & Mahan (1984) *Mol. Pharmacol.* 25, 1-9.
    """
    t = require_finite_array(times_s, "times_s", min_len=2)
    require_positive(probe_conc_m, "probe_conc_m")
    require_nonnegative(comp_conc_m, "comp_conc_m")
    require_positive(ka_probe, "ka_probe")
    require_positive(kd_probe, "kd_probe")
    require_positive(ka_comp, "ka_comp")
    require_positive(kd_comp, "kd_comp")
    require_positive(r_max, "r_max")

    k1, k2 = ka_probe, kd_probe
    k3, k4 = ka_comp, kd_comp
    ka = k1 * probe_conc_m + k2
    kb = k3 * comp_conc_m + k4
    s = np.sqrt(max((ka - kb) ** 2 + 4.0 * k1 * k3 * probe_conc_m * comp_conc_m, 0.0))
    kf = 0.5 * (ka + kb + s)
    ks = 0.5 * (ka + kb - s)
    diff = max(kf - ks, EPS_SAFE)

    scale = (r_max * k1 * probe_conc_m) / max(kf * ks, EPS_SAFE)
    bracket = (
        k4 * diff
        + ks * (k4 - kf) * np.exp(-np.clip(kf * t, 0.0, LOG_EXP_CLIP))
        - kf * (k4 - ks) * np.exp(-np.clip(ks * t, 0.0, LOG_EXP_CLIP))
    ) / diff
    return np.asarray(scale * bracket, dtype=np.float64)


def cheng_prusoff_ki(ic50_m: float, probe_conc_m: float, kd_probe_m: float) -> float:
    """Classic Cheng-Prusoff conversion from equilibrium IC50 to true K_i."""
    require_positive(ic50_m, "ic50_m")
    require_nonnegative(probe_conc_m, "probe_conc_m")
    require_positive(kd_probe_m, "kd_probe_m")
    return float(ic50_m / (1.0 + probe_conc_m / kd_probe_m))


def estimate_cfca_active_concentration(
    initial_slopes_ru_s: Sequence[float],
    mass_transport_kt_ru_m_s: Sequence[float],
    dilution_factors: Sequence[float],
) -> tuple[float, float, float]:
    """Calibration-Free Concentration Analysis (CFCA) under mass-transport control.

    Under strong MTL, initial binding slope ``S_i = dR/dt|_0`` at flow rate ``i``
    satisfies ``1 / S_i = 1 / (k_t,i * C_active) + 1 / (k_a * R_max * C_active)``.
    Fits ``C_active`` (M) and intrinsic initial rate factor across flow rates
    (e.g. 5 and 100 uL/min) using ``minimize_scalar`` + linear least squares.

    Returns ``(active_conc_m, ka_rmax_s_inv, relative_residual)``.
    """
    slopes = require_finite_array(np.asarray(initial_slopes_ru_s), "initial_slopes_ru_s", min_len=2)
    kts = require_finite_array(np.asarray(mass_transport_kt_ru_m_s), "mass_transport_kt_ru_m_s", min_len=2)
    dils = require_finite_array(np.asarray(dilution_factors), "dilution_factors", min_len=2)
    if not (slopes.shape == kts.shape == dils.shape):
        raise ValidationError("CFCA arrays must share identical lengths.")
    if np.any(slopes <= 0.0) or np.any(kts <= 0.0) or np.any(dils <= 0.0):
        raise ValidationError("CFCA slopes, k_t, and dilution factors must be positive.")

    # Linearize: 1 / (S_i * dil_i) = (1 / C_active) * (1 / kt_i) + (1 / (ka * Rmax * C_active))
    # (note: dil_i multiplies nominal stock concentration, so S_i / dil_i = kt_i*C*kaR / (kt_i + kaR))
    y_inv = dils / slopes
    x_inv = 1.0 / kts
    coeffs = np.polyfit(x_inv, y_inv, deg=1)
    m_slope = float(coeffs[0])
    b_int = float(coeffs[1])
    if m_slope <= 0.0:
        raise ConvergenceError("CFCA linear regression produced non-positive slope.")
    c_active = 1.0 / m_slope
    if b_int <= 0.0:
        ka_rmax = 1e12
    else:
        ka_rmax = m_slope / b_int

    def _pred_rel_err(log_c: float) -> float:
        c = 10.0**log_c
        pred = (kts * ka_rmax * c / dils) / (kts + ka_rmax)
        return float(np.sum(((pred - slopes) / slopes) ** 2))

    opt = minimize_scalar(
        _pred_rel_err,
        bounds=(np.log10(c_active) - 0.5, np.log10(c_active) + 0.5),
        method="bounded",
    )
    c_ref = float(10.0 ** opt.x)
    pred_final = (kts * ka_rmax * c_ref / dils) / (kts + ka_rmax)
    rel_res = float(np.linalg.norm(pred_final - slopes)) / max(float(np.linalg.norm(slopes)), EPS_SAFE)
    return c_ref, float(ka_rmax), rel_res
