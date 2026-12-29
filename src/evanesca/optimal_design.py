"""Fisher-Information D-optimal, A-optimal, and E-optimal biophysical assay design.

Optimizes experimental protocols before wasting expensive protein or chip life:

1. **SPR Multi-Cycle Kinetics (MCK) concentration ladder & phase-duration optimizer**:
   Searches feasible analyte concentrations and association/dissociation durations
   using coordinate-exchange refinement to maximize ``log det(FIM)`` (D-optimality)
   relative to a standard naive 2-fold or 3-fold geometric dilution series.
2. **ITC titration schedule optimizer**:
   Selects non-uniform injection volume schedules concentrating small volumes
   across the steep Wiseman inflection region (molar ratio ~0.6-1.4) while using
   larger baseline/tail steps to minimize syringe consumption and variance on
   ``(n, log10 K_D, dH)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .binding_models import InjectionStep, simulate_langmuir_1to1_analytical
from .constants import EPS_SAFE, ValidationError, require_positive
from .itc_calorimetry import ITCProtocol, simulate_itc_single_site


@dataclass(frozen=True)
class OptimalityMetrics:
    """Scalar Fisher-information design criteria and worst-case parameter RSE."""

    label: str
    log_det_fim: float
    a_opt_neg_trace_cov: float
    e_opt_min_eig: float
    rel_se_pct: dict[str, float]
    max_rse_pct: float
    concentrations_m: np.ndarray
    t_assoc_s: float
    t_dissoc_s: float


@dataclass(frozen=True)
class DesignComparisonResult:
    """Side-by-side comparison of naive geometric vs D-optimal SPR assay designs."""

    naive: OptimalityMetrics
    optimal: OptimalityMetrics
    d_efficiency_ratio: float
    volume_ratio: float
    recommendation: str


def _spr_fim_metrics(
    label: str,
    concentrations_m: Sequence[float] | np.ndarray,
    t_assoc_s: float,
    t_dissoc_s: float,
    ka_nom: float,
    kd_nom: float,
    r_max_nom: float,
    sigma_ru: float,
    n_points: int = 120,
) -> OptimalityMetrics:
    """Compute exact central-difference sensitivity Jacobian & FIM in log10 space."""
    t_end = 5.0 + t_assoc_s + t_dissoc_s
    times = np.linspace(0.0, t_end, n_points)
    theta = np.array([np.log10(ka_nom), np.log10(kd_nom), np.log10(r_max_nom)], dtype=np.float64)
    h = 1e-4

    def _eval(th: np.ndarray) -> np.ndarray:
        ka_v, kd_v, rm_v = [float(10.0**v) for v in th]
        segs = [
            simulate_langmuir_1to1_analytical(
                times, (InjectionStep(float(c), 5.0, 5.0 + t_assoc_s),), ka_v, kd_v, rm_v
            )
            for c in concentrations_m
        ]
        return np.concatenate(segs)

    jac = np.empty((len(concentrations_m) * n_points, 3), dtype=np.float64)
    for j in range(3):
        tp = theta.copy()
        tm = theta.copy()
        tp[j] += h
        tm[j] -= h
        jac[:, j] = (_eval(tp) - _eval(tm)) / (2.0 * h)

    fim = (jac.T @ jac) / max(sigma_ru**2, EPS_SAFE)
    eigvals = np.linalg.eigvalsh(fim)
    min_eig = float(max(eigvals[0], 1e-18))
    sign, logdet_raw = np.linalg.slogdet(fim)
    logdet = float(logdet_raw) if sign > 0 else -100.0
    cov = np.linalg.pinv(fim, rcond=1e-14)
    se_log = np.sqrt(np.maximum(np.diag(cov), 0.0))
    names = ("ka", "kd", "r_max")
    rse_pct = {nm: float(np.log(10.0) * se_log[i] * 100.0) for i, nm in enumerate(names)}

    return OptimalityMetrics(
        label=label,
        log_det_fim=float(logdet),
        a_opt_neg_trace_cov=float(-np.trace(cov)),
        e_opt_min_eig=min_eig,
        rel_se_pct=rse_pct,
        max_rse_pct=float(max(rse_pct.values())),
        concentrations_m=np.asarray(concentrations_m, dtype=np.float64),
        t_assoc_s=float(t_assoc_s),
        t_dissoc_s=float(t_dissoc_s),
    )


def optimize_spr_design(
    ka_nom: float = 5.0e5,
    kd_nom: float = 1.0e-3,
    r_max_nom: float = 100.0,
    sigma_ru: float = 0.5,
    n_cycles: int = 5,
    c_min_m: float | None = None,
    c_max_m: float | None = None,
    total_time_budget_s: float = 360.0,
    seed: int = 42,
) -> DesignComparisonResult:
    """Optimize SPR concentration ladder and assoc/dissoc split by D-optimality.

    Uses randomized coordinate exchange over log-concentrations (spanning
    feasible instrument limits) plus optimal association/dissociation timing
    split subject to ``t_assoc + t_dissoc == total_time_budget_s``.
    """
    require_positive(ka_nom, "ka_nom")
    require_positive(kd_nom, "kd_nom")
    require_positive(r_max_nom, "r_max_nom")
    if n_cycles < 3:
        raise ValidationError("n_cycles must be >= 3.")
    kd_nom = float(kd_nom)
    kd_est = kd_nom / ka_nom
    c_lo = 0.05 * kd_est if c_min_m is None else float(c_min_m)
    c_hi = 40.0 * kd_est if c_max_m is None else float(c_max_m)
    if c_hi <= c_lo:
        raise ValidationError("c_max_m must exceed c_min_m.")

    # Naive baseline: compact 2-fold ladder centered slightly below Kd with fixed 50/50 split
    naive_concs = np.array([kd_est * (0.25 * (2.0**i)) for i in range(n_cycles)], dtype=np.float64)
    naive_concs = np.clip(naive_concs, c_lo, c_hi)
    naive_ta = 0.5 * total_time_budget_s
    naive_td = 0.5 * total_time_budget_s
    naive = _spr_fim_metrics(
        "naive_2fold", naive_concs, naive_ta, naive_td, ka_nom, kd_nom, r_max_nom, sigma_ru
    )

    # Candidate concentration grid in log10 space
    grid_c = np.logspace(np.log10(c_lo), np.log10(c_hi), 18)
    rng = np.random.default_rng(seed)

    # Start from a wide geometric spread spanning [c_lo, c_hi]
    best_concs = np.logspace(np.log10(c_lo), np.log10(c_hi), n_cycles)
    best_ta = 0.35 * total_time_budget_s
    best_td = 0.65 * total_time_budget_s
    best_m = _spr_fim_metrics(
        "d_optimal", best_concs, best_ta, best_td, ka_nom, kd_nom, r_max_nom, sigma_ru
    )

    # Coordinate exchange passes over concentration points + timing split
    for _pass in range(3):
        order = rng.permutation(n_cycles)
        for idx in order:
            cur_best = best_m.log_det_fim
            cur_val = float(best_concs[idx])
            for cand in grid_c:
                trial = best_concs.copy()
                trial[idx] = float(cand)
                m = _spr_fim_metrics(
                    "d_optimal", trial, best_ta, best_td, ka_nom, kd_nom, r_max_nom, sigma_ru
                )
                if m.log_det_fim > cur_best:
                    cur_best = m.log_det_fim
                    cur_val = float(cand)
                    best_m = m
            best_concs[idx] = cur_val

        for frac in (0.15, 0.25, 0.35, 0.45, 0.55, 0.70):
            ta = frac * total_time_budget_s
            td = total_time_budget_s - ta
            m = _spr_fim_metrics(
                "d_optimal", best_concs, ta, td, ka_nom, kd_nom, r_max_nom, sigma_ru
            )
            if m.log_det_fim > best_m.log_det_fim:
                best_m = m
                best_ta, best_td = ta, td

    best_concs = np.sort(best_concs)
    best_m = _spr_fim_metrics(
        "d_optimal", best_concs, best_ta, best_td, ka_nom, kd_nom, r_max_nom, sigma_ru
    )
    # D-efficiency ratio = (det(FIM_opt) / det(FIM_naive))^(1/p)
    d_eff = float(np.exp((best_m.log_det_fim - naive.log_det_fim) / 3.0))
    vol_ratio = float(np.sum(best_concs) * best_ta / max(np.sum(naive_concs) * naive_ta, EPS_SAFE))

    rec = (
        f"D-optimal schedule increases FIM efficiency {d_eff:.2f}x "
        f"(max RSE {naive.max_rse_pct:.2f}% -> {best_m.max_rse_pct:.2f}%) "
        f"with {best_ta:.0f}s assoc / {best_td:.0f}s dissoc split."
    )
    return DesignComparisonResult(
        naive=naive,
        optimal=best_m,
        d_efficiency_ratio=d_eff,
        volume_ratio=vol_ratio,
        recommendation=rec,
    )


def optimize_itc_schedule(
    cell_conc_m: float = 2.0e-5,
    syringe_conc_m: float = 2.0e-4,
    kd_nom_m: float = 2.0e-7,
    dh_nom_j_mol: float = -38000.0,
    n_injections: int = 19,
    sigma_j_mol: float = 600.0,
) -> tuple[ITCProtocol, float, float]:
    """Compare uniform vs inflection-clustered ITC injection volume schedules.

    Returns ``(optimal_protocol, log_det_fim_uniform, log_det_fim_clustered)``.
    """
    uniform = ITCProtocol(
        cell_conc_m=cell_conc_m, syringe_conc_m=syringe_conc_m, n_injections=n_injections
    )
    # Cluster finer injections near the 1:1 stoichiometric inflection point
    total_vol = float(np.sum(uniform.volumes_array()))
    weights = np.empty(n_injections, dtype=np.float64)
    mid = 0.48 * (n_injections - 1)
    for i in range(n_injections):
        if i == 0:
            weights[i] = 0.25
        else:
            # Smaller steps near molar ratio 1.0, wider steps in baseline/saturation tails
            dist = abs(i - mid) / max(mid, 1.0)
            weights[i] = 0.55 + 1.35 * (dist**1.6)
    vols_opt = weights * (total_vol / float(np.sum(weights)))
    clustered = ITCProtocol(
        cell_conc_m=cell_conc_m,
        syringe_conc_m=syringe_conc_m,
        injection_volumes_l=vols_opt,
        n_injections=n_injections,
    )

    def _fim_logdet(proto: ITCProtocol) -> float:
        th = np.array([1.0, np.log10(kd_nom_m), dh_nom_j_mol / 40000.0], dtype=np.float64)
        h = 1e-4
        jac = np.empty((n_injections, 3), dtype=np.float64)
        for j in range(3):
            tp = th.copy()
            tm = th.copy()
            tp[j] += h
            tm[j] -= h
            q_p = simulate_itc_single_site(
                proto, float(tp[0]), float(10.0 ** tp[1]), float(tp[2] * 40000.0), 0.0
            )
            q_m = simulate_itc_single_site(
                proto, float(tm[0]), float(10.0 ** tm[1]), float(tm[2] * 40000.0), 0.0
            )
            jac[:, j] = (q_p.heat_per_mol_j - q_m.heat_per_mol_j) / (2.0 * h)
        fim = (jac.T @ jac) / max(sigma_j_mol**2, EPS_SAFE)
        sign, ld = np.linalg.slogdet(fim)
        return float(ld) if sign > 0 else -100.0

    ld_uni = _fim_logdet(uniform)
    ld_opt = _fim_logdet(clustered)
    return clustered, ld_uni, ld_opt
