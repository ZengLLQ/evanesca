"""Uncertainty propagation, Jansen-Saltelli Sobol sensitivity, and cycle closure.

Provides quantitative verification and global sensitivity infrastructure:

1. **Thermodynamic & Kinetic Cycle Closure** checker across SPR kinetic
   ``K_D = k_d/k_a``, steady-state SPR ``K_D``, ITC ``K_D``, MST ``K_D``,
   Brandts-Lin nanoDSF ``K_D(298 K)``, and Eyring ``dH_a* - dH_d*`` vs ITC ``dH``.
2. **Monte Carlo Uncertainty Propagation** from parameter covariance into
   derived drug-discovery quantities (``K_D``, ``tau``, ``dG``, ``TO_24h``).
3. **Jansen-Saltelli Global Sobol Sensitivity** indices (``S_1`` and ``S_T``)
   using scrambled Sobol low-discrepancy sequences, including the analytical
   **Ishigami test function** verification benchmark.
4. **Normalized Local Elasticities** ``d(ln y)/d(ln theta_i)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.stats import qmc

from .constants import EPS_SAFE, ValidationError, kd_to_dg


@dataclass(frozen=True)
class SobolResult:
    """First-order and total-order Jansen-Saltelli Sobol sensitivity indices."""

    param_names: tuple[str, ...]
    s1: np.ndarray
    st: np.ndarray
    y_mean: float
    y_var: float
    n_base_samples: int


@dataclass(frozen=True)
class MonteCarloBand:
    """Summary percentiles from Monte Carlo parameter uncertainty propagation."""

    metric_name: str
    mean: float
    std: float
    q05: float
    q50: float
    q95: float
    samples: np.ndarray


@dataclass(frozen=True)
class CycleClosureCheck:
    """Single cross-assay thermodynamic or kinetic consistency check."""

    name: str
    value_a: float
    value_b: float
    units: str
    difference: float
    tolerance: float
    passed: bool


@dataclass(frozen=True)
class CycleClosureReport:
    """Aggregated cross-assay thermodynamic consistency verification."""

    checks: tuple[CycleClosureCheck, ...]
    all_passed: bool
    max_dg_spread_kj_mol: float


def compute_sobol_jansen(
    model_fn: Callable[[np.ndarray], np.ndarray],
    bounds: Sequence[tuple[float, float]],
    param_names: Sequence[str],
    n_base_power_of_2: int = 256,
    seed: int = 42,
) -> SobolResult:
    """Compute first-order ``S_1`` and total-order ``S_T`` Sobol indices (Jansen 1999).

    Evaluates ``N * (d + 2)`` vectorized model calls on a scrambled Sobol
    quasi-Monte-Carlo design matrix ``A``, ``B``, and ``A_B^(i)``.
    """
    d = len(bounds)
    if d < 2 or len(param_names) != d:
        raise ValidationError("Sobol analysis requires >= 2 matching bounds and param_names.")
    n = int(n_base_power_of_2)
    # Round up to power of 2 for Sobol balance property
    m_pow = int(np.ceil(np.log2(max(n, 16))))
    n_qmc = 2**m_pow

    sampler = qmc.Sobol(d=2 * d, scramble=True, seed=seed)
    unit = sampler.random_base2(m=m_pow)
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    mat_a = qmc.scale(unit[:, :d], lo, hi)
    mat_b = qmc.scale(unit[:, d:], lo, hi)

    y_a = np.asarray(model_fn(mat_a), dtype=np.float64)
    y_b = np.asarray(model_fn(mat_b), dtype=np.float64)
    y_all = np.concatenate([y_a, y_b])
    y_mean = float(np.mean(y_all))
    y_var = float(np.var(y_all))
    if y_var < EPS_SAFE:
        return SobolResult(
            param_names=tuple(param_names),
            s1=np.zeros(d, dtype=np.float64),
            st=np.zeros(d, dtype=np.float64),
            y_mean=y_mean,
            y_var=0.0,
            n_base_samples=n_qmc,
        )

    s1 = np.empty(d, dtype=np.float64)
    st = np.empty(d, dtype=np.float64)
    for i in range(d):
        ab_i = mat_a.copy()
        ab_i[:, i] = mat_b[:, i]
        y_abi = np.asarray(model_fn(ab_i), dtype=np.float64)
        # Jansen (1999) unbiased low-variance estimators for S1 and ST
        s1_i = 1.0 - np.mean((y_b - y_abi) ** 2) / (2.0 * y_var)
        st_i = np.mean((y_a - y_abi) ** 2) / (2.0 * y_var)
        s1[i] = float(np.clip(s1_i, 0.0, 1.05))
        st[i] = float(np.clip(st_i, 0.0, 1.05))

    return SobolResult(
        param_names=tuple(param_names),
        s1=s1,
        st=st,
        y_mean=y_mean,
        y_var=y_var,
        n_base_samples=n_qmc,
    )


def ishigami_function(x: np.ndarray, a: float = 7.0, b: float = 0.1) -> np.ndarray:
    """Classic non-monotonic Ishigami Sobol benchmark over ``[-pi, pi]^3``."""
    return np.asarray(
        np.sin(x[:, 0]) + a * (np.sin(x[:, 1]) ** 2) + b * (x[:, 2] ** 4) * np.sin(x[:, 0]),
        dtype=np.float64,
    )


def ishigami_exact_sobol(a: float = 7.0, b: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Analytical first-order ``S_1`` and total-order ``S_T`` for Ishigami."""
    var_y = (a**2) / 8.0 + (b * np.pi**4) / 5.0 + (b**2 * np.pi**8) / 18.0 + 0.5
    v1 = 0.5 * (1.0 + b * np.pi**4 / 5.0) ** 2
    v2 = (a**2) / 8.0
    v13 = (b**2 * np.pi**8 / 18.0) - (b**2 * np.pi**8 / 50.0)
    s1 = np.array([v1 / var_y, v2 / var_y, 0.0], dtype=np.float64)
    st = np.array([(v1 + v13) / var_y, v2 / var_y, v13 / var_y], dtype=np.float64)
    return s1, st


def compute_local_elasticities(
    scalar_fn: Callable[[np.ndarray], float],
    params: Sequence[float],
    param_names: Sequence[str],
    rel_step: float = 1e-4,
) -> dict[str, float]:
    """Central-difference normalized elasticities ``(p_i / y) * dy/dp_i``."""
    p = np.asarray(params, dtype=np.float64)
    y0 = float(scalar_fn(p))
    denom = y0 if abs(y0) > EPS_SAFE else 1.0
    out: dict[str, float] = {}
    for i, nm in enumerate(param_names):
        step = max(abs(float(p[i])) * rel_step, 1e-12)
        pp = p.copy()
        pm = p.copy()
        pp[i] += step
        pm[i] -= step
        sens = (float(scalar_fn(pp)) - float(scalar_fn(pm))) / (2.0 * step)
        out[nm] = float(sens * (float(p[i]) / denom))
    return out


def propagate_uncertainty_mc(
    log10_mean: np.ndarray,
    log10_cov: np.ndarray,
    metric_fn: Callable[[np.ndarray], float],
    metric_name: str,
    n_samples: int = 200,
    seed: int = 42,
) -> MonteCarloBand:
    """Propagate correlated log10-parameter covariance through any scalar metric."""
    rng = np.random.default_rng(seed)
    # Symmetrize & clip eigenvalues for numerical PSD robustness
    sym = 0.5 * (log10_cov + log10_cov.T)
    vals, vecs = np.linalg.eigh(sym)
    sym_psd = (vecs * np.maximum(vals, 0.0)) @ vecs.T
    draws_log = rng.multivariate_normal(mean=log10_mean, cov=sym_psd, size=n_samples)
    samples = np.array([float(metric_fn(10.0**row)) for row in draws_log], dtype=np.float64)
    q05, q50, q95 = np.percentile(samples, [5.0, 50.0, 95.0])
    return MonteCarloBand(
        metric_name=metric_name,
        mean=float(np.mean(samples)),
        std=float(np.std(samples)),
        q05=float(q05),
        q50=float(q50),
        q95=float(q95),
        samples=samples,
    )


def verify_thermodynamic_cycle_closure(
    kd_spr_kinetic_m: float,
    kd_itc_m: float | None = None,
    kd_dsf_m: float | None = None,
    kd_mst_m: float | None = None,
    dh_eyring_eq_j_mol: float | None = None,
    dh_itc_j_mol: float | None = None,
    dg_tol_kj_mol: float = 2.5,
    dh_tol_kj_mol: float = 6.0,
) -> CycleClosureReport:
    """Cross-validate orthogonal biophysical assays via free-energy & enthalpy closure."""
    dg_spr = kd_to_dg(kd_spr_kinetic_m) / 1000.0
    dg_values = [dg_spr]
    checks: list[CycleClosureCheck] = []

    def _add_kd_check(label: str, kd_other: float) -> None:
        dg_other = kd_to_dg(kd_other) / 1000.0
        dg_values.append(dg_other)
        diff = abs(dg_spr - dg_other)
        checks.append(
            CycleClosureCheck(
                name=label,
                value_a=dg_spr,
                value_b=dg_other,
                units="kJ/mol",
                difference=float(diff),
                tolerance=dg_tol_kj_mol,
                passed=bool(diff <= dg_tol_kj_mol),
            )
        )

    if kd_itc_m is not None:
        _add_kd_check("dG(SPR) vs dG(ITC)", kd_itc_m)
    if kd_dsf_m is not None:
        _add_kd_check("dG(SPR) vs dG(DSF)", kd_dsf_m)
    if kd_mst_m is not None:
        _add_kd_check("dG(SPR) vs dG(MST)", kd_mst_m)
    if dh_eyring_eq_j_mol is not None and dh_itc_j_mol is not None:
        dh_e = dh_eyring_eq_j_mol / 1000.0
        dh_i = dh_itc_j_mol / 1000.0
        diff = abs(dh_e - dh_i)
        checks.append(
            CycleClosureCheck(
                name="dH(Eyring) vs dH(ITC)",
                value_a=dh_e,
                value_b=dh_i,
                units="kJ/mol",
                difference=float(diff),
                tolerance=dh_tol_kj_mol,
                passed=bool(diff <= dh_tol_kj_mol),
            )
        )

    spread = float(max(dg_values) - min(dg_values))
    all_ok = all(c.passed for c in checks) if checks else True
    return CycleClosureReport(checks=tuple(checks), all_passed=all_ok, max_dg_spread_kj_mol=spread)
