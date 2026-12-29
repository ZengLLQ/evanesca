"""Global nonlinear regression, FIM uncertainty, profile likelihood, and model selection.

Fits mechanistic SPR/BLI binding models simultaneously across all concentration
traces (MCK or SCK) in log10 parameter space using Latin Hypercube multi-start
Trust-Region Reflective optimization, then evaluates:

- Cramér-Rao covariance, parameter standard errors, correlation matrix, VIF, and
  Jacobian condition number from the Fisher Information Matrix (FIM).
- Residual diagnostics: reduced chi-squared, RMSE, R^2, Durbin-Watson serial
  autocorrelation, and Wald-Wolfowitz runs test.
- Information-theoretic model discrimination: AIC, AICc, BIC, Akaike weights,
  and nested F-test p-values (e.g. ``langmuir_1to1`` vs ``langmuir_mtl``).
- Raue et al. (2009) **Profile Likelihood** structural and practical
  identifiability classification against the ``chi2(1, 0.95) = 3.8415`` bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import f as f_dist
from scipy.stats import qmc

from .binding_models import (
    MECHANISM_PARAM_NAMES,
    KineticSummary,
    MechanismName,
    SensorgramTrace,
    simulate_mechanism,
    summarize_kinetics,
)
from .constants import CHI2_1DOF_95, EPS_SAFE, ValidationError

LossType = Literal["linear", "soft_l1", "cauchy"]


@dataclass(frozen=True)
class ProfileLikelihoodCurve:
    """1D profile-likelihood curve and identifiability verdict for one parameter."""

    param_name: str
    mle_value: float
    grid_values: np.ndarray
    delta_chi2: np.ndarray
    ci95_low: float | None
    ci95_high: float | None
    status: Literal["identifiable", "practically_non_identifiable", "structurally_non_identifiable"]


@dataclass(frozen=True)
class ResidualDiagnostics:
    """Statistical checks for systematic kinetic model mis-specification."""

    rmse_ru: float
    r_squared: float
    chi2: float
    reduced_chi2: float
    durbin_watson: float
    runs_z_score: float
    aic: float
    aicc: float
    bic: float


@dataclass(frozen=True)
class GlobalFitResult:
    """Complete result of global multi-concentration binding parameter estimation."""

    mechanism: MechanismName
    param_names: tuple[str, ...]
    params: dict[str, float]
    log10_params: np.ndarray
    param_se_rel: dict[str, float]
    cov_log10: np.ndarray
    corr_matrix: np.ndarray
    vif: dict[str, float]
    fim_condition_number: float
    residuals: np.ndarray
    predicted_traces: list[np.ndarray]
    diagnostics: ResidualDiagnostics
    summary: KineticSummary
    sigma_ru: float
    success: bool


@dataclass(frozen=True)
class ModelComparisonReport:
    """Side-by-side comparison and Akaike weights across candidate binding mechanisms."""

    fits: dict[MechanismName, GlobalFitResult]
    akaike_weights: dict[MechanismName, float]
    best_mechanism: MechanismName
    mtl_f_test_pvalue: float | None
    recommendation: str


def _default_log10_bounds(
    mechanism: MechanismName,
    max_ru_observed: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct physically broad default log10 parameter bounds."""
    r_hi = np.log10(max(max_ru_observed * 15.0, 200.0))
    r_lo = np.log10(max(max_ru_observed * 0.25, 1.0))
    if mechanism == "langmuir_1to1":
        return np.array([3.0, -5.5, r_lo]), np.array([8.0, 0.0, r_hi])
    if mechanism == "langmuir_mtl":
        return np.array([3.0, -5.5, r_lo, 5.0]), np.array([8.0, 0.0, r_hi, 10.0])
    if mechanism == "two_state":
        return np.array([3.0, -5.0, -4.5, -5.5, r_lo]), np.array([8.0, 0.0, 0.0, -0.5, r_hi])
    if mechanism == "heterogeneous":
        r_lo_h = np.log10(max(max_ru_observed * 0.05, 0.5))
        return np.array([3.0, -5.5, 3.0, -5.5, r_lo_h, r_lo_h]), np.array([8.0, 0.0, 8.0, 0.0, r_hi, r_hi])
    if mechanism == "bivalent":
        return np.array([3.0, -5.5, -6.5, -5.5, r_lo]), np.array([8.0, 0.0, -1.5, 0.0, r_hi])
    raise ValidationError(f"Unknown mechanism '{mechanism}'.")


def _simulate_all(
    mechanism: MechanismName,
    traces: Sequence[SensorgramTrace],
    linear_params: Sequence[float],
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> list[np.ndarray]:
    return [
        simulate_mechanism(mechanism, tr.times_s, tr.injections, linear_params, rtol=rtol, atol=atol)
        for tr in traces
    ]


def _runs_test_z(residuals: np.ndarray) -> float:
    """Wald-Wolfowitz runs test z-score on sign sequence of residuals."""
    signs = np.sign(residuals)
    nz = signs[signs != 0.0]
    n = len(nz)
    if n < 10:
        return 0.0
    n_pos = int(np.sum(nz > 0.0))
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    runs = 1 + int(np.sum(nz[1:] != nz[:-1]))
    mu = 1.0 + (2.0 * n_pos * n_neg) / n
    var = (2.0 * n_pos * n_neg * (2.0 * n_pos * n_neg - n)) / max(n * n * (n - 1), 1)
    if var <= EPS_SAFE:
        return 0.0
    return float((runs - mu) / np.sqrt(var))


def _compute_diagnostics(
    observed: np.ndarray,
    residuals: np.ndarray,
    n_params: int,
    sigma_ru: float,
) -> ResidualDiagnostics:
    """Compute RMSE, R^2, chi2, Durbin-Watson, runs z-score, AIC, AICc, and BIC."""
    n = len(observed)
    dof = max(n - n_params, 1)
    rss = float(np.sum(residuals**2))
    rmse = float(np.sqrt(rss / max(n, 1)))
    ss_tot = float(np.sum((observed - np.mean(observed)) ** 2))
    r2 = 1.0 - rss / max(ss_tot, EPS_SAFE)

    var_noise = max(sigma_ru**2, EPS_SAFE)
    chi2 = rss / var_noise
    red_chi2 = chi2 / dof

    dw_num = float(np.sum(np.diff(residuals) ** 2))
    dw = dw_num / max(rss, EPS_SAFE)
    runs_z = _runs_test_z(residuals)

    # Gaussian profile AIC/AICc/BIC using residual variance estimate
    nll_part = n * np.log(max(rss / n, EPS_SAFE))
    k_eff = n_params + 1
    aic = float(nll_part + 2.0 * k_eff)
    aicc = float(aic + (2.0 * k_eff * (k_eff + 1)) / max(n - k_eff - 1, 1))
    bic = float(nll_part + k_eff * np.log(max(n, 2)))

    return ResidualDiagnostics(
        rmse_ru=rmse,
        r_squared=float(r2),
        chi2=float(chi2),
        reduced_chi2=float(red_chi2),
        durbin_watson=float(dw),
        runs_z_score=runs_z,
        aic=aic,
        aicc=aicc,
        bic=bic,
    )


def _compute_fim_stats(
    jac: np.ndarray,
    rss: float,
    dof: int,
    param_names: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, float], float]:
    """Compute Cramér-Rao covariance, correlations, rel SE, VIF, and cond(FIM)."""
    p = len(param_names)
    jtj = jac.T @ jac
    eigvals = np.linalg.eigvalsh(jtj)
    cond = float(max(eigvals[-1], EPS_SAFE) / max(eigvals[0], EPS_SAFE))
    s2 = rss / max(dof, 1)
    # Regularized pseudo-inverse prevents crash on structurally singular models
    cov = s2 * np.linalg.pinv(jtj, rcond=1e-12)
    diag = np.maximum(np.diag(cov), 0.0)
    se_log = np.sqrt(diag)
    # Relative SE of linear parameter theta = 10^log_theta is ln(10) * SE(log_theta)
    se_rel = {name: float(np.log(10.0) * se_log[i]) for i, name in enumerate(param_names)}

    corr = np.eye(p, dtype=np.float64)
    for i in range(p):
        for j in range(p):
            denom = se_log[i] * se_log[j]
            if denom > EPS_SAFE:
                corr[i, j] = float(np.clip(cov[i, j] / denom, -1.0, 1.0))

    corr_pinv = np.linalg.pinv(corr, rcond=1e-12)
    vif = {name: float(max(corr_pinv[i, i], 1.0)) for i, name in enumerate(param_names)}
    return cov, corr, se_rel, vif, cond


def fit_global_kinetics(
    traces: Sequence[SensorgramTrace],
    mechanism: MechanismName = "langmuir_1to1",
    sigma_ru: float | None = None,
    n_starts: int = 4,
    seed: int = 42,
    loss: LossType = "linear",
    bounds_log10: tuple[np.ndarray, np.ndarray] | None = None,
    initial_log10: Sequence[float] | None = None,
    max_nfev: int = 250,
) -> GlobalFitResult:
    """Globally fit a mechanistic binding model across all sensorgram traces."""
    if len(traces) == 0:
        raise ValidationError("At least one SensorgramTrace is required for global fitting.")
    if n_starts < 1:
        raise ValidationError("n_starts must be >= 1.")

    param_names = MECHANISM_PARAM_NAMES[mechanism]
    observed = np.concatenate([tr.response_ru for tr in traces])
    max_ru = float(max(np.max(observed), 5.0))
    lb, ub = _default_log10_bounds(mechanism, max_ru) if bounds_log10 is None else bounds_log10
    p_dim = len(param_names)
    if lb.shape != (p_dim,) or ub.shape != (p_dim,):
        raise ValidationError(f"bounds_log10 must have shape ({p_dim},).")

    # Build Latin Hypercube multi-start seeds inside bounds
    starts: list[np.ndarray] = []
    if initial_log10 is not None:
        starts.append(np.clip(np.asarray(initial_log10, dtype=np.float64), lb + 1e-6, ub - 1e-6))
    sampler = qmc.LatinHypercube(d=p_dim, seed=seed)
    unit_pts = sampler.random(n=max(n_starts - len(starts), 1))
    scaled = qmc.scale(unit_pts, lb + 0.08 * (ub - lb), ub - 0.08 * (ub - lb))
    for row in scaled:
        if len(starts) < n_starts:
            starts.append(row)

    def _residual_vec(theta_log: np.ndarray) -> np.ndarray:
        lin = [float(10.0**v) for v in theta_log]
        try:
            preds = _simulate_all(mechanism, traces, lin)
        except Exception:
            return np.full_like(observed, 1e6)
        pred_cat = np.concatenate(preds)
        if not np.all(np.isfinite(pred_cat)):
            return np.full_like(observed, 1e6)
        return np.asarray(pred_cat - observed, dtype=np.float64)

    best_sol = None
    for x0 in starts:
        sol = least_squares(
            _residual_vec,
            x0=x0,
            bounds=(lb, ub),
            method="trf",
            loss=loss,
            max_nfev=max_nfev,
            ftol=1e-7,
            xtol=1e-7,
        )
        if best_sol is None or sol.cost < best_sol.cost:
            best_sol = sol

    assert best_sol is not None
    log_opt = np.asarray(best_sol.x, dtype=np.float64)
    # Canonicalize heterogeneous ligand ordering so site 1 has higher affinity (lower Kd)
    if mechanism == "heterogeneous":
        kd1 = 10.0 ** (log_opt[1] - log_opt[0])
        kd2 = 10.0 ** (log_opt[3] - log_opt[2])
        if kd2 < kd1:
            log_opt = np.array([log_opt[2], log_opt[3], log_opt[0], log_opt[1], log_opt[5], log_opt[4]])

    lin_opt = [float(10.0**v) for v in log_opt]
    preds = _simulate_all(mechanism, traces, lin_opt)
    pred_cat = np.concatenate(preds)
    residuals = pred_cat - observed
    rss = float(np.sum(residuals**2))
    dof = max(len(observed) - p_dim, 1)
    est_sigma = float(np.sqrt(rss / dof)) if sigma_ru is None else float(sigma_ru)

    cov, corr, se_rel, vif, cond = _compute_fim_stats(best_sol.jac, rss, dof, param_names)
    diagnostics = _compute_diagnostics(observed, residuals, p_dim, est_sigma)
    params_dict = {name: val for name, val in zip(param_names, lin_opt)}
    summary = summarize_kinetics(mechanism, lin_opt)

    return GlobalFitResult(
        mechanism=mechanism,
        param_names=param_names,
        params=params_dict,
        log10_params=log_opt,
        param_se_rel=se_rel,
        cov_log10=cov,
        corr_matrix=corr,
        vif=vif,
        fim_condition_number=cond,
        residuals=residuals,
        predicted_traces=preds,
        diagnostics=diagnostics,
        summary=summary,
        sigma_ru=est_sigma,
        success=bool(best_sol.success),
    )


def compare_binding_models(
    traces: Sequence[SensorgramTrace],
    mechanisms: Sequence[MechanismName] = ("langmuir_1to1", "langmuir_mtl", "two_state", "bivalent"),
    sigma_ru: float | None = None,
    n_starts: int = 4,
    seed: int = 42,
) -> ModelComparisonReport:
    """Fit multiple candidate mechanisms and rank them via AICc weights and F-test."""
    if len(mechanisms) < 2:
        raise ValidationError("Need at least 2 candidate mechanisms for model comparison.")

    fits: dict[MechanismName, GlobalFitResult] = {}
    for idx, mech in enumerate(mechanisms):
        fits[mech] = fit_global_kinetics(
            traces=traces,
            mechanism=mech,
            sigma_ru=sigma_ru,
            n_starts=n_starts,
            seed=seed + 13 * idx,
            max_nfev=220,
        )

    min_aicc = min(f.diagnostics.aicc for f in fits.values())
    raw_w = {m: float(np.exp(-0.5 * min(f.diagnostics.aicc - min_aicc, 500.0))) for m, f in fits.items()}
    w_sum = sum(raw_w.values())
    weights = {m: w / max(w_sum, EPS_SAFE) for m, w in raw_w.items()}
    best_mech = max(weights, key=lambda m: weights[m])

    # Nested F-test for Mass-Transport Limitation (1:1 vs 1:1 + k_t)
    mtl_pval: float | None = None
    if "langmuir_1to1" in fits and "langmuir_mtl" in fits:
        rss1 = float(np.sum(fits["langmuir_1to1"].residuals ** 2))
        rss2 = float(np.sum(fits["langmuir_mtl"].residuals ** 2))
        n_obs = len(fits["langmuir_1to1"].residuals)
        df1 = 1
        df2 = max(n_obs - 4, 1)
        if rss1 > rss2 and rss2 > EPS_SAFE:
            f_stat = ((rss1 - rss2) / df1) / (rss2 / df2)
            mtl_pval = float(f_dist.sf(f_stat, df1, df2))
        else:
            mtl_pval = 1.0

    best_fit = fits[best_mech]
    if best_mech == "langmuir_mtl" and mtl_pval is not None and mtl_pval < 1e-3:
        rec = "Significant mass-transport limitation detected; increase flow rate or lower R_max."
    elif best_mech == "two_state":
        rec = "Linked conformational-change model preferred over simple 1:1 binding."
    elif best_mech == "bivalent":
        rec = "Avidity-driven bivalent model preferred; consider inverting orientation."
    elif best_mech == "heterogeneous":
        rec = "Heterogeneous immobilized population detected; verify ligand homogeneity."
    elif abs(best_fit.diagnostics.durbin_watson - 2.0) > 0.7:
        rec = "1:1 selected by AICc, but residual autocorrelation warrants inspecting higher models."
    else:
        rec = "Simple 1:1 Langmuir binding adequately explains global sensorgrams."

    return ModelComparisonReport(
        fits=fits,
        akaike_weights=weights,
        best_mechanism=best_mech,
        mtl_f_test_pvalue=mtl_pval,
        recommendation=rec,
    )


def compute_profile_likelihood(
    traces: Sequence[SensorgramTrace],
    fit: GlobalFitResult,
    param_name: str,
    span_decades: float = 0.8,
    n_grid: int = 17,
) -> ProfileLikelihoodCurve:
    """Compute Raue et al. (2009) 1D profile-likelihood curve for one parameter.

    Fixes ``param_name`` across a log10 grid centered at the MLE, re-optimizes
    all nuisance parameters, and reports exact ``chi2`` 95% confidence bounds
    and structural/practical identifiability status.
    """
    if param_name not in fit.param_names:
        raise ValidationError(f"Unknown parameter '{param_name}' for {fit.mechanism}.")
    if n_grid < 5:
        raise ValidationError("n_grid must be >= 5.")

    p_idx = fit.param_names.index(param_name)
    observed = np.concatenate([tr.response_ru for tr in traces])
    max_ru = float(max(np.max(observed), 5.0))
    lb, ub = _default_log10_bounds(fit.mechanism, max_ru)
    sigma2 = max(fit.sigma_ru**2, EPS_SAFE)
    chi2_mle = float(np.sum(fit.residuals**2)) / sigma2

    mle_log = float(fit.log10_params[p_idx])
    lo = max(float(lb[p_idx]), mle_log - span_decades)
    hi = min(float(ub[p_idx]), mle_log + span_decades)
    grid_log = np.linspace(lo, hi, n_grid)
    # Include exact MLE point in grid
    grid_log[int(np.argmin(np.abs(grid_log - mle_log)))] = mle_log
    d_chi2 = np.empty(n_grid, dtype=np.float64)

    free_idxs = [i for i in range(len(fit.param_names)) if i != p_idx]
    free_lb = lb[free_idxs]
    free_ub = ub[free_idxs]

    for g_i, val_log in enumerate(grid_log):
        if abs(val_log - mle_log) < 1e-12:
            d_chi2[g_i] = 0.0
            continue
        x0_free = fit.log10_params[free_idxs].copy()

        def _res_fixed(theta_free: np.ndarray, fixed_v: float = float(val_log)) -> np.ndarray:
            full = np.empty(len(fit.param_names), dtype=np.float64)
            full[p_idx] = fixed_v
            for k, fi in enumerate(free_idxs):
                full[fi] = float(theta_free[k])
            preds = _simulate_all(fit.mechanism, traces, [float(10.0**v) for v in full])
            return np.asarray(np.concatenate(preds) - observed, dtype=np.float64)

        if len(free_idxs) == 0:
            chi2_val = float(np.sum(_res_fixed(np.array([])) ** 2)) / sigma2
        else:
            sol = least_squares(
                _res_fixed,
                x0=x0_free,
                bounds=(free_lb, free_ub),
                method="trf",
                max_nfev=90,
            )
            chi2_val = float(np.sum(sol.fun**2)) / sigma2
        d_chi2[g_i] = max(chi2_val - chi2_mle, 0.0)

    idx_mle = int(np.argmin(d_chi2))
    thr = CHI2_1DOF_95
    ci_lo: float | None = None
    ci_hi: float | None = None
    for i in range(idx_mle, 0, -1):
        if d_chi2[i - 1] >= thr >= d_chi2[i]:
            frac = (thr - d_chi2[i]) / max(d_chi2[i - 1] - d_chi2[i], EPS_SAFE)
            ci_lo = float(10.0 ** (grid_log[i] + frac * (grid_log[i - 1] - grid_log[i])))
            break
    for i in range(idx_mle, n_grid - 1):
        if d_chi2[i] <= thr <= d_chi2[i + 1]:
            frac = (thr - d_chi2[i]) / max(d_chi2[i + 1] - d_chi2[i], EPS_SAFE)
            ci_hi = float(10.0 ** (grid_log[i] + frac * (grid_log[i + 1] - grid_log[i])))
            break

    max_delta = float(np.max(d_chi2))
    if ci_lo is not None and ci_hi is not None:
        status: Literal["identifiable", "practically_non_identifiable", "structurally_non_identifiable"] = (
            "identifiable"
        )
    elif max_delta < 0.25:
        status = "structurally_non_identifiable"
    else:
        status = "practically_non_identifiable"

    return ProfileLikelihoodCurve(
        param_name=param_name,
        mle_value=float(10.0**mle_log),
        grid_values=10.0**grid_log,
        delta_chi2=d_chi2,
        ci95_low=ci_lo,
        ci95_high=ci_hi,
        status=status,
    )
