"""Multi-assay drug candidate prioritization, efficiency metrics, and Pareto ranking.

Aggregates SPR kinetics (``k_on``, ``k_off``, ``tau``), ITC thermodynamics
(``dH``, ``-TdS``), nanoDSF thermal stabilization (``dT_m``), kinetic selectivity
against an off-target paralog, and 24-hour open-system target occupancy into a
transparent Pareto frontier + TOPSIS multi-criteria lead-selection table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .constants import EPS_SAFE, ValidationError, j_to_kcal, kd_to_dg, kd_to_pkd
from .target_engagement import (
    PKConfig,
    TargetParams,
    evaluate_kinetic_selectivity,
    simulate_target_engagement,
)


@dataclass(frozen=True)
class CandidateBiophysics:
    """Raw biophysical assay profile for one discovery compound."""

    name: str
    series: str
    heavy_atoms: int
    clogp: float
    ka_on_m_inv_s_inv: float
    kd_on_s_inv: float
    kd_off_target_s_inv: float
    dh_j_mol: float
    delta_tm_k: float
    mtl_flagged: bool = False
    aggregation_flagged: bool = False


@dataclass(frozen=True)
class ScoredCandidate:
    """Derived efficiency metrics, PK/PD engagement, gates, and Pareto/TOPSIS rank."""

    profile: CandidateBiophysics
    kd_m: float
    pkd: float
    residence_time_h: float
    dg_kcal_mol: float
    tds_kcal_mol: float
    ligand_efficiency: float
    lle: float
    enthalpic_efficiency: float
    ksi_ratio: float
    auo_open_24h: float
    trough_to_last: float
    pareto_optimal: bool
    topsis_score: float
    gate_flags: tuple[str, ...]


def build_benchmark_candidate_panel() -> list[CandidateBiophysics]:
    """Build an 8-compound archetypal medicinal-chemistry biophysical panel."""
    return [
        CandidateBiophysics("EV-101_Fragment", "Fragment", 16, 1.4, 2.0e5, 8.0e-2, 1.2e-1, -24500.0, 2.1),
        CandidateBiophysics("EV-204_FastLead", "Pyrimidine", 29, 2.8, 3.2e6, 2.5e-2, 9.0e-2, -26000.0, 4.8),
        CandidateBiophysics("EV-309_SlowWinner", "Indazole", 31, 2.5, 9.5e5, 2.2e-5, 1.8e-2, -46000.0, 12.6),
        CandidateBiophysics("EV-315_GreasyEntr", "Naphthyl", 34, 4.9, 1.1e6, 4.0e-4, 1.1e-3, -9500.0, 6.2),
        CandidateBiophysics("EV-402_Balanced", "Triazole", 27, 2.1, 1.4e6, 1.1e-4, 4.5e-2, -41000.0, 9.8),
        CandidateBiophysics(
            "EV-418_MTLArtifact", "Quinazoline", 30, 3.1, 1.5e7, 6.0e-4, 2.0e-3, -31000.0, 7.5, True, False
        ),
        CandidateBiophysics(
            "EV-501_Aggregator", "BisAryl", 36, 5.4, 5.0e5, 1.5e-4, 3.0e-4, -14000.0, 3.0, False, True
        ),
        CandidateBiophysics("EV-612_UltraRes", "Macrocycle", 38, 2.9, 4.2e5, 8.0e-6, 1.5e-2, -52000.0, 14.9),
    ]


def _pareto_non_dominated(matrix: np.ndarray) -> np.ndarray:
    """Return boolean mask of non-dominated rows (all objectives maximized)."""
    n = matrix.shape[0]
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if np.all(matrix[j] >= matrix[i]) and np.any(matrix[j] > matrix[i]):
                is_pareto[i] = False
                break
    return is_pareto


def _topsis_scores(matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute Technique for Order Preference by Similarity to Ideal Solution (TOPSIS)."""
    norms = np.linalg.norm(matrix, axis=0)
    norms = np.where(norms > EPS_SAFE, norms, 1.0)
    weighted = (matrix / norms) * weights
    ideal_best = np.max(weighted, axis=0)
    ideal_worst = np.min(weighted, axis=0)
    d_best = np.linalg.norm(weighted - ideal_best, axis=1)
    d_worst = np.linalg.norm(weighted - ideal_worst, axis=1)
    return np.asarray(d_worst / np.maximum(d_best + d_worst, EPS_SAFE), dtype=np.float64)


def triage_candidate_panel(
    candidates: Sequence[CandidateBiophysics],
    pk_cfg: PKConfig | None = None,
) -> list[ScoredCandidate]:
    """Evaluate PK/PD engagement, efficiency metrics, Pareto front, and TOPSIS rank."""
    if len(candidates) < 2:
        raise ValidationError("Need at least 2 candidates for triage ranking.")
    pk = PKConfig(dose_mg=25.0, n_doses=2) if pk_cfg is None else pk_cfg

    intermediate: list[tuple[CandidateBiophysics, float, float, float, float, float, float, float, float, float, float, float, tuple[str, ...]]] = []  # noqa: E501
    obj_rows: list[list[float]] = []

    for c in candidates:
        kd = c.kd_on_s_inv / max(c.ka_on_m_inv_s_inv, EPS_SAFE)
        pkd = kd_to_pkd(kd)
        tau_h = (1.0 / max(c.kd_on_s_inv, EPS_SAFE)) / 3600.0
        dg_kcal = j_to_kcal(kd_to_dg(kd))
        dh_kcal = j_to_kcal(c.dh_j_mol)
        tds_kcal = dh_kcal - dg_kcal
        le = -dg_kcal / max(c.heavy_atoms, 1)
        lle = pkd - c.clogp
        ee = -dh_kcal / max(c.heavy_atoms, 1)

        t_on = TargetParams(ka_m_inv_s_inv=c.ka_on_m_inv_s_inv, kd_s_inv=c.kd_on_s_inv)
        t_off = TargetParams(ka_m_inv_s_inv=c.ka_on_m_inv_s_inv, kd_s_inv=c.kd_off_target_s_inv)
        te_res = simulate_target_engagement(pk, t_on, n_points=181)
        sel_res = evaluate_kinetic_selectivity(pk, t_on, t_off)

        flags: list[str] = []
        if c.mtl_flagged:
            flags.append("MTL_RISK")
        if c.aggregation_flagged:
            flags.append("AGGREGATION")
        if lle < 4.5:
            flags.append("LOW_LLE")
        if dh_kcal > -4.0:
            flags.append("ENTROPY_ONLY")

        obj_rows.append(
            [
                pkd,
                min(np.log10(max(tau_h, 1e-6)) + 6.0, 8.0),
                lle,
                np.log10(max(sel_res.ksi_ratio, 1e-2)) + 2.0,
                te_res.trough_occupancy_last_dose,
                c.delta_tm_k,
            ]
        )
        intermediate.append(
            (
                c,
                kd,
                pkd,
                tau_h,
                dg_kcal,
                tds_kcal,
                le,
                lle,
                ee,
                sel_res.ksi_ratio,
                te_res.auo_open_h,
                te_res.trough_occupancy_last_dose,
                tuple(flags),
            )
        )

    mat = np.asarray(obj_rows, dtype=np.float64)
    pareto_mask = _pareto_non_dominated(mat)
    weights = np.array([0.16, 0.16, 0.20, 0.16, 0.20, 0.12], dtype=np.float64)
    topsis = _topsis_scores(mat, weights)

    scored: list[ScoredCandidate] = []
    for idx, row in enumerate(intermediate):
        (c, kd, pkd, tau_h, dg_k, tds_k, le, lle, ee, ksi, auo, trough, row_flags) = row
        # Soft penalty on critical QC failures while preserving raw metric transparency
        penalty = 0.0
        if "AGGREGATION" in row_flags:
            penalty += 0.20
        if "MTL_RISK" in row_flags:
            penalty += 0.08
        scored.append(
            ScoredCandidate(
                profile=c,
                kd_m=kd,
                pkd=pkd,
                residence_time_h=tau_h,
                dg_kcal_mol=dg_k,
                tds_kcal_mol=tds_k,
                ligand_efficiency=le,
                lle=lle,
                enthalpic_efficiency=ee,
                ksi_ratio=ksi,
                auo_open_24h=auo,
                trough_to_last=trough,
                pareto_optimal=bool(pareto_mask[idx]),
                topsis_score=float(max(topsis[idx] - penalty, 0.0)),
                gate_flags=row_flags,
            )
        )

    scored.sort(key=lambda s: s.topsis_score, reverse=True)
    return scored
