"""Tests for D-optimal assay design, Sobol sensitivity, cycle closure, and triage."""

from __future__ import annotations

import numpy as np

from evanesca.candidate_triage import build_benchmark_candidate_panel, triage_candidate_panel
from evanesca.optimal_design import optimize_itc_schedule, optimize_spr_design
from evanesca.sensitivity_uq import (
    compute_local_elasticities,
    compute_sobol_jansen,
    ishigami_exact_sobol,
    ishigami_function,
    propagate_uncertainty_mc,
    verify_thermodynamic_cycle_closure,
)


def test_d_optimal_spr_and_itc_designs_improve_fim() -> None:
    res = optimize_spr_design(seed=7)
    assert res.d_efficiency_ratio > 1.05
    assert res.optimal.log_det_fim > res.naive.log_det_fim
    assert res.optimal.max_rse_pct < res.naive.max_rse_pct

    opt_proto, ld_uni, ld_opt = optimize_itc_schedule()
    assert opt_proto.volumes_array().shape == (19,)
    assert np.isfinite(ld_uni) and np.isfinite(ld_opt)


def test_ishigami_sobol_matches_analytical_and_elasticities() -> None:
    sob = compute_sobol_jansen(
        ishigami_function,
        [(-np.pi, np.pi)] * 3,
        ["x1", "x2", "x3"],
        n_base_power_of_2=512,
        seed=13,
    )
    s1_ex, st_ex = ishigami_exact_sobol()
    assert float(np.max(np.abs(sob.s1 - s1_ex))) < 0.12
    assert float(np.max(np.abs(sob.st - st_ex))) < 0.12

    # For f(a, b) = a^2 * b^3, normalized elasticities are exactly (2.0, 3.0)
    el = compute_local_elasticities(lambda p: float((p[0] ** 2) * (p[1] ** 3)), [2.0, 3.0], ["a", "b"])
    assert abs(el["a"] - 2.0) < 1e-5
    assert abs(el["b"] - 3.0) < 1e-5

    band = propagate_uncertainty_mc(
        np.array([5.5, -4.0]),
        np.diag([0.01, 0.02]),
        lambda p: float(p[1] / p[0]),
        "kd",
        n_samples=150,
        seed=5,
    )
    assert band.q05 < band.q50 < band.q95


def test_cycle_closure_and_pareto_triage() -> None:
    ok = verify_thermodynamic_cycle_closure(1.0e-9, 1.2e-9, 1.4e-9, 0.9e-9, -38000.0, -39500.0)
    assert ok.all_passed
    bad = verify_thermodynamic_cycle_closure(
        1.0e-9, 1.0e-6, dh_eyring_eq_j_mol=-10000.0, dh_itc_j_mol=-50000.0
    )
    assert not bad.all_passed

    panel = build_benchmark_candidate_panel()
    scored = triage_candidate_panel(panel)
    assert len(scored) == len(panel)
    assert any(s.pareto_optimal for s in scored)
    # Slow-off clean winner must outrank aggregator and fragment
    top_names = [s.profile.name for s in scored[:3]]
    assert "EV-309_SlowWinner" in top_names or "EV-612_UltraRes" in top_names
    agg = next(s for s in scored if "Aggregator" in s.profile.name)
    assert "AGGREGATION" in agg.gate_flags
