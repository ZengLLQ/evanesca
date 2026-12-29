"""Tests for binding kinetics models, analytical Jacobians, PROTAC, and CFCA."""

from __future__ import annotations

import numpy as np
import pytest

from evanesca.binding_models import (
    MechanismName,
    binding_rhs_and_jac,
    build_mck_injections,
    build_sck_injections,
    cheng_prusoff_ki,
    estimate_cfca_active_concentration,
    simulate_langmuir_1to1_analytical,
    simulate_mechanism,
    simulate_motulsky_mahan_competitive,
    solve_ternary_equilibrium,
    summarize_kinetics,
)
from evanesca.constants import ValidationError


def test_langmuir_analytical_matches_radau_ode_for_mck_and_sck() -> None:
    t_mck, steps_mck = build_mck_injections([2e-8], t_assoc_s=90.0, t_dissoc_s=120.0, n_points=200)
    y_ana = simulate_langmuir_1to1_analytical(t_mck, steps_mck[0], 6e5, 3e-3, 120.0)
    y_ode = simulate_mechanism(
        "langmuir_1to1", t_mck, steps_mck[0], [6e5, 3e-3, 120.0], use_analytical_1to1=False
    )
    assert float(np.max(np.abs(y_ana - y_ode))) < 1e-5

    t_sck, steps_sck = build_sck_injections(
        [5e-9, 2e-8, 8e-8, 3.2e-7], t_assoc_s=50.0, t_final_dissoc_s=100.0
    )
    s_ana = simulate_mechanism(
        "langmuir_1to1", t_sck, steps_sck, [5e5, 2e-3, 100.0], use_analytical_1to1=True
    )
    s_ode = simulate_mechanism(
        "langmuir_1to1", t_sck, steps_sck, [5e5, 2e-3, 100.0], use_analytical_1to1=False
    )
    assert float(np.max(np.abs(s_ana - s_ode))) < 1e-4

    ts_ana = simulate_mechanism(
        "two_state", t_mck, steps_mck[0], [5e5, 5e-3, 3e-2, 1.5e-3, 100.0], use_analytical_1to1=True
    )
    ts_ode = simulate_mechanism(
        "two_state", t_mck, steps_mck[0], [5e5, 5e-3, 3e-2, 1.5e-3, 100.0], use_analytical_1to1=False
    )
    assert float(np.max(np.abs(ts_ana - ts_ode))) < 1e-4


@pytest.mark.parametrize(
    ("mech", "params", "state"),
    [
        ("langmuir_1to1", [5e5, 1e-3, 100.0], np.array([25.0])),
        ("langmuir_mtl", [5e5, 1e-3, 100.0, 1e8], np.array([3e-8, 25.0])),
        ("two_state", [4e5, 3e-3, 2e-2, 2e-3, 100.0], np.array([15.0, 12.0])),
        ("heterogeneous", [8e5, 1e-3, 5e4, 2e-2, 60.0, 40.0], np.array([20.0, 8.0])),
        ("bivalent", [2e5, 4e-3, 2e-4, 5e-4, 100.0], np.array([18.0, 10.0])),
    ],
)
def test_analytical_jacobian_matches_finite_difference(
    mech: MechanismName, params: list[float], state: np.ndarray
) -> None:
    conc = 5e-8
    _, jac_ana = binding_rhs_and_jac(mech, params, conc, state)
    jac_fd = np.zeros_like(jac_ana)
    for j in range(len(state)):
        h = max(abs(float(state[j])) * 1e-6, 1e-11)
        sp, sm = state.copy(), state.copy()
        sp[j] += h
        sm[j] -= h
        fp = binding_rhs_and_jac(mech, params, conc, sp)[0]
        fm = binding_rhs_and_jac(mech, params, conc, sm)[0]
        jac_fd[:, j] = (fp - fm) / (2.0 * h)
    rel = float(np.linalg.norm(jac_ana - jac_fd) / max(np.linalg.norm(jac_fd), 1e-12))
    assert rel < 1e-6


def test_summaries_and_mechanism_physical_properties() -> None:
    t, steps = build_mck_injections([1e-7], t_assoc_s=100.0, t_dissoc_s=200.0, n_points=120)
    y_mtl_slow = simulate_mechanism("langmuir_mtl", t, steps[0], [1e6, 1e-3, 100.0, 2e6])
    y_mtl_fast = simulate_mechanism("langmuir_mtl", t, steps[0], [1e6, 1e-3, 100.0, 1e10])
    y_1to1 = simulate_mechanism("langmuir_1to1", t, steps[0], [1e6, 1e-3, 100.0])
    # High kt must converge onto 1:1 Langmuir; low kt slows association
    assert float(np.max(np.abs(y_mtl_fast - y_1to1))) < 0.5
    assert y_mtl_slow[40] < y_1to1[40]

    s_ts = summarize_kinetics("two_state", [5e5, 5e-3, 2e-2, 1e-3, 100.0])
    assert s_ts.residence_time_s > 1.0 / 5e-3
    assert s_ts.kd_m < 5e-3 / 5e5
    assert summarize_kinetics("bivalent", [2e5, 4e-3, 1e-4, 5e-4, 100.0]).kd_m > 0.0
    assert summarize_kinetics("heterogeneous", [8e5, 1e-3, 1e5, 1e-2, 60.0, 40.0]).kd_m > 0.0


def test_ternary_protac_hook_effect_and_detailed_balance() -> None:
    concs = np.logspace(-11, -4, 80)
    res_pos = solve_ternary_equilibrium(concs, 1e-7, 1e-7, 5e-8, 8e-8, alpha_cooperativity=15.0)
    res_neg = solve_ternary_equilibrium(concs, 1e-7, 1e-7, 5e-8, 8e-8, alpha_cooperativity=0.2)
    assert res_pos.cycle_closure_rel_err < 1e-12
    assert res_pos.peak_ternary_m > res_neg.peak_ternary_m * 3.0
    assert res_pos.ternary_conc_m[-1] < 0.15 * res_pos.peak_ternary_m
    assert res_pos.tf50_low_m is not None and res_pos.hook_ic50_high_m is not None


def test_motulsky_mahan_and_cfca() -> None:
    t = np.linspace(0.0, 300.0, 150)
    # Zero competitor must reproduce exact 1:1 Langmuir probe curve
    y_mm = simulate_motulsky_mahan_competitive(t, 2e-8, 0.0, 5e5, 2e-3, 4e5, 1e-3, 100.0)
    y_1 = simulate_langmuir_1to1_analytical(
        t,
        build_mck_injections([2e-8], 300.0, 0.0, t_baseline_s=0.0)[1][0],
        5e5,
        2e-3,
        100.0,
    )
    assert float(np.max(np.abs(y_mm - y_1))) < 1e-6
    y_inh = simulate_motulsky_mahan_competitive(t, 2e-8, 1e-7, 5e5, 2e-3, 4e5, 1e-3, 100.0)
    assert y_inh[-1] < y_mm[-1]
    assert abs(cheng_prusoff_ki(2e-8, 1e-8, 1e-8) - 1e-8) < 1e-15

    # Synthetic CFCA recovery
    c_true = 1.5e-8
    ka_r = 2.0e8
    kts = np.array([1.2e8, 2.0e8, 3.3e8])
    dils = np.array([1.0, 1.0, 1.0])
    slopes = (kts * ka_r * c_true / dils) / (kts + ka_r)
    c_est, _, rel_res = estimate_cfca_active_concentration(slopes, kts, dils)
    assert abs(c_est - c_true) / c_true < 1e-3
    assert rel_res < 1e-4
    with pytest.raises(ValidationError):
        build_sck_injections([1e-8])
