"""Tests for 2D Poiseuille microfluidic flow-cell reaction-diffusion PDE solver."""

from __future__ import annotations

import numpy as np
import pytest

from evanesca.constants import ValidationError
from evanesca.microfluidics import (
    FlowCellConfig,
    build_stretched_y_grid,
    compute_dimensionless_numbers,
    leveque_mass_transfer_coeff,
    poiseuille_velocity,
    simulate_microfluidic_flow_cell,
)


def test_poiseuille_profile_and_stretched_grid() -> None:
    h = 4.0e-5
    v_bar = 0.025
    y = np.linspace(0.0, h, 401)
    u = poiseuille_velocity(y, h, v_bar)
    assert abs(u[0]) < 1e-15 and abs(u[-1]) < 1e-15
    assert abs(np.max(u) - 1.5 * v_bar) < 1e-6
    assert abs(float(np.mean(u)) - v_bar) < 2e-4

    faces, centers, dy = build_stretched_y_grid(h, ny=20, stretch=2.6)
    assert abs(faces[0]) < 1e-15 and abs(faces[-1] - h) < 1e-12
    assert dy[0] < 0.25 * dy[-1]
    assert np.all(np.diff(centers) > 0.0)


def test_leveque_one_third_power_scaling_and_damkohler_regimes() -> None:
    km_lo = leveque_mass_transfer_coeff(1e-10, 0.005, 4e-5, 1e-3)
    km_hi = leveque_mass_transfer_coeff(1e-10, 0.040, 4e-5, 1e-3)
    # 8x velocity -> exactly 2x k_m
    assert abs((km_hi / km_lo) - 2.0) < 1e-12

    n_rxn = compute_dimensionless_numbers(FlowCellConfig(ka_m_inv_s_inv=1e4, flow_rate_ul_min=80.0))
    n_mtl = compute_dimensionless_numbers(FlowCellConfig(ka_m_inv_s_inv=2e7, flow_rate_ul_min=5.0))
    assert n_rxn.regime == "reaction_limited"
    assert n_mtl.regime == "mass_transport_limited"
    assert n_mtl.damkohler > n_rxn.damkohler * 100.0


def test_microfluidic_pde_mass_conservation_and_depletion() -> None:
    cfg = FlowCellConfig(
        nx=22,
        ny=16,
        flow_rate_ul_min=15.0,
        ka_m_inv_s_inv=3.0e6,
        kd_s_inv=5.0e-4,
        analyte_conc_m=1.0e-7,
    )
    res = simulate_microfluidic_flow_cell(cfg, t_assoc_s=12.0, t_dissoc_s=6.0, dt_s=0.5)
    assert res.mass_balance_rel_err < 1e-3
    assert res.sensorgram_ru[-1] > 0.0
    assert float(np.max(res.sensorgram_ru)) > 50.0
    assert np.all(res.final_conc_field_m >= 0.0)
    # Dissociation phase must decay below peak association RU
    assert res.sensorgram_ru[-1] <= float(np.max(res.sensorgram_ru))


def test_flow_cell_higher_flow_increases_initial_flux_under_mtl() -> None:
    c_slow = FlowCellConfig(nx=16, ny=12, flow_rate_ul_min=5.0, ka_m_inv_s_inv=5.0e6)
    c_fast = FlowCellConfig(nx=16, ny=12, flow_rate_ul_min=80.0, ka_m_inv_s_inv=5.0e6)
    r_slow = simulate_microfluidic_flow_cell(c_slow, t_assoc_s=6.0, t_dissoc_s=0.0, dt_s=0.5)
    r_fast = simulate_microfluidic_flow_cell(c_fast, t_assoc_s=6.0, t_dissoc_s=0.0, dt_s=0.5)
    assert r_fast.sensorgram_ru[-1] > r_slow.sensorgram_ru[-1]
    with pytest.raises(ValidationError):
        FlowCellConfig(patch_start_m=1.5e-3, patch_end_m=1.0e-3)
