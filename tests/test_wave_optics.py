"""Tests for Kretschmann SPR Abeles transfer-matrix optics and BLI interferometry."""

from __future__ import annotations

import numpy as np
import pytest

from evanesca.constants import ValidationError
from evanesca.wave_optics import (
    abeles_transfer_matrix,
    adlayer_thickness_nm_to_ru,
    bk7_refractive_index,
    build_kretschmann_stack,
    compute_bulk_ri_sensitivity,
    evanescent_penetration_depth_nm,
    fresnel_single_interface,
    gold_permittivity_drude_lorentz,
    plasmon_dispersion_angle_deg,
    ru_to_adlayer_thickness_nm,
    sf10_refractive_index,
    silver_refractive_index,
    simulate_bli_interferogram,
    simulate_spr_angular_scan,
    simulate_spr_wavelength_scan,
)


def test_dispersion_models_physical_ranges() -> None:
    n_bk7 = bk7_refractive_index(760.0)
    n_sf10 = sf10_refractive_index(760.0)
    assert 1.50 < n_bk7 < 1.53
    assert n_sf10 > n_bk7 + 0.15
    eps_au = gold_permittivity_drude_lorentz(760.0)
    assert eps_au.real < -15.0 and eps_au.imag > 0.0
    n_ag = silver_refractive_index(633.0)
    assert n_ag.real < 0.25 and n_ag.imag > 3.5


def test_abeles_matches_analytical_fresnel_and_conserves_energy() -> None:
    for pol in ("p", "s"):
        for angle in (20.0, 45.0, 62.0, 75.0):
            _, r_fres = fresnel_single_interface(
                angle, 1.515, complex(1.333, 0.0), pol  # type: ignore[arg-type]
            )
            r_tmm, t_tmm, a_tmm, _ = abeles_transfer_matrix(
                760.0, angle, 1.515, [], complex(1.333, 0.0), pol  # type: ignore[arg-type]
            )
            assert abs(r_tmm - r_fres) < 1e-12
            assert abs(r_tmm + t_tmm + a_tmm - 1.0) < 1e-12


def test_spr_dip_shifts_right_with_protein_adlayer() -> None:
    s0 = simulate_spr_angular_scan(wavelength_nm=760.0, num_points=181)
    assert s0.r_min < 0.12
    assert 60.0 < s0.spr_angle_deg < 80.0
    assert 100.0 < s0.penetration_depth_nm < 450.0
    assert s0.quality_factor > 10.0

    d_nm = ru_to_adlayer_thickness_nm(3000.0)
    assert abs(adlayer_thickness_nm_to_ru(d_nm) - 3000.0) < 1e-9
    stack_b = build_kretschmann_stack(wavelength_nm=760.0, protein_nm=d_nm)
    s1 = simulate_spr_angular_scan(wavelength_nm=760.0, num_points=181, layers=stack_b)
    assert s1.spr_angle_deg > s0.spr_angle_deg + 0.15


def test_spp_dispersion_bulk_sensitivity_and_wavelength_scan() -> None:
    n_p = bk7_refractive_index(760.0)
    est_ang = plasmon_dispersion_angle_deg(760.0, n_p, gold_permittivity_drude_lorentz(760.0), 1.333)
    assert 58.0 < est_ang < 78.0
    lp = evanescent_penetration_depth_nm(760.0, n_p, est_ang, 1.333)
    assert np.isfinite(lp) and lp > 50.0

    sens, shift_1000 = compute_bulk_ri_sensitivity(wavelength_nm=760.0)
    assert 45.0 < sens < 220.0
    assert 0.03 < shift_1000 < 0.25

    wls, rp, dip_wl = simulate_spr_wavelength_scan(fixed_angle_deg=est_ang + 1.5, num_points=121)
    assert len(wls) == len(rp) == 121
    assert 600.0 <= dip_wl <= 900.0


def test_bli_interferogram_redshifts_on_binding() -> None:
    bli0 = simulate_bli_interferogram(protein_thickness_nm=0.0, num_points=401)
    bli1 = simulate_bli_interferogram(protein_thickness_nm=5.0, num_points=401)
    assert abs(bli0.peak_shift_nm) < 0.05
    assert bli1.peak_shift_nm > 1.0
    assert bli1.estimated_ru > 1000.0
    with pytest.raises(ValidationError):
        abeles_transfer_matrix(760.0, 95.0, 1.5, [], complex(1.333, 0.0))
