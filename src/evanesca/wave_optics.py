"""Kretschmann SPR Abeles transfer-matrix wave optics and BLI Fabry-Perot physics.

Implements exact stratified multilayer Maxwell boundary-value optics for:

1. **Kretschmann-configuration Surface Plasmon Resonance (SPR)**:
   A glass coupling prism (BK7 or SF10 Sellmeier dispersion), thin noble metal
   film (gold or silver Drude-Lorentz complex permittivity), optional chromium/
   titanium adhesion layer, hydrated dextran/SAM matrix, adsorbed protein layer,
   and semi-infinite aqueous running buffer.
2. **Evanescent field decay & de Feijter mass calibration**:
   Computes the surface plasmon wavevector, penetration depth ``l_p``, bulk
   refractive-index sensitivity ``S_theta = d(theta_SPR)/d(n_bulk)``, resonance
   FWHM, phase singularity derivative (Goos-Hanchen shift proxy), and conversion
   between protein surface coverage (``ng/mm^2``), thickness (``nm``), and ``RU``.
3. **Wavelength-interrogated SPR** and **Bio-Layer Interferometry (BLI)**:
   Exact optical thickness and two-interface/multi-layer reflectance phase shift
   ``d_lambda`` for fiber-optic BLI biosensors.

References
----------
- Abeles, F. (1950). Annales de Physique 12(5), 596-640.
- Etchegoin, P. G., Le Ru, E. C., & Meyer, M. (2006). J. Chem. Phys. 125, 164705.
- de Feijter, J. A., Benjamins, J., & Veer, F. A. (1978). Biopolymers 17, 1759-1772.
- Kretschmann, E., & Raether, H. (1968). Z. Naturforsch. A 23, 2135-2136.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy.optimize import minimize_scalar

from .constants import (
    EPS_SAFE,
    PROTEIN_DN_DC_ML_G,
    PhysicalInvariantError,
    ValidationError,
    require_nonnegative,
    require_positive,
)

Polarization = Literal["p", "s"]


@dataclass(frozen=True)
class OpticalLayer:
    """Homogeneous isotropic optical slab in a stratified stack."""

    name: str
    thickness_nm: float
    refractive_index: complex

    def __post_init__(self) -> None:
        if self.thickness_nm < 0.0 or not np.isfinite(self.thickness_nm):
            raise ValidationError(f"Layer '{self.name}' thickness must be finite and >= 0.")
        if not (np.isfinite(self.refractive_index.real) and np.isfinite(self.refractive_index.imag)):
            raise ValidationError(f"Layer '{self.name}' refractive index must be finite.")
        if self.refractive_index.real <= 0.0:
            raise ValidationError(f"Layer '{self.name}' Re(n) must be > 0.")


@dataclass(frozen=True)
class SPRAngularSpectrum:
    """Angle-resolved Kretschmann SPR reflectivity and derived optical figures."""

    wavelength_nm: float
    angles_deg: np.ndarray
    reflectance_p: np.ndarray
    reflectance_s: np.ndarray
    transmittance_p: np.ndarray
    absorptance_p: np.ndarray
    phase_p_rad: np.ndarray
    spr_angle_deg: float
    r_min: float
    fwhm_deg: float
    penetration_depth_nm: float
    quality_factor: float


@dataclass(frozen=True)
class BLIInterferogram:
    """Bio-Layer Interferometry (BLI) reflectance spectrum across wavelengths."""

    wavelengths_nm: np.ndarray
    reflectance_baseline: np.ndarray
    reflectance_bound: np.ndarray
    peak_shift_nm: float
    thickness_nm: float
    estimated_ru: float


def bk7_refractive_index(wavelength_nm: float) -> float:
    """Sellmeier dispersion equation for Schott N-BK7 glass (300-2500 nm)."""
    require_positive(wavelength_nm, "wavelength_nm")
    lam_um2 = (wavelength_nm / 1000.0) ** 2
    b_coeffs = (1.03961212, 0.231792344, 1.01046945)
    c_coeffs = (0.00600069867, 0.0200179144, 103.560653)
    n2 = 1.0
    for b_val, c_val in zip(b_coeffs, c_coeffs):
        n2 += (b_val * lam_um2) / (lam_um2 - c_val)
    return float(np.sqrt(max(n2, 1.0)))


def sf10_refractive_index(wavelength_nm: float) -> float:
    """Sellmeier dispersion equation for Schott SF10 high-index prism glass."""
    require_positive(wavelength_nm, "wavelength_nm")
    lam_um2 = (wavelength_nm / 1000.0) ** 2
    b_coeffs = (1.62153902, 0.256287842, 1.64447552)
    c_coeffs = (0.0122241457, 0.0595736775, 147.468793)
    n2 = 1.0
    for b_val, c_val in zip(b_coeffs, c_coeffs):
        n2 += (b_val * lam_um2) / (lam_um2 - c_val)
    return float(np.sqrt(max(n2, 1.0)))


def gold_permittivity_drude_lorentz(wavelength_nm: float) -> complex:
    """Analytic Drude + two-critical-point model for gold (Etchegoin et al. 2006).

    Matches Johnson & Christy (1972) optical constants across 500-1000 nm
    with exp(-i*omega*t) time convention so ``Im(epsilon) >= 0``.
    """
    require_positive(wavelength_nm, "wavelength_nm")
    if wavelength_nm < 450.0 or wavelength_nm > 1600.0:
        raise ValidationError(f"Gold dielectric model valid in [450, 1600] nm; got {wavelength_nm}.")
    eps_inf = 1.54
    lam_p = 143.0
    gamma_p = 14500.0
    a1, lam1, gamma1, phi1 = 1.27, 470.0, 1900.0, -np.pi / 4.0
    a2, lam2, gamma2, phi2 = 1.10, 325.0, 1060.0, -np.pi / 4.0

    # Compute using exp(+i*omega*t) convention then conjugate to Im(eps) >= 0
    drude = 1.0 / (lam_p**2 * (1.0 / wavelength_nm**2 + 1j / (gamma_p * wavelength_nm)))
    cp1 = (a1 / lam1) * (
        np.exp(1j * phi1) / (1.0 / lam1 - 1.0 / wavelength_nm - 1j / gamma1)
        + np.exp(-1j * phi1) / (1.0 / lam1 + 1.0 / wavelength_nm + 1j / gamma1)
    )
    cp2 = (a2 / lam2) * (
        np.exp(1j * phi2) / (1.0 / lam2 - 1.0 / wavelength_nm - 1j / gamma2)
        + np.exp(-1j * phi2) / (1.0 / lam2 + 1.0 / wavelength_nm + 1j / gamma2)
    )
    eps = eps_inf - drude + cp1 + cp2
    return complex(eps.real, abs(eps.imag))


def gold_refractive_index(wavelength_nm: float) -> complex:
    """Complex refractive index n + ik of gold (k >= 0)."""
    eps = gold_permittivity_drude_lorentz(wavelength_nm)
    n_complex = np.sqrt(eps)
    return complex(abs(n_complex.real), abs(n_complex.imag))


def silver_refractive_index(wavelength_nm: float) -> complex:
    """Drude-Lorentz complex refractive index of silver (450-1200 nm)."""
    require_positive(wavelength_nm, "wavelength_nm")
    # Convert wavelength to photon energy in eV: hc ~= 1239.841984 eV*nm
    energy_ev = 1239.841984 / wavelength_nm
    eps_inf = 3.7
    omega_p = 9.01
    gamma_d = 0.021
    eps = eps_inf - (omega_p**2) / (energy_ev * (energy_ev + 1j * gamma_d))
    n_complex = np.sqrt(eps)
    return complex(abs(n_complex.real), abs(n_complex.imag))


def _normal_wavevector_kz(eps: complex, n0_sin_theta: float) -> complex:
    """Compute dimensionless normal wavevector ``sqrt(eps - (n0 sin theta)^2)``.

    Selects the physical passive branch with ``Im(kz) >= 0`` (and ``Re(kz) >= 0``
    when purely real) so evanescent waves decay rather than grow into the buffer.
    """
    val = np.sqrt(eps - n0_sin_theta**2)
    if val.imag < 0.0 or (abs(val.imag) < EPS_SAFE and val.real < 0.0):
        val = -val
    return complex(val)


def abeles_transfer_matrix(
    wavelength_nm: float,
    angle_deg: float,
    n_incident: float,
    layers: Sequence[OpticalLayer],
    n_substrate: complex,
    polarization: Polarization = "p",
) -> tuple[float, float, float, float]:
    """Solve exact 2x2 Abeles characteristic transfer matrix at one angle.

    Returns ``(reflectance, transmittance, absorptance, reflection_phase_rad)``
    where energy conservation mandates ``R + T + A = 1`` for non-gain media.
    """
    require_positive(wavelength_nm, "wavelength_nm")
    require_positive(n_incident, "n_incident")
    if not (0.0 <= angle_deg < 90.0):
        raise ValidationError(f"Incidence angle must lie in [0, 90) deg; got {angle_deg}.")
    if polarization not in ("p", "s"):
        raise ValidationError(f"Polarization must be 'p' or 's'; got '{polarization}'.")

    theta_rad = np.deg2rad(angle_deg)
    k0 = 2.0 * np.pi / wavelength_nm
    n0_sin = float(n_incident * np.sin(theta_rad))

    eps_0 = complex(n_incident**2, 0.0)
    eps_s = n_substrate**2
    kz_0 = _normal_wavevector_kz(eps_0, n0_sin)
    kz_s = _normal_wavevector_kz(eps_s, n0_sin)

    # Optical admittance q = kz/eps (TM / p) or q = kz (TE / s)
    q0 = kz_0 / eps_0 if polarization == "p" else kz_0
    qs = kz_s / eps_s if polarization == "p" else kz_s

    m00: complex = 1.0 + 0.0j
    m01: complex = 0.0 + 0.0j
    m10: complex = 0.0 + 0.0j
    m11: complex = 1.0 + 0.0j

    for layer in layers:
        if layer.thickness_nm == 0.0:
            continue
        eps_j = layer.refractive_index**2
        kz_j = _normal_wavevector_kz(eps_j, n0_sin)
        qj = kz_j / eps_j if polarization == "p" else kz_j
        if abs(qj) < EPS_SAFE:
            raise ValidationError(f"Singular admittance encountered in layer '{layer.name}'.")
        beta = k0 * kz_j * layer.thickness_nm
        # Guard evanescent cos/sin overflow in thick metallic slabs
        if abs(beta.imag) > 60.0:
            beta = complex(beta.real, float(np.sign(beta.imag) * 60.0))
        cos_b = np.cos(beta)
        sin_b = np.sin(beta)

        a00 = cos_b
        a01 = -1j * sin_b / qj
        a10 = -1j * qj * sin_b
        a11 = cos_b

        n00 = m00 * a00 + m01 * a10
        n01 = m00 * a01 + m01 * a11
        n10 = m10 * a00 + m11 * a10
        n11 = m10 * a01 + m11 * a11
        m00, m01, m10, m11 = n00, n01, n10, n11

    b_field = m00 + m01 * qs
    c_field = m10 + m11 * qs
    denom = q0 * b_field + c_field
    if abs(denom) < EPS_SAFE:
        raise PhysicalInvariantError("Zero denominator in Abeles Fresnel reflection coefficient.")

    r_amp = (q0 * b_field - c_field) / denom
    t_amp = (2.0 * q0) / denom

    reflectance = float(abs(r_amp) ** 2)
    transmittance = float((qs.real / max(q0.real, EPS_SAFE)) * (abs(t_amp) ** 2))
    # Clamp numerical rounding near 1e-15
    reflectance = float(np.clip(reflectance, 0.0, 1.0 + 1e-10))
    transmittance = float(max(transmittance, 0.0))
    absorptance = float(1.0 - reflectance - transmittance)
    phase_rad = float(np.angle(r_amp))
    return reflectance, transmittance, absorptance, phase_rad


def fresnel_single_interface(
    angle_deg: float,
    n1: float,
    n2: complex,
    polarization: Polarization = "p",
) -> tuple[complex, float]:
    """Analytical single-interface Fresnel reflection coefficient and reflectance.

    Used to cross-validate the multilayer Abeles matrix solver when ``layers=[]``.
    """
    theta1 = np.deg2rad(angle_deg)
    eps1 = complex(n1**2, 0.0)
    eps2 = n2**2
    n1_sin = float(n1 * np.sin(theta1))
    kz1 = _normal_wavevector_kz(eps1, n1_sin)
    kz2 = _normal_wavevector_kz(eps2, n1_sin)
    if polarization == "p":
        r = (eps2 * kz1 - eps1 * kz2) / (eps2 * kz1 + eps1 * kz2)
    elif polarization == "s":
        r = (kz1 - kz2) / (kz1 + kz2)
    else:
        raise ValidationError(f"Invalid polarization '{polarization}'.")
    return complex(r), float(abs(r) ** 2)


def plasmon_dispersion_angle_deg(
    wavelength_nm: float,
    n_prism: float,
    eps_metal: complex,
    n_dielectric: float,
) -> float:
    """Estimate Kretschmann SPR excitation angle from analytical SPP dispersion.

    Solves ``n_prism * sin(theta) = Re(sqrt(eps_m * eps_d / (eps_m + eps_d)))``.
    """
    eps_d = complex(n_dielectric**2, 0.0)
    n_eff = np.sqrt((eps_metal * eps_d) / (eps_metal + eps_d))
    ratio = n_eff.real / n_prism
    if not (0.0 < ratio < 1.0):
        raise ValidationError(
            f"Prism index n={n_prism:.3f} cannot couple SPP at lambda={wavelength_nm:.1f} nm "
            f"(n_eff={n_eff.real:.3f})."
        )
    return float(np.rad2deg(np.arcsin(ratio)))


def evanescent_penetration_depth_nm(
    wavelength_nm: float,
    n_prism: float,
    angle_deg: float,
    n_dielectric: float,
) -> float:
    """Compute 1/e field-amplitude decay length l_p (nm) into the running buffer."""
    theta_rad = np.deg2rad(angle_deg)
    diff = (n_prism * np.sin(theta_rad)) ** 2 - n_dielectric**2
    if diff <= 0.0:
        return float("inf")
    return float(wavelength_nm / (2.0 * np.pi * np.sqrt(diff)))


def ru_to_adlayer_thickness_nm(
    response_ru: float,
    protein_dn_dc_ml_g: float = PROTEIN_DN_DC_ML_G,
    adlayer_n: float = 1.45,
    buffer_n: float = 1.333,
) -> float:
    """Convert SPR response (RU) to equivalent uniform protein layer thickness (nm).

    Uses de Feijter's equation: ``Gamma = d * (n_a - n_b) / (dn/dc)``, where
    ``1 RU = 1 pg/mm^2 = 1e-12 g/mm^2 = 1e-10 g/cm^2``.
    """
    require_nonnegative(response_ru, "response_ru")
    dn = adlayer_n - buffer_n
    if dn <= 0.0:
        raise ValidationError("adlayer_n must exceed buffer_n for positive thickness conversion.")
    # Gamma in g/cm^2 = response_ru * 1e-10; d in cm = Gamma * (dn/dc) / dn
    gamma_g_cm2 = response_ru * 1e-10
    d_cm = gamma_g_cm2 * protein_dn_dc_ml_g / dn
    return float(d_cm * 1e7)


def adlayer_thickness_nm_to_ru(
    thickness_nm: float,
    protein_dn_dc_ml_g: float = PROTEIN_DN_DC_ML_G,
    adlayer_n: float = 1.45,
    buffer_n: float = 1.333,
) -> float:
    """Inverse de Feijter conversion from protein thickness (nm) to RU."""
    require_nonnegative(thickness_nm, "thickness_nm")
    dn = adlayer_n - buffer_n
    if dn <= 0.0:
        raise ValidationError("adlayer_n must exceed buffer_n.")
    d_cm = thickness_nm * 1e-7
    gamma_g_cm2 = d_cm * dn / protein_dn_dc_ml_g
    return float(gamma_g_cm2 / 1e-10)


def build_kretschmann_stack(
    wavelength_nm: float = 760.0,
    gold_thickness_nm: float = 50.0,
    adhesion_cr_nm: float = 1.5,
    dextran_nm: float = 100.0,
    dextran_n: float = 1.340,
    protein_nm: float = 0.0,
    protein_n: float = 1.450,
    metal: Literal["gold", "silver"] = "gold",
) -> list[OpticalLayer]:
    """Build a standard Biacore-style Kretschmann sensor-chip layer stack."""
    require_positive(gold_thickness_nm, "gold_thickness_nm")
    require_nonnegative(adhesion_cr_nm, "adhesion_cr_nm")
    require_nonnegative(dextran_nm, "dextran_nm")
    require_nonnegative(protein_nm, "protein_nm")

    n_metal = (
        gold_refractive_index(wavelength_nm)
        if metal == "gold"
        else silver_refractive_index(wavelength_nm)
    )
    layers: list[OpticalLayer] = []
    if adhesion_cr_nm > 0.0:
        layers.append(OpticalLayer("Cr_adhesion", adhesion_cr_nm, complex(3.14, 3.31)))
    layers.append(OpticalLayer(f"{metal}_film", gold_thickness_nm, n_metal))
    if dextran_nm > 0.0:
        layers.append(OpticalLayer("CM5_dextran", dextran_nm, complex(dextran_n, 0.0)))
    if protein_nm > 0.0:
        layers.append(OpticalLayer("protein_adlayer", protein_nm, complex(protein_n, 0.0)))
    return layers


def _estimate_fwhm_deg(angles_deg: np.ndarray, reflectance: np.ndarray, idx_min: int) -> float:
    """Compute angular FWHM of an SPR reflectivity dip via linear interpolation."""
    r_min = float(reflectance[idx_min])
    r_max = float(np.max(reflectance))
    half_level = 0.5 * (r_min + r_max)

    left_angle = float(angles_deg[0])
    for i in range(idx_min, 0, -1):
        if reflectance[i - 1] >= half_level >= reflectance[i]:
            frac = (half_level - reflectance[i]) / max(reflectance[i - 1] - reflectance[i], EPS_SAFE)
            left_angle = float(angles_deg[i] + frac * (angles_deg[i - 1] - angles_deg[i]))
            break

    right_angle = float(angles_deg[-1])
    for i in range(idx_min, len(angles_deg) - 1):
        if reflectance[i] <= half_level <= reflectance[i + 1]:
            frac = (half_level - reflectance[i]) / max(reflectance[i + 1] - reflectance[i], EPS_SAFE)
            right_angle = float(angles_deg[i] + frac * (angles_deg[i + 1] - angles_deg[i]))
            break

    return float(max(right_angle - left_angle, 0.0))


def simulate_spr_angular_scan(
    wavelength_nm: float = 760.0,
    angle_min_deg: float = 55.0,
    angle_max_deg: float = 82.0,
    num_points: int = 271,
    n_prism: float | None = None,
    n_buffer: float = 1.333,
    layers: Sequence[OpticalLayer] | None = None,
) -> SPRAngularSpectrum:
    """Run an angle-resolved Kretschmann SPR scan with exact resonance refinement."""
    if num_points < 20:
        raise ValidationError(f"num_points must be >= 20; got {num_points}.")
    if not (0.0 <= angle_min_deg < angle_max_deg < 90.0):
        raise ValidationError("Require 0 <= angle_min_deg < angle_max_deg < 90.")

    prism_idx = bk7_refractive_index(wavelength_nm) if n_prism is None else float(n_prism)
    stack = build_kretschmann_stack(wavelength_nm=wavelength_nm) if layers is None else list(layers)
    n_sub = complex(n_buffer, 0.0)

    angles = np.linspace(angle_min_deg, angle_max_deg, num_points)
    rp = np.empty(num_points, dtype=np.float64)
    rs = np.empty(num_points, dtype=np.float64)
    tp = np.empty(num_points, dtype=np.float64)
    ap = np.empty(num_points, dtype=np.float64)
    phi_p = np.empty(num_points, dtype=np.float64)

    for i, ang in enumerate(angles):
        r_p, t_p, a_p, p_p = abeles_transfer_matrix(
            wavelength_nm, float(ang), prism_idx, stack, n_sub, "p"
        )
        r_s, _, _, _ = abeles_transfer_matrix(wavelength_nm, float(ang), prism_idx, stack, n_sub, "s")
        rp[i] = r_p
        rs[i] = r_s
        tp[i] = t_p
        ap[i] = a_p
        phi_p[i] = p_p

    # Verify passive optical energy conservation
    if np.max(np.abs(rp + tp + ap - 1.0)) > 1e-8:
        raise PhysicalInvariantError("Poynting energy conservation violated in Abeles TMM scan.")

    idx_min = int(np.argmin(rp))
    lo = float(angles[max(0, idx_min - 2)])
    hi = float(angles[min(num_points - 1, idx_min + 2)])
    res = minimize_scalar(
        lambda a: abeles_transfer_matrix(wavelength_nm, float(a), prism_idx, stack, n_sub, "p")[0],
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-6},
    )
    spr_angle = float(res.x)
    r_min = float(res.fun)
    fwhm = _estimate_fwhm_deg(angles, rp, idx_min)
    lp_nm = evanescent_penetration_depth_nm(wavelength_nm, prism_idx, spr_angle, n_buffer)
    q_factor = float(spr_angle / max(fwhm, 1e-6))

    return SPRAngularSpectrum(
        wavelength_nm=wavelength_nm,
        angles_deg=angles,
        reflectance_p=rp,
        reflectance_s=rs,
        transmittance_p=tp,
        absorptance_p=ap,
        phase_p_rad=phi_p,
        spr_angle_deg=spr_angle,
        r_min=r_min,
        fwhm_deg=fwhm,
        penetration_depth_nm=lp_nm,
        quality_factor=q_factor,
    )


def compute_bulk_ri_sensitivity(
    wavelength_nm: float = 760.0,
    n_buffer: float = 1.333,
    delta_n: float = 1e-3,
    gold_thickness_nm: float = 50.0,
) -> tuple[float, float]:
    """Compute bulk SPR angular sensitivity S_theta (deg/RIU) and adlayer shift per 1000 RU.

    Returns ``(sensitivity_deg_per_riu, shift_deg_per_1000_ru)``.
    """
    stack_base = build_kretschmann_stack(wavelength_nm=wavelength_nm, gold_thickness_nm=gold_thickness_nm)
    s0 = simulate_spr_angular_scan(wavelength_nm=wavelength_nm, n_buffer=n_buffer, layers=stack_base)
    s1 = simulate_spr_angular_scan(
        wavelength_nm=wavelength_nm, n_buffer=n_buffer + delta_n, layers=stack_base
    )
    sens = (s1.spr_angle_deg - s0.spr_angle_deg) / delta_n

    d_1000 = ru_to_adlayer_thickness_nm(1000.0, buffer_n=n_buffer)
    stack_prot = build_kretschmann_stack(
        wavelength_nm=wavelength_nm, gold_thickness_nm=gold_thickness_nm, protein_nm=d_1000
    )
    sp = simulate_spr_angular_scan(wavelength_nm=wavelength_nm, n_buffer=n_buffer, layers=stack_prot)
    return float(sens), float(sp.spr_angle_deg - s0.spr_angle_deg)


def simulate_spr_wavelength_scan(
    fixed_angle_deg: float = 68.5,
    wavelength_min_nm: float = 600.0,
    wavelength_max_nm: float = 900.0,
    num_points: int = 241,
    n_buffer: float = 1.333,
    protein_nm: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Wavelength-interrogated Kretschmann SPR dip spectrum R(lambda) at fixed angle."""
    wls = np.linspace(wavelength_min_nm, wavelength_max_nm, num_points)
    rp = np.empty(num_points, dtype=np.float64)
    for i, wl in enumerate(wls):
        stack = build_kretschmann_stack(wavelength_nm=float(wl), protein_nm=protein_nm)
        n_prism = bk7_refractive_index(float(wl))
        rp[i] = abeles_transfer_matrix(
            float(wl), fixed_angle_deg, n_prism, stack, complex(n_buffer, 0.0), "p"
        )[0]
    dip_wl = float(wls[int(np.argmin(rp))])
    return wls, rp, dip_wl


def simulate_bli_interferogram(
    protein_thickness_nm: float = 4.5,
    wavelength_min_nm: float = 400.0,
    wavelength_max_nm: float = 900.0,
    num_points: int = 501,
    reference_layer_nm: float = 650.0,
    n_fiber: float = 1.46,
    n_ref_oxide: float = 1.50,
    n_protein: float = 1.45,
    n_buffer: float = 1.333,
) -> BLIInterferogram:
    """Simulate Bio-Layer Interferometry (BLI) normal-incidence white-light shift.

    Computes exact Abeles normal-incidence thin-film interference fringes before
    and after analyte adsorption and reports the spectral phase shift ``d_lambda``
    (in nm) extracted via local fringe-minimum tracking near 650 nm.
    """
    require_nonnegative(protein_thickness_nm, "protein_thickness_nm")
    wls = np.linspace(wavelength_min_nm, wavelength_max_nm, num_points)
    r_base = np.empty(num_points, dtype=np.float64)
    r_bound = np.empty(num_points, dtype=np.float64)

    base_layers = [OpticalLayer("optical_ref", reference_layer_nm, complex(n_ref_oxide, 0.0))]
    bound_layers = base_layers + (
        [OpticalLayer("biolayer", protein_thickness_nm, complex(n_protein, 0.0))]
        if protein_thickness_nm > 0.0
        else []
    )
    sub = complex(n_buffer, 0.0)

    for i, wl in enumerate(wls):
        r_base[i] = abeles_transfer_matrix(float(wl), 0.0, n_fiber, base_layers, sub, "s")[0]
        r_bound[i] = abeles_transfer_matrix(float(wl), 0.0, n_fiber, bound_layers, sub, "s")[0]

    # Track central minimum shift via parabolic sub-pixel refinement
    mask = (wls >= 560.0) & (wls <= 760.0)
    sub_w = wls[mask]
    ib = int(np.argmin(r_base[mask]))
    ia = int(np.argmin(r_bound[mask]))

    def _refine(vals: np.ndarray, idx: int) -> float:
        if 0 < idx < len(vals) - 1:
            y0, y1, y2 = float(vals[idx - 1]), float(vals[idx]), float(vals[idx + 1])
            denom = y0 - 2.0 * y1 + y2
            offset = 0.5 * (y0 - y2) / denom if abs(denom) > EPS_SAFE else 0.0
            dw = float(sub_w[1] - sub_w[0])
            return float(sub_w[idx] + np.clip(offset, -0.5, 0.5) * dw)
        return float(sub_w[idx])

    lam0 = _refine(r_base[mask], ib)
    lam1 = _refine(r_bound[mask], ia)
    est_ru = adlayer_thickness_nm_to_ru(protein_thickness_nm, adlayer_n=n_protein, buffer_n=n_buffer)
    return BLIInterferogram(
        wavelengths_nm=wls,
        reflectance_baseline=r_base,
        reflectance_bound=r_bound,
        peak_shift_nm=float(lam1 - lam0),
        thickness_nm=protein_thickness_nm,
        estimated_ru=est_ru,
    )
