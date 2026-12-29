"""Physical constants, unit conversions, typed configuration, and domain exceptions.

All internal calculations in Evanesca use coherent SI/biophysical units unless
explicitly stated in the function docstring:

- Concentration: molar (``M`` = mol/L)
- Association rate ``k_a``: ``M^-1 s^-1``
- Dissociation rate ``k_d``: ``s^-1``
- Equilibrium dissociation constant ``K_D``: ``M``
- Response signal: resonance units (``RU``, approx. ``1 pg/mm^2`` protein mass)
- Temperature: kelvin (``K``)
- Energy/enthalpy: ``J/mol`` (with helpers for ``kcal/mol`` and ``kJ/mol``)
- Entropy/heat capacity: ``J/(mol*K)``
- Length: meters (``m``), with optics helpers using nanometers (``nm``)
- Time: seconds (``s``)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

# Fundamental CODATA 2018 exact constants
GAS_CONSTANT_J_MOL_K: Final[float] = 8.31446261815324
GAS_CONSTANT_KCAL_MOL_K: Final[float] = 1.9872042586408316e-3
BOLTZMANN_J_K: Final[float] = 1.380649e-23
PLANCK_J_S: Final[float] = 6.62607015e-34
AVOGADRO: Final[float] = 6.02214076e23
SPEED_OF_LIGHT_M_S: Final[float] = 299792458.0
VACUUM_PERMITTIVITY_F_M: Final[float] = 8.8541878128e-12

# Standard biophysical reference states
T_REF_K: Final[float] = 298.15
ZERO_CELSIUS_K: Final[float] = 273.15
WATER_VISCOSITY_25C_PA_S: Final[float] = 8.90e-4
J_PER_CAL: Final[float] = 4.184
RU_PER_PG_MM2: Final[float] = 1.0
PROTEIN_DN_DC_ML_G: Final[float] = 0.185
CHI2_1DOF_95: Final[float] = 3.841458820694124
CHI2_1DOF_99: Final[float] = 6.6348966010212145

# Numerical stability guards
EPS_SAFE: Final[float] = 1e-15
LOG_EXP_CLIP: Final[float] = 500.0


class EvanescaError(Exception):
    """Base exception for all Evanesca errors."""


class ValidationError(EvanescaError):
    """Raised when inputs violate physical or schema preconditions."""


class ConvergenceError(EvanescaError):
    """Raised when an ODE, root-finder, or nonlinear optimizer fails to converge."""


class PhysicalInvariantError(EvanescaError):
    """Raised when a conservation law or thermodynamic cycle constraint is breached."""


class IOFormatError(EvanescaError):
    """Raised when CSV/JSON assay files fail parsing or integrity checks."""


def celsius_to_kelvin(temp_c: float) -> float:
    """Convert temperature from degrees Celsius to kelvin."""
    temp_k = float(temp_c) + ZERO_CELSIUS_K
    if temp_k <= 0.0:
        raise ValidationError(f"Temperature must exceed absolute zero; got {temp_c} C.")
    return temp_k


def kelvin_to_celsius(temp_k: float) -> float:
    """Convert temperature from kelvin to degrees Celsius."""
    if temp_k <= 0.0:
        raise ValidationError(f"Kelvin temperature must be positive; got {temp_k} K.")
    return float(temp_k) - ZERO_CELSIUS_K


def j_to_kcal(energy_j_mol: float) -> float:
    """Convert molar energy from J/mol to kcal/mol."""
    return float(energy_j_mol) / (1000.0 * J_PER_CAL)


def kcal_to_j(energy_kcal_mol: float) -> float:
    """Convert molar energy from kcal/mol to J/mol."""
    return float(energy_kcal_mol) * 1000.0 * J_PER_CAL


def j_to_kj(energy_j_mol: float) -> float:
    """Convert molar energy from J/mol to kJ/mol."""
    return float(energy_j_mol) / 1000.0


def kd_to_dg(kd_m: float, temp_k: float = T_REF_K) -> float:
    """Compute standard Gibbs binding free energy (J/mol) from K_D (M).

    Uses ``dG = R * T * ln(K_D / c0)`` with standard state ``c0 = 1 M``.
    """
    if kd_m <= 0.0 or not np.isfinite(kd_m):
        raise ValidationError(f"K_D must be finite and positive; got {kd_m}.")
    if temp_k <= 0.0 or not np.isfinite(temp_k):
        raise ValidationError(f"Temperature must be finite and positive; got {temp_k}.")
    return float(GAS_CONSTANT_J_MOL_K * temp_k * np.log(kd_m))


def dg_to_kd(dg_j_mol: float, temp_k: float = T_REF_K) -> float:
    """Compute equilibrium dissociation constant K_D (M) from dG (J/mol)."""
    if temp_k <= 0.0 or not np.isfinite(temp_k):
        raise ValidationError(f"Temperature must be finite and positive; got {temp_k}.")
    exponent = float(np.clip(dg_j_mol / (GAS_CONSTANT_J_MOL_K * temp_k), -LOG_EXP_CLIP, LOG_EXP_CLIP))
    return float(np.exp(exponent))


def kd_to_pkd(kd_m: float) -> float:
    """Convert equilibrium dissociation constant K_D (M) to pK_D = -log10(K_D)."""
    if kd_m <= 0.0 or not np.isfinite(kd_m):
        raise ValidationError(f"K_D must be finite and positive; got {kd_m}.")
    return float(-np.log10(kd_m))


def format_concentration(conc_m: float) -> str:
    """Format molar concentration in compact ASCII units (pM, nM, uM, mM, M)."""
    if conc_m == 0.0:
        return "0 M"
    mag = abs(conc_m)
    if mag < 1e-9:
        return f"{conc_m * 1e12:.3g} pM"
    if mag < 1e-6:
        return f"{conc_m * 1e9:.3g} nM"
    if mag < 1e-3:
        return f"{conc_m * 1e6:.3g} uM"
    if mag < 1.0:
        return f"{conc_m * 1e3:.3g} mM"
    return f"{conc_m:.3g} M"


def format_duration(seconds: float) -> str:
    """Format a duration in compact ASCII units (ms, s, min, h, d)."""
    mag = abs(seconds)
    if mag < 1.0:
        return f"{seconds * 1e3:.3g} ms"
    if mag < 120.0:
        return f"{seconds:.3g} s"
    if mag < 7200.0:
        return f"{seconds / 60.0:.3g} min"
    if mag < 172800.0:
        return f"{seconds / 3600.0:.3g} h"
    return f"{seconds / 86400.0:.3g} d"


def require_positive(value: float, name: str) -> float:
    """Validate that a scalar parameter is finite and strictly positive."""
    fval = float(value)
    if not np.isfinite(fval) or fval <= 0.0:
        raise ValidationError(f"Parameter '{name}' must be finite and > 0; got {value}.")
    return fval


def require_nonnegative(value: float, name: str) -> float:
    """Validate that a scalar parameter is finite and non-negative."""
    fval = float(value)
    if not np.isfinite(fval) or fval < 0.0:
        raise ValidationError(f"Parameter '{name}' must be finite and >= 0; got {value}.")
    return fval


def require_finite_array(values: np.ndarray, name: str, min_len: int = 1) -> np.ndarray:
    """Convert to 1D float64 numpy array and enforce finiteness and length."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < min_len:
        raise ValidationError(f"Array '{name}' must be 1D with length >= {min_len}; got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"Array '{name}' contains NaN or Inf values.")
    return arr


def water_viscosity_pa_s(temp_k: float) -> float:
    """Approximate liquid water dynamic viscosity (Pa*s) using Vogel-Fulcher-Tammann.

    Accurate within ~1% across 275-355 K for Smoluchowski diffusion limits.
    """
    if temp_k < 273.15 or temp_k > 373.15:
        raise ValidationError(f"Water viscosity correlation valid in [273.15, 373.15] K; got {temp_k}.")
    return float(2.414e-5 * (10.0 ** (247.8 / (temp_k - 140.0))))


@dataclass(frozen=True)
class BiophysicalConditions:
    """Shared assay buffer and instrument temperature conditions."""

    temperature_k: float = T_REF_K
    ph: float = 7.4
    ionic_strength_m: float = 0.15
    dmso_fraction: float = 0.01
    buffer_name: str = "HEPES"

    def __post_init__(self) -> None:
        require_positive(self.temperature_k, "temperature_k")
        if not (0.0 <= self.ph <= 14.0):
            raise ValidationError(f"pH must lie in [0, 14]; got {self.ph}.")
        require_nonnegative(self.ionic_strength_m, "ionic_strength_m")
        if not (0.0 <= self.dmso_fraction < 0.5):
            raise ValidationError(f"dmso_fraction must lie in [0, 0.5); got {self.dmso_fraction}.")
