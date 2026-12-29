"""Pure 7-bit ASCII terminal visualizers for biophysical optics, kinetics, and PK/PD.

Every returned string uses strictly ASCII codes 0-127 so Windows cp1252 consoles
and headless CI runners never raise ``UnicodeEncodeError``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .candidate_triage import ScoredCandidate
from .constants import CHI2_1DOF_95, EPS_SAFE, format_concentration, format_duration
from .global_fitting import GlobalFitResult, ProfileLikelihoodCurve
from .itc_calorimetry import ITCIsotherm, ITCThermogram
from .microfluidics import MicrofluidicResult
from .sensitivity_uq import SobolResult
from .target_engagement import TargetEngagementResult
from .thermal_shift import MeltingCurveResult
from .wave_optics import SPRAngularSpectrum


def _assert_ascii(text: str) -> str:
    """Guarantee strict 7-bit ASCII output."""
    return text.encode("ascii", errors="replace").decode("ascii")


def _resample(values: np.ndarray, width: int) -> np.ndarray:
    """Resample a 1D curve onto ``width`` horizontal columns."""
    if len(values) == width:
        return values.astype(np.float64)
    src = np.linspace(0.0, 1.0, len(values))
    dst = np.linspace(0.0, 1.0, width)
    return np.asarray(np.interp(dst, src, values), dtype=np.float64)


def plot_spr_angular_dip(
    spec: SPRAngularSpectrum,
    width: int = 62,
    height: int = 12,
    overlay_spec: SPRAngularSpectrum | None = None,
) -> str:
    """Render Kretschmann SPR angular reflectivity R_p(theta) dip curve."""
    grid = [[" " for _ in range(width)] for _ in range(height)]
    rp = _resample(spec.reflectance_p, width)
    for col in range(width):
        row = int(round((1.0 - float(np.clip(rp[col], 0.0, 1.0))) * (height - 1)))
        grid[row][col] = "#"
    if overlay_spec is not None:
        rp2 = _resample(overlay_spec.reflectance_p, width)
        for col in range(width):
            row = int(round((1.0 - float(np.clip(rp2[col], 0.0, 1.0))) * (height - 1)))
            grid[row][col] = "*" if grid[row][col] == " " else "@"

    lines = [
        f"SPR Angular Reflectivity R_p(theta)  [lambda={spec.wavelength_nm:.0f} nm | "
        f"theta_SPR={spec.spr_angle_deg:.3f} deg | FWHM={spec.fwhm_deg:.2f} deg]"
    ]
    if overlay_spec is not None:
        shift = overlay_spec.spr_angle_deg - spec.spr_angle_deg
        lines.append(
            f"  Legend: # baseline | * bound ({overlay_spec.spr_angle_deg:.3f} deg, dTheta={shift:+.3f} deg)"
        )
    for r in range(height):
        val = 1.0 - r / max(height - 1, 1)
        lines.append(f" {val:4.2f} |" + "".join(grid[r]))
    lines.append("      +" + "-" * width)
    lines.append(
        f"       {spec.angles_deg[0]:5.1f} deg" + " " * (width - 20) + f"{spec.angles_deg[-1]:5.1f} deg"
    )
    return _assert_ascii("\n".join(lines))


def plot_sensorgrams(
    times_s: np.ndarray,
    observed_traces: Sequence[np.ndarray],
    fit_result: GlobalFitResult | None = None,
    labels: Sequence[str] | None = None,
    width: int = 64,
    height: int = 12,
) -> str:
    """Render overlaid multi-concentration SPR/BLI sensorgrams + optional fit residuals."""
    symbols = ("*", "+", "o", "x", ":", ".", "^", "v")
    y_all = np.concatenate(list(observed_traces))
    y_min = float(min(np.min(y_all), 0.0))
    y_max = float(max(np.max(y_all), 1.0))
    span = max(y_max - y_min, EPS_SAFE)

    grid = [[" " for _ in range(width)] for _ in range(height)]
    for idx, tr in enumerate(observed_traces):
        ch = symbols[idx % len(symbols)]
        ys = _resample(tr, width)
        for col in range(width):
            frac = (float(ys[col]) - y_min) / span
            row = height - 1 - int(round(np.clip(frac, 0.0, 1.0) * (height - 1)))
            grid[row][col] = ch

    if fit_result is not None:
        for pred in fit_result.predicted_traces:
            ys = _resample(pred, width)
            for col in range(width):
                frac = (float(ys[col]) - y_min) / span
                row = height - 1 - int(round(np.clip(frac, 0.0, 1.0) * (height - 1)))
                if grid[row][col] == " ":
                    grid[row][col] = "-"

    title = "Global Sensorgram Overlay (RU vs Time)"
    if fit_result is not None:
        title += f"  [model={fit_result.mechanism} | R2={fit_result.diagnostics.r_squared:.4f}]"
    lines = [title]
    for r in range(height):
        yv = y_max - (r / max(height - 1, 1)) * span
        lines.append(f" {yv:6.1f} |" + "".join(grid[r]))
    lines.append("        +" + "-" * width)
    t_lbl = f"        {times_s[0]:5.0f} s" + " " * (width - 18) + f"{times_s[-1]:5.0f} s"
    lines.append(t_lbl)
    if labels:
        leg = ", ".join(f"{symbols[i % len(symbols)]}={lb}" for i, lb in enumerate(labels[:6]))
        lines.append(f"  Traces: {leg}")
    if fit_result is not None:
        res_r = _resample(fit_result.residuals, width)
        r_max = max(float(np.max(np.abs(res_r))), 0.1)
        strip = []
        for v in res_r:
            if abs(v) < 0.25 * r_max:
                strip.append("-")
            elif v >= 0.65 * r_max:
                strip.append("^")
            elif v > 0.0:
                strip.append("+")
            elif v <= -0.65 * r_max:
                strip.append("v")
            else:
                strip.append(".")
        lines.append(
            f"  Resid : |{''.join(strip)}| (+/-{r_max:.2f} RU, DW={fit_result.diagnostics.durbin_watson:.2f})"
        )
    return _assert_ascii("\n".join(lines))


def plot_depletion_heatmap(result: MicrofluidicResult, width: int = 56, height: int = 10) -> str:
    """Render 2D microfluidic Poiseuille analyte depletion field c(x, y) / c_bulk."""
    ramp = " .:-=+*#%@"
    c_max = max(float(np.max(result.final_conc_field_m)), EPS_SAFE)
    norm = np.clip(result.final_conc_field_m / c_max, 0.0, 1.0)
    ny, nx = norm.shape
    lines = [
        "2D Microfluidic Channel Concentration Field  "
        f"[Da={result.numbers.damkohler:.2f} | Pe={result.numbers.peclet_height:.0f} | "
        f"{result.numbers.regime}]"
    ]
    for r in range(height):
        # Top wall at top row, reactive sensor patch at bottom row (y = 0)
        iy = int(round((height - 1 - r) * (ny - 1) / max(height - 1, 1)))
        chars = []
        for c in range(width):
            ix = int(round(c * (nx - 1) / max(width - 1, 1)))
            level = int(round(float(norm[iy, ix]) * (len(ramp) - 1)))
            chars.append(ramp[level])
        tag = "top" if r == 0 else ("y=0" if r == height - 1 else "   ")
        lines.append(f" {tag} |" + "".join(chars) + "|")
    patch_bar = []
    for c in range(width):
        ix = int(round(c * (nx - 1) / max(width - 1, 1)))
        patch_bar.append("=" if result.patch_mask[ix] else "-")
    lines.append("     +" + "".join(patch_bar) + "+  (=== active patch)")
    return _assert_ascii("\n".join(lines))


def plot_itc_thermogram(
    iso: ITCIsotherm,
    thermogram: ITCThermogram | None = None,
    width: int = 60,
    height: int = 10,
) -> str:
    """Render ITC Wiseman binding isotherm and optional raw power DP(t) trace."""
    lines: list[str] = []
    if thermogram is not None:
        dp = _resample(thermogram.raw_dp_uw - np.median(thermogram.raw_dp_uw[:10]), width)
        p_min, p_max = float(np.min(dp)), float(np.max(dp))
        span_p = max(p_max - p_min, 0.1)
        g = [[" " for _ in range(width)] for _ in range(6)]
        for col in range(width):
            r = 5 - int(round((float(dp[col]) - p_min) / span_p * 5))
            g[r][col] = "|"
        lines.append(
            f"ITC Raw Power DP(t) [Tian recovery rel err={thermogram.recovery_rel_err:.3f}]"
        )
        for r in range(6):
            yv = p_max - (r / 5.0) * span_p
            lines.append(f" {yv:5.2f} |" + "".join(g[r]))
        lines.append("       +" + "-" * width)

    q_kcal = iso.heat_per_mol_j / 4184.0
    q_min, q_max = float(np.min(q_kcal)), float(np.max(q_kcal))
    span_q = max(q_max - q_min, 0.5)
    grid = [[" " for _ in range(width)] for _ in range(height)]
    mr_min, mr_max = float(iso.molar_ratio[0]), float(iso.molar_ratio[-1])
    for mr, qv in zip(iso.molar_ratio, q_kcal):
        col = int(round((float(mr) - mr_min) / max(mr_max - mr_min, EPS_SAFE) * (width - 1)))
        col = int(np.clip(col, 0, width - 1))
        row = height - 1 - int(round((float(qv) - q_min) / span_q * (height - 1)))
        row = int(np.clip(row, 0, height - 1))
        grid[row][col] = "o"
    lines.append(f"ITC Integrated Wiseman Isotherm (kcal/mol)  [c={iso.wiseman_c:.1f}]")
    for r in range(height):
        yv = q_max - (r / max(height - 1, 1)) * span_q
        lines.append(f" {yv:5.1f} |" + "".join(grid[r]))
    lines.append("       +" + "-" * width)
    lines.append(f"        ratio {mr_min:.2f}" + " " * (width - 22) + f"ratio {mr_max:.2f}")
    return _assert_ascii("\n".join(lines))


def plot_thermal_shift(
    apo: MeltingCurveResult,
    bound: MeltingCurveResult | None = None,
    width: int = 60,
    height: int = 10,
) -> str:
    """Render nanoDSF melting curves and first-derivative dF/dT peaks."""
    curves = [apo.signal] + ([bound.signal] if bound is not None else [])
    y_min = float(min(np.min(c) for c in curves))
    y_max = float(max(np.max(c) for c in curves))
    span = max(y_max - y_min, EPS_SAFE)
    grid = [[" " for _ in range(width)] for _ in range(height)]

    s1 = _resample(apo.signal, width)
    for col in range(width):
        r = height - 1 - int(round((float(s1[col]) - y_min) / span * (height - 1)))
        grid[r][col] = "."
    if bound is not None:
        s2 = _resample(bound.signal, width)
        for col in range(width):
            r = height - 1 - int(round((float(s2[col]) - y_min) / span * (height - 1)))
            grid[r][col] = "#" if grid[r][col] == " " else "@"

    hdr = f"nanoDSF Thermal Melting Curve  [Tm_apo={apo.tm_derivative_k - 273.15:.1f} C"
    if bound is not None:
        hdr += f" | Tm_bound={bound.tm_derivative_k - 273.15:.1f} C (dTm={bound.tm_derivative_k - apo.tm_derivative_k:+.1f} C)"  # noqa: E501
    hdr += "]"
    lines = [hdr]
    for r in range(height):
        yv = y_max - (r / max(height - 1, 1)) * span
        lines.append(f" {yv:5.2f} |" + "".join(grid[r]))
    lines.append("       +" + "-" * width)
    t0 = apo.temps_k[0] - 273.15
    t1 = apo.temps_k[-1] - 273.15
    lines.append(f"        {t0:4.1f} C" + " " * (width - 14) + f"{t1:4.1f} C")
    return _assert_ascii("\n".join(lines))


def plot_isoaffinity_map(
    candidates: Sequence[ScoredCandidate],
    width: int = 58,
    height: int = 12,
) -> str:
    """Render classic RaPID isoaffinity map: log10(k_on) vs log10(k_off)."""
    grid = [[" " for _ in range(width)] for _ in range(height)]
    x_min, x_max = 4.0, 8.0  # log10(ka)
    y_min, y_max = -6.0, 0.0  # log10(kd)

    # Diagonal iso-Kd guide lines: log10(kd) = log10(ka) + log10(Kd)
    for log_kd in (-11, -9, -7, -5):
        for col in range(width):
            lk_on = x_min + (col / max(width - 1, 1)) * (x_max - x_min)
            lk_off = lk_on + log_kd
            if y_min <= lk_off <= y_max:
                row = height - 1 - int(round((lk_off - y_min) / (y_max - y_min) * (height - 1)))
                if grid[row][col] == " ":
                    grid[row][col] = "."

    legend_lines: list[str] = []
    for idx, sc in enumerate(candidates[:9]):
        tag = str(idx + 1)
        lx = float(np.log10(max(sc.profile.ka_on_m_inv_s_inv, EPS_SAFE)))
        ly = float(np.log10(max(sc.profile.kd_on_s_inv, EPS_SAFE)))
        col = int(round(np.clip((lx - x_min) / (x_max - x_min), 0.0, 1.0) * (width - 1)))
        row = height - 1 - int(round(np.clip((ly - y_min) / (y_max - y_min), 0.0, 1.0) * (height - 1)))
        grid[row][col] = tag
        star = "*" if sc.pareto_optimal else " "
        legend_lines.append(
            f"  {tag}{star} {sc.profile.name:<18} Kd={format_concentration(sc.kd_m):<9} "
            f"tau={format_duration(sc.residence_time_h * 3600.0)}"
        )

    lines = ["Isoaffinity Kinetic Map  (X: log10 k_on [M-1 s-1], Y: log10 k_off [s-1], . = iso-Kd)"]
    for r in range(height):
        yv = y_max - (r / max(height - 1, 1)) * (y_max - y_min)
        lines.append(f" {yv:4.1f} |" + "".join(grid[r]))
    lines.append("      +" + "-" * width)
    lines.append("       1e4" + " " * (width - 12) + "1e8 M-1s-1")
    lines.extend(legend_lines)
    return _assert_ascii("\n".join(lines))


def plot_profile_likelihood(curve: ProfileLikelihoodCurve, width: int = 56, height: int = 9) -> str:
    """Render 1D Raue profile likelihood delta-chi2 curve with 95% threshold line."""
    cap = max(float(np.max(curve.delta_chi2)), CHI2_1DOF_95 * 2.0, 6.0)
    cap = min(cap, 40.0)
    vals = _resample(np.minimum(curve.delta_chi2, cap), width)
    grid = [[" " for _ in range(width)] for _ in range(height)]
    thr_row = height - 1 - int(round(CHI2_1DOF_95 / cap * (height - 1)))
    for col in range(width):
        if 0 <= thr_row < height:
            grid[thr_row][col] = "-"
        row = height - 1 - int(round(float(vals[col]) / cap * (height - 1)))
        grid[row][col] = "#"

    lines = [
        f"Profile Likelihood: {curve.param_name} = {curve.mle_value:.3e}  [{curve.status}]",
        f"  95% CI threshold (--): chi2(1,0.95) = {CHI2_1DOF_95:.2f}",
    ]
    for r in range(height):
        yv = cap * (1.0 - r / max(height - 1, 1))
        lines.append(f" {yv:5.1f} |" + "".join(grid[r]))
    lines.append("       +" + "-" * width)
    lo_s = f"{curve.grid_values[0]:.2e}"
    hi_s = f"{curve.grid_values[-1]:.2e}"
    lines.append(f"        {lo_s}" + " " * max(width - len(lo_s) - len(hi_s), 2) + f"{hi_s}")
    return _assert_ascii("\n".join(lines))


def plot_target_occupancy(res: TargetEngagementResult, width: int = 62, height: int = 10) -> str:
    """Render open-system kinetic TO(t) (#) vs closed equilibrium TO(t) (.) over time."""
    grid = [[" " for _ in range(width)] for _ in range(height)]
    to_o = _resample(res.occupancy_open, width)
    to_c = _resample(res.occupancy_closed_eq, width)
    for col in range(width):
        rc = height - 1 - int(round(float(np.clip(to_c[col], 0.0, 1.0)) * (height - 1)))
        ro = height - 1 - int(round(float(np.clip(to_o[col], 0.0, 1.0)) * (height - 1)))
        grid[rc][col] = "."
        grid[ro][col] = "#"

    lines = [
        f"In-Vivo Target Occupancy TO(t)  [open (#) vs closed-eq (.) | "
        f"gain={res.residence_time_gain_ratio:.2f}x | trough={res.trough_occupancy_last_dose * 100:.1f}%]"
    ]
    for r in range(height):
        pct = 100.0 * (1.0 - r / max(height - 1, 1))
        lines.append(f" {pct:4.0f}% |" + "".join(grid[r]))
    lines.append("       +" + "-" * width)
    lines.append(f"        {res.times_h[0]:4.0f} h" + " " * (width - 14) + f"{res.times_h[-1]:4.0f} h")
    return _assert_ascii("\n".join(lines))


def plot_sobol_bars(sobol: SobolResult, bar_width: int = 30) -> str:
    """Render horizontal 7-bit ASCII bar chart of Sobol S1 and ST indices."""
    lines = [f"Jansen-Saltelli Sobol Global Sensitivity  (N={sobol.n_base_samples} base QMC samples)"]
    for name, s1, st in zip(sobol.param_names, sobol.s1, sobol.st):
        n1 = int(round(np.clip(float(s1), 0.0, 1.0) * bar_width))
        nt = int(round(np.clip(float(st), 0.0, 1.0) * bar_width))
        bar = "#" * n1 + "=" * max(nt - n1, 0) + " " * max(bar_width - nt, 0)
        lines.append(f"  {name:<16} |{bar}| S1={s1:.3f}  ST={st:.3f}")
    lines.append("  Legend: # = first-order S1, = = interaction (ST - S1)")
    return _assert_ascii("\n".join(lines))


def plot_pareto_table(scored: Sequence[ScoredCandidate]) -> str:
    """Render compact ASCII candidate triage and Pareto/TOPSIS ranking table."""
    lines = [
        "Candidate            Series       Kd        tau      LLE   dTm  TO_tr  Par  TOPSIS  Flags",
        "-" * 96,
    ]
    for s in scored:
        par = "YES" if s.pareto_optimal else "no "
        fl = ",".join(s.gate_flags) if s.gate_flags else "PASS"
        lines.append(
            f"{s.profile.name:<20} {s.profile.series:<11} {format_concentration(s.kd_m):<9} "
            f"{format_duration(s.residence_time_h * 3600.0):<8} {s.lle:4.2f} {s.profile.delta_tm_k:5.1f} "
            f"{s.trough_to_last * 100:5.1f}%  {par}  {s.topsis_score:6.3f}  {fl}"
        )
    return _assert_ascii("\n".join(lines))
