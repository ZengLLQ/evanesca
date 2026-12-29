# Evanesca

![CI](https://github.com/ZengLLQ/evanesca/actions/workflows/ci.yml/badge.svg)
![Version](https://img.shields.io/badge/version-0.1.0-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Domain](https://img.shields.io/badge/domain-biophysical%20drug%20discovery-teal)

Label-free biophysical drug discovery simulator combining Kretschmann surface plasmon optics,
2D microfluidic mass-transport PDEs, multi-mechanism binding kinetics, isothermal titration
calorimetry, thermal-shift thermodynamics, Eyring transition-state kinetics, MicroScale
Thermophoresis, Fisher-information optimal experimental design, and residence-time driven
in-vivo target engagement modeling.

> **Research & Benchmarking Scope**: Evanesca is a computational biophysics, simulation, and
> experimental-design suite intended for research, method verification, and teaching. It is not
> certified for clinical diagnosis, GMP batch release, or regulatory filing without independent
> experimental validation.

---

## Executive Overview

Modern lead discovery relies on orthogonal label-free biophysical assays to move beyond static
$K_D$ values toward **binding mechanism**, **thermodynamic driving forces**, **residence time**
($\tau = 1 / k_{\text{off}}$), **assay identifiability**, and **durable in-vivo target occupancy**.
Evanesca unifies this entire biophysical characterization cascade inside one zero-bloat,
self-contained software suite requiring only standard numerical arrays and scientific solvers:

- **Stratified Wave Optics**: Exact $2 \times 2$ Abeles characteristic transfer matrix for
  Kretschmann SPR prism-gold-dextran-protein stacks (angle & wavelength interrogation) plus
  Bio-Layer Interferometry (BLI) thin-film Fabry-Perot spectral shifts.
- **Microfluidic Mass-Transport Physics**: Conservative 2D finite-volume Poiseuille laminar
  convection-diffusion-reaction PDE on a wall-refined transverse grid with machine-precision
  molar conservation and Leveque boundary-layer scaling diagnostics.
- **Seven Binding Kinetic Mechanisms**: Multi-cycle (MCK) and single-cycle (SCK) kinetics across
  1:1 Langmuir, 2-compartment mass-transport limitation (MTL), induced-fit two-state,
  heterogeneous parallel sites, avidity-driven bivalent analyte, PROTAC/molecular-glue ternary
  cooperativity with hook effect, and Motulsky-Mahan competitive inhibition + CFCA.
- **Signal Processing & Global Identifiability**: Realistic artifact synthesis (bulk DMSO jumps,
  NSB, pink drift, Taylor-Aris lag, air-bubble spikes), double referencing, Hampel despiking,
  Savitzky-Golay filtering, Latin Hypercube multi-start global Trust-Region Reflective fitting,
  AICc/BIC/F-test model selection, and Raue (2009) profile-likelihood confidence bounds.
- **Calorimetry & Thermal Stability**: Exact MicroCal overflow-diluted ITC (1-site, 2-site,
  sequential Adair, Sigurskjold competitive displacement down to picomolar $K_D$), RC thermal
  lag + regularized Tian deconvolution, buffer protonation linkage, $\Delta C_p$/SASA series,
  Krug compensation diagnostic, Gibbs-Helmholtz cold denaturation, nanoDSF two-/three-state
  melting, Brandts-Lin $T_m$-shift $K_D$ inversion, chemical LEM, and Chevron folding kinetics.
- **Transition-State Energetics & In-Vivo PK/PD**: Eyring-Polanyi activation barriers with
  Smoluchowski diffusion check, quadratic Morrison MST tight-binding fitting, 1-/2-compartment
  oral/IV PK coupled to open-system target turnover and indirect-response biomarkers,
  hysteresis loop integration, and Kinetic Selectivity Index (KSI).
- **Optimal Design, Sensitivity & Lead Triage**: Coordinate-exchange D-optimal SPR and
  inflection-clustered ITC schedules, Monte Carlo covariance propagation, Jansen-Saltelli Sobol
  global sensitivity, cross-assay thermodynamic cycle closure, and Pareto/TOPSIS candidate ranking.

---

## System Architecture

```mermaid
flowchart TD
    OPT["wave_optics.py<br/>Abeles TMM SPR + BLI"] --> MF["microfluidics.py<br/>2D Poiseuille PDE + Leveque"]
    MF --> BM["binding_models.py<br/>7 Mechanisms + Exact 2x2 Expm + Radau"]
    BM --> DSP["sensorgram_dsp.py<br/>Double Ref + Hampel + SavGol"]
    DSP --> GF["global_fitting.py<br/>LHS-TRF + FIM + AICc + Profile Lik"]
    ITC["itc_calorimetry.py<br/>Wiseman + Tian + Displacement + dCp"] --> UQ["sensitivity_uq.py<br/>Cycle Closure + MC + Sobol"]
    DSF["thermal_shift.py<br/>Gibbs-Helmholtz + Brandts-Lin + Chevron"] --> UQ
    EYR["eyring_mst.py<br/>Eyring Barriers + Morrison MST"] --> UQ
    GF --> UQ
    GF --> OD["optimal_design.py<br/>D/A/E-Optimal SPR & ITC"]
    GF --> PK["target_engagement.py<br/>Multi-Dose PK + Open-System TO(t)"]
    PK --> TR["candidate_triage.py<br/>LE/LLE/EE + Pareto + TOPSIS"]
    UQ --> TR
    ITC --> TR
    DSF --> TR
    TR --> VIZ["ascii_viz.py & io_formats.py<br/>7-Bit ASCII Plots + CSV/JSON"]
    OD --> WF["workflows.py -> cli.py<br/>9 Subcommands + 12 Benchmarks"]
    VIZ --> WF
```

### Biophysical Assay-to-Decision Execution Flow

```mermaid
sequenceDiagram
    participant User as CLI / SDK Caller
    participant Optics as Optics & Microfluidics
    participant Kinetics as Kinetics, DSP & Global Fit
    participant Thermo as ITC / DSF / Eyring / MST
    participant PKPD as Optimal Design, UQ & PK/PD
    User->>Optics: Build Kretschmann stack & solve 2D Poiseuille PDE
    Optics-->>Kinetics: l_p, S_theta, Da, Leveque k_m
    Kinetics->>Kinetics: Double-reference, Hampel despike, LHS-TRF fit
    Kinetics-->>PKPD: k_on, k_off, tau, FIM cov, Profile Likelihood
    Thermo->>Thermo: Tian deconv, 10 pM displacement, Brandts-Lin Tm-shift
    Thermo-->>PKPD: dG, dH, -TdS, dCp, n_H, Ea
    PKPD->>PKPD: Verify cycle closure, run PK/PD TO(t), rank Pareto front
    PKPD-->>User: 7-bit ASCII diagnostics + deterministic JSON/CSV
```

---

## Mathematical Formulations

### 1. Kretschmann SPR Abeles Transfer Matrix & de Feijter Mass Calibration

For a stratified stack of layers $j = 1, \dots, N$ with thickness $d_j$ and complex permittivity
$\varepsilon_j = (n_j + i k_j)^2$, the normal wavevector is
$k_{z,j} = \sqrt{\varepsilon_j - (n_0 \sin\theta)^2}$ with passive branch
$\operatorname{Im}(k_{z,j}) \ge 0$. Optical admittance is $q_j = k_{z,j}/\varepsilon_j$ (TM/$p$)
or $q_j = k_{z,j}$ (TE/$s$). Multiplying characteristic slab matrices

$$M = \prod_{j=1}^{N} \begin{pmatrix} \cos\beta_j & -\frac{i}{q_j}\sin\beta_j \\ -i q_j \sin\beta_j & \cos\beta_j \end{pmatrix}, \qquad \beta_j = \frac{2\pi}{\lambda} k_{z,j} d_j,$$

yields the Fresnel reflection amplitude $r = \frac{q_0(M_{00}+M_{01}q_s) - (M_{10}+M_{11}q_s)}{q_0(M_{00}+M_{01}q_s) + (M_{10}+M_{11}q_s)}$,
with reflectance $R = |r|^2$, transmittance $T = \frac{\operatorname{Re}(q_s)}{\operatorname{Re}(q_0)}|t|^2$,
and passive absorptance $A = 1 - R - T$. Protein surface coverage converts via de Feijter's law:

$$\Gamma = d \frac{n_{\text{adlayer}} - n_{\text{buffer}}}{dn/dc}, \qquad 1\text{ RU} \approx 1\text{ pg/mm}^2.$$

### 2. 2D Poiseuille Microfluidic Reaction-Diffusion PDE & Leveque Limit

Inside a rectangular channel of height $H$ and mean velocity $\bar{v}$:

$$\frac{\partial c}{\partial t} + \frac{3}{2}\bar{v}\left[1 - \left(\frac{2y}{H} - 1\right)^2\right]\frac{\partial c}{\partial x} = D \left(\frac{\partial^2 c}{\partial x^2} + \frac{\partial^2 c}{\partial y^2}\right),$$

coupled on the active patch $y = 0, x \in [x_0, x_1]$ to

$$D \left.\frac{\partial c}{\partial y}\right|_{y=0} = \frac{\partial \Gamma}{\partial t} = k_a c(x, 0, t)(\Gamma_{\max} - \Gamma(x, t)) - k_d \Gamma(x, t).$$

The analytical Leveque mass-transport coefficient and Damkohler number are

$$k_m = 0.807 \left(\frac{D^2 \dot{\gamma}}{L}\right)^{1/3}, \quad \dot{\gamma} = \frac{6\bar{v}}{H}, \qquad \text{Da} = \frac{k_a \Gamma_{\max}}{k_m}.$$

### 3. Multi-Mechanism Binding Kinetics & Detailed-Balance Ternary Cycles

- **1:1 Langmuir (closed form)**: $k_{\text{obs}} = k_a [A] + k_d$, $R_{\text{eq}} = R_{\max} k_a [A] / k_{\text{obs}}$, $R(t) = R_{\text{eq}} + (R_0 - R_{\text{eq}}) e^{-k_{\text{obs}}(t - t_a)}$.
- **Two-state conformational change**: $A + B \underset{k_{d1}}{\overset{k_{a1}}{\rightleftharpoons}} AB \underset{k_{d2}}{\overset{k_{a2}}{\rightleftharpoons}} AB^*$, solved exactly per segment via the negative-exponent $2\times 2$ matrix exponential, with effective affinity and mean first-passage residence time:

$$K_D^{\text{app}} = \frac{k_{d1}}{k_{a1}} \cdot \frac{k_{d2}}{k_{a2} + k_{d2}}, \qquad \tau_{\text{eff}} = \frac{1}{k_{d2}} + \frac{1 + k_{a2}/k_{d2}}{k_{d1}}.$$

- **Bivalent analyte (avidity)**: stoichiometric factor 2 on first capture and release: $\dot{[AB]} = 2 k_{a1}[A][B_{\text{free}}] - k_{d1}[AB] - k_{a2}[AB][B_{\text{free}}] + 2 k_{d2}[AB_2]$, where $[B_{\text{free}}] = R_{\max} - [AB] - 2[AB_2]$.
- **PROTAC ternary cooperativity**: enforces cycle closure $K_1 K_4 = K_2 K_3$ with $K_3 = K_1/\alpha$ and $K_4 = K_2/\alpha$, capturing bell-shaped hook suppression at high degrader concentrations.
- **Motulsky-Mahan competitive kinetics**: exact two-eigenvalue solution for probe $L$ competing with unlabeled inhibitor $I$ ($k_f, k_s$ eigenvalues of the coupled receptor occupancy matrix).
- **CFCA active concentration**: linearizes initial mass-transport-limited slopes across flow rates via $1/S_i = 1/(k_{t,i} C_{\text{active}}) + 1/(k_a R_{\max} C_{\text{active}})$.

### 4. Global Fitting, Model Selection & Raue Profile Likelihood

Given concatenated sensorgram residuals $r(\theta)$ parameterized in $\theta = \log_{10} p$, the
Fisher Information Matrix and Cramér-Rao covariance are $\text{FIM} = J^T J / \sigma^2$ and
$\Sigma = s^2 (J^T J)^+$. Competing mechanisms are scored by small-sample corrected AICc and
nested $F$-test for mass-transport limitation. Structural and practical identifiability are
diagnosed by profiling

$$\Delta \chi^2(\theta_i) = \min_{\theta_{-i}} \chi^2(\theta_i, \theta_{-i}) - \chi^2(\hat{\theta}) \le \chi^2_{1, 0.95} = 3.8415.$$

### 5. ITC Calorimetry, Tian Deconvolution & Buffer Protonation Linkage

MicroCal displaced-cell concentrations follow
$M_i = M_0 \frac{1 - x_i}{1 + x_i}$ and $L_i = L_{\text{syr}} \frac{V_{\text{cum},i}}{V_0}(1 - x_i)$
where $x_i = V_{\text{cum},i} / (2 V_0)$, with differential heat
$q_i = \frac{1}{\Delta V_i L_{\text{syr}}}\left[Q_i + \frac{\Delta V_i}{V_0}\frac{Q_i + Q_{i-1}}{2} - Q_{i-1}\right] + q_{\text{dil}}$
and Wiseman parameter $c = n [M]_0 K_a$. Raw differential power is inverted via the regularized
Tian equation $P_{\text{true}}(t) = \text{DP}(t) + \tau_c \frac{d\,\text{DP}}{dt}$. Multi-buffer
and multi-temperature studies fit:

$$\Delta H_{\text{obs}} = \Delta H_{\text{int}} + n_H \Delta H_{\text{ion}}, \qquad \Delta H(T) = \Delta H(T_{\text{ref}}) + \Delta C_p (T - T_{\text{ref}}).$$

### 6. Thermal Shift (Gibbs-Helmholtz, Brandts-Lin, LEM & Chevron)

Protein unfolding stability obeys

$$\Delta G_u(T) = \Delta H_m \left(1 - \frac{T}{T_m}\right) - \Delta C_p \left[(T_m - T) + T \ln\left(\frac{T}{T_m}\right)\right],$$

with exact maximum-stability temperature $T_s = T_m \exp(-\Delta H_m / (T_m \Delta C_p))$. Shifted
melting temperatures $T_m([L]_0)$ solve the exact Brandts-Lin condition
$K_u(T_m) = 1 + [L]_{\text{free}}(T_m) K_b(T_m)$ with quadratic free-ligand depletion. Chemical
denaturation follows $\Delta G_u([D]) = \Delta G_u^0 - m[D]$, and Chevron kinetics follow
$\ln k_{\text{obs}}([D]) = \ln\left(k_f^0 e^{-m_f [D]/RT} + k_u^0 e^{+m_u [D]/RT}\right)$ with
Tanford compactness $\beta_T = m_f / (m_f + m_u)$.

### 7. Eyring Barriers, MST Morrison & Open-System Target Engagement PK/PD

Activation thermodynamics satisfy $\ln\frac{k}{T} = \ln\frac{\kappa k_B}{h} + \frac{\Delta S^\ddagger}{R} - \frac{\Delta H^\ddagger}{RT}$
with equilibrium consistency $\Delta H^\ddagger_a - \Delta H^\ddagger_d = \Delta H^\circ_{\text{eq}}$
and diffusion check $k_{\text{diff}} = 8RT/(3\eta)$. Solution-phase MST uses Boltzmann thermal
depletion $F_{\text{norm}} = 1000\exp(-S_T \Delta T)$ coupled to exact quadratic Morrison
fractional occupancy. In-vivo target engagement couples 1-/2-compartment oral/IV dosing to target
synthesis ($k_{\text{syn}}$), turnover ($k_{\text{deg}}$), complex internalization
($k_{\text{int}}$), and indirect-response biomarker suppression ($k_{\text{in}}, k_{\text{out}}$),
measuring dynamic occupancy $\text{TO}(t) = [CT]/(T+[CT])$, effective lifetime
$\tau_{\text{eff}} = 1/(k_{\text{off}} + k_{\text{int}})$, hysteresis area, and
$\text{KSI} = k_{\text{off,off}} / k_{\text{off,on}}$.

See [docs/MATHEMATICAL_METHODS.md](docs/MATHEMATICAL_METHODS.md) for discretization proofs,
branch-selection invariants, and numerical stability guards.

---

## Subsystem Breakdown (`src/evanesca/`)

| Module | Primary Responsibility | Key Classes / Functions |
| --- | --- | --- |
| `constants.py` | CODATA constants, SI unit conversions, validators, custom exceptions | `BiophysicalConditions`, `kd_to_dg`, `water_viscosity_pa_s` |
| `wave_optics.py` | Kretschmann SPR Abeles TMM, Drude-Lorentz Au/Ag, Sellmeier prisms, BLI | `abeles_transfer_matrix`, `simulate_spr_angular_scan`, `simulate_bli_interferogram` |
| `microfluidics.py` | 2D stretched finite-volume Poiseuille reaction-diffusion PDE & Leveque | `FlowCellConfig`, `simulate_microfluidic_flow_cell`, `leveque_mass_transfer_coeff` |
| `binding_models.py` | 7 binding mechanisms, exact 2x2 expm, Radau Jacobians, PROTAC, CFCA | `simulate_mechanism`, `solve_ternary_equilibrium`, `simulate_motulsky_mahan_competitive` |
| `sensorgram_dsp.py` | Artifact synthesis, double referencing, Hampel, SavGol, steady-state | `synthesize_noisy_sensorgrams`, `double_reference`, `analyze_kobs_linearity` |
| `global_fitting.py` | Multi-start LHS-TRF regression, FIM/VIF, AICc/BIC/F-test, profile lik | `fit_global_kinetics`, `compare_binding_models`, `compute_profile_likelihood` |
| `itc_calorimetry.py` | Wiseman 1/2-site, sequential, displacement, Tian deconv, linkage, dCp | `simulate_itc_competitive`, `simulate_and_deconvolve_thermogram`, `krug_compensation_test` |
| `thermal_shift.py` | Gibbs-Helmholtz, 2/3-state nanoDSF, Brandts-Lin, LEM, Chevron rollover | `analyze_protein_stability_curve`, `fit_brandts_lin_tm_shift`, `fit_chevron_plot` |
| `eyring_mst.py` | Eyring activation barriers (`dCp*`), Smoluchowski limit, MST Morrison | `analyze_transition_state_landscape`, `fit_mst_morrison`, `simulate_mst_tjump_trace` |
| `target_engagement.py` | 1-/2-compartment oral/IV PK, open-system target turnover, PD, KSI | `simulate_target_engagement`, `evaluate_kinetic_selectivity` |
| `optimal_design.py` | Coordinate-exchange D/A/E-optimal SPR & clustered ITC schedules | `optimize_spr_design`, `optimize_itc_schedule` |
| `sensitivity_uq.py` | Jansen-Saltelli Sobol, Ishigami verifier, MC propagation, cycle closure | `compute_sobol_jansen`, `propagate_uncertainty_mc`, `verify_thermodynamic_cycle_closure` |
| `candidate_triage.py` | Multi-assay LE/LLE/EE profiling, Pareto frontier & TOPSIS ranking | `build_benchmark_candidate_panel`, `triage_candidate_panel` |
| `io_formats.py` | Lossless CSV/JSON telemetry export & strict schema validation | `export_sensorgrams_csv`, `load_sensorgrams_csv`, `write_json_report` |
| `ascii_viz.py` | Strict 7-bit ASCII terminal plots (zero Unicode box-drawing) | `plot_spr_angular_dip`, `plot_depletion_heatmap`, `plot_isoaffinity_map` |
| `benchmarks.py` | 12 quantitative physics, Jacobian, recovery, and Sobol benchmarks | `run_all_benchmarks`, `format_benchmark_table` |
| `workflows.py` | High-level end-to-end orchestrators connecting all subsystems | `run_spr_fitting_workflow`, `run_itc_workflow`, `run_campaign_workflow` |
| `cli.py` | Headless `argparse` interface with 9 subcommands & JSON exports | `main` (`evanesca` console script) |

---

## Installation & Quick Start

```bash
git clone https://github.com/ZengLLQ/evanesca.git
cd evanesca
pip install -e ".[dev]"
```

### CLI Reference (9 Subcommands)

All subcommands emit strict 7-bit ASCII (`ord(c) < 128`) and accept `--json-out <path>`:

| Command | Description | Key Flags |
| --- | --- | --- |
| `evanesca optics` | Kretschmann SPR angular scan, sensitivity, BLI shift | `--wavelength`, `--points`, `--protein-ru` |
| `evanesca microfluidics` | 2D Poiseuille laminar flow-cell PDE & MTL heatmap | `--nx`, `--ny`, `--flow-rate`, `--ka`, `--t-end` |
| `evanesca fit` | Double-ref, despike, global fit, AICc & profile lik | `--mechanism`, `--seed`, `--no-profile` |
| `evanesca itc` | Wiseman / competitive ITC, Tian deconv, linkage, dCp | `--mode {single_site,competitive}`, `--seed` |
| `evanesca dsf` | nanoDSF melting, Brandts-Lin, LEM, Chevron kinetics | `--mode {brandts_lin,chevron}`, `--seed` |
| `evanesca pkpd` | Eyring barriers, MST Morrison, multi-dose PK/PD TO(t) | `--seed` |
| `evanesca design` | D-optimal SPR/ITC design & Sobol sensitivity bars | `--assay {spr,itc}`, `--seed` |
| `evanesca campaign` | 8-candidate isoaffinity map, Pareto/TOPSIS & closure | `--seed` |
| `evanesca benchmark` | Runs all 12 quantitative verification benchmarks | `--json-out` |

### SDK Example

```python
from evanesca import (
    ArtifactConfig,
    build_mck_injections,
    compare_binding_models,
    double_reference,
    synthesize_noisy_sensorgrams,
)

times, steps = build_mck_injections([1e-8, 4e-8, 1.6e-7, 6.4e-7], t_assoc_s=120.0, t_dissoc_s=180.0)
raw, blank = synthesize_noisy_sensorgrams(
    "two_state", [5.0e5, 6.0e-3, 2.5e-2, 1.5e-3, 100.0], times, steps, ArtifactConfig(seed=42)
)
report = compare_binding_models(double_reference(raw, blank), ("langmuir_1to1", "two_state"))
print(report.best_mechanism, report.akaike_weights, report.fits[report.best_mechanism].summary.kd_m)
```

---

## Verified Quantitative Benchmarks

Actual output from `python -m evanesca.cli benchmark`:

```text
Benchmark                    Metric         Value        Threshold            Status
--------------------------------------------------------------------------------------
01_tmm_fresnel_parity        max_err        2.220e-16    < 1e-12              PASS
02_spr_resonance_dip         R_min          1.649e-03    < 0.15               PASS
03_microfluidic_mass_bal     rel_err        6.025e-16    < 1e-3 & lev<1e-12   PASS
04_langmuir_ana_vs_ode       rel_err        4.547e-11    < 1e-7               PASS
05_ode_jacobian_parity       max_rel_err    2.702e-10    < 1e-6               PASS
06_global_fit_recovery       kd_rel_err     1.800e-03    < 0.08               PASS
07_aicc_model_selection      w_two_state    1.000e+00    > 0.90               PASS
08_ternary_cycle_hook        cycle_err      4.930e-17    < 1e-12              PASS
09_itc_tian_wiseman          max_rel_err    6.150e-03    < 0.06               PASS
10_itc_displacement_10pM     log10_kd_err   1.776e-14    < 0.10               PASS
11_brandts_lin_eyring        combined_err   3.638e-15    < 0.08               PASS
12_d_opt_and_sobol           sobol_max_err  1.034e-02    < 0.12 & D_eff>1     PASS
--------------------------------------------------------------------------------------
Summary: 12/12 benchmarks PASSED
```

---

## Sample 7-Bit ASCII Terminal Outputs

### 2D Microfluidic Depletion Boundary Layer (`examples/01_spr_optics_and_mtl.py`)

```text
2D Microfluidic Channel Concentration Field  [Da=5.60 | Pe=5000 | mass_transport_limited]
 top |                                                        |
     |                                                        |
     |                                                        |
     |                                                        |
     |                                             ...........|
     |                              ..........................|
     |                  ........:::::::::---------------------|
     |              ..::-----=====++++++++++++++========------|
     |              --++*****##########*********+++=======----|
 y=0 |              **%%@@@@@@@@@@%%%%%%%#####**+++=======----|
     +--------------============================--------------+  (=== active patch)
Re=1.120, Pe_H=5000.0, Da=5.60 (mass_transport_limited), mass_err=1.12e-16
```

### Raue Profile Likelihood (`examples/02_global_kinetics_and_identifiability.py`)

```text
Profile Likelihood: ka1 = 5.000e+05  [identifiable]
  95% CI threshold (--): chi2(1,0.95) = 3.84
  40.0 |########################        ########################
  35.0 |                                                        
  30.0 |                        #      #                        
  25.0 |                                                        
  20.0 |                         #    #                         
  15.0 |                          #  #                          
  10.0 |                                                        
   5.0 |---------------------------##---------------------------
   0.0 |                                                        
       +--------------------------------------------------------
        7.92e+04                                        3.15e+06
```

### Multi-Assay Isoaffinity Map & Pareto/TOPSIS Triage (`examples/04_residence_time_campaign.py`)

```text
Candidate            Series       Kd        tau      LLE   dTm  TO_tr  Par  TOPSIS  Flags
------------------------------------------------------------------------------------------------
EV-612_UltraRes      Macrocycle  19 pM     34.7 h   7.82  14.9  89.6%  YES   0.976  PASS
EV-309_SlowWinner    Indazole    23.2 pM   12.6 h   8.14  12.6  89.6%  YES   0.910  PASS
EV-402_Balanced      Triazole    78.6 pM   2.53 h   8.00   9.8  74.7%  no    0.771  PASS
EV-418_MTLArtifact   Quinazoline 40 pM     27.8 min 7.30   7.5  84.3%  no    0.562  MTL_RISK
EV-315_GreasyEntr    Naphthyl    364 pM    41.7 min 4.54   6.2  39.1%  no    0.373  ENTROPY_ONLY
EV-501_Aggregator    BisAryl     300 pM    111 min  4.12   3.0  46.5%  no    0.178  AGGREGATION,LOW_LLE,ENTROPY_ONLY
EV-204_FastLead      Pyrimidine  7.81 nM   40 s     5.31   4.8   2.7%  no    0.152  PASS
EV-101_Fragment      Fragment    400 nM    12.5 s   5.00   2.1   0.1%  no    0.064  PASS
```

---

## Standalone Examples

```bash
python examples/01_spr_optics_and_mtl.py
python examples/02_global_kinetics_and_identifiability.py
python examples/03_itc_dsf_thermodynamics.py
python examples/04_residence_time_campaign.py
```

---

## Architectural Trade-Offs & Known Limitations

1. **Two-Dimensional Flow Cell**: The microfluidic PDE models an ideal wide parallel-plate duct
   (aspect ratio $W/H \gg 1$), neglecting lateral sidewall boundary layers and Taylor-Aris axial
   valve dispersion inside the PDE itself (dispersion is modeled separately in `sensorgram_dsp.py`).
2. **Stiff MTL/Bivalent ODE Fitting Speed**: While `langmuir_1to1`, `heterogeneous`, and
   `two_state` use exact closed-form expressions (sub-millisecond per multi-trace evaluation),
   `langmuir_mtl` and `bivalent` integrate nonlinear ODEs via Radau during optimization and are
   correspondingly slower in multi-start model selection.
3. **Homogeneous Surface Approximation**: Bulk dextran optical films are treated as uniform slabs
   with fixed refractive index rather than depth-graded swollen hydrogel profiles.
4. **Calorimeter Thermal Filter**: `simulate_and_deconvolve_thermogram` models a single RC time
   constant $\tau_c$; real differential scanning calorimeters occasionally exhibit bi-exponential
   cell-holder thermal lags.
5. **PK/PD Simplification**: Target engagement uses well-mixed plasma compartments without
   tissue-specific TMDD permeability barriers, active efflux transporters, or covalent re-synthesis lag.
6. **ASCII Visualization Downsampling**: Narrow terminal pulse trains (e.g., 4 s ITC injections
   over a 3,000 s trace) can alias visually in 60-column ASCII plots; quantitative integration in
   `itc_calorimetry.py` operates on the full un-resampled array.

---

## Verification Suite

```bash
python -m compileall -q src tests examples
flake8 --max-line-length=110 --extend-ignore=E203,W503 src tests examples
mypy src
pytest -v
```

Automated CI runs across `ubuntu-latest`, `macos-latest`, and `windows-latest` on both
Python `3.11` and `3.12` (6/6 matrix).

## License

MIT License — see [LICENSE](LICENSE).
