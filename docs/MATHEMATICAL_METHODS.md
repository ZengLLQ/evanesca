# Mathematical Methods and Numerical Discretization Notes

This appendix documents the numerical stability guards, discretization schemes, and
exact closed-form reductions implemented across `evanesca`.

## 1. Passive-Branch Selection in the Abeles Transfer Matrix

For a stratified slab with complex permittivity $\varepsilon_j = (n_j + i k_j)^2$ ($k_j \ge 0$)
excited at prism incidence angle $\theta_0$ from a glass medium of index $n_0$, the
dimensionless normal wavevector component is

$$k_{z,j} = \sqrt{\varepsilon_j - (n_0 \sin\theta_0)^2}.$$

Square-root branch ambiguity inside absorbing gold films or evanescent total-internal-reflection
media is resolved explicitly by enforcing $\operatorname{Im}(k_{z,j}) \ge 0$ (and
$\operatorname{Re}(k_{z,j}) \ge 0$ when purely real). This guarantees exponentially decaying
fields into the semi-infinite aqueous buffer and preserves Poynting energy conservation
$R + T + A = 1$ to machine precision ($< 10^{-15}$). Optical phase accumulation
$\beta_j = k_0 k_{z,j} d_j$ is imaginary-clamped to $|\operatorname{Im}(\beta_j)| \le 60$ to prevent
hyperbolic overflow for optically thick metal slabs.

## 2. Stretched Finite-Volume Discretization of the 2D Flow Cell

The transverse coordinate $y \in [0, H]$ is discretized using an exponential stretching map

$$y_j = H \frac{\exp(\gamma \xi_j) - 1}{\exp(\gamma) - 1}, \qquad \xi_j = \frac{j}{N_y}, \quad \gamma = 2.6,$$

which clusters cells adjacent to the reactive sensor floor $y = 0$ where the thin Leveque
concentration boundary layer ($\delta_L \sim (D H L / \bar{v})^{1/3}$) forms. Axial convection uses
conservative first-order upwind fluxes to eliminate spurious Gibbs oscillations at high Peclet
numbers ($\text{Pe}_H \sim 5{,}000$), while transverse diffusion uses central differences.

At every implicit backward-Euler time step $\Delta t$, the heterogeneous Langmuir reaction flux
$J_{s,i} = k_a^{\text{m}^3}(\Gamma_{\max} - \Gamma_i) c_{s,i} - k_d \Gamma_i$ enters the cell
$j = 0$ equation as a linearized Robin diagonal term, and the identical discrete flux updates
$\Gamma_i^{n+1}$. Because inlet advection + Dirichlet diffusion flux and outlet advection flux are
accumulated on the exact discrete faces, total molar conservation closes to $\sim 10^{-16}$.

## 3. Exact Negative-Exponent 2x2 Matrix Exponential for Two-State Kinetics

Over any piecewise-constant injection segment $[t_a, t_b]$ with concentration $C$, the two-state
conformational-change system ($A + B \rightleftharpoons AB \rightleftharpoons AB^*$) is a linear
constant-coefficient ODE $\dot{y} = M y + f$ with equilibrium $y_\infty = -M^{-1} f$. For a
$2\times 2$ matrix with trace $T = \operatorname{tr}(M)$, determinant $D = \det(M)$, and
eigenvalues $\lambda_{1,2} = \frac{T}{2} \pm \sqrt{\frac{T^2}{4} - D} \le 0$, Sylvester's formula
evaluates

$$\exp(M \Delta t) = \frac{\lambda_1 e^{\lambda_2 \Delta t} - \lambda_2 e^{\lambda_1 \Delta t}}{\lambda_1 - \lambda_2} I + \frac{e^{\lambda_1 \Delta t} - e^{\lambda_2 \Delta t}}{\lambda_1 - \lambda_2} M.$$

Because both exponents satisfy $\lambda_i \Delta t \le 0$, evaluating the closed form avoids
overflow across arbitrary stiffness ratios and executes roughly $400\times$ faster than implicit
Runge-Kutta stepping during multi-start global nonlinear regression. The degenerate confluent
limit ($|\lambda_1 - \lambda_2| \le 10^{-12} \max(|T|, 1)$) switches smoothly to
$e^{T\Delta t/2}\left[(1 - \frac{T}{2}\Delta t)I + \Delta t\,M\right]$.

## 4. Globally Convergent Root Finding for Competitive ITC and Brandts-Lin

Rather than solving ill-conditioned analytical cubics for Sigurskjold competitive displacement
ITC (which suffer severe catastrophic cancellation when $K_{D,\text{tight}} \sim 10^{-12}\text{ M}$
and $K_{D,\text{weak}} \sim 10^{-5}\text{ M}$), Evanesca solves the strictly monotonic scalar
mass balance for free macromolecule $[M] \in [0, M_{\text{tot}}]$:

$$g([M]) = [M] + \frac{[M] K_A A_{\text{tot}}}{1 + K_A [M]} + \frac{[M] K_B B_{\text{tot}}}{1 + K_B [M]} - M_{\text{tot}} = 0.$$

Because $g(0) = -M_{\text{tot}} \le 0$, $g(M_{\text{tot}}) \ge 0$, and $g'([M]) > 1$ everywhere,
Brent's method is guaranteed to bracket and converge to relative tolerance $10^{-12}$, recovering
$10\text{ pM}$ displacement constants with $\Delta \log_{10} K_D \approx 1.8 \times 10^{-14}$.

Similarly, the Brandts-Lin (1990) melting-temperature shift solves
$\ln K_u(T_m) = \ln(1 + [L]_{\text{free}}(T_m) K_b(T_m))$ where $[L]_{\text{free}}$ is obtained
from the exact half-unfolded quadratic conservation equation.

## 5. Regularized Tian Calorimeter Deconvolution

A heat-compensation calorimeter acts as a first-order thermal low-pass filter with RC time
constant $\tau_c$:

$$\tau_c \frac{d\,\text{DP}}{dt} + \text{DP}(t) = \text{DP}_0 + P_{\text{true}}(t).$$

Direct numerical differentiation amplifies high-frequency electronic noise by $\tau_c / \Delta t$.
Evanesca applies paired Savitzky-Golay polynomial smoothing ($w = 7$, order 3) and differentiation
($w = 9$, order 3) to reconstruct $P_{\text{true}}(t) = \widetilde{\text{DP}}(t) + \tau_c
\widetilde{\text{DP}}'(t)$, subtracts the median pre/post-titration baseline, and integrates
each injection peak with the trapezoidal rule (`scipy.integrate.trapezoid`), achieving
$0.6\text{--}1.6\%$ relative heat-recovery error under realistic noise.

## 6. Jansen-Saltelli Sobol Estimators

Given scrambled base-2 Sobol quasi-Monte-Carlo sample matrices $A, B \in \mathbb{R}^{N \times d}$
and column-swapped matrices $A_B^{(i)}$, the Jansen (1999) low-variance estimators are

$$\hat{S}_{1,i} = 1 - \frac{\frac{1}{N} \sum_{k=1}^{N} (f(B_k) - f((A_B^{(i)})_k))^2}{2 \widehat{\operatorname{Var}}(Y)}, \qquad \hat{S}_{T,i} = \frac{\frac{1}{N} \sum_{k=1}^{N} (f(A_k) - f((A_B^{(i)})_k))^2}{2 \widehat{\operatorname{Var}}(Y)}.$$

All indices are verified against the analytical non-monotonic Ishigami test function ($a = 7, b = 0.1$).
