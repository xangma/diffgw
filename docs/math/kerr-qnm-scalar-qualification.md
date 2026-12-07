# Scalar qualification of the Kerr 220 QNM input

Specification ID: `kerr-220-qnm-scalar/v1`.

## Scope and status

This bounded check concerns the dimensionless fundamental `(s,l,m,n)=(-2,2,2,0)`
frequency `M_f omega` and its angular separation constant `A(a omega)`. It
does not qualify other modes, overtones, amplitudes, remnant fits, or the
waveform as a whole.

## Inputs, conventions, and options

The dimensionless remnant spin is `a`. The reference uses `M=1`,
`exp(-i omega t)`, spin weight `s=-2`, and the ingoing-horizon,
outgoing-infinity choices `zeta=+i omega`, `xi=2-i sigma_+`,
`eta=2+i sigma_-`. The checked spins are `0`, `0.35`, `0.417`, `0.7`,
and `0.733`; this is a selected moderate-spin domain.

## Mathematics and components

The independent reference in `src/diffgw_reference/kerr_qnm.py` implements
the transformed radial equation and three-term recurrence from
[Cook and Zalutskiy (2014), Eqs. (23)--(43)](https://arxiv.org/abs/1410.7698v2).
Here `r_±=1±sqrt(1-a²)`,
`sigma_±=(2 omega r_±-2a)/(r_+-r_-)`, `p=i omega sqrt(1-a²)`, and
`alpha=1-4i omega`. The residual is `beta_0+alpha_0 R_0`, where
`R_n=-gamma_(n+1)/(beta_(n+1)+alpha_(n+1) R_(n+1))` and the tail is set to
zero at finite depth. mpmath solves this scalar complex residual. This differs
from the generated asset solver's inverted fraction and asymptotic tail.

The angular `A` is an mpmath eigenvalue of the Galerkin operator
`diag(l(l+1)-2)-4(a omega)X-(a omega)²X²`, whose matrix elements are integrated
from the Lean-exported spin-weighted spherical harmonics. Its spherical branch
starts at `A(0)=4`. [Cook and Zalutskiy, Eqs. (48)–(57)](https://arxiv.org/pdf/1410.7698#page=7)

At a simple angular eigenvalue, the Galerkin matrix is holomorphic in
$c=a\omega$. The complex slope $A_c$ therefore equals the derivative along
$\operatorname{Re}c$, even though the eigenvector uses a real normalization
and a positive real anchor. The linearized eigenproblem supplies $A_c$.
Lean differentiates $c$ in the independent $a$ and $\omega$ directions and
propagates $dA=A_c(\omega\,da+a\,d\omega)$ through the five radial
coefficients and every backward recurrence step. The zero tail has zero
derivative. For a simple QNM root of the resulting residual $R(a,\omega)$,
the exported implicit slope is $d\omega/da=-R_a/R_\omega$.
`KerrDerivatives.rootSlope_closes` proves that this value satisfies the
linearized equation $R_a+R_\omega(d\omega/da)=0$ whenever $R_\omega\ne0$.

## Implementation mapping

`diffgw_reference.kerr_qnm.ScalarQNM220` evaluates the radial residual and
angular eigenproblem without importing either frontend. The
`test_kerr_qnm_math_reference.py` tests compare frozen scalar solutions with
Torch `dimensionless_qnm` and JAX `evaluate_kerr_qnm_220`, and compare
their angular eigenvalues and spin derivatives.

## Evidence and limitations

The predeclared CPU FP64 acceptance gates are absolute complex-frequency
error `1e-8`, angular-eigenvalue error `1e-10`, and spin-derivative error
`2e-5` for each frequency component. Scalar truncation gates are `2e-12`
between radial depths 200 and 400 and `2e-11` between angular bases ending
at `ell=8` and `ell=10`. Checks use spins `0`, `0.35`, `0.417`, `0.7`, and
`0.733` for values, including two off-grid points. Torch and JAX spin
gradients at `0.35` and `0.7` are compared with the implicit slope. The
original `h=1e-4` centered-root values remain independent numerical holdouts.
A second `h=1e-6` check perturbs the unmodified residual along the predicted
root tangent and checks both partials, using an imaginary frequency
perturbation for $R_\omega$. It also compares with two freshly solved roots.

At zero spin, both Torch QNM entry points use the same implicit result for
frequency and positive damping $-\operatorname{Im}\omega$. Independent
eigenvalue samples at `±1e-7` check the signed continuation at the original
absolute tolerance of `5e-8`. The ordinary backend test carries the rounded
complex slope and recomputes it when mpmath is available.

The radial zero-tail convergence is tested only in this moderate-spin domain.
It should not be extrapolated to near-extremal spins or higher overtones, where
the minimal-solution tail converges more slowly and root identity needs wider
continuation checks.

## Reproduce the checks

From the repository root, run the CPU FP64 checks with the reference and
backend dependencies installed.

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu PYTHONPATH=src \
  python -m pytest -q tests/test_kerr_qnm_math_reference.py tests/test_phenomd_qnm_regression.py
```
