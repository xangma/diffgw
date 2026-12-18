# Kerr 220 source-spectral angular composition

Specification ID: `kerr-220-source-spectral-angular-composition/v1`.

## Scope and status

This is a selected-input, direct-call composition gate for Torch and JAX
`kerr220_td/fd` with `angular_convention="source_spectral"`. It checks the
physical-energy (2,2,0) carrier with an equation-defined angular factor.
This is the default for both direct functions. The named frequency-domain
dispatcher preserves [binary compatibility](kerr-ringdown-public-clean-gate.md)
by default. Pass `angular_convention="source_spectral"` on its 220 energy
route to select the same spectral pair within the requested frequency band.

## Inputs, conventions, and options

The frozen `(spin, mass/Msun, distance/Mpc, energy fraction, inclination,
phic, tc/s)` cases are `(0.35,53,230,0.017,1.1,0.41,0.002)`,
`(0.7,92,430,0.005,0.55,-0.27,-0.001)` and
`(0.5237,71,320,0.012,2.31,0.63,0.0007)`. The TD grid is
`tc+(-0.001,0,0.002,0.008)` seconds; the signed FD grid is
`(-130,0,35,110,270)` Hz. CPU FP64 is required. The angular solution has
spin weight `-2`, `exp(+2i phic)`, unit-sphere norm, and a phase rotation
making its value at `(theta,phi)=(pi/2,0)` positive real. The other factor
uses `pi-inclination`. The TD step has `H(0)=1`, and the FD kernel is
`exp(-2 pi i f t)`.

## Mathematics and components

The independent frequency is the continued-fraction 220 root specified in
[scalar QNM qualification](kerr-qnm-scalar-qualification.md). With
`c=spin*(M omega)` for complex `M omega`, the angular function solves
[Cook and Zalutskiy, arXiv:1410.7698v2](https://arxiv.org/html/1410.7698v2)
Eq. (4) by the convergent spherical expansion of Eqs. (49)–(57). Its
complex phase is arbitrary; the equatorial-positive rule above fixes it
without using a public binary. The same paper's Eq. (15b) gives a
convergent Frobenius expansion, but it does not prescribe the absolute
`0.01` first-small-term stop in the inferred compatibility path. The
[conditional carrier](kerr-ringdown.md) specifies the single-mode energy
amplitude, causal polarization pair, and analytic two-pole FD transform.
[Lim et al., Eq. (3.3)](https://arxiv.org/pdf/1901.05902) give the complex
conjugate of the reflected harmonic in the second term. The common excitation
of the pair and the equator-positive gauge are project choices.

## Implementation mapping

The source-spectral option evaluates the existing native spherical
eigensolver in `torchwave.approximants.kerr_angular` or
`jaxwave.approximants.kerr_ringdown`, then applies the equatorial phase
rotation before calling the existing carrier. The independent reference
uses `diffgw_reference.kerr_qnm`, `diffgw_reference.kerr_angular`, and
`diffgw_reference.kerr_lean`. The scalar QNM and angular values are solved
independently of the frontends. A single native eigenvector supplies the
equator, the inclination and the reflected inclination. Both spectral
implementations use the generated signed QNM interval `|a| ≤ 0.99999`.
For compatibility the JAX public interpolator still clamps at `0.9999`.

## Evidence and limitations

For each case and backend, the predeclared gates are `3e-10` maximum
absolute error for either complex angular factor and `3e-9` relative L2
error across both polarizations on each TD and FD grid. The scalar reference
uses 40-digit mpmath, radial depth 400, Galerkin `ell_max=10`, and
Gauss–Legendre order 32. Its angular convergence check compares
`ell_max=10` with `12` and must be below `1e-11`. Native `ell_max=18` is
fixed. The off-grid case at spin 0.5237 has a larger reflected mode than
positive mode. The table reports the larger error over both backends.

| Spin | Maximum angular error | TD relative L2 | FD relative L2 |
| ---: | ---: | ---: | ---: |
| 0.35 | `7.85e-17` | `5.12e-15` | `6.50e-15` |
| 0.7 | `3.02e-14` | `7.91e-14` | `5.21e-14` |
| 0.5237 | `4.09e-16` | `3.18e-15` | `3.93e-15` |

JAX uses native differentiable inverse iteration. The signed-spin checks
compare compiled JAX and Torch values and spin derivatives at
`−0.99999, −0.7, 0, 0.35, 0.7, 0.99999` in both domains, with centered
differences at the four interior points. The endpoints check implementation
agreement only. These samples do not establish a uniform error bound or
agreement with a binary using a different angular convention.

## Reproduce the checks

With the Torch, JAX, reference and development extras installed, run

```sh
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTHONPATH=src:tests python -m pytest -q -ra \
  --reference-device=cpu tests/test_kerr_source_angular_math_reference.py \
  tests/parity/test_kerr_ringdown_parity.py
```

This focused selection omits `--require-math-reference`, whose full-suite
contract requires all reference files.
The diagnostic script prints per-case errors and source hashes with
`python scripts/audit_kerr220_public_angular_gate.py
--angular-convention source_spectral` under the same environment.
