# Kerr 220 angular conventions

**The direct spectral calls pass the independent angular check.** The earlier
discrepancy came from truncating the angular series and normalizing that
truncated function. Both backends now separate the equation-based calculation
from the convention inferred from the public binary.

| Entry point | Default | How to select the other result |
| --- | --- | --- |
| `kerr220_td`, `kerr220_fd` | `source_spectral` | Pass `angular_convention="public_compat"` to reproduce earlier direct calls. |
| `get_fd_waveform("KerrRingdown", ...)` or `"ringdown"` on the 220 energy route | `public_compat` | Pass `angular_convention="source_spectral"` for the spectral solution inside the requested positive-frequency band. |

See the [spectral comparison](kerr-ringdown-source-angular-gate.md) for the
current three cases. The [conditional carrier](kerr-ringdown.md) and the
[separate KerrRingdown class](kerr-ringdown-direct-class.md) retain their own
specifications. This page records why the compatibility setting differs.

## Scope and status

The check composes the public-clean QNM and angular factors with the causal
TD and Fourier-minus FD polarizations for one physical-energy mode and its
equatorial mirror. It checks three off-axis spins in CPU FP64. It does not
qualify other modes, overtones, excitation, an entire spin domain, or
intrinsic/angle gradients.

## Inputs, conventions, and options

The cases are `(final_spin, final_mass/Msun, distance/Mpc, energy_fraction,
inclination/rad, phic/rad, tc/s)` equal to
`(0.35, 53, 230, 0.017, 1.1, 0.41, 0.002)`,
`(0.7, 92, 430, 0.005, 0.55, -0.27, -0.001)` and
`(0.5237, 71, 320, 0.012, 2.31, 0.63, 0.0007)`. The third case is between
spline knots and favors the reflected mode.
The TD samples are `tc + (-0.001, 0, 0.002, 0.008)` seconds and the FD
samples are `(-130, 0, 35, 110, 270)` Hz. The reference uses the same
unit-sphere angular norm, `exp(+2i phic)` azimuthal dependence, equatorial
mirror, `H(0)=1`, and Fourier kernel `exp(-2 pi i f t)` as the
[conditional carrier](kerr-ringdown.md). A complex phase rotation makes the
reference spheroidal value at `(theta, phi)=(pi/2, 0)` positive real, matching
the public angular evaluator's gauge before any comparison.

## Mathematics and components

The independent 220 frequency comes from the radial continued fraction and
angular eigenvalue equations recorded in the
[scalar QNM qualification](kerr-qnm-scalar-qualification.md). For its complex
oblateness `c=final_spin * M omega`, the angular reference diagonalizes the
spin-weight `-2` operator in a unit-normalized spherical-harmonic basis. It
continues the 220 eigenvalue from `c=0`, then evaluates the positive and
reflected angular factors. This follows Cook and Zalutskiy's
[angular equation, spherical expansion, and reflection symmetry](https://arxiv.org/html/1410.7698v2),
Eqs. (4), (48), and (49)–(57), as detailed in the
[angular projection specification](kerr-angular-projection.md). The
[finite-quality-factor energy amplitude](https://arxiv.org/pdf/gr-qc/0512160v2)
is mapped under the stated convention in the carrier specification, using
the [mode energy flux](https://arxiv.org/pdf/0707.4654v3). The scalar carrier
then computes both polarizations and the exact two-pole Fourier transform.

## Implementation mapping

[`audit_kerr220_public_angular_gate.py`](https://github.com/xangma/diffgw/blob/main/scripts/audit_kerr220_public_angular_gate.py)
uses `diffgw_reference.kerr_qnm`, `diffgw_reference.kerr_angular`, and
`diffgw_reference.kerr_lean` without passing native QNM or angular values
into the scalar calculation. It compares the resulting complete TD and FD
pairs with `kerr220_td` and `kerr220_fd` in both
`torchwave.approximants.kerr_ringdown_public_clean` and
`jaxwave.approximants.kerr_ringdown_public_clean`. Its source SHA-256 output
allows a remote source snapshot to be checked against a Git checkout.

The Torch compatibility path uses the separate
`kerr_angular_table_convention` implementation. Its absolute `0.01`
Frobenius-series stopping rule and adaptive normalization were inferred from
public binary outputs. JAX implements the same convention. The angular paper
does not specify that cutoff.

The historical angular cutoff ablation evaluated the same complex oblateness
with a converged Frobenius series and
the independent scalar Galerkin projection. Cook and Zalutskiy's
[power series, Eq. (15b), and spectral expansion, Eq. (49)](https://arxiv.org/html/1410.7698v2)
define the regular angular solution through convergent expansions; neither
defines a first-term-below-`0.01` stop. All ablation values use the same
unit-sphere norm and an equatorial-real phase gauge.

## Evidence and limitations

The table shows maximum errors over both CPU FP64 backends using
`public_compat` against the independent scalar solution. The QNM error is in dimensionless `M omega`; angular errors are
absolute complex-value errors. TD/FD errors are relative L2 norms over both
polarizations and the sample grids above.

| Spin | QNM error | Angular `ell_max=10` versus `12` | Public angular `S_+` error | Public angular mirror error | TD error | FD error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.35 | `3.9e-16` | `3.5e-18` | `6.1e-5` | `1.6e-5` | `1.68e-4` | `1.98e-4` |
| 0.7 | `4.2e-16` | `3.0e-14` | `5.35e-4` | `1.6e-6` | `9.44e-4` | `9.47e-4` |
| 0.5237 | `6.15e-16` | `4.08e-16` | `3.23e-6` | `1.46e-4` | `3.44e-4` | `3.26e-4` |

The discrepancy persists after gauge alignment. The following historical
two-case ablation isolates the angular-series stop and its effect on the norm.

| Spin | Full series/full norm vs. scalar spectral, max relative | Stopped series/full norm, max relative | Full series/stopped norm, max relative | Stopped series/stopped norm, max relative |
| --- | ---: | ---: | ---: | ---: |
| 0.35 | `2e-15` | `2.51e-4` | `3.79e-4` | `3.70e-4` |
| 0.7 | `4.4e-15` | `5.14e-4` | `6.93e-4` | `9.13e-4` |

The three angles are `1.1`, `pi-1.1`, and `pi/2` radians. At spin `0.35`, the
first included term below `0.01` is index 2 at all three angles; at `0.7`
it is index 3, 2, and 3, respectively. The stopped/full norm ratios minus
one are `+3.7936e-4` and `-6.9287e-4`. The stopped-series/stopped-norm
values reproduce the separate inferred public-compatible evaluator to
`<4e-16` relative, while the full-series/full-norm values agree with the
independent equation solver near rounding precision. Thus the independent
spectral solution needs no angular correction to explain this gap. The stop
and its normalization are numerical compatibility choices, not a published
angular equation or physical normalization.

### Independent binary check

The strict off-axis dispatcher holdout passed with LALSuite 7.26.15 and
PyCBC 2.11.0. On the additional spin-0.5237 case the two-polarization
relative L2 differences from the converged public TD transform were
`1.46e-7` for `public_compat` and `3.30e-4` for `source_spectral` in both
backends. The diagnostic uses 50–500 Hz with 0.25 Hz spacing and the same
Fourier time shift. Compare those numbers with the
[equation-based results](kerr-ringdown-source-angular-gate.md#evidence-and-limitations)
when choosing a convention. The spectral route makes no binary-parity claim.

## Reproduce the checks

In a checkout with the required scalar and frontend dependencies:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu \
  python scripts/audit_kerr220_public_angular_gate.py --angular-convention public_compat
```

The script freezes the exact cases in source and reports source hashes and
per-backend errors as JSON. With the pinned binary dependencies installed,
run `python -m pytest -q tests/test_kerr_ringdown_public_clean.py` to include
the strict dispatcher holdout.
The separate cutoff ablation above is a historical diagnostic performed
with Torch, SymPy, and mpmath; its one-off replay script is not maintained.
The maintained source-angular check is
`tests/test_kerr_source_angular_math_reference.py`, which does not replay
the inferred cutoff ablation.
