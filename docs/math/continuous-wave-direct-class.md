# ContinuousWave H1 direct class

Specification ID: `cw-h1-direct-class/v3`.

<!-- BEGIN GENERATED WAVEFORM DEFINITION -->

| Definition field | Catalog value |
| --- | --- |
| Model ID | `ContinuousWaveH1Direct` |
| Reference composition | `cw-h1-direct-class/v3` |
| Scope | Selected float64 CPU principal-axis 2f strain at H1 and source derivatives with zero and nonzero spin-down in the direct Torch and JAX classes. |
| Domain and modes | `time`; `(2, 2)` |
| Native backends | `torch`, `jax` |
| Scoped verification claims | 6 |
| Lean specification | [Component declarations and exact theorems](lean-proofs.md#lean-continuouswaveh1direct) |

| Option | Default | Native choices | Reference-only choices |
| --- | --- | --- | --- |
| `call_route` | `direct_class` | `direct_class` | None |
| `detector` | `H1` | `H1` | None |
| `spindown` | `f1=f2=0` | `f1=f2=0`, `nonzero` | None |
| `phase_model` | `barycentric` | `barycentric`, `jks` | None |
| `amplitude_input` | `h0` | `h0`, `ellipticity_distance` | None |

<!-- END GENERATED WAVEFORM DEFINITION -->

## Scope and status

The direct Torch and JAX `ContinuousWave` classes produce a detector strain
at H1 for a principal-axis source at twice its rotation frequency. The
[spin-down check](#choosing-the-phase-model) covers both timing conventions,
both amplitude routes and first derivatives of the complete strain with
respect to the source parameters. The comparisons use selected CPU float64
samples. The historical beam geometry is tested separately.

## Inputs, conventions, and options

`t` and `t0` are in GPS seconds. The reference assumes a GPS–UTC offset
of 17 seconds, valid from July 2015 through December 2016. `t0=1126259462` seconds sets both intrinsic frequency
and zero circular-orbit phase. `f0` is GW frequency in Hz, twice the stellar
rotation frequency. `ra`, `dec`, `psi`, and `phi0` are radians; `cos_iota` is
dimensionless. Either `h0` is given directly or the class computes it from
ellipticity, SI distance, and `i_zz` in kg m². The same reference-epoch
amplitude applies throughout a spinning-down signal. The project model uses a circular 1-AU
orbit, obliquity 0.4090928042223289 rad, and sidereal year 365.256363004
days. Earth rotation uses IAU 1982 GMST with UTC substituted for UT1.
The unchanged amplitude, clock, phase, antenna, and strain components retain
their v1 IDs. Version 2 added the independent H1 site survey. Version 3 adds
`cw.direct_h1.spindown.v1` and retains the earlier monochromatic checks.

### Choosing the phase model

Pass `phase_model` to a `ContinuousWave` instance when calling it, or to
`continuous_wave_phase`, `continuous_wave_basis` or `continuous_wave_strain`.
The option is keyword-only in both backends. With `jax.jit`, close over the
choice or mark it static. Use float64 for GPS times to retain subsecond offsets.

For GW frequency derivatives $f_1$ in Hz/s and $f_2$ in Hz/s² at the reference
epoch, write $u=t-t_0$ and $P(u)=f_0u+f_1u^2/2+f_2u^3/6$ in cycles.

| `phase_model` | Phase in radians | When to use it |
| --- | --- | --- |
| `"barycentric"` (default) | $\phi_0+2\pi P(u+\tau)$ | Evaluate the full cubic with the geometric delay. |
| `"jks"` | $\phi_0+2\pi[P(u)+\tau P'(u)]$ | Reproduce JKS Eq. (14) through the second frequency derivative. |

[JKS Appendix A, Eqs. (122)–(131)](https://arxiv.org/pdf/gr-qc/9804014v1#page=19)
explains the delay expansion. [Lean proves](https://github.com/xangma/diffgw/blob/main/formal/Radiation.lean)
that the default phase minus the first-order phase is exactly
$2\pi[(f_1+f_2u)\tau^2/2+f_2\tau^3/6]$. The two agree for a monochromatic
source. Both use the same approximate orbit and clock.

## Mathematics and components

[Jaranowski, Królak and Schutz (1998), PDF Eqs. (23)–(24)](https://arxiv.org/pdf/gr-qc/9804014v1)
give $h_0=4\pi^2GI_{zz}\epsilon f_0^2/(c^4d)$ after mapping their
rotation frequency to the native GW frequency. With $\Delta t=t-t_0$,
Eq. (18)'s geometric Roemer delay is $\tau=\mathbf n\cdot
(\mathbf r_{\rm orbit}+\mathbf r_{\rm H1})/c$. The circular orbit and its
phase origin are project conventions. The monochromatic limit of Eq. (14)
is $\Phi=\phi_0+2\pi f_0(\Delta t+\tau)$.

JKS PDF Eqs. (1)–(6) form $F_+$ and $F_\times$ from the H1 arm tensor at the
Greenwich sidereal angle. Eqs. (19)–(22), at the principal-axis angle, give

$$h(t)=h_0\left[\frac{1+\cos^2\iota}{2}F_+(t)\cos\Phi(t)
+\cos\iota F_\times(t)\sin\Phi(t)\right].$$

The scalar reference computes these equations directly. The native class
contracts the JKS four-amplitude basis, so the test also checks the full
composition and convention signs.

| Component ID | Source and scope |
| --- | --- |
| `cw.direct_h1.amplitude.v1` | JKS PDF Eqs. 23–24; both native amplitude routes |
| `cw.direct_h1.clock.v1` | Aoki 1982 GMST, UTC approximation and fixed leap offset |
| `cw.direct_h1.delay_phase.v1` | JKS PDF Eqs. 14, 18; monochromatic circular-orbit adapter |
| `cw.direct_h1.antenna.v1` | JKS PDF Eqs. 1–6; conditioned on supplied H1 site vectors |
| `cw.direct_h1.strain.v1` | JKS PDF Eqs. 19–22 and native four-amplitude composition |
| `cw.direct_h1.site.v1` | [LIGO T980044-10, §2.1 and Table 4](https://dcc.ligo.org/public/0002/T980044/001/T980044-10.pdf#page=10), Hanford Earth-fixed/geodetic vertex and arm directions at published precision |
| `cw.direct_h1.spindown.v1` | JKS PDF Eqs. 1–6, 14, 18–24 and Appendix A, with both phase laws and fixed GPS sample times |

## Implementation mapping

[`RadiationKernels.h1SpinStrain`](https://github.com/xangma/diffgw/blob/main/formal/RadiationKernels.lean)
combines the geometric delay, antenna factors, phase and amplitude in Lean.
The site and sidereal angle are inputs. Lean evaluates the clock at a fixed
GPS time and differentiates the strain with respect to the active source
coordinates. Right ascension and declination affect both the delay and the
antenna. In the ellipticity route, frequency affects both phase and amplitude.
`diffgw_reference.continuous_wave_direct_class.spindown_h1_sample` evaluates
the packaged Lean expression or a selected partial via `wrt`.

`diffgw_reference.continuous_wave_direct_class.monochromatic_h1_sample`
uses mpmath and the existing paper-literal quadrupole and phase-response
references. It does not import native waveform functions or constants. The
H1 vertex and normalized arm vectors are explicit conditioning inputs from
the detector object in the tight `2e-8` normalized comparison. A separate
`survey_h1_sample` supplies the decimal values printed in LIGO Table 4;
these constants are independent of the native detector definitions. The two
native `ContinuousWave` classes run their own amplitude, timing, antenna,
basis, and strain code paths.

## Evidence and limitations

Both backends are checked against the same 70-digit evaluation. At 30 and
71 Hz the spin-down cases use `f1=-2e-10` Hz/s and `f2=1e-15` Hz/s²,
with offsets from −3600 s through +86400 s including the epoch. Across
both phase and amplitude choices this gives 36 strains and 360 first
derivatives per backend. The nine fixed-amplitude coordinates are `ra`,
`dec`, `f0`, `f1`, `f2`, `cos_iota`, `psi`, `phi0` and `h0`. The triaxial
route replaces `h0` with `ellipticity`, `distance` and `i_zz`.

Each strain or derivative column must agree within `2e-8` of its own
peak magnitude. Each entry must also agree within `1e-7` relative error
with zero absolute floor. At the epoch the JKS derivatives in `f1` and
`f2` vanish exactly. The full delayed cubic gives nonzero derivatives
at the sampled sites. At zero spin-down both laws recover the earlier
monochromatic strain. That check retains its five samples per amplitude
route and selected frequency and phase derivatives.

The separate source-site gate uses
[LIGO T980044-10 Table 4](https://dcc.ligo.org/public/0002/T980044/001/T980044-10.pdf#page=10):
the native H1 vertex is 0.0432 m from the printed Earth-fixed vertex, inside
the 0.05 m per-coordinate rounding interval. Independently converting the
printed geodetic position with §2.1's WGS-84 constants yields a vertex within
0.3 mm numerically; the printed latitude, longitude, and height limit the
physical precision to coarser than that arithmetic match. The two arm-direction
separations are about 0.79 µrad, inside the table's 1.93 µrad estimated angular
error. The native x/y arm components do **not** all round to Table 4's printed
digits, so this does not source their inherited full precision. A separate
whole-strain comparison at the published site uses a `5e-6 h0` gate allowing
for the two estimated arm errors, printed-vector truncation, and vertex phase
error at 71 Hz; the tight
conditioned gate remains `2e-8`.

[IERS Bulletin C49](https://datacenter.iers.org/data/html/bulletinc-049.html)
supports the 17-second GPS–UTC offset. [IERS EOP 14 C04, MJD 57279](https://datacenter.iers.org/data/html/eopc04_14.15.html)
reports UT1–UTC = +0.2553711 s at 2015-09-14 0h UTC. The test confirms the
native clock follows the declared UTC substitution; the measured difference
from the corresponding UT1 sidereal angle is about 1.86e-5 rad. There is no
time-varying Earth-orientation input or physical timing claim. The circular
orbit has no planetary ephemeris, Einstein/Shapiro delay, binary orbit, or
proper motion.

### Historical and surveyed Hanford arms

[JKS Table 1](https://arxiv.org/pdf/gr-qc/9804014v1#page=4) gives a horizontal
arm bisector of $171.8^\circ$ based on [Allen Table I](https://arxiv.org/pdf/gr-qc/9607075#page=2).
At Hanford, grid north and geodetic north differ by about $0.8^\circ$
([LIGO T980044-10, Table 4 note a](https://dcc.ligo.org/public/0002/T980044/001/T980044-10.pdf#page=11)).
[Anderson et al., Appendix B, Table I](https://arxiv.org/pdf/gr-qc/0008066v1#page=19)
correct the LIGO arm directions. The production H1 detector keeps those
orientations at the precision printed by Anderson.

The tests use a separate detector with the historical arms to reproduce the
JKS closed beam formula. For production H1, the tests compare both beams with
the Lean arm response using the normalized survey vectors. At fixed sidereal
angle the absolute tolerance is twice the survey's $1.93$ µrad arm uncertainty.
These checks cover selected sky positions and times. They establish neither
external binary compatibility nor astrophysical accuracy.

## Reproduce the checks

With the reference, Torch, JAX and development dependencies installed, run
the strict CPU checks from the repository root. The suite checks the
monochromatic and spin-down strains, their source derivatives, the isolated
phase laws and both Hanford geometries. The phase derivatives use the checked-in Lean
expressions at zero detector displacement. No local Lean installation is required.

```sh
JAX_PLATFORMS=cpu python -m pytest -q --require-selected-reference \
  --reference-device=cpu tests/test_continuous_wave_*_reference.py
```

Run `python scripts/generate_waveform_library_table.py --check` to verify
the generated catalog tables.
