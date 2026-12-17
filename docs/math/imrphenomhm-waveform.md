# IMRPhenomHM published-calibration composition

<!-- BEGIN GENERATED WAVEFORM DEFINITION -->

| Definition field | Catalog value |
| --- | --- |
| Model ID | `IMRPhenomHM` |
| Reference composition | `imrphenomhm-independent-waveform/v3` |
| Scope | Bounded independent mathematical composition for published D calibration and named source PN variants; inherited defaults remain separate. |
| Domain and modes | `frequency`; `(2, 2)`, `(2, 1)`, `(3, 3)`, `(3, 2)`, `(4, 4)`, `(4, 3)` |
| Native backends | `torch`, `jax` |
| Scoped verification claims | 23 |
| Lean specification | [Component declarations and exact theorems](lean-proofs.md#lean-imrphenomhm) |

| Option | Default | Native choices | Reference-only choices |
| --- | --- | --- | --- |
| `calibration` | `inherited` | `inherited`, `published` | None |
| `hm_mapping_transitions` | `phenomd_runtime` | `phenomd_runtime`, `london_2018` | None |
| `hm_reference_phase` | `legacy` | `legacy`, `orbital` | None |
| `hm_phase_convention` | `legacy` | `legacy`, `spa_sxs_v1` | None |
| `hm_21_pn_variant` | `binary_compatible` | `binary_compatible`, `mishra_eq12b` | None |
| `hm_32_pn_variant` | `binary_compatible` | `binary_compatible`, `mishra_eq12d` | None |
| `hm_43_pn_variant` | `binary_compatible` | `binary_compatible`, `mishra_eq12g` | None |
| `phasing_convention` | `coalescence` | `coalescence`, `reference_frequency` | None |

<!-- END GENERATED WAVEFORM DEFINITION -->

## Scope and status

`imrphenomhm-independent-waveform/v3` independently composes the six
positive-frequency modes $(2,2)$, $(2,1)$, $(3,3)$, $(3,2)$, $(4,4)$ and
$(4,3)$ and their complex plus/cross polarizations. Its native option tuple is
`calibration="published"`, `hm_21_pn_variant="mishra_eq12b"`,
`hm_32_pn_variant="mishra_eq12d"`, and `hm_43_pn_variant="mishra_eq12g"`,
with the exact native D carrier. Both mapping-transition settings have
independent expressions. These options are available through the
[frequency-domain API](../guides/waveform-generation.md) in Torch and JAX.

Version 2 adds `hm_reference_phase="orbital"`, a separately versioned project
phase-origin convention. The original v1 components and default `"legacy"`
behavior are retained. The extension changes no fitted coefficient or
amplitude prescription and does not qualify physical NR accuracy.
Version 3 adds the independently versioned opt-in `hm_phase_convention="spa_sxs_v1"`,
composing the existing [SPA derivation](imrphenomhm-spa-conventions.md) and
[signed-pair transport](imrphenomhm-signed-projection.md). Both earlier
conventions and their component versions remain available unchanged.

The executable reference takes physical binary parameters, not native carrier
amplitudes, phases, fitted coefficients or QNM evaluations. It extends the
[conditional intrinsic-mode check](imrphenomhm-intrinsic-modes.md) by composing
those inputs independently from printed fit coefficients and declared numerical
QNM data. Qualification is bounded by the reviewed claims in the generated
catalog table; a reference implementation alone is not a passing gate.

The default remains `calibration="inherited"` with `binary_compatible` PN
ratios. That tuple is outside this published-source reference. This page
makes no binary-equivalence or NR physical-accuracy claim for the published
variant. The [research ledger](../waveforms/research/phenom-higher-modes.md)
preserves previous default-variant evidence and unresolved NR failures.

## Inputs, conventions, and options

`compose(mass1, mass2, chi1, chi2, distance_mpc=100)` requires
$m_1\ge m_2>0$ in solar masses, $|\chi_i|\le1$, and positive distance in Mpc.
Its `evaluate(frequency_hz, ...)` accepts positive Hz, inclination and harmonic
azimuth `phi0` in radians, orbital phase `phic` in radians and time `tc` in
seconds. The reference returns complex plus/cross and intrinsic modes. Native
carriers support tensor inputs; this reference is a scalar evaluator.

`calibration="published"` selects the printed Khan Table V coefficients and
Husa remnant constants throughout D amplitude, phase, remnant, peak slope and
HM QNM mass scaling. It does **not** select the three source PN options or the
mapping option automatically. XAS/custom carriers and a custom D remnant
provider are unsupported for published calibration. No default coefficient
asset is replaced.

The reference `transition` argument maps to native `hm_mapping_transitions`:
`london_2018` uses $f_0^A=0.018r_{\ell m}/r_{22}$ and
$f_0^\varphi=0.014r_{\ell m}/r_{22}$, while `phenomd_runtime` uses the
respective constants $0.014$ and $0.018$. D's own amplitude/phase joins retain
the D prescription in either case.

`f_ref_hz=None` uses the coalescence convention. Positive `f_ref_hz` corresponds
to native `f_ref` and `phasing_convention="reference_frequency"`; the D peak
slope is independently derived. Set `hm_reference_phase="orbital"` in both
the reference and native evaluators to make the phase-origin change a common
orbital rotation. The default `"legacy"` retains the extra HM-relative factor
and reproduces earlier evidence. The mode adapter
uses $\exp(-i\varphi_{\ell m})$, orbital factor $\exp(im\,\mathrm{phic})$
and time factor $\exp(-2\pi if\,\mathrm{tc})$. Projection follows the
[positive-frequency mode-pair convention](imrphenomhm-projection.md), with
$h=h_+-ih_\times$. Other reference-frame overrides are outside this reference.

The native orbital option requires the exact native D carrier. Explicit
`reference_frequency`, `reffreq`, or `ref` aliases require an explicit `f_ref`;
an implicit first-bin anchor would differ between mapped carrier calls.
Explicit coalescence phasing keeps D's coalescence convention. Unknown options
and unsupported carriers raise `ValueError`. These restrictions apply equally
to Torch and JAX. For example:

```python
import diffgw

hp, hc = diffgw.get_fd_waveform(
    backend="torch", approximant="IMRPhenomHM",
    mass1=35., mass2=20., chi1=.2, chi2=-.1, distance=100.,
    f_lower=20., f_final=512., delta_f=1., f_ref=40.,
    hm_reference_phase="orbital",
)
```

Other options in this example retain their defaults; select the printed
calibration and three source PN variants explicitly for the independent
published composition.

`hm_phase_convention="spa_sxs_v1"` selects the source-derived, 22-preserving
positive-frequency carrier convention below. Its default `"legacy"` preserves
all previous outputs. This option is independent of `hm_reference_phase`,
calibration, PN amplitude variants and mapping transitions; it requires the
exact native D carrier and rejects unknown values or custom carriers. Applying
it with inherited fits or binary PN variants is supported algebraically, but
those combinations remain outside the independent published-source reference.
The `v1` suffix freezes the common TD sign and odd-mode branch choice.

Numerical inputs are the repository's rounded D natural-spline knots,
generated signed high-spin Kerr spline coefficients, and independent HM N61
polynomial coefficients. They are shared **data**, evaluated independently;
see [QNM provenance](../provenance_ledger.md#212-clean-room-kerr-quasinormal-mode-solvers-generation-torchwaveqnm)
and [N61 off-grid evidence](imrphenomhm-qnm-n61-offgrid.md). This composition
adds no new QNM fit or accuracy bound.

## Mathematics and components

The source chain is:

1. [Husa et al., 1508.07250v2](https://arxiv.org/pdf/1508.07250v2),
   PDF pp. 10–11 Eqs. (3.6)–(3.8) (HTML Eqs. 22–24), supplies printed remnant
   spin/energy fits. The [remnant/QNM reference](imrphenomd-remnant-qnm.md)
   applies independent interpolation and total-mass scaling.
2. [Khan et al., 1508.07253v2](https://arxiv.org/pdf/1508.07253v2),
   Appendix C Table V on PDF p. 27 and the amplitude/phase equations, supplies
   printed D coefficients. The independent [D amplitude](imrphenomd-amplitude.md),
   [phase](imrphenomd-phase.md) and [waveform](imrphenomd-waveform.md) references
   produce the base carrier, joins, peak slope and phase coefficients.
3. [London et al., 1708.00404v4, Eqs. (2)–(9)](https://arxiv.org/pdf/1708.00404v4)
   maps the base carrier into HM amplitudes and phases. The source amplitude
   ratios use [Mishra et al., 1601.05588v1, Eqs. (11)–(12)](https://arxiv.org/html/1601.05588v1):
   named 1.5PN expressions for 21/32/43 and retained leading expressions for
   33/44. See the [intrinsic-mode composition](imrphenomhm-intrinsic-modes.md)
   for the mode equations and branch adapters.
4. London's Eq. (1), evaluated through independent Wigner expressions and the
   documented positive-frequency adapter, gives
   $h_+=\sum_{\ell m}C^+_{\ell m}h_{\ell m}$ and
   $h_\times=\sum_{\ell m}C^\times_{\ell m}h_{\ell m}$.

With `calibration="published"`, each mode applies the D cutoff separately
to the mapped amplitude and phase frequencies. Above $Mf=0.2$ the
corresponding D contribution is zero. Equality stays in support. For the
$(2,1)$ mode the phase map can cross the cutoff while the amplitude
remains nonzero. In that case only the D phase input is zeroed before
adding the ringdown correction and transferring the phase. This can
produce a jump at the cutoff. Standalone D still exposes its unmasked
diagnostic phase, and inherited HM retains its previous convention.
Odd-mode zeros and the retained leading 33 mass-difference zero are
evaluated explicitly.

### Orbital reference-phase extension

Let $r=M_\mathrm{sec}f_\mathrm{ref}$, $s$ be the D peak phase slope, and
$\phi(u)$ the joined intrinsic D phase. Changing from coalescence to a finite
reference adds the constant $C(r)=\pi/4-\phi(r)+sr$ to D's positive phase.
London's continuous phase map sends this constant to $mC/2$ on each branch;
the continuity offsets cancel at the joins. With the orbital option,

$$
P_{\ell m}(r)/P_{\ell m}(\mathrm{None})=e^{-imC(r)/2}.
$$

Adding $C(r)/2$ to `phic` therefore restores every mode and both projected
polarizations at fixed inclination, polarization and time. Between two finite
references use $[C(r_2)-C(r_1)]/2$. This is a project API convention derived
from the orbital rotation law and London composition, not a newly recovered
historical implementation setting. The identity requires nonzero mode support
and mapped carrier phase evaluations below the D hard cutoff.

The legacy option additionally multiplies by $e^{i(m/2-1)sr}$. The orbital
option omits that factor, leaving $(2,2)$ and all no-reference evaluations
unchanged. The derivation and the distinction between a Fourier phase and
physical polarization rotation are recorded in the
[diagnostic receipt](../validation/imrphenomhm_published_options_20260927.md).

### SPA/SXS carrier-convention extension

The separately versioned `imrphenomhm-spa-sxs-carrier/v1` composes the unchanged
intrinsic waveform and projection with

$$P^{\mathrm{spa}}_{\ell m}(f)=q_m P^{\mathrm{legacy}}_{\ell m}(f),
\qquad q_m=\exp\left[i\left(\frac m2-1\right)\frac{3\pi}{4}\right].$$

The common TD sign is $-1$ in the declared SXS spherical basis. The
[SPA derivation](imrphenomhm-spa-conventions.md) obtains this factor from the
leading coefficients of Blanchet et al., arXiv:0802.1249v3 Eqs. (9.3)–(9.4),
the $+\pi/4$ stationary-phase contribution, and an orbital normalization that
preserves the D-anchored 22 carrier. Boyle et al., arXiv:1904.04831v2
Appendix C Eqs. (C21)–(C24), supplies the stated SXS basis convention. The
principal phase branch fixes one common odd-$m$ sign; changing it by $\pi$
in orbital phase flips every odd-$m$ mode. No factor is inferred or fitted
from NR or LAL residuals.

| $m$ | Multiplier $q_m$ |
| --- | --- |
| 1 | $e^{-3\pi i/8}$ |
| 2 | $1$ |
| 3 | $e^{3\pi i/8}$ |
| 4 | $e^{3\pi i/4}$ |

The factor is applied once to each intrinsic positive-frequency carrier before
forming either per-mode or summed polarizations. It commutes with orbital and
time shifts, preserves magnitudes and frequency-phase slopes, and leaves both
22 and 32 exactly unchanged. The two phase options remain independent: the
orbital reference-frequency covariance is preserved because $q_m$ does not
depend on reference frequency.

For the exact two-sided pair the signed-projection reference instead transports
$(P,Q)\mapsto(q_mP,\overline{q_m}Q)$. Native HM retains its existing one-sided
$D_A P$ approximation and does not add an opposite-support contribution.
This is not a real polarization-basis rotation, and it is not guaranteed to
leave projected detector observables unchanged. Applying the leading-inspiral
factor unchanged through intermediate and merger/ringdown branches is an
explicit project model-convention assumption; the SPA derivation does **not**
establish the correct late-time phases or improve amplitudes. Physical
qualification requires separate evidence for this named variant.

## Implementation mapping

| Component ID | Independent reference | Native mapping and maintained test |
| --- | --- | --- |
| `hm.waveform.independent_published.v1` | `diffgw_reference.imrphenomhm_waveform.compose(...).evaluate(...)` | Torch/JAX `IMRPhenomHM` with published calibration and source PN options; `test_published_complete_modes_and_projection` and `test_published_symmetry_zeros` |
| `hm.waveform.independent_published_derivatives.v1` | Converged scalar finite differences of that composition | Native autodiff; `test_published_smooth_derivatives` |
| `hm.waveform.orbital_reference.polarizations.v1` | Scalar composition with `hm_reference_phase="orbital"` | Torch/JAX native D modes and complex projections |
| `hm.waveform.orbital_reference.derivatives.v1` | Independent scalar derivatives of the orbital composition | Torch/JAX autodiff at smooth sample points |
| `hm.waveform.orbital_reference.covariance.v1` | Independently derived $C(r)$ and orbital rotation | Compensated modes and polarizations, unchanged legacy/(2,2), batching and JIT |
| `hm.waveform.spa_sxs.polarizations.v1` | Existing scalar composition times the independent signed-pair phase factor | Torch/JAX intrinsic and projected modes and totals; `test_spa_complete_modes_and_projection` |
| `hm.waveform.spa_sxs.derivatives.v1` | Converged scalar derivatives of the SPA/SXS composition | Native autodiff; `test_spa_smooth_derivatives` and `test_spa_reference_derivatives` |

Native D uses `diffgw_core.phenomd_published_fits`; the scalar reference retains
its separate printed transcription. The native waveform code uses neither
the symbolic evaluator nor the reference package. The reference imports no Torch/JAX evaluator, production
fit helper or native phase/amplitude callback. It shares versioned numerical
QNM data, not their evaluation algorithms.

## Evidence and limitations

### Lean derivatives near the mode transitions

The physical carrier tests compare Torch and JAX with [Lean samples](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomhm_carrier.py)
for the published calibration and the Mishra PN variants. They check
[values](https://github.com/xangma/diffgw/blob/main/tests/test_lean_phenomhm_carrier.py),
[smooth derivatives](https://github.com/xangma/diffgw/blob/main/tests/test_lean_phenomhm_derivatives.py)
and [mode transitions](https://github.com/xangma/diffgw/blob/main/tests/test_lean_phenomhm_joins.py)
in separate files. Eight unequal-mass
binaries cover both transition settings, each with all four combinations
of reference phase and Fourier convention. Each combination uses a
different source. The mass ratios range from $31/29$ to $8$. Six cases
use a finite reference frequency and two omit it.

For each of the six modes, Lean locates the amplitude transition, phase
transition and shared ringdown anchor. It samples $f_j(1\pm10^{-5})$
around each anchor $f_j$. The test compares the projected plus and cross
polarizations of the selected mode and the full six-mode sum. This checks
a weak mode even when another mode dominates the total strain.

A separate pair of frequencies brackets the $(2,1)$ phase cutoff for
$(m_1,m_2,\chi_1,\chi_2)=(48,12,0.73,0.42)$ while the mapped amplitude
is still active. In total each backend checks 290 source and frequency
pairs and 580 directional derivatives. One direction changes both
component masses and aligned spins. The other also varies the observation
frequency, distance, angles, time and any finite reference frequency. The offsets select the initial
frequencies. The derivative does not follow the motion of the anchor.
The relative tolerances on each complex polarization are $5\times10^{-8}$
for values and $2\times10^{-7}$ for derivatives. These comparisons probe
both sides of a transition. The [continuity proofs](lean-proofs.md)
explain why the amplitude map can have a corner at the transition itself.

### Equal masses and mode support

The [boundary tests](https://github.com/xangma/diffgw/blob/main/tests/test_phenomhm_boundaries_math_reference.py)
compare Torch and JAX with [Lean values](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomhm_boundaries.py)
for the six projected modes and their sum. They use both transition
settings, the orbital reference phase at 52 Hz and the legacy Fourier
convention. Each backend checks 156 samples, including directional
derivatives at 96 of them.

| Samples | Boundary | What the test checks |
| ---: | --- | --- |
| 56 | Equal masses | Exchanging spins multiplies mode $m$ by $(-1)^m$. Odd modes vanish for equal spins. The retained $(3,3)$ amplitude also vanishes for unequal spins. |
| 48 | $(m_1-m_2)/(m_1+m_2)=10^{-3},10^{-6}$ | Strain and directional derivatives as the ordered masses approach equality for three spin pairs. |
| 48 | Each mode's mapped amplitude cutoff | Strain and directional derivatives at factors $1\pm10^{-6}$ around the edge. Only the crossing mode switches off. |
| 4 | $(2,2)$ cutoff at $M_s f=0.2$ | The dominant mode remains active at equality. |

For odd $m$, the mass difference sets the sign until the masses are
equal, when the spin difference breaks the tie. With fixed body labels
and $\chi_1<\chi_2$, the nonzero $(2,1)$ and $(4,3)$ modes therefore
change sign at equality. The ordered limit test accounts for that sign
and checks that each polarization approaches its equal-mass value as the
fractional mass difference decreases from $10^{-3}$ to $10^{-6}$.

For a mode with ringdown frequency $r_{\ell m}$ in total-mass units, the
upper amplitude map is $g_A(u)=r_{22}+u-r_{\ell m}$. The two support
probes therefore bracket $u=r_{\ell m}+0.2-r_{22}$. The derivative
calculations vary both masses, both spins and the observer parameters.
At mass equality and at the cutoff itself the tests check values only.

### Implementation closure — 2026-09-28

The bounded implementation review is **closed for the 22 recorded
`sampled_pass` claims** in composition v3. This means agreement with the
declared independent mathematics at the recorded samples, not a uniform
parameter-domain guarantee or whole-family physical qualification. No claim
status, threshold, default, equation or calibration is changed by this review.

| Claim group | Recorded scope | Evidence |
| --- | --- | --- |
| Six original claims | Published D calibration and source PN options; both maps; legacy conventions; complex modes/projections at no reference and 40 Hz, and selected smooth derivatives | [Composition run](../validation/imrphenomhm_published_composition_20260927.md) |
| Five orbital claims | Same source options; values and reference-frequency covariance under both maps; primary-mass/reference-frequency derivatives under London mapping | [Orbital run](../validation/imrphenomhm_orbital_reference_20260928.md) |
| Eleven SPA/SXS claims | Same source options; both maps and reference-phase options at explicitly listed samples; selected derivatives with narrower coverage | [SPA/SXS run](../validation/imrphenomhm_spa_native_20260928.md) |

The exact tuples, CPU FP64 precision and exclusions remain in the catalog and
the evidence below. [CI on revision 0b2d15c](https://github.com/xangma/diffgw/actions/runs/36448702626)
passed all nine jobs, including strict mathematical-reference, binary-oracle
and documentation checks. Binary-oracle CI does not establish historical
binary identity for the distinct published-calibration variant.

There is no demonstrated unresolved native/reference discrepancy within these
recorded samples. There **is** a known finite-reference covariance defect in
the retained `legacy` adapter: reproducing it in the scalar reference verifies
that adapter's implementation, not its physical invariance. The separately
tested `orbital` option addresses it on supported carrier branches. Changing
the compatibility default is a separate API decision. Runtime map constants
also differ from the paper's printed London choice; each option is identified
explicitly rather than claiming both reproduce the same printed model.

Physical validation remains unsuccessful on the recorded failing cases.
The audits below found no sampled amplitude-factor transcription error and
showed that optimizer refinement, tested conditioning changes and mapped NR22
carrier replacement do not resolve the higher-mode discrepancies. This bounds
the diagnosis; it does not prove a unique cause or excuse an untested defect.
The full-IMR SPA extension and shared generated QNM data retain their stated
assumptions. No additional mixing investigation, refit or NR campaign is
required to close these implementation claims. Such work would need a separate
model-development scope; a physical-accuracy claim still requires its own
successful validation. Inherited defaults, other carriers, XHM/XPHM and
untested parameter regions gain no qualification from this closure.

The complete-composition tests cover the published, orbital and stationary-phase
conventions in separate files matching `tests/test_imrphenomhm_waveform*math_reference.py`.
A fourth file checks the bindings across all three conventions. The legacy sample is
$(m_1,m_2,\chi_1,\chi_2)=(35,20,0.2,-0.1)$ and
$(30,30,0.35,-0.2)$, plus symmetric $(30,30,0.2,0.2)$ zeros, at 100 Mpc.
It uses inclination $0.93$, azimuth $0.27$, orbital phase $0.37$ and time
$0.008$ s, both transition settings, and no reference or $f_\mathrm{ref}=40$ Hz.
For all six modes it samples outer amplitude/phase joins, the mode ringdown
frequency, and inverse images of the D amplitude/phase joins at their centers
and factors $1\pm10^{-6}$, plus $Mf=0.005,0.035,0.12$.
The target comparison includes intrinsic modes, projected per-mode
polarizations and summed plus/cross, with relative tolerance $3\times10^{-8}$
and absolute tolerance $2\times10^{-10}$ times the comparison-array scale.

Selected smooth derivatives use the first binary, both transition settings,
finite 40 Hz reference, and $Mf=0.005,0.035,0.12$. They cover frequency,
inclination, azimuth, orbital phase, time and distance. Reference slopes are
fourth-order central differences at at least 50 digits, checked against a
halved step, then compared to FP64 CPU autodiff with relative tolerance
$3\times10^{-6}$ and absolute tolerance $2\times10^{-10}$ times the column
scale. The original legacy gate does not qualify intrinsic mass/spin derivatives, join derivatives,
high-spin branches, arbitrary batches or full-domain errors.

The separate `tests/test_phenomd_published_calibration_math_reference.py`
checks option routing, printed payloads, default preservation, native batch
behavior and supported autodiff/JIT routes. Those API checks do not substitute
for the independent full-composition gate. Test definitions and thresholds
are not evidence of a pass until a run is reviewed and recorded. The
[reviewed len run](../validation/imrphenomhm_published_composition_20260927.md)
records 98 passing composition/QNM checks and 17 passing calibration/API checks.
The catalog retains six legacy implementation claims for the tested mapping
and phase-gauge combinations. The orbital extension adds five separately
scoped claims: values and covariance under each mapping choice, and selected
primary-mass/reference-frequency derivatives under the London mapping. See its
[receipt](../validation/imrphenomhm_orbital_reference_20260928.md) for the exact sample.

Shared QNM data can share a data error; separate QNM checks remain necessary.
Printed precision defines a distinct calibration and cannot inherit historical
binary agreement. The inherited calibration, binary PN defaults, XAS/custom
carriers, untested regions and physical NR accuracy remain outside this claim.
All earlier red NR results remain in the research ledger without reclassification.

A separate [prospective physical comparison](../validation/imrphenomhm_published_nr_receipt_20260927.md)
now evaluates this exact published option with `london_2018` mapping against
SXS:BBH:2374 and 2163. Both NR resolution screens pass. Both frontends pass
the first view but fail the second view's match and norm gates in each case:
matches are 0.971608 and 0.972273 versus the 0.980 floor. These results leave
physical qualification open; they do not invalidate the separate bounded
mathematical implementation checks.

The subsequent [source-option and gauge diagnostic](../validation/imrphenomhm_published_options_20260927.md)
identifies a finite-reference covariance problem in the documented API adapter.
The independent reference reproduces this adapter, so its passing implementation
checks do not establish that changing `f_ref` preserves the physical template
family. Mapping choices also affect the NR scores; neither observation closes
the physical gates.

The orbital extension addresses that adapter problem explicitly. Its
[implementation receipt](../validation/imrphenomhm_orbital_reference_20260928.md)
records the new checks and the remaining physical discrepancy. Earlier
receipts use the retained legacy option unless they explicitly state otherwise.

The SPA/SXS checks reuse the same independent complete-waveform samples,
including both sides of all mapped joins, both transition settings, both
reference-phase options and both observer hemispheres with nonzero azimuth.
Selected smooth derivatives cover frequency, inclination, azimuth, orbital
phase, time and distance; the orbital/London case also checks primary mass and
reference frequency. Batched Torch and batched/JIT JAX calls are compared with
independent scalar results. Separate regressions enforce bitwise default
preservation, unchanged $m=2$, a single phase multiplication, projected mode
returns, frequency masks, odd-mode exchange signs, symmetric zeros, and carrier
rejection. These checks establish only their recorded mathematical and API
scope when executed; they do not promote an NR diagnostic into qualification.
The [native extension receipt](../validation/imrphenomhm_spa_native_20260928.md)
records the run and the separate seen-NR before/after comparison, including
remaining overlap, norm and optimizer failures. The subsequent
[periodic optimizer and residual audit](../validation/imrphenomhm_periodic_optimizer_20260928.md)
recovers the same best scores and explains the seed spread, while retaining
all historical failures. Physical match/norm discrepancies remain. The
[intrinsic/projection diagnostic](../validation/imrphenomhm_intrinsic_projection_20260928.md)
separates substantial higher-mode amplitude and phase errors from polarization
effects on the optimized detector norm. It changes no qualification claim.
The subsequent [amplitude and conditioning audit](../validation/imrphenomhm_amplitude_audit_20260928.md)
finds agreement with the independently evaluated amplitude factors, but the
paper's alternative factor leaves the targeted NR discrepancies unresolved.
Five conditioning variations change integrated amplitude spectra by less than
0.09%; a separate 200M end-taper stress test attenuates merger and is reported
explicitly. Production options and physical qualification remain unchanged.
The [mapped NR22-carrier ablation](../validation/imrphenomhm_carrier_ablation_20260928.md)
then evaluates NR22 directly at the mapped frequencies, holding each factor,
map and phase fixed. It leaves the large 21/44 amplitude errors unresolved
on shared support; the receipt accounts for the excluded 17–24% of NR44 power.
This distinguishes carrier error from the combined higher-mode scaling/map
discrepancy without promoting either physical qualification or a new model.

## Reproduce the checks

Use the optional reference, Torch and JAX dependencies with FP64 enabled:

```sh
JAX_ENABLE_X64=1 python -m pytest -q tests/test_imrphenomhm_waveform*math_reference.py tests/test_phenomd_published_calibration_math_reference.py tests/test_waveform_definitions.py
python scripts/generate_waveform_library_table.py
python scripts/generate_waveform_library_table.py --check
```

Run numerical work on `len`. The strict math-reference gate must include both
backends and must not silently skip either. Record package versions and the
exact checkout with the reviewed outcome; changes to equations, declared data,
conventions or claimed scope require review of the versioned reference and
catalog together.
