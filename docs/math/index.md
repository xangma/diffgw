# Mathematical component specifications

Every component in the versioned waveform catalog has a named Lean definition.
Look up a component ID in the model's definition table to find its equation
and any exact theorem that names it. The model pages give the conventions,
native backend support, numerical checks and physical validation evidence.
This index also lists research components outside the versioned catalog.
[Lean definitions and exact theorems](lean-proofs.md) · [Waveform library](../waveforms/index.md)

The specification template describes the six sections used for each model,
component or extension. The documentation generator fills the cataloged
model pages' identity, Lean links and option tables.
[Model specification template](waveform-spec-template.md)

| Model specification | Covered | Pending |
| --- | --- | --- |
| [TaylorF2, `taylorf2-nonspinning-3.5pn/v1`](taylorf2.md) | Nonspinning point-particle phase through 3.5PN, Newtonian amplitude, polarizations, explicit phase conventions, selected derivatives | Spins, tides, eccentricity outside the separate low-e slice, higher harmonics, cutoffs and tapers |
| [TaylorF2_HM, `taylorf2-hm-leading-carrier/v1`](taylorf2-hm.md) | Eight leading-amplitude SPA modes, Wigner-d angular projections, inherited aligned-spin phase, source-composed nonspinning polarizations, complex Torch/JAX comparisons and selected derivatives | Higher-PN and spin-amplitude terms, independent external numerical eight-mode oracle, Kerr/taper checks and physical validation |
| [TaylorF2_Eccentric nonspinning composition, `taylorf2-eccentric-nonspinning-e2-3pn/v1`](taylorf2-eccentric.md) | Restricted-amplitude 3PN order-`e0²` inspiral polarizations; independent scalar composition, Torch/JAX checks, and two strict pinned-LAL holdouts | Aligned-spin eccentric composition, optional amplitude, wider-domain binary and physical validation |
| [TaylorF2_Eccentric phase, `ecc.phase-3pn-e2/v1`](taylorf2-eccentric-phase.md) | Moore et al. order-`e0²` SPA phase through relative 3PN, all six native PN truncations and the separate `f_ref` gauge, checked against Torch/JAX | Optional amplitude factor, spin-eccentric coupling, cutoffs and physical validation |
| [Aligned-spin TaylorF2, `taylorf2-aligned-bh-spin-3.5pn/v1`](taylorf2-aligned-spin.md) | Composes the unchanged baseline with separately evidenced black-hole spin terms; explicit term sets, legacy frontend profiles, spin derivatives, FP64 checks | General quadrupoles, tides, absorption, precession, spin amplitude corrections, cutoffs and tapers; spinning FP32 qualification |
| [Adiabatic tidal TaylorF2, `taylorf2-adiabatic-quadrupolar-tides-6.5pn/v1`](taylorf2-tidal.md) | Composes both prior specifications with 5PN/6PN electric quadrupole tides and the 6.5PN tail; independent component/effective forms, explicit selectors and missing inputs, tidal derivatives | General neutron-star spin multipoles, magnetic/octupolar/dynamical tides, spin-tidal couplings, tidal amplitude corrections, cutoffs and tapers; tidal FP32 qualification |
| [NRTidal v1 nonspinning tidal phase, `nrtidalv1-nonspinning-tidal-phase/v1`](nrtidalv1-phase.md) | Published Padé phase and its three-decimal carrier realization, independent scalar math, Torch/JAX derivatives and direct complex-quotient LAL binary gate | Exact analytic 1PN constraint in the rounded carrier, merger/taper, spinning cases, inherited baseline and physical validation |
| [NRTidal v1 merger taper and composition, `nrtidalv1-nonspinning-merger-taper/v1`](nrtidalv1-merger-taper.md) | Published merger fit and Planck taper against Torch/JAX, complex tidal factor, six-case premerger full-carrier and zero-tide taper public-binary gates | Nonzero-tide binary taper discrepancy, full tapered waveform, spins and physical validation |
| [NRTidalv2 nonspinning tidal phase, `nrtidalv2-nonspinning-tidal-phase/v1`](nrtidalv2-phase.md) | Published Padé phase, mass-weighted deformability, selected Torch/JAX derivatives and direct complex-quotient LAL binary gate | Tidal amplitude, merger and taper, self-spin, other modes, full-family or physical validation |
| [NRTidalv2 nonspinning amplitude and taper, nrtidalv2-nonspinning-tidal-amplitude-taper/v1](nrtidalv2-amplitude-taper.md) | Eq. (24) additive amplitude is a separately verified Pv2 component; explicit `paper_2019` D omits it; historical default retains pinned-LAL binary compatibility with unresolved amplitude-normalization provenance | Self-spin, other modes, full-family or physical validation |
| [NRTidalv2 spinning paper-D composition, `nrtidalv2-spinning-paper-d-composition/v1`](nrtidalv2-paper-d-composition.md) | Printed tidal phase, 2PN+3PN self-spin and merger taper jointly checked as unaligned complex Torch/JAX quotients through the taper on three positive-Lambda spinning systems | Fig. 7 and pinned-binary merger/amplitude conflicts, reference-frequency adapter, full waveform and physical validation |
| [NRTidalv2 Pv2 aligned additive terms, `nrtidalv2-pv2-aligned-additive-terms/v1`](nrtidalv2-pv2-aligned-additive-terms.md) | Signed Eq. (24) amplitude, printed tidal phase, 2PN+3PN+3.5PN self-spin and merger taper jointly checked before precession rotation on three spinning systems | Public Pv2 BNS assembly, binary contract, Fig. 7 and merger-frequency conflicts, full waveform and physical validation |
| [NRTidalv2 Pv2 positive-22 projection, `nrtidalv2-pv2-positive-22-projection/v1`](nrtidalv2-pv2-positive-22-projection.md) | Published positive-frequency mode-to-polarization operator and pre-rotation linearity checked against independent scalar reference for Torch/JAX | BNS angle dynamics, full waveform and physical validation |
| [NRTidalv2 Pv2 tidal-mode normalization, `nrtidalv2-pv2-tidal-mode-normalization/v1`](nrtidalv2-pv2-tidal-mode-normalization.md) | Signed Eq. (24) face-on strain converted to positive-22 mode and projected at supplied angles against an independent scalar reference | BNS angle dynamics, reference-frequency convention and full waveform validation |
| [NRTidalv2 Pv2 aligned BNS carrier, `nrtidalv2-pv2-aligned-carrier/v1`](nrtidalv2-pv2-aligned-carrier.md) | Published finite-size phase, signed amplitude and merger taper composed with a supplied BBH carrier before rotation; Torch/JAX complex carrier and supplied-angle projections against 80-digit scalar reference | Native BNS precession-angle and reference-frequency conventions, public dispatch, source/binary conflicts and physical validation |
| [NRTidalv2 Pv2 public assembly boundary, `nrtidalv2-pv2-public-assembly/v0`](nrtidalv2-pv2-public-assembly-boundary.md) | Source audit of inherited angle, source frame and phase/time origin; records the native compatibility conventions without claiming a BNS dispatch | Paper-exact BNS angles, merger-time spline, reference-frequency phase gauge, complete complex waveform and physical validation |
| [NSBH London 220 QNM input, `nsbh.qnm.london-220.v1`](nsbh-london-qnm.md) | Printed Kerr 220 polynomial, frequency and quality factor checked against an independent scalar on 18 supplied remnant states in Torch/JAX | Remnant mass and spin providers, phase QNM, amplitude assembly and whole waveform |
| [NSBH remnant rounded-coefficient interval, `nsbh.remnant.rounding_interval/v1`](nsbh-remnant-rounding-interval.md) | Jiménez-Forteza BBH remnant and Zappa tidal corrections through both native Torch/JAX providers on five calibrated, guard-inactive cases, bounded by the papers' printed precision | Native extrapolation guards, coefficient provenance beyond printed digits, calibration/NR accuracy, full-domain and whole-waveform validation |
| [NSBH remnant guard source boundary, `nsbh.remnant.guards/v0`](nsbh-remnant-guard-source-boundary.md) | Published physical bounds and printed-coefficient intervals contrasted with native factor clipping and fallback at two source-defined examples | Paper does not define the native predicates or a unique guarded output; no executable paper-alignment gate |
| [NSBH amplitude windows and sum, `nsbh.amplitude.window-sum/v1`](nsbh-amplitude-window-sum.md) | Thompson Eq. (4)/(30) three-term window composition on supplied carriers, centers, width, and mass; independent scalar values and selected Torch/JAX derivatives through production-called helpers | Upstream carrier fits, low/no-torus center, Eq. (26)/(29) variants, normalization, and whole waveform |
| [NSBH low-tidal ringdown width, `nsbh.amplitude.low-lambda-width/v1`](nsbh-low-lambda-ringdown-width.md) | Thompson Eq. (29) closed $0\leq\Lambda\leq1$ correction and Eq. (28) width on supplied $\delta_2$, $f_{\rm RD}$, and $Q$; frozen scalar/Torch/JAX gate passed on len | Disputed $\Lambda>1$ Eq. (29) window, Eq. (26), upstream inputs, full amplitude and whole waveform |
| [Spin-induced quadrupole TaylorF2, `taylorf2-spin-induced-quadrupole-3.5pn/v1`](taylorf2-spin-quadrupole.md) | Composes the prior three specifications with non-Kerr 2PN/3PN/3.5PN quadrupole phase corrections, including cubic spin; selectors, derivatives and compiled frontend checks | Independent spin-induced octupoles, spin–tidal couplings, precession, amplitude corrections, cutoffs and merger |
| [SI/IAU units, `si-iau-waveform-units/v1`](units.md) | Independent definitions and FP64 rounding checks for speed of light, solar mass in seconds, and Mpc | Other physical constants |
| [IMRPhenomD amplitude, `imrphenomd-amplitude-joins-paper-precision/v1`](imrphenomd-amplitude.md) | Seven printed amplitude fits, PN and merger-ringdown amplitude, peak and quartic joins; Torch/JAX equation checks | Physical validation and provenance of inherited extra fit digits; waveform composition is covered separately below |
| [IMRPhenomD remnant and QNM inputs, `imrphenomd-remnant-qnm-paper-precision/v1`](imrphenomd-remnant-qnm.md) | Printed final-spin/radiated-energy fits, mass and QNM scaling, interior natural spline, high-spin generated continuation and numerical holdout checks for both frontends | Independent QNM eigenproblem specification, full-domain physical validation, and provenance of inherited extra remnant digits |
| [IMRPhenomD phase and joins, `imrphenomd-phase-joins-paper-precision/v1`](imrphenomd-phase.md) | Printed phase fits, aligned-spin PN phase, three integrated phase branches, two $C^1$ joins, frontend phase gauges; Torch/JAX checks | Provenance of inherited extra fit digits and physical validation; waveform composition is covered separately below |
| [IMRPhenomD composed polarizations, `imrphenomd-composed-polarizations/v1`](imrphenomd-waveform.md) | Composes the amplitude and phase slices with audited SI/IAU units; direct FP64 Torch/JAX complex-strain and selected derivative checks on declared QNM inputs and both phase conventions | Inherited fit provenance, FP32, full-domain intrinsic derivatives and physical validation; a selected full-chain intrinsic slice follows below |
| [IMRPhenomD intrinsic composition, `imrphenomd-intrinsic-composition/v1`](imrphenomd-intrinsic.md) | Connects published remnant fits, declared numerical QNM data, and unchanged composed polarizations; selected full-chain mass-ratio and spin derivatives on rounded, signed high-spin, and active-cap branches, plus complete high-spin waveform samples, against Torch/JAX | Inherited fit provenance, derivatives at the cap/switch itself, FP32, full-domain derivative qualification and physical validation |
| [IMRPhenomHM published-calibration composition, `imrphenomhm-independent-waveform/v1`](imrphenomhm-waveform.md) | Independent printed D/remnant fits, generated QNM data, source PN ratios, six complex modes and plus/cross; explicit published option tuple and maintained value/derivative gates | Claims require recorded passing runs; inherited/default PN variants, intrinsic derivatives, broad domain, binary equivalence and NR physical accuracy remain separate |
| [IMRPhenomHM frequency map, `hm.fmap.eq5.v1` and `hm.fmap.phase.eq8.v1`](imrphenomhm-frequency-map.md) | London et al. piecewise amplitude and D-carrier phase maps; independent scalar values, joins, and selected Torch/JAX derivatives | QNM fit provenance, mode amplitude and phase-offset assembly, complete waveform and physical validation; research-only component |
| [IMRPhenomHM N61 six-mode QNM off-grid input, `hm.qnm.n61.offgrid-six-mode/v1`](imrphenomhm-qnm-n61-offgrid.md) | Clean-room Kerr roots at three off-grid oriented spins for all six fundamental HM modes; bounded complex-fit error and public Torch/JAX mass conversion | Historical author-training identity, near-extremal/full-domain fit accuracy, remnant provider, complete waveform and physical validation |
| [IMRPhenomHM phase offsets, `hm.phase.offsets.eq9.v1`](imrphenomhm-phase-offsets.md) | London et al. three-branch phase multipliers and continuity offsets on a supplied carrier; scalar values and full frequency-input derivatives against live Torch/JAX helpers | Default mapping reverses the paper's phase/amplitude transition frequencies; explicit London option and published composition are separately scoped; QNM input provenance, full mode assembly and physical validation remain open; research-only component |
| [IMRPhenomHM ringdown phase shape, `hm.phase.ringdown.eq9-c1.v1`](imrphenomhm-ringdown-phase.md) | London Eq. (9) arctangent correction to PhenomD Eq. (14), with native D-carrier C1 attachment; supplied-input scalar and Torch/JAX values and derivatives | D/HM QNM convention, alpha and QNM input provenance, full phase gauge and mode assembly, physical validation; research-only component |
| [IMRPhenomHM public intrinsic phase composition, `hm.phase.public-composition.eq3-14.v1`](imrphenomhm-phase-composition.md) | London phase maps, offsets and modified PhenomD arctangent composed with a supplied D carrier; public Torch/JAX five-mode phasors and one-sided slopes at three joins for both outer-map settings | D phase/fit and QNM provenance, amplitude sign/zero cases, nonzero phase/time gauges, complete modes and physical validation; research-only component |
| [IMRPhenomHM complex intrinsic modes, `hm.intrinsic.complex-assembly.eq3.v1`](imrphenomhm-intrinsic-modes.md) | London amplitude and phase composition; six full complex scalar modes agree conditionally with public Torch/JAX on one asymmetric binary, two transition settings and `f_ref=None` or `40 Hz` | Independently calibrated D/HM fits, broader parameter domain and physical NR accuracy |
| [IMRPhenomHM–SXS conventions, `hm.conventions.sxs-bridge.v1`](imrphenomhm-sxs-conventions.md) | Paper-derived Fourier mode pair, frequency reversal, strain and orbital/time gauges, checked symbolically and by sampled transforms; finite-reference public adapter checked conditionally | No source-justified constant HM–SXS phase correction or qualified red NR holdouts |
| [IMRPhenomHM leading (3,3) amplitude ratio, `hm.amp.beta33.leading.eq4.v1`](imrphenomhm-amplitude-ratio.md) | London and Mishra leading (3,3)/(2,2) ratio on a supplied amplitude map, checked against scalar and public Torch/JAX modes | Higher PN orders, other modes, fit inputs, full HM waveform and physical validation |
| [IMRPhenomHM leading (4,4) amplitude ratio, `hm.amp.beta44.leading.eq4.v1`](imrphenomhm-amplitude-ratio-44.md) | London and Mishra leading (4,4)/(2,2) ratio on a supplied amplitude map; Lean expectations for public Torch/JAX CPU FP64 value and one-sided slope gate | Higher PN terms, other modes, QNM and D carrier inputs, phase, projection, complete HM waveform and physical validation |
| [IMRPhenomHM (2,1) 1.5PN amplitude ratio, `hm.amp.beta21.1p5pn.eq4.v1`](imrphenomhm-amplitude-ratio-21.md) | London Eq. (4) with Mishra's printed complex (2,1) polynomial through $V_1^4$; Lean expectations for public Torch/JAX CPU FP64 value, join-slope, and symmetric-zero gates for explicit `mishra_eq12b` option | Default binary-compatible (2,1) coefficient is a distinct claim; higher PN terms, QNM and D carrier inputs, phase, projection, complete HM waveform and physical validation |
| [IMRPhenomHM (3,2) 1.5PN amplitude ratio, `hm.amp.beta32.1p5pn.eq4.v1`](imrphenomhm-amplitude-ratio-32.md) | London Eq. (4) with Mishra's printed spin-dependent (3,2) polynomial through $V_2^3$; Lean expectations for public Torch/JAX CPU FP64 value and join-slope gates for explicit `mishra_eq12d` option | Default binary-compatible (3,2) leading term is a distinct claim; higher PN terms, QNM and D carrier inputs, phase, projection, complete HM waveform and physical validation |
| [IMRPhenomHM (4,3) 1.5PN amplitude ratio, `hm.amp.beta43.1p5pn.eq4.v1`](imrphenomhm-amplitude-ratio-43.md) | London Eq. (4) with Mishra's printed spin-dependent (4,3) polynomial through $V_3^4$; Lean expectations for public Torch/JAX CPU FP64 value, join-slope, and symmetric-zero gates for explicit `mishra_eq12g` option | Default binary-compatible (4,3) leading term is a distinct claim; higher PN terms, QNM and D carrier inputs, phase, projection, complete HM waveform and physical validation |
| [IMRPhenomHM six-mode projection, `hm.projection.london-eq1.v1`](imrphenomhm-projection.md) | London spin -2 expansion and explicit positive-frequency mode-pair adapter; Lean projection coefficients, public Torch/JAX per-mode and six-mode complex plus/cross at pole, edge and generic angles, phase/time/azimuth and odd-mode symmetry | Intrinsic carrier, QNM and fit inputs, negative-frequency reconstruction, complete HM waveform and physical validation; research-only component |
| [IMRPhenomT TaylorT3 PN kernel, `T-PN-T3-v1`](phenomt-taylor-t3.md) | Estellés/THM 3.5PN frequency coefficients and integrated phase for the dominant carrier; paper-literal and documented author-corrected variants checked against Torch/JAX | Calibrated t0 and collocation fits, full inspiral, other modes, and physical validation |
| [IMRPhenomT inspiral fit inputs, `T-PN-FIT-INPUT-v1`](phenomt-inspiral-fit-inputs.md) | Pinned MIT author-source t0 and five collocation-frequency outputs on a frozen grid, checked against shared fits and Torch/JAX carrier assembly on len | Independent calibration/NR targets, full inspiral, other modes, and physical validation |
| [IMRPhenomT dominant ringdown frequency and phase, `T-RD-22-FREQ-PHASE-C4ZERO-v1`](phenomt-ringdown-frequency.md) | Peak-matched, zero-`c4` THM ringdown frequency, phase increment, and slope against scalar math through production Torch/JAX on supplied inputs; printed Eq. (25)/(27a) sign conflict documented | QNM and calibrated fit provenance, amplitude, other modes, whole waveform, physical validation |
| [IMRPhenomT dominant ringdown amplitude, `T-RD-22-AMP-v1`](phenomt-ringdown-amplitude.md) | THM Eqs. (26), (27c)–(27e) amplitude and slope on supplied peak/QNM/shape inputs against the public Torch/JAX carriers; native bounded-`d2` branch identified separately | QNM/peak/shape fit provenance, inspiral and merger, other modes, whole waveform, physical validation |
| [IMRPhenomXAS amplitude, phase, composed polarizations, and mass scaling](imrphenomxas.md) | Paper-literal amplitude equations and all three phase branches, with carrier differences identified; complete quartic boundary adapter, composed complex strain, phase, and selected total-mass/mass-ratio/spin tangents against Torch/JAX; selected LAL binary amplitudes; opt-in author-asset fit values and parameter derivatives | Fifth-order amplitude frontend support, full-domain intrinsic derivative bounds, independent calibration and physical validation |
| [IMRPhenomXHM (3,2) transition and mixing](imrphenomxhm-transition-mixing.md) | Published intermediate collocation, spherical mixed-ringdown C2 join, spheroidal phase derivative, and two-mode projection checked against Torch/JAX | Current-release 122022 calibration and mixing asset provenance, full-waveform catalog and holdout gates; research-only component |
| [IMRPhenomXHM (3,2) spheroidal ringdown phase, `xhm.phase.32.spheroidal-ringdown-shape.v1`](imrphenomxhm-32-spheroidal-ringdown-phase.md) | Eqs. (46)–(47) phase and derivative on supplied QNM frequencies and coefficients, with scalar/Torch/JAX values and full Jacobians | Four-target Eq. (48) calibration, Eq. (49)–(50) fitted alignment inputs, exceptional `(3,2)` cuts, and complete mode qualification |
| [IMRPhenomXHM (3,2) spheroidal alignment, `xhm.phase.32.spheroidal-alignment.v1`](imrphenomxhm-32-spheroidal-alignment.md) | Eqs. (49)–(50) alignment algebra at author-notebook reference frequencies on supplied fit targets, with scalar/Torch/JAX values and full Jacobians | Four-target Eq. (48) calibration, fitted alignment surfaces, exceptional `(3,2)` cuts, and complete mode qualification |
| [IMRPhenomXHM (3,2) four-target ringdown phase solve, `xhm.phase.32.spheroidal-four-target-solve.v1`](imrphenomxhm-32-four-target-ringdown-phase.md) | Eq. (48) linear solve at four published nodes with supplied derivative targets; scalar and standalone Torch/JAX coefficient and Jacobian checks, with rank and conditioning diagnostics | Target fit surfaces, production three-target calibration, exceptional `(3,2)` cuts, and complete mode qualification |
| [KerrRingdown direct-class physical-energy 220, `kerr-ringdown-220-energy-direct-class/v1`](kerr-ringdown-direct-class.md) | Source-backed independent QNM and spectral angular factors composed with energy amplitude into causal TD/FD polarizations; two selected whole-waveform Torch/JAX checks and extrinsic derivatives | Direct-class public-binary mismatch, dispatcher and other options/modes, intrinsic JAX spin gradient, excitation physics, and domain-wide validation |
| [ContinuousWave monochromatic H1 direct class, `cw-monochromatic-h1-direct-class/v2`](continuous-wave-direct-class.md) | Monochromatic 2f strain, both amplitude routes and H1 response. Separate tests check the two spin-down phases, their derivatives and historical beam geometry. | A full spin-down waveform claim, other sites, full-precision H1 survey, UT1, ephemeris, external binary and physical validation |
| [Kerr 220 public-clean carrier, `kerr-220-energy-carrier-conditional/v1`](kerr-ringdown.md) | Scalar energy normalization, causal mode/mirror polarizations, and Fourier transform checked against both frontends on supplied inputs; separate selected 220 QNM and angular-input checks | [Opt-in public-clean composition is blocked by an independent angular mismatch](kerr-ringdown-public-clean-gate.md); excitation physics, other modes/overtones, and domain-wide validation |
| [Kerr 220 source-spectral angular composition, `kerr-220-source-spectral-angular-composition/v1`](kerr-ringdown-source-angular-gate.md) | Explicit direct-call spectral-angular option checked against an independent QNM, Galerkin angular, and TD/FD scalar carrier on two selected spins in Torch/JAX | The default public-compatible route retains its angular blocker; dispatcher, binary parity, spin gradients, and domain-wide validation remain open |
| [Kerr angular projection, `kerr-angular-projection-scalar/v1`](kerr-angular-projection.md) | Independent scalar spherical and spheroidal angular factors, selected eigenvalues, and angle derivatives checked against Torch/JAX; Torch real-oblateness derivative | JAX oblateness gradient, all supported modes, angular-series stopping rule, and domain-wide validation |
| [Kerr selected 220 QNM inputs](kerr-qnm-scalar-qualification.md) | Independent radial continued-fraction frequency and angular eigenvalue checks, including selected spin derivatives, against Torch/JAX | Near-extremal spins, other modes and overtones, domain-wide validation |
| [Dominant-pair nonlinear memory, `memory.dominant_22/v1`](memory-dominant-22.md) | Favata's symmetric ±22 full plus pattern, its $h_{20}$ projection, and selected Torch/JAX values and derivatives with explicit SI distance | General mode-pair coupling, waveform generation, legacy polarization-only carrier, prior-history offset and physical validation |
| [MemoryWaveform22Direct, `memory-dominant-22-direct-class/v1`](memory-dominant-22-direct-class.md) | Scoped direct-class `evaluate_22` route with independent sampled-grid scalar comparison | Legacy class call, arbitrary-mode coupling, external same-model comparison, and physical validation |
| [EMRI prototype leading Peters flux, `emri.flux.peters_leading.v1`](emri-kludge.md) | Source-derived `p,e` secular rates and CPU float64 Torch/JAX checks; research-only component | Generic Kerr orbit, harmonic and LISA TDI response; full EMRI waveform qualification |
| [ppE inspiral amplitude, phase and dispersion](ppe-phase-dispersion.md) | Separate amplitude `v1` and phase/dispersion `v1` scalar checks against Torch/JAX; a scoped real-TaylorF2 inspiral ratio and derivative gate on len | Merger/ringdown branches, absolute carrier fidelity, and wider cosmologies |
| Other waveform families | No executable specification yet | Further family-by-family slices |

The Kerr carrier has separate, bounded input evidence for
[angular projection](kerr-angular-projection.md) and
[scalar 220 QNM frequencies and eigenvalues](kerr-qnm-scalar-qualification.md).

## How to read a specification

Each component has a stable ID, a formula, input units and domain, a pinned paper
version and equation number, and any transformations needed to reach the chosen
convention. Project choices and calibrated data must be identified separately
from published analytic results. Corrections that change numerical meaning need
a new specification version and an explanation of the difference.

The Lean declaration gives the versioned component's mathematical definition.
The frontend tests take their expected values and derivatives from Lean-exported
equations or checked-in Lean evaluations. The CPU run also compares
independent scalar implementations and external data where available.
Lean differentiates the TaylorF2 equations and exports the arithmetic for their
parameter and frequency derivatives. The Python tests evaluate those derivatives
at the requested precision. SymPy also checks identities in the scalar implementations. Research-only models
outside the versioned catalog retain their documented reference tests.
TaylorF2's coefficient table is generated from the scalar
reference. Its traceability map links paper equations, reference functions,
frontend functions and maintained tests. [Component traceability](taylorf2.md#component-traceability)
Structural tests detect missing IDs, dangling links, coefficient-order drift,
and stale rendered documentation without importing either frontend.
The [aligned-spin map](taylorf2-aligned-spin.md#component-traceability) retains
every inherited component version and adds separately sourced corrections and
composed expressions. Its [option table](taylorf2-aligned-spin.md#frontend-option-contract)
distinguishes the frontends' legacy selectors from physical PN orders.
The [tidal map](taylorf2-tidal.md#component-traceability) retains both earlier
specifications and records the separate tidal terms, effective parameters,
and [missing-input/selector contract](taylorf2-tidal.md#frontend-option-contract).
The [spin-quadrupole extension](taylorf2-spin-quadrupole.md) retains all three
earlier versions and traces each non-Kerr correction to pinned paper equations.

## What the evidence establishes

- **Source fidelity** depends on the paper revision, equation transcription,
  model conventions and provenance of fitted data.
- **Exact verification** proves a particular mathematical relation over its
  stated domain. Each theorem records its assumptions, including supplied
  values such as a ringdown frequency.
- **Sampled verification** compares implementation outputs, derivatives or
  residuals against independent expectations at specified inputs and precision.
  A frozen fixture records the generating reference's output at its test point.
- **Physical validation** compares predictions against separate physical data,
  such as numerical-relativity waveforms, over a stated parameter range.

For example, the XAS intermediate-amplitude theorems constrain both endpoint slopes
and all supplied collocation values. Their fitted values enter as inputs. Accuracy
against a numerical-relativity waveform is a separate measurement.
[XAS component definitions and theorem assumptions](lean-proofs.md#lean-imrphenomxas)

## Development workflow

For each new versioned component, record the paper equation, units,
assumptions and project conventions in its Lean definition, then add its ID
to the standalone registry. Test the implementation against a relation or
example derived from those sources. Record disagreements before deciding
whether they are transcription errors, numerical errors or model choices.

Review changes to sources, formulas, conventions, and calibration inputs against
the affected component IDs. A change in mathematical meaning requires a new
specification version, an explanation of the difference, updated traces and
coverage, and reviewed regenerated artifacts. Numerical comparisons must not be
used to choose source equations simply because they match existing code.

### Reproduce the CPU qualification

From the checkout, install the Python dependencies and run the numerical checks.
They use the packaged Lean export and run without a Lean installation.

```sh
python -m pip install -e '.[reference,torch,jax,dev]'
python -m scripts.run_math_reference_ci
```

The command checks the generated artifacts, the public quickstart and the
numerical reference tests. To also rebuild the definitions, check the packaged equations and test data
against fresh Lean output and run the proofs, install the pinned toolchain with
elan and add `--with-lean`. [Optional Lean setup](../installation.md#optional-lean-verification)

```sh
elan toolchain install "$(cat formal/lean-toolchain)"
python -m scripts.run_math_reference_ci --with-lean
```

Both modes require every test in their inventory to execute and pass. Ordinary
local `pytest` skips the toolchain-dependent tests unless you pass `--with-lean`.

In a full CI run, the Lean derivative proofs and the preflight checks run
alongside ten groups of CPU tests on GitHub and twelve on Forgejo.
Timing estimates determine how the jobs divide up the files in
`tests/math_reference_files.txt`. The selection tests check that each layout
covers every required file exactly once. To reproduce a GitHub job, append
`--part proofs`, `--part preflight` or `--part cpu-1` through `--part cpu-10`
to the command above. For Forgejo, use `--forgejo --part cpu-1` through
`--forgejo --part cpu-12`. Omit `--part` for the complete run.

The Lean job reuses compiled dependencies for the pinned toolchain and
Lake manifests. It builds the project's proofs from the current checkout and
runs the axiom audit on every scheduled proof check. GitHub keeps the Python
download caches for documentation, reference tests, external oracles and
installation tests separate. The proof job skips those caches.

A separate CPU CI job installs current LALSuite and PyCBC releases, then runs
maintained focused LAL tests and frozen strict binary-oracle comparisons. This includes
selected same-model IMRPhenomD intrinsic derivatives, TaylorF2 non-Kerr
quadrupoles, and nonspinning TaylorF2 electric tides. Its
[coverage and model boundaries](../validation.md) are distinct from the
paper-based mathematical-reference gate.

### Reproduce the CUDA checks

With CUDA builds of PyTorch and JAX, run the following from an installed
checkout on a Linux host with an NVIDIA GPU.

```sh
ci/forgejo/test-cuda.sh
```

The private Forgejo workflow runs the two backends in separate processes on
the same GPU. It compares batched IMRPhenomD polarizations and spin derivatives
with the checked-in Lean vectors, checks Kerr interpolation values and slopes,
and tests IMRPhenomXAS across its frequency regions. The CUDA checks fail if
a backend falls back to CPU. They require no local Lean installation.

### Which checks run on pull requests?

Pushes to `main` and manual runs of the **CI** workflow run the full suite.
On pull requests, **Select checks** lists the comparison commit and the
checks for the proposed merge. For an update to the same PR, it can compare
against the previous head when that commit passed CI, contains the current
base and is an ancestor of the new head. Otherwise it checks the whole PR
against its base.

| Change | Checks on the PR |
| --- | --- |
| Guide or tutorial | Strict documentation build and generated tables |
| Mathematical specification | Documentation, catalog, generated artifacts and tests that read the page |
| Reference test | The whole file and tests that use its helpers |
| Phenom test vectors | Regenerate the vectors with Lean, check the affected consumers and inspect the release packages |
| Derivative proofs in `formal/verification` | Rebuild the proof audit and inspect the release packages |
| Runtime code, shared configuration, deletions or unrecognized paths | Full suite |

Mixed changes combine their checks. A full run takes precedence. A selected
reference run fails on a missing file, skipped test, expected failure or
deselection. Its report covers only the listed files. Use the full command
above to reproduce the complete CPU qualification.

See the [TaylorF2 reproduction commands](taylorf2.md#reproduce-the-checks) and the
broader [validation evidence](../validation.md).
