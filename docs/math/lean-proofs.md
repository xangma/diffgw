# Lean waveform definitions and verification

The [waveform catalog](../waveforms/index.md) gives each component a stable ID
and a Lean declaration. You can run Torch and JAX and replay the checked-in
examples without installing Lean. [Run the checks](#reproduce-the-checks) ·
[Find a component](#catalog-by-waveform) ·
[Add a waveform](https://github.com/xangma/diffgw/blob/main/CONTRIBUTING.md#adding-or-changing-a-versioned-waveform)

## What the checks establish

| Evidence | What it establishes | What still needs checking |
| --- | --- | --- |
| [Lean declaration](https://github.com/xangma/diffgw/blob/main/formal/WaveformAuthority.lean) | The component ID resolves to a formula, algorithm or condition in the specification. | Compare the transcription, units, conventions and fitted inputs with the cited source. |
| Exact theorem | Lean checks the stated relation under its hypotheses. | Check that those hypotheses hold for the intended physical inputs and branch. |
| [Derivative proof](#derivatives-of-exported-expressions) | A specified derivative agrees with differentiation of a mathematical expression or parameter path. | Verify any supplied input derivatives and the behavior at excluded joins or cutoffs. |
| Sampled comparison | The tested scalar, Torch or JAX values or derivatives agree at the recorded points within tolerance. | Accuracy elsewhere, empirical calibration and [physical validation](../validation.md) require separate evidence. |

The TaylorF2 checks illustrate the distinction. Lean defines phase coefficients
from the stationary-phase solution and checks a second derivation using orbital
energy and radiated flux. That relation can detect a shared phase error even if
the three Python implementations agree.
[Buonanno et al., Eqs. (3.1–3.3), (3.14–3.18)](https://arxiv.org/pdf/0907.0700v1)

The [family checker](https://github.com/xangma/diffgw/blob/main/scripts/check_waveform_lean.py)
uses SymPy to construct some of the expressions Lean checks. For example,
it extracts the [TaylorF2 phase coefficients](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)
from the scalar reference and checks them against the balance relation
defined in Lean. The [standalone export](../lean.md#check-the-exported-definitions)
and [test-vector generators](https://github.com/xangma/diffgw/blob/main/tests/test_lean_vector_regeneration.py)
run without SymPy or either tensor backend. They can share input data such
as physical constants and QNM tables with the implementations under test.

Lean also exports the Taylor coefficient and derivative expressions.
[Python evaluates them](https://github.com/xangma/diffgw/blob/main/src/diffgw_reference/taylor_gradients.py)
with mpmath to regenerate 65-significant-digit fixtures. SymPy renders exact
coefficient tables and supplies scalar expressions for separate conformance
checks. The [fixture tests](https://github.com/xangma/diffgw/blob/main/tests/test_lean_waveform_authority.py)
disable scalar coefficient evaluation and symbolic differentiation while
reproducing the numerical snapshots.

The [ppE checks](ppe-phase-dispersion.md) compare complex waveform ratios and
parameter derivatives with the Lean multiplier and its partials. The
[HM checks](imrphenomhm-waveform.md) compare six modes and their sum.
For the SPA phase correction, dividing two Lean mode samples at the same
frequency cancels the common carrier. This isolates the phase change from
the choice of calibration. Separate [projection checks](https://github.com/xangma/diffgw/blob/main/scripts/lean_xas_hm_authority.py)
take mode values and derivatives as inputs.

The PhenomD sample tables use binary64 arithmetic. At mass ratio 2000, the
accumulated phase can exceed 100,000 radians. Rounding that phase by one
representable step changes the real and imaginary parts of the strain.
Regeneration checks the phase difference against its rounding scale, then
compares each polarization and its derivatives at the same carrier phase.
The relative tolerance for each quadrature is $5\times10^{-12}$.
[PhenomD fixture check](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_waveform_vectors.py)

## Sources of the independent equations

The source revision matters when equation numbers or parameter conventions differ. For instance, the IMRPhenomD phase joins appear in Eq. (35) of the pinned PDF and Eq. (37) of the HTML edition. The theorem checker also records its assumptions about constants, roots and special functions. It audits each proof for axiom use and allows Lean's standard `propext`, `Classical.choice` and `Quot.sound`. [Khan et al., PDF p. 14](https://arxiv.org/pdf/1508.07253v2) · [HTML Sec. VIII](https://arxiv.org/html/1508.07253v2#S8) · [Lean proof validation](https://lean-lang.org/doc/reference/latest/ValidatingProofs/)

| Family | Independent input |
| --- | --- |
| TaylorF2 and eccentric TaylorF2 | Orbital energy and flux fix the circular phase curvature. The published phase fixes its integration constant. The low-eccentricity orbital clock checks the eccentric phase. [Buonanno et al.](https://arxiv.org/pdf/0907.0700v1) · [Moore et al.](https://arxiv.org/pdf/1605.00304v2) |
| TaylorF2 aligned spin, tides and spin-induced quadrupoles | Separate spin coordinates, effective tidal deformabilities and finite-quadrupole phases provide alternate expressions for the same binary. The theorem entries identify the equations and the PN orders. [Pratten et al.](https://arxiv.org/pdf/2001.11412v1) · [Wade et al.](https://arxiv.org/pdf/1402.5156v1) · [Damour et al.](https://arxiv.org/pdf/1203.4352v1) · [Nagar et al.](https://arxiv.org/pdf/1812.07923v1) · [Dietrich et al.](https://arxiv.org/pdf/1905.06011v2) |
| TaylorF2 higher modes | Stationary-phase frequencies and signed leading coefficients fix all eight amplitude ratios. A finite Wigner sum and the positive-frequency mode convention independently fix their plus and cross projections. [Mishra et al., Eqs. (11–12)](https://arxiv.org/pdf/1601.05588v1) · [Arun et al., Eqs. (4.2–4.3)](https://arxiv.org/pdf/0810.5336v1) · [García-Quirós et al., Eqs. (2), (4–9)](https://arxiv.org/pdf/2001.10914v1) |
| IMRPhenomD | The printed remnant fits, Table V coefficients, branch functions, matching frequencies and collocation conditions define the paper model. [Husa et al., Sec. III](https://arxiv.org/pdf/1508.07250v2) · [Khan et al., Eqs. (14), (16), (21–26), (31), (35) and Table V](https://arxiv.org/pdf/1508.07253v2) |
| IMRPhenomHM | London’s frequency maps and the Fourier mode-pair expansion determine the projected strain. The orbital origin and the SPA/SXS phase factor are named project conventions. [London et al., Eqs. (1–9)](https://arxiv.org/pdf/1708.00404v4) · [García-Quirós et al., Eqs. (2), (4–9), (14)](https://arxiv.org/pdf/2001.10914v2) · [Blanchet et al., Eqs. (9.3–9.4)](https://arxiv.org/pdf/0802.1249v3) · [Boyle et al., Appendix C](https://arxiv.org/pdf/1904.04831v2) |
| IMRPhenomXAS | The amplitude and phase series, transition frequencies and collocation conditions come from the pinned paper. The paper's intermediate amplitude has numerator $K f^{-7/6}$ in dimensionless frequency. The carrier quartic uses a constant $K$. The Lean declarations specify both forms and both signs of the intermediate-phase Lorentzian. [Pratten et al., Secs. V–VII and Appendix A](https://arxiv.org/pdf/2001.11412v1) |
| Kerr ringdown and continuous waves | The integrated mode energy and the causal damped oscillator constrain the ringdown amplitude and Fourier poles. For the triaxial source, the rotation-to-GW frequency conversion, first-order delay and two polarizations constrain the strain. The Hanford survey supplies the vertex and arm directions at its printed precision. [Ruiz et al., Eq. (2.8)](https://arxiv.org/pdf/0707.4654v3) · [Flanagan & Hughes, Eq. (3.22)](https://arxiv.org/abs/gr-qc/9701039) · [Jaranowski et al., Eqs. (14), (19–24)](https://arxiv.org/pdf/gr-qc/9804014v1) · [LIGO T980044-10, Table 4](https://dcc.ligo.org/public/0002/T980044/001/T980044-10.pdf#page=10) |
| Dominant-pair gravitational-wave memory | Projecting the published angular pattern onto unit-normalized spin-weighted harmonics determines the plus strain and its quadrupole coefficient. [Favata, Eq. (21)](https://arxiv.org/pdf/1003.3486v1) · [Talbot et al., Eqs. (1–9)](https://arxiv.org/pdf/1807.00990v2) |
| Newtonian eccentric EMRI | The semimajor-axis and eccentricity fluxes determine the semilatus-rectum evolution. The eccentric harmonic moments and observer rotation determine both polarizations. [Peters, Eqs. (5.6–5.7)](https://doi.org/10.1103/PhysRev.136.B1224) · [Barack & Cutler, Eqs. (6–10)](https://arxiv.org/pdf/gr-qc/0310125) |
| Parameterized inspiral and massive-graviton dispersion | The ppE ansatz fixes the chirp-mass combination. The published luminosity and dispersion integrals independently constrain the absolute normalization of both distance formulas and the Fourier phase. The solar mass and megaparsec decimals are project conventions. [Yunes & Pretorius, Eq. (1)](https://arxiv.org/pdf/0909.3328v2) · [Mirshekari et al., Eqs. (15–16), (28–30)](https://arxiv.org/pdf/1110.2720v2) · [project constants at 973399a5](https://github.com/xangma/diffgw/blob/973399a5/src/diffgw_core/constants.py) · [CODATA 2018](https://physics.nist.gov/cuu/pdf/wall_2018.pdf) |

### Calibration, interpolation and eigenfrequencies

IMRPhenomD's published fit coefficients have the decimal precision of Table V. Comparisons that use the frontends' additional coefficient digits take those digits as inputs. The natural cubic uses supplied spin knots and rounded cyclic QNM ordinates. At high spin the project uses signed, degree-five Kerr splines with supplied knots and coefficients. Checking the spline, angular-to-cyclic conversion and remnant-mass scaling establishes how the waveform uses those data. The Schwarzschild frequency gives an independent anchor at zero spin. [IMRPhenomD remnant and QNM evidence](imrphenomd-remnant-qnm.md) · [Berti, Cardoso & Will](https://arxiv.org/abs/gr-qc/0512160)

The direct Kerr 220 component specifies a radial continued fraction coupled to the angular eigenproblem. At a simple mode root, the Lean derivatives of both equations give the change in complex mode frequency with spin. Independently solved neighboring roots check that slope at the sampled spins. The continued-fraction depth and angular basis size control the truncation. For XAS, Lean differentiates the empirical fits and the two QNM expressions from the external author file. Offline tests replay the resulting numerical samples. [Cook & Zalutskiy, radial Eqs. (23–43)](https://arxiv.org/abs/1410.7698) · [Kerr 220 checks](kerr-qnm-scalar-qualification.md) · [XAS evidence](imrphenomxas.md#evidence-and-limitations)

## Reproduce the checks

From the repository root, run the default CPU checks with the Python test dependencies installed. A Lean installation is optional. [CPU qualification environment](index.md#reproduce-the-cpu-qualification)

```sh
python -m scripts.run_math_reference_ci
```

To rebuild the expected data and check the proofs, install the pinned Lean toolchain and run the combined check. [Optional Lean setup](../lean.md#check-the-exported-definitions)

```sh
elan toolchain install "$(cat formal/lean-toolchain)"
python -m scripts.run_math_reference_ci --with-lean
```

To type-check the standalone Lean library directly, run Lake in the directory containing the toolchain pin.

```sh
(cd formal && lake build)
```

To also compare the exported definitions with the packaged copy, use the standalone checker. It rebuilds the library in a temporary directory and uses only Python's standard library to check the export.

```sh
python -S scripts/check_waveform_authority.py
```

### Derivatives of exported expressions

For expressions in `GeneratorProof.Term`, `GeneratorProof.derivative_sound`
connects the JSON returned by `ExpressionDerivative.derivative` to the partial
derivative in a chosen input. `DirectionalProof.hasDerivAt_value` proves the
chain rule along a real parameter, with each complex input following a
differentiable path. `DirectionalProof.packed_sound` proves that the first
exported field is the original JSON and the second evaluates to this derivative.
The stored `d:<name>` values supply the input derivatives.
`pi`, `gamma` and `i` are held fixed. [Partial derivative proof](https://github.com/xangma/diffgw/blob/main/formal/verification/GeneratorProof.lean) · [Directional derivative proof](https://github.com/xangma/diffgw/blob/main/formal/verification/DirectionalProof.lean)

The expression grammar includes numeric literals, inputs, arithmetic, fixed
rational powers, log, sin, cos and exp. Division requires a nonzero denominator.
Rational powers require a positive denominator in the exponent.
Logarithms and fractional powers use the principal branch off the nonpositive
real axis. An integer power written with denominator one also admits negative
real bases, and a nonnegative integer power admits zero. Other JSON operations,
including variable powers, explicit square roots, atan, abs and floor, fall
outside this theorem. The paper derivations, numerical implementation checks
and calibration evidence for each waveform are recorded separately below.
[Grammar and smoothness conditions](https://github.com/xangma/diffgw/blob/main/formal/verification/GeneratorSemantics.lean)

**Which derivatives reach the packaged tables?** The current catalog has
127 coordinate partials across 48 expressions and 65 directional programs.
Lean checks the requested names against the expression trees and rules out
duplicate keys. Given a successful export, `CatalogExportProof.verified_partial`
and `verified_direction` identify the stored programs and prove their values
are the derivatives of those expressions on the stated smooth domains.
The directional result requires the supplied input velocities to match the path.
This covers individual expressions in multi-stage models such as IMRPhenomXAS,
Kerr ringdown and memory. It does not establish differentiability of every
branch choice, solver or native backend that consumes them.
[Request tables](https://github.com/xangma/diffgw/blob/main/formal/WaveformAuthority.lean) · [Expression coverage](https://github.com/xangma/diffgw/blob/main/formal/verification/CatalogDerivativeProof.lean) · [Export lookup](https://github.com/xangma/diffgw/blob/main/formal/verification/CatalogExportProof.lean)

The [H1 spin-down expressions](continuous-wave-direct-class.md) contribute
40 partials. Each phase law has nine source coordinates for fixed amplitude
and eleven for the ellipticity route. The same precomputed sidereal angle
enters the antenna and the geometric delay.

Five partials have a separate proof. The H1 delay phase varies with
frequency, and both monochromatic strains vary with frequency and phase origin.
`ClockDerivativeProof.coordinate` treats the sidereal clock reading as fixed.
Lean checks that substituting the full GPS clock back into the expression
and derivative gives the original and exported JSON. The result makes no
claim about differentiating a floor operation with respect to GPS time.
[Fixed-clock proof](https://github.com/xangma/diffgw/blob/main/formal/verification/ClockDerivativeProof.lean)

For the TaylorF2 Fourier carrier $h=A\exp(-i\psi)$, `DirectionalProof.taylorCarrier_sound`
applies the generator theorem to the actual exported carrier expression. For
arbitrary supplied amplitude and phase derivatives $\dot A$ and $\dot\psi$, its
output is $(\dot A-iA\dot\psi)\exp(-i\psi)$. The physical inputs that determine
$A$, $\psi$ and their derivatives enter this theorem through those four values.
The model page records separate evidence for the post-Newtonian phase terms.
[Carrier definition](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L75) · [TaylorF2 model](taylorf2.md)

For the restricted TaylorF2 amplitude (`tf2.ns35.amplitude.v1`), Lean proves
that the exported tangent equals $-7A(f)/(6f)$ at every $f>0$, with positive
symmetric mass ratio, total mass and luminosity distance held fixed. A second
theorem connects that tangent to the typed waveform evaluator. The exporter
also reconstructs each expression from the instructions the Python tests use
and checks it against the Lean output.

**TaylorF2 frequency derivative.** For the unwindowed, nonspinning 3.5PN
waveform, `TaylorPhaseProof.phase_frequency` connects the nine coefficient
rows, velocity, intrinsic phase and selected phase convention to their packed
derivatives. It differentiates the series analytically, including both log
terms. The source and optional reference frequency are held fixed.
`TaylorStrainProof.strain_frequency` combines this result with the amplitude
derivative and proves both complex polarizations of the physical evaluator.
The inputs are positive frequency, total mass, symmetric mass ratio and distance,
with mass and distance expressed in seconds. The theorem uses real arithmetic
and the usual real functions. The parameter proof below also covers the conversion from solar masses and Mpc.
[Phase proof](https://github.com/xangma/diffgw/blob/main/formal/verification/TaylorPhaseProof.lean) · [Projection proof](https://github.com/xangma/diffgw/blob/main/formal/verification/TaylorProjectionProof.lean) · [Strain proof](https://github.com/xangma/diffgw/blob/main/formal/verification/TaylorStrainProof.lean)

**TaylorF2 parameter derivatives.** `TaylorParameterProof.BinaryPath.strain_parameters`
proves both complex polarizations along any differentiable path in the two
component masses, distance, inclination, coalescence time, orbital phase,
frequency and optional reference frequency. Fix all but one input to obtain
its partial derivative. The masses, distance and frequencies must be positive.
The path keeps the same phase convention throughout. In reference mode both
the evaluation and reference phase respond to mass changes, and the reference
frequency can itself move.

The proof checks the packed input conversions, all nine PN coefficients,
velocity, intrinsic and observed phase, amplitude and both polarization
outputs. A stage supplies the derivative that seeds the next stage. The
distance and inclination derivatives include the amplitude normalization
and the varying angular factors, respectively. The theorem concerns the
unwindowed circular model with zero spin and no matter corrections.
[Conversions](https://github.com/xangma/diffgw/blob/main/formal/verification/TaylorUnitsProof.lean) · [Parameter paths](https://github.com/xangma/diffgw/blob/main/formal/verification/TaylorParameterProof.lean) · [Amplitude](https://github.com/xangma/diffgw/blob/main/formal/verification/TaylorAmplitudeProof.lean) · [Physical strain](https://github.com/xangma/diffgw/blob/main/formal/verification/TaylorBinaryProof.lean)

**TaylorF2 aligned spins and tides.** `TaylorSpinProof.strain_parameters`
extends the path to both aligned spins and both component tidal
deformabilities. Lean checks the expressions exported for all nine spin
coefficients, the three tidal phase coefficients and the two effective tidal
coordinates against the paper-based functions over the reals. It then
checks the packed derivatives through the selected corrections, reference
subtraction, amplitude and both polarizations. The logarithmic 2.5PN spin
term follows the same switch as its companion. The switches stay fixed
along the path. This result covers the unwindowed black-hole spin model
and its tidal extension.
[Exported expressions](https://github.com/xangma/diffgw/blob/main/formal/TaylorCoefficientRows.lean) · [Coefficient proof](https://github.com/xangma/diffgw/blob/main/formal/verification/TaylorRawProof.lean) · [Spin and tidal strain](https://github.com/xangma/diffgw/blob/main/formal/verification/TaylorSpinStrainProof.lean)

**Finite spin-induced quadrupoles.** `TaylorQuadProof.strain_parameters`
adds the selected 2PN, 3PN and 3.5PN terms to the tidal phase. The two
bodies' finite-size parameters can vary together with the spins, masses and
tidal parameters. The proof follows the corrections through the optional
moving reference frequency and both complex polarizations.
[Quadrupole coefficients](https://github.com/xangma/diffgw/blob/main/formal/verification/TaylorQuadRawProof.lean) · [Quadrupole strain](https://github.com/xangma/diffgw/blob/main/formal/verification/TaylorQuadStrainProof.lean)

**Eccentric TaylorF2.** Lean checks the six cumulative phase orders
0, 2, 3, 4, 5 and 6 in powers of orbital velocity. Eccentricity, the frequency
at which it is specified and the phase reference frequency can all vary
independently. Both the eccentric correction and its first derivative vanish
at zero eccentricity. `TaylorEccentricProof.strain_parameters` propagates
the order-six correction through both nonspinning strain polarizations.
[Eccentric phase](https://github.com/xangma/diffgw/blob/main/formal/verification/TaylorEccentricProof.lean) · [Eccentric strain](https://github.com/xangma/diffgw/blob/main/formal/verification/TaylorEccentricStrainProof.lean)

**TaylorF2 higher modes.** `TaylorModeProof.strain_parameters` proves
that for any fixed selection of the eight harmonics, each polarization's
derivative is the sum of the individual mode derivatives. Lean checks the
signed amplitude ratios, Wigner weights, inclination and azimuth factors,
and the scaled signal and reference frequencies. The cutoff frequency
has its own scalar derivative. The strain theorem covers the unwindowed
sum and excludes changes in the active set at a cutoff.
[Mode polynomials](https://github.com/xangma/diffgw/blob/main/formal/verification/TaylorModePolynomialProof.lean) · [Angular factors](https://github.com/xangma/diffgw/blob/main/formal/verification/TaylorModeGeometryProof.lean) · [Mode sum](https://github.com/xangma/diffgw/blob/main/formal/verification/TaylorModeStrainProof.lean)

**IMRPhenomD frequency derivative.** `PhenomStrainProof.waveform_frequency`
proves the frequency derivative of the physical evaluator's four real
quadratures and reported phase, for either fixed phase convention. The
inspiral, intermediate and merger–ringdown calculations include the two
frequency-dependent PN logarithms, all five quartic interpolation conditions
and the affine phase corrections. Lean checks the derivative at each of the
four matching frequencies as well as inside the branches.

The scope is positive frequency, total mass, symmetric mass ratio and distance,
ordered joins, nonzero ringdown width and $M_s f < 1/5$. The source, supplied
ringdown and damping frequencies, and optional reference are fixed. Separate
projection and phase-adapter theorems allow all their local inputs to vary.
[Intrinsic branches](https://github.com/xangma/diffgw/blob/main/formal/verification/PhenomIntrinsicProof.lean) · [Matching conditions](https://github.com/xangma/diffgw/blob/main/formal/verification/PhenomJoinProof.lean) · [Branch selection](https://github.com/xangma/diffgw/blob/main/formal/verification/PhenomFrequencyProof.lean) · [Phase and projection](https://github.com/xangma/diffgw/blob/main/formal/verification/PhenomProjectionProof.lean) · [Physical strain](https://github.com/xangma/diffgw/blob/main/formal/verification/PhenomStrainProof.lean)

**IMRPhenomD mass and spin derivatives.** `PhenomParameterProof.strain_parameters`
checks the result of `intrinsicDerivative` for the four polarization
quadratures and the reported phase. Both component masses and both aligned
spins can vary along the same path. The observer stays fixed. A fixed
reference in Hz still moves in units of total mass. The separate
`heldQNM` theorem covers supplied, fixed ringdown and damping frequencies.

The proof follows the published fits through the capped remnant spin,
Kerr interpolation, mass rescaling, moving amplitude peak and phase gauge.
At each join it differentiates both the boundary value and its frequency
slope. A nested jet records how that slope changes with the source.
For example, varying a mass changes the phase at the reference frequency
through both the coefficients and the dimensionless reference frequency.

The signal may cross either amplitude or phase join. The reference may
cross either phase join. Lean proves that the adjacent expressions give
the same value and path derivative at equality, even when the observation
and the join move at different rates. The proof adds the frequency slope
times the relative velocity to the derivative along the join.
[Relative velocity](https://github.com/xangma/diffgw/blob/main/formal/verification/PhenomJetShift.lean) · [Matching derivatives](https://github.com/xangma/diffgw/blob/main/formal/verification/PhenomMovingJoin.lean)

The source theorem requires positive masses, distance and frequencies,
$M_s f < 1/5$, ordered joins and nonzero denominators. The proof
excludes the spin-cap thresholds and $|\gamma_2|=1$. The selected Kerr
branch and successful spline intervals must stay fixed locally. This
allows a saturated spin with zero tangent. The Kerr tables are inputs.
Numerical tests check floating-point rounding and backend execution.
[Remnant](https://github.com/xangma/diffgw/blob/main/formal/verification/PhenomSourceProof.lean) · [Kerr interpolation](https://github.com/xangma/diffgw/blob/main/formal/verification/PhenomCyclicProof.lean) · [Mixed derivatives](https://github.com/xangma/diffgw/blob/main/formal/verification/PhenomMixedProof.lean) · [Moving joins](https://github.com/xangma/diffgw/blob/main/formal/verification/PhenomAssemblyProof.lean) · [Strain theorem](https://github.com/xangma/diffgw/blob/main/formal/verification/PhenomParameterProof.lean)

**IMRPhenomHM.** `HMProof.strain_parameters` differentiates both complex
polarizations for any fixed list of the six London modes, including the
full sum. It follows the masses and spins through the D remnant and Kerr
interpolation, the per-mode QNM polynomials, the two frequency maps and
the phase attachment. The signal and reference frequencies, distance,
inclination, azimuth, time and orbital phase can vary together. Both
transition choices, both reference conventions and the optional SPA/SXS
rotation use the same typed evaluator.

Both London frequency maps are continuous at their moving anchors.
For fixed anchors a map is differentiable there exactly when its adjacent
slopes agree. In the transferred phase, the reciprocal stretches cancel
the slope changes even when the anchors move. The ringdown correction
also has zero value and path derivative where it attaches to the D phase.
[Frequency maps](https://github.com/xangma/diffgw/blob/main/formal/verification/HMMapJoinProof.lean) · [Phase matching](https://github.com/xangma/diffgw/blob/main/formal/verification/HMTransferJet.lean) · [Ringdown attachment](https://github.com/xangma/diffgw/blob/main/formal/verification/HMRingJoinProof.lean)

The full strain theorem still excludes amplitude-map anchors, including
the ringdown anchor shared with the phase map. The amplitude map has no
corresponding slope cancellation in general. The proof requires strictly
ordered positive masses, locally stable interpolation intervals and
regular remnant fits. It excludes support edges, amplitude nodes and
singular ratios.
A mode whose amplitude maps strictly beyond the D cutoff contributes
zero locally. If only the phase maps beyond the cutoff, the D phase
input vanishes and the mode can still contribute to the strain.
The N=61 polynomial coefficients and D tables are supplied data.
[Physical carrier](https://github.com/xangma/diffgw/blob/main/formal/PhenomHMCarrier.lean) · [Remnant and reference](https://github.com/xangma/diffgw/blob/main/formal/verification/HMSourceProof.lean) · [Amplitude](https://github.com/xangma/diffgw/blob/main/formal/verification/HMEnvelopeProof.lean) · [Phase transfer](https://github.com/xangma/diffgw/blob/main/formal/verification/HMPhaseProof.lean) · [Mode support](https://github.com/xangma/diffgw/blob/main/formal/verification/HMModeProof.lean) · [Projection](https://github.com/xangma/diffgw/blob/main/formal/verification/HMProjectionProof.lean) · [Strain theorem](https://github.com/xangma/diffgw/blob/main/formal/verification/HMStrainProof.lean)

**IMRPhenomXAS.** `XASProof.calibrated_parameters` proves the derivatives
of both complex polarizations and the unwrapped phase of the
[versioned carrier](imrphenomxas.md#composed-complex-polarizations).
Given a fixed table of empirical expressions, the only directions to
specify are those of the source and observer. Lean differentiates the
spin coordinates, remnant, QNM frequencies, moving collocation systems,
quartic amplitude, phase joins and time shift. The proof then applies
`XASProof.strain_parameters` to the reconstructed coefficients. The signal
and optional moving reference can occupy different branches or sit on
their respective joins. For arbitrary supplied coefficients the strain
theorem requires matching values and derivatives at a crossing.
`calibrated_matches` proves this condition for the reconstructed waveform
at both amplitude joins and both phase joins. It also proves that the
inverse-amplitude denominator is nonzero at the two endpoints.
[Amplitude matching](https://github.com/xangma/diffgw/blob/main/formal/verification/XASMovingAmp.lean) · [Phase matching](https://github.com/xangma/diffgw/blob/main/formal/verification/XASMovingPhase.lean)

`masked_parameters` gives zero derivatives on a locally nonpositive
frequency path.

The active-branch theorem requires positive masses, distance and frequencies,
valid roots, ordered joins, nonzero divisors and nonzero elimination pivots.
It covers the stationary peak with $0 < \gamma_2 < 1$ and excludes the
spin-cap thresholds and zero ISCO spin.
The proof concerns real arithmetic for the supplied expression trees.
Selecting and parsing the [author rows](imrphenomxas.md#author-fit-surface-cross-check)
and running binary64 arithmetic are separate numerical checks.

[Calibration evaluator](https://github.com/xangma/diffgw/blob/main/formal/XASCalibration.lean) · [Surface derivatives](https://github.com/xangma/diffgw/blob/main/formal/verification/XASSurfacesProof.lean) · [Complete derivative](https://github.com/xangma/diffgw/blob/main/formal/verification/XASCalibrationProof.lean) · [Typed evaluator](https://github.com/xangma/diffgw/blob/main/formal/XASAuthority.lean) · [Branch proofs](https://github.com/xangma/diffgw/blob/main/formal/verification/XASBranchProof.lean) · [Strain and mask](https://github.com/xangma/diffgw/blob/main/formal/verification/XASStrainProof.lean) · [Closed-form tangents](https://github.com/xangma/diffgw/blob/main/formal/verification/XASTangentProof.lean)

**Kerr ringdown.** `KerrProof.strain_parameters` proves the time-domain
and frequency-domain derivatives of the physical-energy 220 mode for both
polarizations. The spin response comes from differentiating the coupled
radial and angular equations, unit normalization and phase constraint.
The proof propagates that response through the mode frequency, damping,
spherical coefficients, mirror projection, energy normalization and delay.

The theorem fixes the continued-fraction depth and angular basis size.
It requires a continuous branch of exact roots of this finite system,
regular residuals, a positive real anchor and a left inverse of the real
Jacobian. It assumes positive mass, distance and energy and a damped
positive-frequency mode. The time-domain result requires the same causal
branch locally, which holds away from onset. The theorem does not establish
numerical solver convergence, truncation error or interpolation accuracy.
[Spectrum](https://github.com/xangma/diffgw/blob/main/formal/verification/KerrSpectrumProof.lean) · [Wigner basis](https://github.com/xangma/diffgw/blob/main/formal/verification/KerrAngleProof.lean) · [Physical carrier](https://github.com/xangma/diffgw/blob/main/formal/verification/KerrCarrierProof.lean) · [Strain theorem](https://github.com/xangma/diffgw/blob/main/formal/verification/KerrWaveformProof.lean)

**Parameterized post-Einsteinian inspiral and dispersion.** Lean connects
the 20 exported coordinate derivatives to the ppE and distance expressions.
The multiplier proof allows variations of the masses, frequency and real
power-law exponents. The measured-distance redshift derivative also applies
at zero redshift. It takes differentiable cosmological integral means and
their derivatives as inputs. Differentiating the quadrature itself remains
a separate problem.
[ppE expressions](https://github.com/xangma/diffgw/blob/main/formal/verification/PPEProof.lean) · [Exported partials](https://github.com/xangma/diffgw/blob/main/formal/verification/PPEExportProof.lean) · [Physical parameter paths](https://github.com/xangma/diffgw/blob/main/formal/verification/PPEPhysicalProof.lean)

**Newtonian eccentric EMRI.** Lean checks the three Peters partials and
18 directional programs for the orbital rates and Runge–Kutta stages.
`OrbitStepProof.step_export` relates the stored update to the derivative
of one classical RK4 step as both masses, the initial state and the step
size vary. The central mass and semilatus rectum must be positive and
$|e|<1$ at each stage. This result concerns the discrete step. It does
not bound the error against a continuous orbit.
[Orbital kernels](https://github.com/xangma/diffgw/blob/main/formal/verification/OrbitKernelProof.lean) · [RK4 step](https://github.com/xangma/diffgw/blob/main/formal/verification/OrbitStepProof.lean)

Run the command below from a checkout or unpacked source distribution to
compile the derivative proofs.
Lean audits the axioms used by the named results and their dependencies. The optional Lake project pins
mathlib and fetches precompiled dependencies for the imports across all proof files.
The combined `--with-lean` command includes this check.
[TaylorF2 application](https://github.com/xangma/diffgw/blob/main/formal/verification/WaveformDerivativeProof.lean) · [Axiom audit](https://github.com/xangma/diffgw/blob/main/formal/verification/AuditDerivativeProof.lean) · [mathlib cache documentation](https://github.com/leanprover-community/mathlib4/blob/fc4f59e577feb1a4956671bc04ac18aaaf8cd842/Cache/README.md)

```sh
python -S -m scripts.check_derivative_proof
```

With the `reference` extra installed, the first command checks the exact theorems and their index. The second prints the Lean input for the TaylorF2 proof group, including its axiom checks.

```sh
python -m scripts.check_waveform_lean
python -m scripts.check_waveform_lean --show-source taylorf2
```

To run the [IMRPhenomD](imrphenomd-intrinsic.md#lean-derivatives-near-the-joins)
and [IMRPhenomHM](imrphenomhm-waveform.md#lean-derivatives-near-the-mode-transitions)
checks near moving joins, use the archived Lean values and derivatives.
The following command needs pytest and at least one native backend.
It runs without a Lean installation. Install both backends to check both.

```sh
python -m pytest -q \
  tests/test_imrphenomd_waveform_math_reference.py::test_physical_join_jets \
  tests/test_lean_phenomhm_carrier.py::test_physical_hm_native \
  tests/test_lean_phenomhm_derivatives.py tests/test_lean_phenomhm_joins.py
```

The following command uses the same installation to check the
[Kerr interpolation and spin caps](imrphenomd-remnant-qnm.md#interpolation-boundaries-and-spin-caps),
[hard cutoff](imrphenomd-intrinsic.md#hard-cutoff-in-hz) and
[equal masses and mode support](imrphenomhm-waveform.md#equal-masses-and-mode-support).

```sh
python -m pytest -q \
  tests/test_imrphenomd_remnant_math_reference.py \
  tests/test_imrphenomd_waveform_math_reference.py \
  tests/test_phenomhm_boundaries_math_reference.py \
  -k 'kerr_knot or kerr_boundary or remnant_boundary or remnant_cap or remnant_switch_roundoff or hard_cutoff_neighbors or hm_boundaries'
```

To compare the checked-in expectations with fresh Lean output, run the fixture checker from a source checkout. The generators run with Lean and the Python standard library. After an intentional equation or test-case change, pass `--write` and review the diff. The physical calibration data are inputs to this operation.

```sh
PYTHONPATH=src python -S -m scripts.check_lean_test_vectors
```

To check only the Taylor carrier examples and derivative tables against freshly compiled Lean equations, run the Taylor exporter. It checks both phase conventions and the physical-coordinate conversions.

```sh
python -m scripts.lean_taylor_carriers --check-vectors
```

With the Python `reference` extra installed, you can evaluate the exported Taylor derivatives directly. This example returns the complex plus-polarization derivative with respect to the first component mass in solar masses, at fixed second mass, distance and frequency.

```python
from diffgw_reference.taylor_gradients import waveform

values, jac = waveform(
    {"mass1": 30, "mass2": 20, "distance": 100, "f": 45, "iota": "0.7"},
    axes=("mass1",),
    dps=80,
)
dh_plus_dm1 = jac["h_plus"]["mass1"]
```

To check the XAS calibration and its effect on the waveform using the
archived inputs, run the first command with the pinned Lean toolchain
and the CPU qualification dependencies. To reproduce the numerical inputs
and waveform derivatives directly from the [pinned APS file](imrphenomxas.md#author-fit-surface-cross-check),
run the second command. It checks the SHA-256 digest before translating
the selected expressions for Lean and needs only the Python standard
library and the pinned Lean toolchain.

```sh
python -m pytest -q --with-lean tests/test_lean_xas_assembly.py
python -S -m scripts.lean_xas_surfaces --asset /path/to/IMRPhenomXAS_Parameter_Space_Fits_Public_Release_Candidate.m
```

The separate `python -m scripts.phenomxas_author_samples /path/to/file.m`
command checks the older value-only samples used for the neighboring-point
cross-check. It requires the reference dependencies.

To check one family in the CPU qualification environment, choose its command.

```sh
python -m scripts.lean_phenomd_authority --native all
python -m scripts.lean_xas_hm_authority
python -m scripts.lean_phenomhm_carrier --native all
python -m scripts.lean_taylor_carriers --native all
```

## Catalog by waveform

Each table links component IDs to the declarations in the checked-in source.
The *Exact relations* column counts the catalog theorems that explicitly name
that ID for this model. A dash means there is no such entry.

In 0.1.0 and both release candidates, the 88 catalog theorems name 90 distinct component IDs.
The [family index](https://github.com/xangma/diffgw/blob/main/src/diffgw_core/waveform_definitions/lean_evidence.json)
supplies 86 theorems. The [TaylorF2 catalog entry](#lean-taylorf2-theorems)
also includes one of the three 1PN checks and the frequency derivative of
the restricted amplitude. The [derivative audit](https://github.com/xangma/diffgw/blob/main/formal/verification/AuditDerivativeProof.lean)
covers additional results about whole expressions and parameter paths.

<!-- BEGIN GENERATED LEAN THEOREMS -->

<a id="lean-taylorf2"></a>

## TaylorF2 nonspinning reference

[Model specification](taylorf2.md)

| Component ID | Lean declaration | Exact relations |
| --- | --- | --- |
| `tf2.ns35.phi0.v1` | [`TaylorCarrierAuthority.phi0`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L33) | [1](#lean-taylorf2-theorems) |
| `tf2.ns35.phi2.v1` | [`TaylorCarrierAuthority.phi2`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L34) | [2](#lean-taylorf2-theorems) |
| `tf2.ns35.phi3.v1` | [`TaylorCarrierAuthority.phi3`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L35) | [1](#lean-taylorf2-theorems) |
| `tf2.ns35.phi4.v1` | [`TaylorCarrierAuthority.phi4`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L36) | [1](#lean-taylorf2-theorems) |
| `tf2.ns35.phi5.v1` | [`TaylorCarrierAuthority.phi5`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L37) | [1](#lean-taylorf2-theorems) |
| `tf2.ns35.phi5_log.v1` | [`TaylorCarrierAuthority.phi5Log`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L38) | [2](#lean-taylorf2-theorems) |
| `tf2.ns35.phi6.v1` | [`TaylorCarrierAuthority.phi6`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L39) | [1](#lean-taylorf2-theorems) |
| `tf2.ns35.phi6_log.v1` | [`TaylorCarrierAuthority.phi6Log`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L43) | [1](#lean-taylorf2-theorems) |
| `tf2.ns35.phi7.v1` | [`TaylorCarrierAuthority.phi7`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L44) | [1](#lean-taylorf2-theorems) |
| `tf2.ns35.intrinsic_phase.v1` | [`PhysicalTaylorAuthority.circularPhase`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L60) | [8](#lean-taylorf2-theorems) |
| `tf2.ns35.paper_phase.v1` | [`PhysicalTaylorAuthority.circularPaperPhase`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L66) | [1](#lean-taylorf2-theorems) |
| `tf2.ns35.amplitude.v1` | [`TaylorCarrierAuthority.amplitude`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L18) | [1](#lean-taylorf2-theorems) |
| `tf2.ns35.polarizations.v1` | [`PhysicalTaylorAuthority.nsStrain`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L178) | — |
| `tf2.ns35.coalescence_phase.v1` | [`PhysicalTaylorAuthority.nsCoalescence`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L176) | — |
| `tf2.ns35.reference_phase.v1` | [`PhysicalTaylorAuthority.nsReference`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L177) | — |

<a id="lean-taylorf2-theorems"></a>

### Exact theorems

[TaylorF2.lean](https://github.com/xangma/diffgw/blob/main/formal/TaylorF2.lean) · [WaveformDerivativeProof.lean](https://github.com/xangma/diffgw/blob/main/formal/verification/WaveformDerivativeProof.lean) · [TaylorF2Family.lean](https://github.com/xangma/diffgw/blob/main/formal/TaylorF2Family.lean)

| Theorem and components | Proved relation | Domain and assumptions |
| --- | --- | --- |
| [`TaylorF2.reference_phi2`](https://github.com/xangma/diffgw/blob/main/scripts/check_taylorf2_lean.py)<br>`tf2.ns35.phi2.v1` | 1PN phase coefficient from orbital energy and flux | all symmetric mass ratios in a characteristic-zero field |
| [`WaveformDerivativeProof.taylorAmplitude_frequency`](https://github.com/xangma/diffgw/blob/main/formal/verification/WaveformDerivativeProof.lean)<br>`tf2.ns35.amplitude.v1` | The exported frequency derivative of the restricted amplitude A is −7A/(6f). | positive frequency with fixed positive symmetric mass ratio, total mass and distance |
| [`TaylorF2Family.nonspinningBalance0`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.ns35.intrinsic_phase.v1`, `tf2.ns35.phi0.v1` | Energy-flux balance of the actual intrinsic phase at relative v^0, Buonanno et al. (0907.0700v1) Eqs. (3.1–3.3, 3.14–3.18). | Positive v and 0<eta<=1/4. The SPA curvature acts on formal log-polynomial coefficients. |
| [`TaylorF2Family.nonspinningBalance1`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.ns35.intrinsic_phase.v1` | Energy-flux balance of the actual intrinsic phase at relative v^1, Buonanno et al. (0907.0700v1) Eqs. (3.1–3.3, 3.14–3.18). | Positive v and 0<eta<=1/4. The SPA curvature acts on formal log-polynomial coefficients. |
| [`TaylorF2Family.nonspinningBalance2`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.ns35.intrinsic_phase.v1`, `tf2.ns35.phi2.v1` | Energy-flux balance of the actual intrinsic phase at relative v^2, Buonanno et al. (0907.0700v1) Eqs. (3.1–3.3, 3.14–3.18). | Positive v and 0<eta<=1/4. The SPA curvature acts on formal log-polynomial coefficients. |
| [`TaylorF2Family.nonspinningBalance3`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.ns35.intrinsic_phase.v1`, `tf2.ns35.phi3.v1` | Energy-flux balance of the actual intrinsic phase at relative v^3, Buonanno et al. (0907.0700v1) Eqs. (3.1–3.3, 3.14–3.18). | Positive v and 0<eta<=1/4. The SPA curvature acts on formal log-polynomial coefficients. |
| [`TaylorF2Family.nonspinningBalance4`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.ns35.intrinsic_phase.v1`, `tf2.ns35.phi4.v1` | Energy-flux balance of the actual intrinsic phase at relative v^4, Buonanno et al. (0907.0700v1) Eqs. (3.1–3.3, 3.14–3.18). | Positive v and 0<eta<=1/4. The SPA curvature acts on formal log-polynomial coefficients. |
| [`TaylorF2Family.nonspinningBalance5`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.ns35.intrinsic_phase.v1`, `tf2.ns35.phi5_log.v1` | Energy-flux balance of the actual intrinsic phase at relative v^5, Buonanno et al. (0907.0700v1) Eqs. (3.1–3.3, 3.14–3.18). | Positive v and 0<eta<=1/4. The SPA curvature acts on formal log-polynomial coefficients. |
| [`TaylorF2Family.nonspinningBalance6`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.ns35.intrinsic_phase.v1`, `tf2.ns35.phi6.v1`, `tf2.ns35.phi6_log.v1` | Energy-flux balance of the actual intrinsic phase at relative v^6, Buonanno et al. (0907.0700v1) Eqs. (3.1–3.3, 3.14–3.18). | Positive v and 0<eta<=1/4. The SPA curvature acts on formal log-polynomial coefficients. |
| [`TaylorF2Family.nonspinningBalance7`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.ns35.intrinsic_phase.v1`, `tf2.ns35.phi7.v1` | Energy-flux balance of the actual intrinsic phase at relative v^7, Buonanno et al. (0907.0700v1) Eqs. (3.1–3.3, 3.14–3.18). | Positive v and 0<eta<=1/4. The SPA curvature acts on formal log-polynomial coefficients. |
| [`TaylorF2Family.nonspinningPhaseGauge`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.ns35.phi5.v1`, `tf2.ns35.phi5_log.v1`, `tf2.ns35.paper_phase.v1` | Logarithm coefficient and complete paper-to-carrier gauge shift, Buonanno Eq. (3.18) at v_lso=1/sqrt(6). | Positive v and eta with log(v_lso)=-(ln 2+ln 3)/2. |

<a id="lean-taylorf2-eccentric"></a>

## TaylorF2_Eccentric nonspinning low-e slice

[Model specification](taylorf2-eccentric.md)

| Component ID | Lean declaration | Exact relations |
| --- | --- | --- |
| `tf2.ns35.phi0.v1` | [`TaylorCarrierAuthority.phi0`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L33) | — |
| `tf2.ns35.phi2.v1` | [`TaylorCarrierAuthority.phi2`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L34) | — |
| `tf2.ns35.phi3.v1` | [`TaylorCarrierAuthority.phi3`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L35) | — |
| `tf2.ns35.phi4.v1` | [`TaylorCarrierAuthority.phi4`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L36) | — |
| `tf2.ns35.phi5.v1` | [`TaylorCarrierAuthority.phi5`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L37) | — |
| `tf2.ns35.phi5_log.v1` | [`TaylorCarrierAuthority.phi5Log`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L38) | — |
| `tf2.ns35.phi6.v1` | [`TaylorCarrierAuthority.phi6`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L39) | — |
| `tf2.ns35.phi6_log.v1` | [`TaylorCarrierAuthority.phi6Log`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L43) | — |
| `tf2.ns35.phi7.v1` | [`TaylorCarrierAuthority.phi7`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L44) | — |
| `tf2.ns35.intrinsic_phase.v1` | [`PhysicalTaylorAuthority.circularPhase`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L60) | — |
| `tf2.ns35.amplitude.v1` | [`TaylorCarrierAuthority.amplitude`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L18) | — |
| `tf2.ns35.polarizations.v1` | [`PhysicalTaylorAuthority.nsStrain`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L178) | — |
| `tf2.ns35.reference_phase.v1` | [`PhysicalTaylorAuthority.nsReference`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L177) | — |
| `tf2.ecc.paper_phase.v1` | [`EccentricAuthority.phase`](https://github.com/xangma/diffgw/blob/main/formal/EccentricAuthority.lean#L44) | [5](#lean-taylorf2-eccentric-theorems) |
| `tf2.ecc.reference_phase.v1` | [`PhysicalTaylorAuthority.eccentricReference`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L129) | — |
| `tf2.ecc.polarizations.v1` | [`PhysicalTaylorAuthority.eccentricStrain`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L133) | — |

<a id="lean-taylorf2-eccentric-theorems"></a>

### Exact theorems

[TaylorF2Family.lean](https://github.com/xangma/diffgw/blob/main/formal/TaylorF2Family.lean)

| Theorem and components | Proved relation | Domain and assumptions |
| --- | --- | --- |
| [`TaylorF2Family.eccentricClock1PN`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.ecc.paper_phase.v1` | The derivative of the O(e0²) Fourier phase through relative 1PN gives the independently integrated time to coalescence (Moore et al. 1605.00304v2, Eqs. 4.19a–b, 6.26). | s=v^(1/3)>0, u=v0^(1/3)>0, 0<eta<=1/4, fixed reference eccentricity and frequency. The common Newtonian time and s^-19 factors are removed. The catalog scope has q<=2 and 0<e0<=0.1. |
| [`TaylorF2Family.eccentricClockOrder3`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.ecc.paper_phase.v1` | Complete relative 3/2 PN increment of the O(e0²) second-harmonic phase from the independently integrated TaylorT2 clock (Moore et al. 1605.00304v2, Eqs. 6.5b, 6.7a–b, 6.26). | Positive s=v^(1/3), u=v0^(1/3), 0<eta<=1/4 and fixed e0,v0. ls and lu denote their natural logarithms. The common Newtonian time and s^-19 factors are removed. The catalog scope has q<=2 and 0<e0<=0.1. |
| [`TaylorF2Family.eccentricClockOrder4`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.ecc.paper_phase.v1` | Complete relative 4/2 PN increment of the O(e0²) second-harmonic phase from the independently integrated TaylorT2 clock (Moore et al. 1605.00304v2, Eqs. 6.5b, 6.7a–b, 6.26). | Positive s=v^(1/3), u=v0^(1/3), 0<eta<=1/4 and fixed e0,v0. ls and lu denote their natural logarithms. The common Newtonian time and s^-19 factors are removed. The catalog scope has q<=2 and 0<e0<=0.1. |
| [`TaylorF2Family.eccentricClockOrder5`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.ecc.paper_phase.v1` | Complete relative 5/2 PN increment of the O(e0²) second-harmonic phase from the independently integrated TaylorT2 clock (Moore et al. 1605.00304v2, Eqs. 6.5b, 6.7a–b, 6.26). | Positive s=v^(1/3), u=v0^(1/3), 0<eta<=1/4 and fixed e0,v0. ls and lu denote their natural logarithms. The common Newtonian time and s^-19 factors are removed. The catalog scope has q<=2 and 0<e0<=0.1. |
| [`TaylorF2Family.eccentricClockOrder6`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.ecc.paper_phase.v1` | Complete relative 6/2 PN increment of the O(e0²) second-harmonic phase from the independently integrated TaylorT2 clock (Moore et al. 1605.00304v2, Eqs. 6.5b, 6.7a–b, 6.26). | Positive s=v^(1/3), u=v0^(1/3), 0<eta<=1/4 and fixed e0,v0. ls and lu denote their natural logarithms. The common Newtonian time and s^-19 factors are removed. The catalog scope has q<=2 and 0<e0<=0.1. |

<a id="lean-taylorf2-hm"></a>

## TaylorF2_HM leading eight-mode carrier

[Model specification](taylorf2-hm.md)

| Component ID | Lean declaration | Exact relations |
| --- | --- | --- |
| `tf2.hm.ratio_22.v1` | [`ExistingAuthority.ratio22`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L44) | [1](#lean-taylorf2-hm-theorems) |
| `tf2.hm.ratio_21.v1` | [`ExistingAuthority.ratio21`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L42) | [1](#lean-taylorf2-hm-theorems) |
| `tf2.hm.ratio_31.v1` | [`ExistingAuthority.ratio31`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L46) | [1](#lean-taylorf2-hm-theorems) |
| `tf2.hm.ratio_32.v1` | [`ExistingAuthority.ratio32`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L48) | [1](#lean-taylorf2-hm-theorems) |
| `tf2.hm.ratio_33.v1` | [`ExistingAuthority.ratio33`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L50) | [1](#lean-taylorf2-hm-theorems) |
| `tf2.hm.ratio_42.v1` | [`ExistingAuthority.ratio42`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L52) | [1](#lean-taylorf2-hm-theorems) |
| `tf2.hm.ratio_43.v1` | [`ExistingAuthority.ratio43`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L54) | [1](#lean-taylorf2-hm-theorems) |
| `tf2.hm.ratio_44.v1` | [`ExistingAuthority.ratio44`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L56) | [1](#lean-taylorf2-hm-theorems) |
| `tf2.hm.projection_22.v1` | [`ExistingAuthority.projection22`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L45) | [1](#lean-taylorf2-hm-theorems) |
| `tf2.hm.projection_21.v1` | [`ExistingAuthority.projection21`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L43) | [1](#lean-taylorf2-hm-theorems) |
| `tf2.hm.projection_31.v1` | [`ExistingAuthority.projection31`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L47) | [1](#lean-taylorf2-hm-theorems) |
| `tf2.hm.projection_32.v1` | [`ExistingAuthority.projection32`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L49) | [1](#lean-taylorf2-hm-theorems) |
| `tf2.hm.projection_33.v1` | [`ExistingAuthority.projection33`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L51) | [1](#lean-taylorf2-hm-theorems) |
| `tf2.hm.projection_42.v1` | [`ExistingAuthority.projection42`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L53) | [1](#lean-taylorf2-hm-theorems) |
| `tf2.hm.projection_43.v1` | [`ExistingAuthority.projection43`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L55) | [1](#lean-taylorf2-hm-theorems) |
| `tf2.hm.projection_44.v1` | [`ExistingAuthority.projection44`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L57) | [1](#lean-taylorf2-hm-theorems) |
| `tf2.hm.mode_phase.v1` | [`PhysicalTaylorAuthority.harmonicPhase`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L139) | — |
| `tf2.hm.polarizations.v1` | [`PhysicalTaylorAuthority.higherModes`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L172) | — |
| `tf2.hm.cutoff_frequency.v1` | [`TaylorCarrierAuthority.modeCutoff`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L99) | — |

<a id="lean-taylorf2-hm-theorems"></a>

### Exact theorems

[TaylorF2Family.lean](https://github.com/xangma/diffgw/blob/main/formal/TaylorF2Family.lean)

| Theorem and components | Proved relation | Domain and assumptions |
| --- | --- | --- |
| [`TaylorF2Family.leadingMode21`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.hm.ratio_21.v1`, `tf2.hm.ratio_22.v1` | Signed leading carrier ratio for (2,1) at observed frequency from Mishra et al. 1601.05588v1, Eqs. 11, 12a–h, against the Mezzasoma–Yunes 2203.15934v1, Eqs. 20–21, 30 construction. | v>0, signed mass difference delta. r2,r3 are positive sixth roots of 2,3 and r5,r7 are positive square roots of 5,7 in the real leading carrier convention. |
| [`TaylorF2Family.leadingMode31`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.hm.ratio_31.v1` | Signed leading carrier ratio for (3,1) at observed frequency from Mishra et al. 1601.05588v1, Eqs. 11, 12a–h, against the Mezzasoma–Yunes 2203.15934v1, Eqs. 20–21, 30 construction. | v>0, signed mass difference delta. r2,r3 are positive sixth roots of 2,3 and r5,r7 are positive square roots of 5,7 in the real leading carrier convention. |
| [`TaylorF2Family.leadingMode32`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.hm.ratio_32.v1` | Signed leading carrier ratio for (3,2) at observed frequency from Mishra et al. 1601.05588v1, Eqs. 11, 12a–h, against the Mezzasoma–Yunes 2203.15934v1, Eqs. 20–21, 30 construction. | v>0, signed mass difference delta. r2,r3 are positive sixth roots of 2,3 and r5,r7 are positive square roots of 5,7 in the real leading carrier convention. |
| [`TaylorF2Family.leadingMode33`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.hm.ratio_33.v1` | Signed leading carrier ratio for (3,3) at observed frequency from Mishra et al. 1601.05588v1, Eqs. 11, 12a–h, against the Mezzasoma–Yunes 2203.15934v1, Eqs. 20–21, 30 construction. | v>0, signed mass difference delta. r2,r3 are positive sixth roots of 2,3 and r5,r7 are positive square roots of 5,7 in the real leading carrier convention. |
| [`TaylorF2Family.leadingMode42`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.hm.ratio_42.v1` | Signed leading carrier ratio for (4,2) at observed frequency from Mishra et al. 1601.05588v1, Eqs. 11, 12a–h, against the Mezzasoma–Yunes 2203.15934v1, Eqs. 20–21, 30 construction. | v>0, signed mass difference delta. r2,r3 are positive sixth roots of 2,3 and r5,r7 are positive square roots of 5,7 in the real leading carrier convention. |
| [`TaylorF2Family.leadingMode43`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.hm.ratio_43.v1` | Signed leading carrier ratio for (4,3) at observed frequency from Mishra et al. 1601.05588v1, Eqs. 11, 12a–h, against the Mezzasoma–Yunes 2203.15934v1, Eqs. 20–21, 30 construction. | v>0, signed mass difference delta. r2,r3 are positive sixth roots of 2,3 and r5,r7 are positive square roots of 5,7 in the real leading carrier convention. |
| [`TaylorF2Family.leadingMode44`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.hm.ratio_44.v1` | Signed leading carrier ratio for (4,4) at observed frequency from Mishra et al. 1601.05588v1, Eqs. 11, 12a–h, against the Mezzasoma–Yunes 2203.15934v1, Eqs. 20–21, 30 construction. | v>0, signed mass difference delta. r2,r3 are positive sixth roots of 2,3 and r5,r7 are positive square roots of 5,7 in the real leading carrier convention. |
| [`TaylorF2Family.projection22`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.hm.projection_22.v1` | Both signed (2,±2) projection factors from García-Quirós et al. 2001.10914v1 Eqs. 2, 4–9 and the independent finite sum of Arun et al. 0810.5336v1, Eqs. 4.2–4.3. | c=cos(iota/2), s=sin(iota/2), real iota and azimuth. The common positive harmonic normalization and exp(-i m phi0) are removed, as is i in the cross factor. |
| [`TaylorF2Family.projection21`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.hm.projection_21.v1` | Both signed (2,±1) projection factors from García-Quirós et al. 2001.10914v1 Eqs. 2, 4–9 and the independent finite sum of Arun et al. 0810.5336v1, Eqs. 4.2–4.3. | c=cos(iota/2), s=sin(iota/2), real iota and azimuth. The common positive harmonic normalization and exp(-i m phi0) are removed, as is i in the cross factor. |
| [`TaylorF2Family.projection31`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.hm.projection_31.v1` | Both signed (3,±1) projection factors from García-Quirós et al. 2001.10914v1 Eqs. 2, 4–9 and the independent finite sum of Arun et al. 0810.5336v1, Eqs. 4.2–4.3. | c=cos(iota/2), s=sin(iota/2), real iota and azimuth. The common positive harmonic normalization and exp(-i m phi0) are removed, as is i in the cross factor. |
| [`TaylorF2Family.projection32`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.hm.projection_32.v1` | Both signed (3,±2) projection factors from García-Quirós et al. 2001.10914v1 Eqs. 2, 4–9 and the independent finite sum of Arun et al. 0810.5336v1, Eqs. 4.2–4.3. | c=cos(iota/2), s=sin(iota/2), real iota and azimuth. The common positive harmonic normalization and exp(-i m phi0) are removed, as is i in the cross factor. |
| [`TaylorF2Family.projection33`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.hm.projection_33.v1` | Both signed (3,±3) projection factors from García-Quirós et al. 2001.10914v1 Eqs. 2, 4–9 and the independent finite sum of Arun et al. 0810.5336v1, Eqs. 4.2–4.3. | c=cos(iota/2), s=sin(iota/2), real iota and azimuth. The common positive harmonic normalization and exp(-i m phi0) are removed, as is i in the cross factor. |
| [`TaylorF2Family.projection42`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.hm.projection_42.v1` | Both signed (4,±2) projection factors from García-Quirós et al. 2001.10914v1 Eqs. 2, 4–9 and the independent finite sum of Arun et al. 0810.5336v1, Eqs. 4.2–4.3. | c=cos(iota/2), s=sin(iota/2), real iota and azimuth. The common positive harmonic normalization and exp(-i m phi0) are removed, as is i in the cross factor. |
| [`TaylorF2Family.projection43`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.hm.projection_43.v1` | Both signed (4,±3) projection factors from García-Quirós et al. 2001.10914v1 Eqs. 2, 4–9 and the independent finite sum of Arun et al. 0810.5336v1, Eqs. 4.2–4.3. | c=cos(iota/2), s=sin(iota/2), real iota and azimuth. The common positive harmonic normalization and exp(-i m phi0) are removed, as is i in the cross factor. |
| [`TaylorF2Family.projection44`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.hm.projection_44.v1` | Both signed (4,±4) projection factors from García-Quirós et al. 2001.10914v1 Eqs. 2, 4–9 and the independent finite sum of Arun et al. 0810.5336v1, Eqs. 4.2–4.3. | c=cos(iota/2), s=sin(iota/2), real iota and azimuth. The common positive harmonic normalization and exp(-i m phi0) are removed, as is i in the cross factor. |

<a id="lean-imrphenomd"></a>

## IMRPhenomD aligned-spin dominant harmonic

[Model specification](imrphenomd-intrinsic.md)

| Component ID | Lean declaration | Exact relations |
| --- | --- | --- |
| `phenomd.amp.fit.rho1.v1` | [`PhenomDAuthority.rho1Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L134) | [1](#lean-imrphenomd-theorems) |
| `phenomd.amp.fit.rho2.v1` | [`PhenomDAuthority.rho2Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L135) | [1](#lean-imrphenomd-theorems) |
| `phenomd.amp.fit.rho3.v1` | [`PhenomDAuthority.rho3Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L136) | [1](#lean-imrphenomd-theorems) |
| `phenomd.amp.fit.v2.v1` | [`PhenomDAuthority.v2Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L137) | [1](#lean-imrphenomd-theorems) |
| `phenomd.amp.fit.gamma1.v1` | [`PhenomDAuthority.gamma1Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L138) | [1](#lean-imrphenomd-theorems) |
| `phenomd.amp.fit.gamma2.v1` | [`PhenomDAuthority.gamma2Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L139) | [1](#lean-imrphenomd-theorems) |
| `phenomd.amp.fit.gamma3.v1` | [`PhenomDAuthority.gamma3Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L140) | [1](#lean-imrphenomd-theorems) |
| `phenomd.amp.spin_coordinates.v1` | [`PhenomDAuthority.coordinates`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L164) | — |
| `phenomd.amp.pn.v1` | [`PhenomDAuthority.amplitudePN`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L177) | — |
| `phenomd.amp.inspiral.v1` | [`PhenomDAuthority.amplitudeInspiral`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L200) | — |
| `phenomd.amp.merger_ringdown.v1` | [`PhenomDAuthority.amplitudeMR`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L206) | — |
| `phenomd.amp.peak.v1` | [`PhenomDAuthority.amplitudePeak`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L214) | — |
| `phenomd.amp.intermediate.v1` | [`PhenomFamilies.PhenomDQuartic`](https://github.com/xangma/diffgw/blob/main/formal/PhenomFamilies.lean#L13) | [1](#lean-imrphenomd-theorems) |
| `phenomd.phase.fit.sigma1.v1` | [`PhenomDAuthority.sigma1Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L141) | [1](#lean-imrphenomd-theorems) |
| `phenomd.phase.fit.sigma2.v1` | [`PhenomDAuthority.sigma2Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L142) | [1](#lean-imrphenomd-theorems) |
| `phenomd.phase.fit.sigma3.v1` | [`PhenomDAuthority.sigma3Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L143) | [1](#lean-imrphenomd-theorems) |
| `phenomd.phase.fit.sigma4.v1` | [`PhenomDAuthority.sigma4Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L144) | [1](#lean-imrphenomd-theorems) |
| `phenomd.phase.fit.beta1.v1` | [`PhenomDAuthority.beta1Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L145) | [1](#lean-imrphenomd-theorems) |
| `phenomd.phase.fit.beta2.v1` | [`PhenomDAuthority.beta2Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L146) | [1](#lean-imrphenomd-theorems) |
| `phenomd.phase.fit.beta3.v1` | [`PhenomDAuthority.beta3Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L147) | [1](#lean-imrphenomd-theorems) |
| `phenomd.phase.fit.alpha1.v1` | [`PhenomDAuthority.alpha1Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L148) | [1](#lean-imrphenomd-theorems) |
| `phenomd.phase.fit.alpha2.v1` | [`PhenomDAuthority.alpha2Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L149) | [1](#lean-imrphenomd-theorems) |
| `phenomd.phase.fit.alpha3.v1` | [`PhenomDAuthority.alpha3Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L150) | [1](#lean-imrphenomd-theorems) |
| `phenomd.phase.fit.alpha4.v1` | [`PhenomDAuthority.alpha4Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L151) | [1](#lean-imrphenomd-theorems) |
| `phenomd.phase.fit.alpha5.v1` | [`PhenomDAuthority.alpha5Fit`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L152) | [1](#lean-imrphenomd-theorems) |
| `phenomd.phase.pn.v1` | [`PhenomDAuthority.phasePN`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L264) | — |
| `phenomd.phase.inspiral.v1` | [`PhenomDAuthority.phaseInspiral`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L274) | — |
| `phenomd.phase.intermediate.v1` | [`PhenomDAuthority.phaseIntermediate`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L280) | — |
| `phenomd.phase.merger_ringdown.v1` | [`PhenomDAuthority.phaseMR`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L284) | — |
| `phenomd.phase.joins.v1` | [`PhenomFamilies.PhenomDPhaseJoins`](https://github.com/xangma/diffgw/blob/main/formal/PhenomFamilies.lean#L23) | [1](#lean-imrphenomd-theorems) |
| `phenomd.phase.frontend_gauge.v1` | [`PhenomDAuthority.peakGauge`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L304) | — |
| `phenomd.remnant.coordinates.v1` | [`PhenomDAuthority.remnantCoordinates`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L483) | — |
| `phenomd.remnant.spin.v1` | [`PhenomDAuthority.finalSpin`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L313) | — |
| `phenomd.remnant.energy.v1` | [`PhenomDAuthority.radiated`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L322) | — |
| `phenomd.remnant.mass.v1` | [`PhenomDAuthority.finalMass`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L327) | — |
| `phenomd.qnm.total_mass_scaling.v1` | [`PhenomDAuthority.qnmTotalMass`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L330) | — |
| `phenomd.qnm.natural_cubic_compatibility.v1` | [`PhenomDAuthority.naturalCubic`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L378) | — |
| `phenomd.waveform.physical_scale.v1` | [`PhenomDAuthority.physicalScale`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L522) | — |
| `phenomd.waveform.phase_adapter.v1` | [`PhenomDAuthority.phaseAdapter`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L529) | — |
| `phenomd.waveform.polarizations.v1` | [`PhenomDAuthority.polarizations`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L537) | — |
| `phenomd.waveform.default_cutoff.v1` | [`PhenomDAuthority.withinCutoff`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L544) | — |
| `phenomd.waveform.polarization_derivatives.v1` | [`PhenomDAuthority.polarizationDerivative`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L565) | — |
| `phenomd.intrinsic.remnant_qnm.v1` | [`PhenomDAuthority.remnantQNM`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L498) | — |
| `phenomd.intrinsic.polarizations.v1` | [`PhenomDAuthority.intrinsicWaveform`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L568) | — |
| `phenomd.intrinsic.derivatives.v1` | [`PhenomDAuthority.intrinsicDerivative`](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean#L576) | — |

<a id="lean-imrphenomd-theorems"></a>

### Exact theorems

[PhenomFamilies.lean](https://github.com/xangma/diffgw/blob/main/formal/PhenomFamilies.lean) · [PhenomDAuthority.lean](https://github.com/xangma/diffgw/blob/main/formal/PhenomDAuthority.lean)

| Theorem and components | Proved relation | Domain and assumptions |
| --- | --- | --- |
| [`PhenomFamilies.reference_D_amplitude_quartic`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenom_families.py)<br>`phenomd.amp.intermediate.v1` | Scaled intermediate-amplitude quartic from intermediate_expr satisfies all three values and both endpoint slopes of Khan et al. Eqs. (21)–(26). | Distinct joins with arbitrary supplied amplitudes and slopes, including the fitted midpoint. |
| [`PhenomFamilies.reference_D_intrinsic_phase_joins`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenom_families.py)<br>`phenomd.phase.joins.v1` | Both joins from phase_pieces match the intrinsic phase and its Mf derivative at 0.018 and f_RD/2. The intermediate and merger-ringdown expressions use the 1/eta normalization of Khan et al. PDF Eqs. (14), (16), (35). | Nonzero symmetric mass ratio, ordered joins, supplied ringdown frequency and differentiable branch shapes. Fits enter through those shapes. The frontend applies its phase/time gauge downstream. |
| [`PhenomDAuthority.reference_rho1`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.amp.fit.rho1.v1` | The live rho1 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_rho2`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.amp.fit.rho2.v1` | The live rho2 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_rho3`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.amp.fit.rho3.v1` | The live rho3 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_v2`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.amp.fit.v2.v1` | The live v2 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_gamma1`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.amp.fit.gamma1.v1` | The live gamma1 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_gamma2`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.amp.fit.gamma2.v1` | The live gamma2 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_gamma3`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.amp.fit.gamma3.v1` | The live gamma3 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_sigma1`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.phase.fit.sigma1.v1` | The live sigma1 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_sigma2`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.phase.fit.sigma2.v1` | The live sigma2 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_sigma3`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.phase.fit.sigma3.v1` | The live sigma3 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_sigma4`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.phase.fit.sigma4.v1` | The live sigma4 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_beta1`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.phase.fit.beta1.v1` | The live beta1 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_beta2`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.phase.fit.beta2.v1` | The live beta2 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_beta3`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.phase.fit.beta3.v1` | The live beta3 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_alpha1`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.phase.fit.alpha1.v1` | The live alpha1 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_alpha2`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.phase.fit.alpha2.v1` | The live alpha2 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_alpha3`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.phase.fit.alpha3.v1` | The live alpha3 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_alpha4`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.phase.fit.alpha4.v1` | The live alpha4 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |
| [`PhenomDAuthority.reference_alpha5`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenomd_authority.py)<br>`phenomd.phase.fit.alpha5.v1` | The live alpha5 polynomial equals Khan Table V and Eq. (31). | All rational symmetric mass ratios and unscaled reduced spins. |

<a id="lean-imrphenomhm"></a>

## IMRPhenomHM published-calibration D-carrier composition

[Model specification](imrphenomhm-waveform.md)

| Component ID | Lean declaration | Exact relations |
| --- | --- | --- |
| `hm.waveform.independent_published.v1` | [`PhenomHMCarrier.legacyPolarizations`](https://github.com/xangma/diffgw/blob/main/formal/PhenomHMCarrier.lean#L372) | [1](#lean-imrphenomhm-theorems) |
| `hm.waveform.independent_published_derivatives.v1` | [`PhenomHMCarrier.legacyDerivatives`](https://github.com/xangma/diffgw/blob/main/formal/PhenomHMCarrier.lean#L374) | — |
| `hm.waveform.orbital_reference.polarizations.v1` | [`PhenomHMCarrier.orbitalPolarizations`](https://github.com/xangma/diffgw/blob/main/formal/PhenomHMCarrier.lean#L376) | — |
| `hm.waveform.orbital_reference.derivatives.v1` | [`PhenomHMCarrier.orbitalDerivatives`](https://github.com/xangma/diffgw/blob/main/formal/PhenomHMCarrier.lean#L378) | — |
| `hm.waveform.orbital_reference.covariance.v1` | [`PhenomHMCarrier.orbitalCovariance`](https://github.com/xangma/diffgw/blob/main/formal/PhenomHMCarrier.lean#L388) | — |
| `hm.waveform.spa_sxs.polarizations.v1` | [`PhenomHMCarrier.spaPolarizations`](https://github.com/xangma/diffgw/blob/main/formal/PhenomHMCarrier.lean#L380) | — |
| `hm.waveform.spa_sxs.derivatives.v1` | [`PhenomHMCarrier.spaDerivatives`](https://github.com/xangma/diffgw/blob/main/formal/PhenomHMCarrier.lean#L382) | — |

<a id="lean-imrphenomhm-theorems"></a>

### Exact theorems

[PhenomFamilies.lean](https://github.com/xangma/diffgw/blob/main/formal/PhenomFamilies.lean)

| Theorem and components | Proved relation | Domain and assumptions |
| --- | --- | --- |
| [`PhenomFamilies.reference_HM_frequency_maps`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenom_families.py)<br>`hm.waveform.independent_published.v1` | The SPA map, intermediate interpolation and two ringdown prescriptions satisfy London Eqs. (5) and (8). Both the symbolic and mpmath references evaluate this branch arithmetic. | Positive m, supplied positive QNM frequencies and f0 below mode ringdown. QNM inputs, mpmath roundoff, mode amplitudes and projection are outside the theorem. |

<a id="lean-imrphenomxas"></a>

## IMRPhenomXAS aligned-spin dominant harmonic

[Model specification](imrphenomxas.md)

| Component ID | Lean declaration | Exact relations |
| --- | --- | --- |
| `phenomxas.amp.intermediate.quartic.v1` | [`SourceCompositions.xasQuartic`](https://github.com/xangma/diffgw/blob/main/formal/SourceCompositions.lean#L14) | [3](#lean-imrphenomxas-theorems) |
| `phenomxas.amp.intermediate.newtonian_factor.v1` | [`SourceCompositions.xasNewtonian`](https://github.com/xangma/diffgw/blob/main/formal/SourceCompositions.lean#L10) | [2](#lean-imrphenomxas-theorems) |
| `phenomxas.amp.intermediate.collocation.v1` | [`PhenomFamilies.XASQuarticData`](https://github.com/xangma/diffgw/blob/main/formal/PhenomFamilies.lean#L58) | [2](#lean-imrphenomxas-theorems) |
| `phenomxas.amp.intermediate.constant_normalization.v1` | [`SourceCompositions.xasCarrier`](https://github.com/xangma/diffgw/blob/main/formal/SourceCompositions.lean#L15) | [2](#lean-imrphenomxas-theorems) |
| `phenomxas.amp.intermediate.fifth_order.v1` | [`SourceCompositions.xasQuintic`](https://github.com/xangma/diffgw/blob/main/formal/SourceCompositions.lean#L16) | [2](#lean-imrphenomxas-theorems) |
| `phenomxas.amp.intermediate.fifth_order_collocation.v1` | [`PhenomFamilies.XASQuinticData`](https://github.com/xangma/diffgw/blob/main/formal/PhenomFamilies.lean#L84) | [1](#lean-imrphenomxas-theorems) |
| `phenomxas.amp.inspiral.pn.v1` | [`PhenomXASHMAuthority.ampPN`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean) | — |
| `phenomxas.amp.inspiral.pseudo_pn.v1` | [`PhenomXASHMAuthority.ampPseudoPN`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean) | — |
| `phenomxas.amp.inspiral.collocation.v1` | [`PhenomXASHMAuthority.ampCollocation`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean#L249) | — |
| `phenomxas.amp.ringdown.lorentzian.v1` | [`PhenomXASHMAuthority.ringAmp`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean) | — |
| `phenomxas.amp.ringdown.peak_printed.v1` | [`PhenomXASHMAuthority.peakPrinted`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean#L259) | — |
| `phenomxas.amp.ringdown.peak_stationary.v1` | [`PhenomXASHMAuthority.peakStationary`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean#L260) | — |
| `phenomxas.phase.ringdown.ansatz.v1` | [`PhenomXASHMAuthority.ringPhase`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean) | — |
| `phenomxas.phase.ringdown.collocation.v1` | [`PhenomXASHMAuthority.ringPhaseCollocation`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean#L286) | — |
| `phenomxas.phase.intermediate.printed.v1` | [`PhenomXASHMAuthority.printedIntermediate`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean#L293) | — |
| `phenomxas.phase.intermediate.collocation.v1` | [`PhenomXASHMAuthority.intermediateCollocation`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean#L300) | — |
| `phenomxas.phase.intermediate.carrier_sign.v1` | [`PhenomXASHMAuthority.carrierIntermediate`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean#L294) | — |
| `phenomxas.phase.intermediate_ringdown.join.v1` | [`PhenomFamilies.PhenomXASJoin`](https://github.com/xangma/diffgw/blob/main/formal/PhenomFamilies.lean#L46) | [1](#lean-imrphenomxas-theorems) |
| `phenomxas.phase.inspiral.pn.v1` | [`PhenomXASHMAuthority.phasePN`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean) | — |
| `phenomxas.phase.inspiral.spin_tail_4pn.v1` | [`PhenomXASHMAuthority.spinTail`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean) | — |
| `phenomxas.phase.inspiral.pseudo_pn.v1` | [`PhenomXASHMAuthority.phasePseudoPN`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean) | — |
| `phenomxas.phase.inspiral.collocation.v1` | [`PhenomXASHMAuthority.inspCollocation`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean#L264) | — |
| `phenomxas.phase.inspiral.join.v1` | [`PhenomXASHMAuthority.inspJoin`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean#L276) | — |
| `phenomxas.waveform.branch_selection.v1` | [`PhenomXASHMAuthority.branch`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean) | — |
| `phenomxas.waveform.physical_scale.v1` | [`PhenomXASHMAuthority.spaScale`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean) | — |
| `phenomxas.waveform.phase_adapter.v1` | [`PhenomXASHMAuthority.phaseAdapter`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean) | — |
| `phenomxas.waveform.polarizations.v1` | [`PhenomXASHMAuthority.polarizations`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean) | — |
| `phenomxas.waveform.nonpositive_mask.v1` | [`PhenomXASHMAuthority.maskWaveform`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean#L311) | — |
| `phenomxas.waveform.extrinsic_derivatives.v1` | [`PhenomXASHMAuthority.extrinsic`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean) | — |
| `phenomxas.waveform.frequency_derivatives.v1` | [`PhenomXASHMAuthority.frequencyTangent`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean) | — |
| `phenomxas.waveform.mass_scaling.v1` | [`PhenomXASHMAuthority.massScaling`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean#L317) | — |
| `phenomxas.waveform.mass_derivatives.v1` | [`PhenomXASHMAuthority.massTangent`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean) | — |
| `phenomxas.waveform.intrinsic_composition_derivatives.v1` | [`PhenomXASHMAuthority.intrinsicTangent`](https://github.com/xangma/diffgw/blob/main/formal/PhenomXASHMAuthority.lean) | — |

<a id="lean-imrphenomxas-theorems"></a>

### Exact theorems

[PhenomFamilies.lean](https://github.com/xangma/diffgw/blob/main/formal/PhenomFamilies.lean)

| Theorem and components | Proved relation | Domain and assumptions |
| --- | --- | --- |
| [`PhenomFamilies.reference_XAS_affine_phase_join`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenom_families.py)<br>`phenomxas.phase.intermediate_ringdown.join.v1` | join_offsets matches the value and first derivative of the intermediate and affine-adjusted ringdown phase at their join (Pratten et al. Sec. VII, PDF Eqs. (7.6), (7.12)). | Supplied phase values and first derivatives at a common join. The composition receives its offsets as inputs. The branch derivatives are supplied. |
| [`PhenomFamilies.reference_XAS_paper_quartic_data`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenom_families.py)<br>`phenomxas.amp.intermediate.quartic.v1`, `phenomxas.amp.intermediate.newtonian_factor.v1`, `phenomxas.amp.intermediate.collocation.v1` | Physical paper quartic coefficient solve satisfies three amplitude values and both physical slopes, with the normalization differentiated in Mf. | Positive ordered endpoints and supplied nonzero node amplitudes and K. The paper variant uses the three positive-frequency Newtonian factors. |
| [`PhenomFamilies.reference_XAS_carrier_quartic_data`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenom_families.py)<br>`phenomxas.amp.intermediate.quartic.v1`, `phenomxas.amp.intermediate.constant_normalization.v1`, `phenomxas.amp.intermediate.collocation.v1` | Physical carrier quartic coefficient solve satisfies three amplitude values and both physical slopes, with the normalization differentiated in Mf. | Positive ordered endpoints and supplied nonzero node amplitudes and K. The paper variant uses the three positive-frequency Newtonian factors. |
| [`PhenomFamilies.reference_XAS_amplitude_normalizations`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenom_families.py)<br>`phenomxas.amp.intermediate.newtonian_factor.v1`, `phenomxas.amp.intermediate.quartic.v1`, `phenomxas.amp.intermediate.constant_normalization.v1`, `phenomxas.amp.intermediate.fifth_order.v1` | At any positive frequency f=r^6 the paper quartic and fifth-order amplitudes have numerator K/r^7, and the carrier quartic has numerator K. | Arbitrary coefficients and K with nonzero span and polynomial denominators at the evaluated frequencies. The fifth-order branch is reference-only. |
| [`PhenomFamilies.reference_XAS_paper_quintic_data`](https://github.com/xangma/diffgw/blob/main/scripts/lean_phenom_families.py)<br>`phenomxas.amp.intermediate.fifth_order.v1`, `phenomxas.amp.intermediate.fifth_order_collocation.v1` | The physical paper quintic solve reproduces four independently supplied denominator values and both endpoint slopes at arbitrary distinct interior nodes (Pratten et al. PDF Eqs. (6.7)–(6.13), Table I). | Ordered positive frequencies, nonzero K and node amplitudes. Node and slope data are supplied in normalized coordinates and converted to physical A and dA/d(Mf) before calling the live solve. Reference-only, with no fit accuracy claim. |

<a id="lean-kerrringdown220direct"></a>

## KerrRingdown direct-class physical-energy 220

[Model specification](kerr-ringdown-direct-class.md)

| Component ID | Lean declaration | Exact relations |
| --- | --- | --- |
| `kerr.direct220.qnm.v1` | [`DetectorAuthority.qnm220`](https://github.com/xangma/diffgw/blob/main/formal/DetectorAuthority.lean#L177) | — |
| `kerr.direct220.angular.v1` | [`DetectorAuthority.angular220`](https://github.com/xangma/diffgw/blob/main/formal/DetectorAuthority.lean#L135) | — |
| `kerr.direct220.energy_amplitude.v1` | [`SourceCompositions.kerrEnergy`](https://github.com/xangma/diffgw/blob/main/formal/SourceCompositions.lean#L62) | [1](#lean-kerrringdown220direct-theorems) |
| `kerr.direct220.causal_td_fd.v1` | [`SourceCompositions.causalMode`](https://github.com/xangma/diffgw/blob/main/formal/SourceCompositions.lean#L81) | [1](#lean-kerrringdown220direct-theorems) |

<a id="lean-kerrringdown220direct-theorems"></a>

### Exact theorems

[Radiation.lean](https://github.com/xangma/diffgw/blob/main/formal/Radiation.lean)

| Theorem and components | Proved relation | Domain and assumptions |
| --- | --- | --- |
| [`Radiation.finiteQEnergy`](https://github.com/xangma/diffgw/blob/main/scripts/lean_radiation.py)<br>`kerr.direct220.energy_amplitude.v1` | Squared single-mode amplitude integrates to the supplied energy fraction. | Positive distance and damping, with a unit angular norm, before the pair rescaling. |
| [`Radiation.causalPoles`](https://github.com/xangma/diffgw/blob/main/scripts/lean_radiation.py)<br>`kerr.direct220.causal_td_fd.v1` | The two Fourier poles reconstruct the real damped oscillator transfer function. | Nonzero pole denominators with supplied conjugate angular projections, unit amplitude and zero onset. |

<a id="lean-continuouswaveh1direct"></a>

## ContinuousWave H1 direct class

[Model specification](continuous-wave-direct-class.md)

| Component ID | Lean declaration | Exact relations |
| --- | --- | --- |
| `cw.direct_h1.amplitude.v1` | [`Radiation.triaxialAmplitude`](https://github.com/xangma/diffgw/blob/main/formal/Radiation.lean#L63) | [1](#lean-continuouswaveh1direct-theorems) |
| `cw.direct_h1.clock.v1` | [`DetectorAuthority.siderealClock`](https://github.com/xangma/diffgw/blob/main/formal/DetectorAuthority.lean#L16) | — |
| `cw.direct_h1.delay_phase.v1` | [`DetectorAuthority.delayPhase`](https://github.com/xangma/diffgw/blob/main/formal/DetectorAuthority.lean#L74) | [1](#lean-continuouswaveh1direct-theorems) |
| `cw.direct_h1.antenna.v1` | [`DetectorAuthority.antenna`](https://github.com/xangma/diffgw/blob/main/formal/DetectorAuthority.lean#L52) | — |
| `cw.direct_h1.strain.v1` | [`Radiation.helicityResponse`](https://github.com/xangma/diffgw/blob/main/formal/Radiation.lean#L58) | [1](#lean-continuouswaveh1direct-theorems) |
| `cw.direct_h1.site.v1` | [`DetectorAuthority.h1Survey`](https://github.com/xangma/diffgw/blob/main/formal/DetectorAuthority.lean#L27) | — |
| `cw.direct_h1.spindown.v1` | [`RadiationKernels.h1SpinStrain`](https://github.com/xangma/diffgw/blob/main/formal/RadiationKernels.lean#L55) | [1](#lean-continuouswaveh1direct-theorems) |

<a id="lean-continuouswaveh1direct-theorems"></a>

### Exact theorems

[Radiation.lean](https://github.com/xangma/diffgw/blob/main/formal/Radiation.lean)

| Theorem and components | Proved relation | Domain and assumptions |
| --- | --- | --- |
| [`Radiation.triaxialAmplitudeSI`](https://github.com/xangma/diffgw/blob/main/scripts/lean_radiation.py)<br>`cw.direct_h1.amplitude.v1` | The intrinsic 2f amplitude agrees with the difference of principal moments in JKS Eqs. (23–24). | Principal-axis rotator, supplied GW frequency twice the rotation frequency, positive SI distance. |
| [`Radiation.roemerTaylorRemainder`](https://github.com/xangma/diffgw/blob/main/scripts/lean_radiation.py)<br>`cw.direct_h1.delay_phase.v1`, `cw.direct_h1.spindown.v1` | The first-order Roemer phase has the exact remainder of the delayed cubic phase. | Supplied delay, two frequency derivatives and a GW phase origin. This identity compares the two phase laws. |
| [`Radiation.detectorHelicities`](https://github.com/xangma/diffgw/blob/main/scripts/lean_radiation.py)<br>`cw.direct_h1.strain.v1` | The detector strain equals the sum of the two circular polarization responses. | Arbitrary supplied beam patterns, phase quadratures and inclination cosine. |

<a id="lean-memorywaveform22direct"></a>

## MemoryWaveform direct-class dominant-pair memory

[Model specification](memory-dominant-22-direct-class.md)

| Component ID | Lean declaration | Exact relations |
| --- | --- | --- |
| `memory.dominant_22.v1` | [`Radiation.memoryMultipoles`](https://github.com/xangma/diffgw/blob/main/formal/Radiation.lean#L68) | [2](#lean-memorywaveform22direct-theorems) |
| `memory.sampled_flux.v1` | [`ExistingAuthority.sampledFlux`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L80) | [1](#lean-memorywaveform22direct-theorems) |

<a id="lean-memorywaveform22direct-theorems"></a>

### Exact theorems

[Radiation.lean](https://github.com/xangma/diffgw/blob/main/formal/Radiation.lean)

| Theorem and components | Proved relation | Domain and assumptions |
| --- | --- | --- |
| [`Radiation.memory20Normalization`](https://github.com/xangma/diffgw/blob/main/scripts/lean_radiation.py)<br>`memory.dominant_22.v1` | The h20 flux coefficient equals the angular projection of Favata's full plus pattern. | Unit-normalized spin-weighted spherical harmonics. The positive root r equals sqrt(30/π). |
| [`Radiation.evenMemoryModes`](https://github.com/xangma/diffgw/blob/main/scripts/lean_radiation.py)<br>`memory.dominant_22.v1` | The dominant-pair plus pattern has the quadrupole and hexadecapole weights of Favata Eq. (21). | Equatorial mirror partner, supplied integrated flux, nonzero light speed and pi. |
| [`Radiation.unequalGridDerivative`](https://github.com/xangma/diffgw/blob/main/scripts/lean_radiation.py)<br>`memory.sampled_flux.v1` | The interior flux stencil differentiates every quadratic exactly. | A scalar component of a mode sampled on unequal adjacent positive time intervals. |

<a id="lean-taylorf2-aligned-bh-spin-3-5pn-v1"></a>

## TaylorF2 aligned black-hole spin 3.5PN

[Model specification](taylorf2-aligned-spin.md)

| Component ID | Lean declaration | Exact relations |
| --- | --- | --- |
| `tf2.ns35.phi0.v1` | [`TaylorCarrierAuthority.phi0`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L33) | — |
| `tf2.ns35.phi2.v1` | [`TaylorCarrierAuthority.phi2`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L34) | — |
| `tf2.ns35.phi3.v1` | [`TaylorCarrierAuthority.phi3`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L35) | — |
| `tf2.ns35.phi4.v1` | [`TaylorCarrierAuthority.phi4`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L36) | — |
| `tf2.ns35.phi5.v1` | [`TaylorCarrierAuthority.phi5`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L37) | — |
| `tf2.ns35.phi5_log.v1` | [`TaylorCarrierAuthority.phi5Log`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L38) | — |
| `tf2.ns35.phi6.v1` | [`TaylorCarrierAuthority.phi6`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L39) | — |
| `tf2.ns35.phi6_log.v1` | [`TaylorCarrierAuthority.phi6Log`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L43) | — |
| `tf2.ns35.phi7.v1` | [`TaylorCarrierAuthority.phi7`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L44) | — |
| `tf2.ns35.intrinsic_phase.v1` | [`PhysicalTaylorAuthority.circularPhase`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L60) | — |
| `tf2.ns35.paper_phase.v1` | [`PhysicalTaylorAuthority.circularPaperPhase`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L66) | — |
| `tf2.ns35.amplitude.v1` | [`TaylorCarrierAuthority.amplitude`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L18) | — |
| `tf2.ns35.polarizations.v1` | [`PhysicalTaylorAuthority.nsStrain`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L178) | — |
| `tf2.ns35.coalescence_phase.v1` | [`PhysicalTaylorAuthority.nsCoalescence`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L176) | — |
| `tf2.ns35.reference_phase.v1` | [`PhysicalTaylorAuthority.nsReference`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L177) | — |
| `tf2.bhspin.SO3.v1` | [`ExistingAuthority.SO3`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L17) | [1](#lean-taylorf2-aligned-bh-spin-3-5pn-v1-theorems) |
| `tf2.bhspin.SS4.v1` | [`ExistingAuthority.SS4`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L15) | [1](#lean-taylorf2-aligned-bh-spin-3-5pn-v1-theorems) |
| `tf2.bhspin.SO5.v1` | [`ExistingAuthority.SO5`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L16) | [1](#lean-taylorf2-aligned-bh-spin-3-5pn-v1-theorems) |
| `tf2.bhspin.SO5_log.v1` | [`ExistingAuthority.SO5_log`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L18) | [1](#lean-taylorf2-aligned-bh-spin-3-5pn-v1-theorems) |
| `tf2.bhspin.SO6.v1` | [`ExistingAuthority.SO6`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L19) | [1](#lean-taylorf2-aligned-bh-spin-3-5pn-v1-theorems) |
| `tf2.bhspin.SS6.v1` | [`ExistingAuthority.SS6`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L20) | [1](#lean-taylorf2-aligned-bh-spin-3-5pn-v1-theorems) |
| `tf2.bhspin.SO7.v1` | [`ExistingAuthority.SO7`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L21) | [1](#lean-taylorf2-aligned-bh-spin-3-5pn-v1-theorems) |
| `tf2.bhspin.SS7.v1` | [`ExistingAuthority.SS7`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L22) | [1](#lean-taylorf2-aligned-bh-spin-3-5pn-v1-theorems) |
| `tf2.bhspin.SSS7.v1` | [`ExistingAuthority.SSS7`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L23) | [1](#lean-taylorf2-aligned-bh-spin-3-5pn-v1-theorems) |
| `tf2.bhspin.intrinsic_phase.v1` | [`PhysicalTaylorAuthority.spinIntrinsic`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L179) | — |
| `tf2.bhspin.coalescence_phase.v1` | [`PhysicalTaylorAuthority.spinCoalescence`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L180) | — |
| `tf2.bhspin.reference_phase.v1` | [`PhysicalTaylorAuthority.spinReference`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L181) | — |
| `tf2.bhspin.polarizations.v1` | [`PhysicalTaylorAuthority.spinStrain`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L182) | — |

<a id="lean-taylorf2-aligned-bh-spin-3-5pn-v1-theorems"></a>

### Exact theorems

[TaylorF2Family.lean](https://github.com/xangma/diffgw/blob/main/formal/TaylorF2Family.lean)

| Theorem and components | Proved relation | Domain and assumptions |
| --- | --- | --- |
| [`TaylorF2Family.alignedSpinThrough25PN`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.bhspin.SO3.v1`, `tf2.bhspin.SS4.v1`, `tf2.bhspin.SO5.v1`, `tf2.bhspin.SO5_log.v1` | Individual-body spin-orbit and spin-spin phase through 2.5PN, including its log, equals the independent symmetric-spin phase (Pratten et al. 2001.11412v1, Eqs. A15–A17). | Positive masses, \|delta\|<1, v>0 and eta=(1-delta²)/4. The Newtonian phase prefactor is removed. Aligned Kerr spins, lv=ln(v). |
| [`TaylorF2Family.alignedSpinSquaredBalance`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.bhspin.SS7.v1` | 3.5PN quadratic-spin phase from binding energy and flux including the hereditary tail (Bohé et al. 1501.01529v1, Eqs. 3.33 and 4.14, and Messina & Nagar 1703.08107v4, Eqs. 23, 26). | Positive masses, \|delta\|<1, v>0 and eta=(1-delta²)/4. The Newtonian phase prefactor is removed. Aligned Kerr spins, flux to infinity. |
| [`TaylorF2Family.spinOrbit3PN`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.bhspin.SO6.v1` | Spin-odd projection of Nagar et al. 1812.07923v1, Eq. 46, isolating the 3PN spin-orbit tail. | Positive masses, \|delta\|<1, v>0 and eta=(1-delta²)/4. The Newtonian phase prefactor is removed. Aligned Kerr spins. |
| [`TaylorF2Family.spinSquared3PN`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.bhspin.SS6.v1` | Spin-even projection of Nagar et al. 1812.07923v1, Eq. 46, isolating the 3PN spin-spin phase. | Positive masses, \|delta\|<1, v>0 and eta=(1-delta²)/4. The Newtonian phase prefactor is removed. Aligned Kerr spins. |
| [`TaylorF2Family.spinOrbit35PN`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.bhspin.SO7.v1` | The linear-in-spin 3.5PN part of Nagar et al. 1812.07923v1, Eq. 47. | Positive masses, \|delta\|<1, v>0 and eta=(1-delta²)/4. The Newtonian phase prefactor is removed. Aligned Kerr spins. |
| [`TaylorF2Family.spinCubic35PN`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.bhspin.SSS7.v1` | The second-harmonic Fourier phase from the Kerr orbital TaylorT2 cubic term in Marsat 1411.4118v1, Eqs. 6.20–6.21. | Positive masses, \|delta\|<1, v>0 and eta=(1-delta²)/4. The Newtonian phase prefactor is removed. Aligned Kerr spins. |

<a id="lean-taylorf2-adiabatic-quadrupolar-tides-6-5pn-v1"></a>

## TaylorF2 adiabatic quadrupolar tides 6.5PN

[Model specification](taylorf2-tidal.md)

| Component ID | Lean declaration | Exact relations |
| --- | --- | --- |
| `tf2.ns35.phi0.v1` | [`TaylorCarrierAuthority.phi0`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L33) | — |
| `tf2.ns35.phi2.v1` | [`TaylorCarrierAuthority.phi2`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L34) | — |
| `tf2.ns35.phi3.v1` | [`TaylorCarrierAuthority.phi3`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L35) | — |
| `tf2.ns35.phi4.v1` | [`TaylorCarrierAuthority.phi4`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L36) | — |
| `tf2.ns35.phi5.v1` | [`TaylorCarrierAuthority.phi5`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L37) | — |
| `tf2.ns35.phi5_log.v1` | [`TaylorCarrierAuthority.phi5Log`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L38) | — |
| `tf2.ns35.phi6.v1` | [`TaylorCarrierAuthority.phi6`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L39) | — |
| `tf2.ns35.phi6_log.v1` | [`TaylorCarrierAuthority.phi6Log`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L43) | — |
| `tf2.ns35.phi7.v1` | [`TaylorCarrierAuthority.phi7`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L44) | — |
| `tf2.ns35.intrinsic_phase.v1` | [`PhysicalTaylorAuthority.circularPhase`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L60) | — |
| `tf2.ns35.paper_phase.v1` | [`PhysicalTaylorAuthority.circularPaperPhase`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L66) | — |
| `tf2.ns35.amplitude.v1` | [`TaylorCarrierAuthority.amplitude`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L18) | — |
| `tf2.ns35.polarizations.v1` | [`PhysicalTaylorAuthority.nsStrain`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L178) | — |
| `tf2.ns35.coalescence_phase.v1` | [`PhysicalTaylorAuthority.nsCoalescence`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L176) | — |
| `tf2.ns35.reference_phase.v1` | [`PhysicalTaylorAuthority.nsReference`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L177) | — |
| `tf2.bhspin.SO3.v1` | [`ExistingAuthority.SO3`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L17) | — |
| `tf2.bhspin.SS4.v1` | [`ExistingAuthority.SS4`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L15) | — |
| `tf2.bhspin.SO5.v1` | [`ExistingAuthority.SO5`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L16) | — |
| `tf2.bhspin.SO5_log.v1` | [`ExistingAuthority.SO5_log`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L18) | — |
| `tf2.bhspin.SO6.v1` | [`ExistingAuthority.SO6`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L19) | — |
| `tf2.bhspin.SS6.v1` | [`ExistingAuthority.SS6`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L20) | — |
| `tf2.bhspin.SO7.v1` | [`ExistingAuthority.SO7`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L21) | — |
| `tf2.bhspin.SS7.v1` | [`ExistingAuthority.SS7`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L22) | — |
| `tf2.bhspin.SSS7.v1` | [`ExistingAuthority.SSS7`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L23) | — |
| `tf2.bhspin.intrinsic_phase.v1` | [`PhysicalTaylorAuthority.spinIntrinsic`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L179) | — |
| `tf2.bhspin.coalescence_phase.v1` | [`PhysicalTaylorAuthority.spinCoalescence`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L180) | — |
| `tf2.bhspin.reference_phase.v1` | [`PhysicalTaylorAuthority.spinReference`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L181) | — |
| `tf2.bhspin.polarizations.v1` | [`PhysicalTaylorAuthority.spinStrain`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L182) | — |
| `tf2.tidal65.T10.v1` | [`ExistingAuthority.T10`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L24) | [1](#lean-taylorf2-adiabatic-quadrupolar-tides-6-5pn-v1-theorems) |
| `tf2.tidal65.T12.v1` | [`ExistingAuthority.T12`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L25) | [1](#lean-taylorf2-adiabatic-quadrupolar-tides-6-5pn-v1-theorems) |
| `tf2.tidal65.T13.v1` | [`ExistingAuthority.T13`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L26) | [1](#lean-taylorf2-adiabatic-quadrupolar-tides-6-5pn-v1-theorems) |
| `tf2.tidal65.lambda_tilde.v1` | [`ExistingAuthority.lambda_tilde`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L27) | [1](#lean-taylorf2-adiabatic-quadrupolar-tides-6-5pn-v1-theorems) |
| `tf2.tidal65.delta_lambda_tilde.v1` | [`ExistingAuthority.delta_lambda_tilde`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L28) | [1](#lean-taylorf2-adiabatic-quadrupolar-tides-6-5pn-v1-theorems) |
| `tf2.tidal65.intrinsic_phase.v1` | [`PhysicalTaylorAuthority.tidalIntrinsic`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L183) | — |
| `tf2.tidal65.coalescence_phase.v1` | [`PhysicalTaylorAuthority.tidalCoalescence`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L184) | — |
| `tf2.tidal65.reference_phase.v1` | [`PhysicalTaylorAuthority.tidalReference`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L185) | — |
| `tf2.tidal65.polarizations.v1` | [`PhysicalTaylorAuthority.tidalStrain`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L186) | — |

<a id="lean-taylorf2-adiabatic-quadrupolar-tides-6-5pn-v1-theorems"></a>

### Exact theorems

[TaylorF2Family.lean](https://github.com/xangma/diffgw/blob/main/formal/TaylorF2Family.lean)

| Theorem and components | Proved relation | Domain and assumptions |
| --- | --- | --- |
| [`TaylorF2Family.tidalT10`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.tidal65.T10.v1` | T10 individual-body phase equals its effective-deformability form. Wade et al. 1402.5156v1, Eqs. 4–6 and A26, and Damour et al. 1203.4352v1, Eqs. B8–B12. | Positive masses, \|delta\|<1, v>0 and eta=(1-delta²)/4. The Newtonian phase prefactor is removed. Adiabatic quadrupolar tides. |
| [`TaylorF2Family.tidalT12`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.tidal65.T12.v1` | T12 individual-body phase equals its effective-deformability form. Wade et al. 1402.5156v1, Eqs. 4–6 and A26, and Damour et al. 1203.4352v1, Eqs. B8–B12. | Positive masses, \|delta\|<1, v>0 and eta=(1-delta²)/4. The Newtonian phase prefactor is removed. Adiabatic quadrupolar tides. |
| [`TaylorF2Family.tidalT13`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.tidal65.T13.v1` | T13 individual-body phase equals its effective-deformability form. Wade et al. 1402.5156v1, Eqs. 4–6 and A26, and Damour et al. 1203.4352v1, Eqs. B8–B12. | Positive masses, \|delta\|<1, v>0 and eta=(1-delta²)/4. The Newtonian phase prefactor is removed. Adiabatic quadrupolar tides. |
| [`TaylorF2Family.effectiveTidalParameters`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.tidal65.lambda_tilde.v1`, `tf2.tidal65.delta_lambda_tilde.v1` | The two reported effective deformabilities follow Wade et al. 1402.5156v1, Eqs. 5–6. This directly checks a second transcription of the published parameter definitions. | Positive masses and dimensionless individual deformabilities. Wade orders the masses. The signed-delta extension relabels both bodies together. |

<a id="lean-taylorf2-spin-induced-quadrupole-3-5pn-v1"></a>

## TaylorF2 spin-induced quadrupole 3.5PN

[Model specification](taylorf2-spin-quadrupole.md)

| Component ID | Lean declaration | Exact relations |
| --- | --- | --- |
| `tf2.ns35.phi0.v1` | [`TaylorCarrierAuthority.phi0`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L33) | — |
| `tf2.ns35.phi2.v1` | [`TaylorCarrierAuthority.phi2`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L34) | — |
| `tf2.ns35.phi3.v1` | [`TaylorCarrierAuthority.phi3`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L35) | — |
| `tf2.ns35.phi4.v1` | [`TaylorCarrierAuthority.phi4`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L36) | — |
| `tf2.ns35.phi5.v1` | [`TaylorCarrierAuthority.phi5`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L37) | — |
| `tf2.ns35.phi5_log.v1` | [`TaylorCarrierAuthority.phi5Log`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L38) | — |
| `tf2.ns35.phi6.v1` | [`TaylorCarrierAuthority.phi6`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L39) | — |
| `tf2.ns35.phi6_log.v1` | [`TaylorCarrierAuthority.phi6Log`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L43) | — |
| `tf2.ns35.phi7.v1` | [`TaylorCarrierAuthority.phi7`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L44) | — |
| `tf2.ns35.intrinsic_phase.v1` | [`PhysicalTaylorAuthority.circularPhase`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L60) | — |
| `tf2.ns35.paper_phase.v1` | [`PhysicalTaylorAuthority.circularPaperPhase`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L66) | — |
| `tf2.ns35.amplitude.v1` | [`TaylorCarrierAuthority.amplitude`](https://github.com/xangma/diffgw/blob/main/formal/TaylorCarrierAuthority.lean#L18) | — |
| `tf2.ns35.polarizations.v1` | [`PhysicalTaylorAuthority.nsStrain`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L178) | — |
| `tf2.ns35.coalescence_phase.v1` | [`PhysicalTaylorAuthority.nsCoalescence`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L176) | — |
| `tf2.ns35.reference_phase.v1` | [`PhysicalTaylorAuthority.nsReference`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L177) | — |
| `tf2.bhspin.SO3.v1` | [`ExistingAuthority.SO3`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L17) | — |
| `tf2.bhspin.SS4.v1` | [`ExistingAuthority.SS4`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L15) | — |
| `tf2.bhspin.SO5.v1` | [`ExistingAuthority.SO5`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L16) | — |
| `tf2.bhspin.SO5_log.v1` | [`ExistingAuthority.SO5_log`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L18) | — |
| `tf2.bhspin.SO6.v1` | [`ExistingAuthority.SO6`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L19) | — |
| `tf2.bhspin.SS6.v1` | [`ExistingAuthority.SS6`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L20) | — |
| `tf2.bhspin.SO7.v1` | [`ExistingAuthority.SO7`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L21) | — |
| `tf2.bhspin.SS7.v1` | [`ExistingAuthority.SS7`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L22) | — |
| `tf2.bhspin.SSS7.v1` | [`ExistingAuthority.SSS7`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L23) | — |
| `tf2.bhspin.intrinsic_phase.v1` | [`PhysicalTaylorAuthority.spinIntrinsic`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L179) | — |
| `tf2.bhspin.coalescence_phase.v1` | [`PhysicalTaylorAuthority.spinCoalescence`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L180) | — |
| `tf2.bhspin.reference_phase.v1` | [`PhysicalTaylorAuthority.spinReference`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L181) | — |
| `tf2.bhspin.polarizations.v1` | [`PhysicalTaylorAuthority.spinStrain`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L182) | — |
| `tf2.tidal65.T10.v1` | [`ExistingAuthority.T10`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L24) | — |
| `tf2.tidal65.T12.v1` | [`ExistingAuthority.T12`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L25) | — |
| `tf2.tidal65.T13.v1` | [`ExistingAuthority.T13`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L26) | — |
| `tf2.tidal65.lambda_tilde.v1` | [`ExistingAuthority.lambda_tilde`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L27) | — |
| `tf2.tidal65.delta_lambda_tilde.v1` | [`ExistingAuthority.delta_lambda_tilde`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L28) | — |
| `tf2.tidal65.intrinsic_phase.v1` | [`PhysicalTaylorAuthority.tidalIntrinsic`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L183) | — |
| `tf2.tidal65.coalescence_phase.v1` | [`PhysicalTaylorAuthority.tidalCoalescence`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L184) | — |
| `tf2.tidal65.reference_phase.v1` | [`PhysicalTaylorAuthority.tidalReference`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L185) | — |
| `tf2.tidal65.polarizations.v1` | [`PhysicalTaylorAuthority.tidalStrain`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L186) | — |
| `tf2.spinq.Q4.v1` | [`ExistingAuthority.Q4`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L32) | [1](#lean-taylorf2-spin-induced-quadrupole-3-5pn-v1-theorems) |
| `tf2.spinq.Q6.v1` | [`ExistingAuthority.Q6`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L33) | [1](#lean-taylorf2-spin-induced-quadrupole-3-5pn-v1-theorems) |
| `tf2.spinq.Q7_tail.v1` | [`ExistingAuthority.Q7_tail`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L34) | [2](#lean-taylorf2-spin-induced-quadrupole-3-5pn-v1-theorems) |
| `tf2.spinq.Q7_cubic.v1` | [`ExistingAuthority.Q7_cubic`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L35) | [1](#lean-taylorf2-spin-induced-quadrupole-3-5pn-v1-theorems) |
| `tf2.spinq.intrinsic_phase.v1` | [`PhysicalTaylorAuthority.quadIntrinsic`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L187) | — |
| `tf2.spinq.coalescence_phase.v1` | [`PhysicalTaylorAuthority.quadCoalescence`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L188) | — |
| `tf2.spinq.reference_phase.v1` | [`PhysicalTaylorAuthority.quadReference`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L189) | — |
| `tf2.spinq.polarizations.v1` | [`PhysicalTaylorAuthority.quadStrain`](https://github.com/xangma/diffgw/blob/main/formal/PhysicalTaylorAuthority.lean#L190) | — |

<a id="lean-taylorf2-spin-induced-quadrupole-3-5pn-v1-theorems"></a>

### Exact theorems

[TaylorF2Family.lean](https://github.com/xangma/diffgw/blob/main/formal/TaylorF2Family.lean)

| Theorem and components | Proved relation | Domain and assumptions |
| --- | --- | --- |
| [`TaylorF2Family.finiteQ4`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.spinq.Q4.v1` | Q4 phase from the full quadrupolar phase with its Kerr value subtracted, Nagar et al. 1812.07923v1, Eq. 50. | Positive masses, \|delta\|<1, v>0 and eta=(1-delta²)/4. The Newtonian phase prefactor is removed. Aligned spins. |
| [`TaylorF2Family.finiteQ6`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.spinq.Q6.v1` | Q6 phase from the full quadrupolar phase with its Kerr value subtracted, Nagar et al. 1812.07923v1, Eq. 51. | Positive masses, \|delta\|<1, v>0 and eta=(1-delta²)/4. The Newtonian phase prefactor is removed. Aligned spins. |
| [`TaylorF2Family.finiteQ7_tail`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.spinq.Q7_tail.v1` | Q7_tail phase from the full quadrupolar phase with its Kerr value subtracted, Nagar et al. 1812.07923v1, Eq. 52. | Positive masses, \|delta\|<1, v>0 and eta=(1-delta²)/4. The Newtonian phase prefactor is removed. Aligned spins. |
| [`TaylorF2Family.finiteQuadrupole35PN`](https://github.com/xangma/diffgw/blob/main/scripts/lean_taylorf2_family.py)<br>`tf2.spinq.Q7_tail.v1`, `tf2.spinq.Q7_cubic.v1` | The assembled cubic and hereditary terms equal an independent transcription of the per-body 3.5PN phase in Dietrich et al. 1905.06011v2, Eqs. 26–27. | Positive masses, \|delta\|<1, v>0 and eta=(1-delta²)/4. The Newtonian phase prefactor is removed. Aligned spins and C_Oc,A=C_Oc,B=1 with independent C_Q,A and C_Q,B. |

<a id="lean-ppe-supported-equations-v2"></a>

## ParameterizedPostEinstein inspiral amplitude, phase and dispersion

[Model specification](ppe-phase-dispersion.md)

| Component ID | Lean declaration | Exact relations |
| --- | --- | --- |
| `ppe.inspiral.fa.v1` | [`SourceCompositions.ppeAmplitude`](https://github.com/xangma/diffgw/blob/main/formal/SourceCompositions.lean#L90) | [3](#lean-ppe-supported-equations-v2-theorems) |
| `ppe.inspiral.deltapsi_ppe.v1` | [`SourceCompositions.ppePhase`](https://github.com/xangma/diffgw/blob/main/formal/SourceCompositions.lean#L91) | [3](#lean-ppe-supported-equations-v2-theorems) |
| `ppe.dispersion.deltapsi_disp.v1` | [`SourceCompositions.dispersion`](https://github.com/xangma/diffgw/blob/main/formal/SourceCompositions.lean#L112) | [2](#lean-ppe-supported-equations-v2-theorems) |

<a id="lean-ppe-supported-equations-v2-theorems"></a>

### Exact theorems

[Radiation.lean](https://github.com/xangma/diffgw/blob/main/formal/Radiation.lean)

| Theorem and components | Proved relation | Domain and assumptions |
| --- | --- | --- |
| [`Radiation.ppeChirpScale`](https://github.com/xangma/diffgw/blob/main/scripts/lean_radiation.py)<br>`ppe.inspiral.fa.v1`, `ppe.inspiral.deltapsi_ppe.v1` | The common ppE frequency variable satisfies the chirp-mass fifth-power identity. | Positive component masses and frequency. The project specifies rounded SI conversion constants. |
| [`Radiation.ppeInspiralModifiers`](https://github.com/xangma/diffgw/blob/main/scripts/lean_radiation.py)<br>`ppe.inspiral.fa.v1`, `ppe.inspiral.deltapsi_ppe.v1` | The separate amplitude and phase corrections and PN exponent selector obey the ppE inspiral ansatz. | Positive u, independent real exponents a and n, u^a and u^(n/3) supplied. The project uses n=3b. |
| [`Radiation.ppeReciprocalPowers`](https://github.com/xangma/diffgw/blob/main/scripts/lean_radiation.py)<br>`ppe.inspiral.fa.v1`, `ppe.inspiral.deltapsi_ppe.v1` | Complementary ppE orders give (amplitude modifier − 1) times the phase correction equal to αβ. | Positive u and an arbitrary real exponent a with n=−3a, using the reciprocal powers u^a and u^(−a). |
| [`Radiation.cosmologicalKernels`](https://github.com/xangma/diffgw/blob/main/scripts/lean_radiation.py)<br>`ppe.dispersion.deltapsi_disp.v1` | The flat matter–Λ luminosity and massive-graviton distance integrals have the published kernels and limits. | Redshift z ≥ 0, x from 0 to z. The positive Hubble ratio is sqrt(Ωm(1+x)^3+ΩΛ). |
| [`Radiation.massiveGravitonDistance`](https://github.com/xangma/diffgw/blob/main/scripts/lean_radiation.py)<br>`ppe.dispersion.deltapsi_disp.v1` | Eliminating the Hubble scale through luminosity distance preserves the massive-graviton phase. | Positive redshift, Hubble constant, wavelength and frequency with supplied nonzero distance integrals. |

<a id="lean-emri-newtonian-eccentric-quadrupole-v1"></a>

## NewtonianEccentricEMRI weak-field eccentric EMRI

[Model specification](emri-kludge.md)

| Component ID | Lean declaration | Exact relations |
| --- | --- | --- |
| `emri.orbit.peters_kepler_rk4.v1` | [`ExistingAuthority.orbitStep`](https://github.com/xangma/diffgw/blob/main/formal/ExistingAuthority.lean#L105) | [1](#lean-emri-newtonian-eccentric-quadrupole-v1-theorems) |
| `emri.harmonics.peters_mathews.v1` | [`SourceCompositions.harmonics`](https://github.com/xangma/diffgw/blob/main/formal/SourceCompositions.lean#L45) | [2](#lean-emri-newtonian-eccentric-quadrupole-v1-theorems) |
| `emri.observer.fixed_polarizations.v1` | [`SourceCompositions.observer`](https://github.com/xangma/diffgw/blob/main/formal/SourceCompositions.lean#L57) | [2](#lean-emri-newtonian-eccentric-quadrupole-v1-theorems) |

<a id="lean-emri-newtonian-eccentric-quadrupole-v1-theorems"></a>

### Exact theorems

[Radiation.lean](https://github.com/xangma/diffgw/blob/main/formal/Radiation.lean)

| Theorem and components | Proved relation | Domain and assumptions |
| --- | --- | --- |
| [`Radiation.petersRates`](https://github.com/xangma/diffgw/blob/main/scripts/lean_radiation.py)<br>`emri.orbit.peters_kepler_rk4.v1` | The semilatus-rectum and eccentricity rates satisfy Peters' two secular flux laws. | Leading extreme-mass-ratio flux, positive mass and p, 0 ≤ eccentricity < 1. |
| [`Radiation.circularEMRI`](https://github.com/xangma/diffgw/blob/main/scripts/lean_radiation.py)<br>`emri.harmonics.peters_mathews.v1`, `emri.observer.fixed_polarizations.v1` | The circular second harmonic gives both polarizations of the rotated Newtonian quadrupole. | n=2, e=0 and nonzero distance, using the Bessel values at zero and supplied angular quadratures. |
| [`Radiation.eccentricHarmonics`](https://github.com/xangma/diffgw/blob/main/scripts/lean_radiation.py)<br>`emri.harmonics.peters_mathews.v1`, `emri.observer.fixed_polarizations.v1` | Each eccentric harmonic gives both projections of the trace, difference and shear quadrupoles. | Positive harmonic n and distance, 0 ≤ e < 1. Bessel values, square root and angular quadratures supplied. |

<!-- END GENERATED LEAN THEOREMS -->
