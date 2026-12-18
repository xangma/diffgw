# ppE inspiral amplitude, phase and dispersion: scoped qualification

<!-- BEGIN GENERATED WAVEFORM DEFINITION -->

| Definition field | Catalog value |
| --- | --- |
| Model ID | `ppe-supported-equations/v2` |
| Reference composition | `ppe-supported-equations/v2` |
| Scope | Parameterized post-Einstein inspiral amplitude modification, phase increment, and massive-graviton dispersion applied to supported GR carriers. |
| Domain and modes | `frequency`; `(2, 2)` |
| Native backends | `torch`, `jax` |
| Scoped verification claims | 5 |
| Lean specification | [Component declarations and exact theorems](lean-proofs.md#lean-ppe-supported-equations-v2) |

| Option | Default | Native choices | Reference-only choices |
| --- | --- | --- | --- |
| `carrier` | `TaylorF2` | `TaylorF2`, `IMRPhenomD`, `IMRPhenomXAS` | None |
| `distance_variant` | `flat_matter_lambda_from_dl` | `supplied_d0`, `flat_matter_lambda_from_dl` | None |

<!-- END GENERATED WAVEFORM DEFINITION -->

## Scope and status

The CPU tests compare the complex carrier ratio and its parameter derivatives with
the Lean multiplier. The same multiplier checks the symbolic implementation.
[Lean equations and test commands](lean-proofs.md#reproduce-the-checks)

The versioned [SymPy equations map](https://github.com/xangma/diffgw/blob/main/src/diffgw_reference/ppe_equations.py) (`ppe-supported-equations/v2`) specifies the supported inspiral amplitude, phase, massive-graviton dispersion, distance conversion, PN selector and negative-Fourier-sign carrier multiplier. Independent mpmath evaluations check that multiplier on TaylorF2, IMRPhenomD and IMRPhenomXAS selectors in both native frontends. The previously frozen `ppe.wrapper.taylorf2_inspiral/v1` real-carrier gate remains narrower. These checks qualify the overlay algebra and composition, not the GR carrier itself, a complete ppE inspiral-merger-ringdown waveform, or a gravity theory. Yunes and Pretorius illustrate an equal-mass nonspinning binary; the unequal-mass tests exercise the published chirp-mass algebra as a phenomenological extension. The catalog record `ppe-supported-equations/v2` formalizes this verified inspiral-only scope.

## Inputs, conventions, and options

Frequency $f>0$ is in Hz. Component masses and chirp mass are in solar masses and must be in the frame of the supplied frequency (detector-frame masses for observed $f$ at nonzero redshift). Luminosity distance $D_L$ is in Mpc, $D_0$ and graviton Compton wavelength $\lambda_g$ in meters, and $z\ge0$. The dimensionless alpha_ppe multiplies the paper's $u^a$; native a_ppe is the **paper exponent** $a$. The dimensionless beta_ppe multiplies $u^b$. Native b_ppe is the exponent of $v=u^{1/3}$, so the paper phase exponent is b_ppe/3. The helpers accept chirp mass; the wrapper forms it from component masses. Infinite $\lambda_g$ gives zero dispersion. An optional d_alpha supplies $D_0$ in meters; otherwise the native distance conversion assumes a flat matter/$\Lambda$ cosmology with $\Omega_m=0.3$ and $\Omega_\Lambda=0.7$. These are the illustrative values in Mirshekari et al., not universal constants. A supplied $(D_L,z)$ pair is taken as given without asserting consistency with a particular $H_0$. The strict gate covers positive frequencies, masses, wavelength and distance; the native frequency clamp outside that domain is unqualified.

## Mathematics and components

[Yunes and Pretorius (2009), arXiv:0909.3328v2, Eqs. (1), (47)](https://arxiv.org/pdf/0909.3328v2) give the inspiral branch $\tilde h_I^{\rm GR}(1+\alpha u^a)\exp(i\beta u^b)$ with $u=\pi\mathcal M f$ and $\mathcal M=(m_1m_2)^{3/5}/(m_1+m_2)^{1/5}$. The independent scalar amplitude factor is $F_A=1+\alpha(\pi\mathcal M f)^a$; at fixed $\mathcal M$, its derivatives are $\partial_fF_A=\alpha a u^a/f$, $\partial_\alpha F_A=u^a$, $\partial_\mathcal M F_A=\alpha a u^a/\mathcal M$, and $\partial_a F_A=\alpha u^a\ln u$. The factor is signed; forcing it positive or taking its absolute value would change the printed formula. The paper-literal phase increment is $\delta\Psi_{\rm ppE}=\beta(\pi\mathcal M f)^b$. The native phase exponent $n=\text{b_ppe}$ means $b=n/3$. Total mass in place of chirp mass is inconsistent with Eq. (1).

For the massive-graviton branch, [Mirshekari, Yunes and Will (2012), arXiv:1110.2720, Eqs. (14)–(16), (28)–(31)](https://arxiv.org/html/1110.2720) define $E(z)=\sqrt{\Omega_m(1+z)^3+\Omega_\Lambda}$ and $I_p(z)=\int_0^z(1+z')^p/E(z')\,dz'$. In SI units $D_0=(1+z)cI_{-2}/H_0$ and $D_L=(1+z)cI_0/H_0$, hence a supplied luminosity distance implies $D_0=D_L I_{-2}/I_0$ and the continuous $z\to0$ ratio is one. Their $\delta\Psi=-\beta_g u^{-1}$ with $\beta_g=\pi^2D_0\mathcal M/[\lambda_g^2(1+z)]$ reduces to $\delta\Psi_{\rm disp}=-\pi D_0c/[\lambda_g^2(1+z)f]$. One factor of $\pi$ cancels against $u=\pi\mathcal M f$. The independent scalar integrates $I_p$ with mpmath; native Torch and JAX use a separate 24-point Gauss–Legendre rule.

The carrier adapter applies $F_A\exp[-i(\delta\Psi_{\rm ppE}+\delta\Psi_{\rm disp})]$ to both polarizations. Its minus sign follows the project's TaylorF2 $\exp(-i\Psi)$ convention. Both cited papers write Fourier strain with $\exp(+i\Psi)$, so their waveform-level complex phase has the opposite sign; the real amplitude factor has no Fourier-sign reversal. Tests keep the paper-literal real components and project complex multiplier separate. The adapter extends its amplitude and phase functions over every frequency requested of the carrier, while the cited ppE branch is inspiral-only. The same factor on both polarizations is a project adapter: the paper describes a detector response, not separate modified polarizations.

### Frozen real-carrier ratio gate

Yunes–Pretorius v2 Eq. (1) applies the inspiral factor to a GR inspiral strain only below $f_{\rm IM}$; its Eq. (11) gives an illustrative transition frequency. For one equal-mass, nonspinning case, freeze $m_1=m_2=25\,M_\odot$, $D_L=200$ Mpc, inclination $0.4$ rad, $z=0.2$, $\Omega_m=0.3$, $\Omega_\Lambda=0.7$, and $f=(30,40,55,70)$ Hz. With $\eta=1/4$, Eq. (11) gives $f_{\rm IM}\simeq162$ Hz; all bins also lie below the native Schwarzschild TaylorF2 cutoff $f_{\rm ISCO}\simeq88$ Hz. Use default zero spins and zero tides, the unsmoothed cutoff, no explicit $D_0$, and the same base carrier instance and arguments for GR and ppE evaluations. The modified case fixes $(\alpha,a,\beta,n,\lambda_g)=(0.4,0.5,0.001,-2,10^{17}\,\mathrm m)$, where $n=3b$; the GR limit fixes $\alpha=\beta=0$ and $\lambda_g=\infty$.

For each nonzero base polarization $p\in\{+,\times\}$, compare the complex ratio $R_p(f)=\tilde h_p^{\rm ppE}(f)/\tilde h_p^{\rm GR}(f)$ with the independent scalar $R(f)=F_A(f)\exp[-i(\delta\Psi_{\rm ppE}(f)+\delta\Psi_{\rm disp}(f))]$ at 70-digit working precision. At 55 Hz compare real and imaginary derivatives of both ratios with the scalar derivatives $\partial_\alpha R=u^a e^{-i\Delta\Psi}$ and $\partial_\beta R=-iu^{n/3}R$. The ratios must agree within relative $5\times10^{-12}$ and absolute $5\times10^{-13}$; the derivatives within relative $10^{-11}$ and absolute $10^{-12}$. The GR-limit ratios must equal one within absolute $5\times10^{-13}$. Require float64 CPU Torch and JAX with JAX JIT, no skips, and both polarizations. The ratio deliberately cancels the base waveform, so this gate checks native wrapper composition and parameter flow, not TaylorF2's absolute source fidelity or ppE merger/ringdown continuation.

## Implementation mapping

The independent reference is [src/diffgw_reference/ppe.py](https://github.com/xangma/diffgw/blob/main/src/diffgw_reference/ppe.py). Its separate amplitude version is `ppe-inspiral-amplitude/v1`; the phase/dispersion version remains `ppe-phase-dispersion/v1`. It contains scalar chirp mass, signed amplitude, direct $H_0$-dependent $D_0$, supplied-$D_L$ ratio, dispersion and carrier adapter functions; it imports neither frontend. [Torch ppE](https://github.com/xangma/diffgw/blob/main/src/torchwave/approximants/ppe.py) and [JAX ppE](https://github.com/xangma/diffgw/blob/main/src/jaxwave/approximants/ppe.py) expose corresponding helpers and ParameterizedPostEinstein. [Native quadrature inputs](https://github.com/xangma/diffgw/blob/main/src/diffgw_core/ppe_cosmology.py) supply only nodes and fixed density parameters. The wrapper accepts any callable carrier and defaults to IMRPhenomD. No source fidelity is inferred for that carrier or other ppE branches.

The separate `ppe-supported-equations/v2` map records exact symbolic expressions and source provenance without importing either frontend or production constants. Its identifiers bind the following options to specific checks:

| Equation identifiers | Published source and project choice | Native and independent check |
| --- | --- | --- |
| `ppe.inspiral.chirp_seconds/v1`, `.u/v1`, `.amplitude/v1`, `.phase/v1` | Yunes–Pretorius Eq. (1) and Eq. (47); native phase exponent $n=3b$ | SymPy amplitude/phase; 70-digit mpmath multiplier versus Torch/JAX on three real carrier selectors |
| `ppe.dispersion.integral_minus2/v1`, `.integral_zero/v1`, `.d0_direct/v1`, `.dl_direct/v1`, `.d0_from_dl/v1` | Mirshekari–Yunes–Will Eqs. (14)–(16); either supplied $D_0$ or $D_L I_{-2}/I_0$ at $\Omega_m=0.3,\Omega_\Lambda=0.7$ | Symbolic $D_0/D_L$ identity; independent mpmath quadrature versus native 24-point rule |
| `ppe.dispersion.massive_graviton/v1` | Mirshekari–Yunes–Will Eqs. (28)–(31), with the separate Lorentz-violating term zero | Symbolic wavelength and frequency limits; scalar and native derivatives |
| `ppe.selector.pn_order/v1`, `ppe.wrapper.carrier_phase_only/v1`, `ppe.wrapper.carrier/v2` | Project PN order $n=2p-5$ and negative Fourier phase sign | Selector identity, GR limit, both polarization ratios, complex derivatives, JAX JIT and Torch `compile` with the eager backend |

The wrapper aligns per-waveform arrays to the carrier's batch axes before evaluating the modifier. The `B=N` and `B\ne N` tests compare each waveform's frequency bins against its own independent scalar multiplier; this catches pairwise broadcasting that a shape-only check misses. Standalone helpers accept explicitly broadcastable inputs; this batch alignment belongs to the wrapper.

## Evidence and limitations

[The maintained gate](https://github.com/xangma/diffgw/blob/main/tests/test_ppe_math_reference.py) checks the paper chirp variable at equal and unequal masses and three exponent signs; value, frequency and coefficient gradients in both frontends; the direct $H_0=72$ paper cosmology and $D_0$ versus the $D_L$-eliminated form; redshift holdouts and derivatives; explicit $D_0$ override; mixed finite/infinite wavelength batches; and both complex polarizations against a scalar carrier adapter. Negative distinctions exclude the former total-mass and local-distance substitutions. Frozen holdouts cover component masses 8–35 solar masses, frequencies 30–180 Hz, $z=0,0.1,0.2,0.5,0.7,2$, and finite wavelengths $10^{17}$ and $2\times10^{17}$ m; they do not establish error bounds outside this set. Scalar evaluations use 70-digit mpmath, compared to float64 CPU Torch and JAX. On len, the focused reference and legacy ppE tests passed 17/17 with Torch 2.14.0+cpu, JAX 0.11.2, mpmath 1.3.0 and NumPy 2.3.5. The relative value/gradient gates use tolerances at or below $5\times10^{-13}$ except exact zero tests.

[The amplitude gate](https://github.com/xangma/diffgw/blob/main/tests/test_ppe_amplitude_math_reference.py) checks four signed and zero-coefficient scalar cases at 70-digit precision, including equal and unequal masses and negative, zero and positive paper exponents. It compares factor values and derivatives with respect to frequency, coefficient, chirp mass and exponent against both float64 frontends, including JAX JIT. A batched two-polarization stub checks the amplitude-plus-phase adapter and its Fourier sign. These are sampled component checks, not an error bound or physical validation of the selected carrier.

The helper omits published merger/ringdown branches, spin and higher-mode modifications, and calibration of the underlying carrier. The massive-graviton term is a dispersion specialization, not the full modified-dispersion family. There is no measured graviton-mass bound, external LAL agreement, arbitrary-cosmology support, or waveform-level astrophysical accuracy claim. The papers' plus-sign Fourier convention and carrier's minus-sign convention remain explicitly distinct.

There is no unique generic full-IMR ppE target to compare against. [Yunes–Pretorius Eq. (1) and Eqs. (43)–(52)](https://arxiv.org/pdf/0909.3328v2) offer several inspiral phase families, an independent merger power/phase branch, two ringdown choices, and free transition frequencies. They state that even their equal-mass nonspinning construction is non-unique. A full target must freeze one member of each branch family, its merger and ringdown parameters, both joins and their matching rule, carrier convention and polarization projection. Extending the current inspiral multiplier across an IMRPhenomD or IMRPhenomXAS carrier is the native adapter's algebraic behavior, not a paper-defined full-IMR model.

At the public interface level, [LALInference 7.26 documents a `--TaylorF2ppE` option restricted to TaylorF2, a separately parameterized `--ppe-parameters` interface, and distinct LIV and testing-GR options](https://lscsoft.docs.ligo.org/lalsuite/7.26/lalinference/_l_a_l_inference_init_c_b_c_8c_source.html). The [ppE Bilby waveform-generator documentation](https://ppe.readthedocs.io/en/latest/WaveformGeneratorPPE.html) lists `beta`, `delta_epsilon` and `b` sampling parameters. Those option names do not identify the same full-IMR branch, transition and distance choices as this project. No output-level external parity claim follows from this interface comparison.

At fixed luminosity distance, the [Lean definition](https://github.com/xangma/diffgw/blob/main/formal/SourceCompositions.lean)
uses $t=zu$ and cancels the common factor $z$ in $I_{-2}/I_0$ for $z>0$.
The resulting integrals both run from $u=0$ to $u=1$. At $z=0$ both means
equal $1/E(0)$, so $D_0=D_L$ in common units when $E(0)>0$.
The direct $H_0$ formula retains the integral from $0$ to $z$ and gives
$D_0=0$ there. Lean differentiates the two mean integrands and the
dispersion phase. The test integrates their values and derivatives with mpmath.
[Mirshekari, Yunes & Will, Eqs. (15)–(16)](https://arxiv.org/pdf/1110.2720v2)

## Reproduce the checks

With Torch, JAX x64, SymPy, mpmath and pytest installed, run: `JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:tests python -m pytest -q -ra --reference-device=cpu tests/test_ppe_supported_equations_math_reference.py tests/test_ppe_taylorf2_carrier_math_reference.py tests/test_ppe_amplitude_math_reference.py tests/test_ppe_math_reference.py tests/test_ppe.py`. The five-file gate passed 34 tests in 27.23 s on `len` with Python 3.12.3, Torch 2.14.0+cpu, JAX 0.11.2, SymPy 1.14.0 and mpmath 1.3.0. The four math-reference files participate in strict full-suite discovery. Re-run the combined gate after changing mass variable, exponent mapping, sign, $\pi$ or $c$ factor, redshift or distance integral, quadrature, wrapper forwarding, or either frontend. Broader source branches require separate references before qualification.
