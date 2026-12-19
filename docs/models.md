# Waveform catalog and support

Choose a model by its physical content, then check the evidence and execution
restrictions for the options you need. The catalog records implemented families;
a familiar approximant name does not establish equivalence to an external model.
For availability in other packages, use the [dated package comparison](comparison.md).
For the mapping from every public dispatcher name to a mathematical
specification status, see [specification coverage](waveforms/coverage.md).
The [waveform library](waveforms/index.md) links the versioned definitions
to their equations, options and component evidence. For a first example,
[generate and differentiate IMRPhenomD](tutorials/01_quickstart_and_parity.md).

## Model catalog

| Family | Approximant(s) | Harmonics / Multipoles | Physical Features & Regimes |
| :--- | :--- | :---: | :--- |
| **Post-Newtonian** | `TaylorF2`<br>`TaylorF2_HM`<br>`TaylorF2_Eccentric` | $(2,2)$<br>Eight modes through $\ell=4$<br>$(2,2)$ | 3.5PN point-particle & spin phasing, BNS tidal deformability<br>Leading-order higher-mode amplitudes<br>Moore et al. (2016) 3PN stationary-phase eccentric corrections |
| **Aligned-Spin IMR** | `IMRPhenomD`, `IMRPhenomXAS` | $(2,2)$ | Dominant mode with model-specific [PhenomD](math/imrphenomd-intrinsic.md) and [XAS](math/imrphenomxas.md) calibration and matching conventions |
| **Aligned-Spin Higher Modes** | `IMRPhenomHM` | $(2,2), (2,1), (3,3), (3,2), (4,4), (4,3)$ | Six modes mapped from PhenomD. The [published calibration](math/imrphenomhm-waveform.md#scope-and-status) requires explicit options. |
| **Aligned-Spin Higher Modes** | `IMRPhenomXHM` | $(2,2), (2,1), (3,3), (3,2), (4,4)$ | Five modes with [project-specific ringdown fits](comparison.md#model-specific-differences) |
| **Native Time-Domain IMR** | `IMRPhenomT`, `IMRPhenomTHM`, `IMRPhenomTP`, `IMRPhenomTPHM` | Up to $(5,\pm 5)$ | Aligned or precessing black hole binaries; see the [T-family guide](imrphenomt.md) |
| **Precessing IMR** | `IMRPhenomP` / `IMRPhenomPv2`<br>`IMRPhenomXP`<br>`IMRPhenomXPHM` | $(2,\pm 2)$ twisted<br>$(2,\pm 2)$ twisted<br>Multipolar twisted | Generic 3D spins with NNLO PN precession angles & Wigner $d$-matrices<br>4th-gen precessing carrier with MSA analytical precession<br>Multipolar precession with MSA (`v223`), SpinTaylor (`v320`) and [provisional PNR angles](comparison.md#numerical-precession-spintaylor-and-pnr) (`v330`) |
| **Tidal & Matter** | `IMRPhenomD_NRTidal`<br>`IMRPhenomD_NRTidalv2`<br>`IMRPhenomNSBH` | $(2,2)$<br>$(2,2)$<br>$(2,2)$ | Dietrich et al. (2017) rational Padé BNS tidal phasing (NRTidal v1)<br>Dietrich et al. (2019) NRTidal v2 with self-spin & Planck windowing<br>Neutron star–black hole model with tidal disruption & remnant torus |
| **Effective-One-Body** | `SEOBNR_ROM` / `SEOBNRv4_ROM` | $(2,2)$ | External SEOBNRv4 ROM data with a native Torch/JAX evaluator |
| **Ringdown** | `KerrRingdown` | $(2,2,0)$ and selected $(\ell,m,n)$ | The [220 dispatcher and direct functions](math/kerr-ringdown-public-clean-gate.md) use different angular defaults. The [class API](math/kerr-ringdown-direct-class.md) has separate options. |
| **Bursts and memory** | `SineGaussianWavelet`<br>`MemoryWaveform` | Burst packet<br>Supplied $(2,\pm2)$ modes | Sine-Gaussian glitch model in `torchwave.inference`<br>[Dominant-pair memory](math/memory-dominant-22-direct-class.md) via `evaluate_22`. The older polarization-only calculation is diagnostic. |
| **Continuous waves** | `ContinuousWave` | Twice the rotation frequency | [H1 detector strain](math/continuous-wave-direct-class.md) with Doppler modulation, optional spin-down and two phase laws |
| **Extreme mass-ratio inspirals** | `NewtonianEccentricEMRI`<br>`EMRIKludge` | Multiple harmonics | [Newtonian eccentric polarizations](math/emri-kludge.md) at a fixed observer via each backend's `approximants.emri_kludge` module<br>[Provisional kludge](math/standalone-family-research-ledger.md#emrikludge) with approximate frequencies and a static LISA projection |
| **Tests of gravity** | `ParameterizedPostEinstein` | Modified carrier | [Inspiral amplitude and phase corrections and massive-graviton dispersion](math/ppe-phase-dispersion.md) |
| **Generation and diagnostics** | `get_td_waveform`<br>`hybrid_meco_velocity`, `hybrid_meco_frequency` | Supported TD and FD models<br>Diagnostic | Native T-family evaluation or a conditioned inverse Fourier transform<br>Minimum energy circular orbit estimates in each backend's `approximants.phenom_meco` module |

<a id="backend-support-and-evidence"></a>

## Generating a waveform

Select a frontend with `backend="torch"` or `backend="jax"` in the unified
`diffgw` API, or call `torchwave` / `jaxwave` directly. For example,
`IMRPhenomXP` is available through `get_fd_waveform` in **both** frontends,
just as `TaylorF2`, `IMRPhenomD` and `IMRPhenomXAS` are. The
[generation guide](guides/waveform-generation.md) explains the shared interface;
its examples illustrate that interface rather than enumerate every available model.

| Generation task | Guide |
| --- | --- |
| Generate frequency-domain polarizations | [Frequency grids and batching](guides/waveform-generation.md#frequency-domain-waveforms-get_fd_waveform); [IMRPhenomXP example](guides/waveform-generation.md#imrphenomxp) |
| Set precessing spins, modes, tides or eccentricity | [Model parameters and examples](guides/waveform-generation.md#generic-3d-precessing-spins-msa-spintaylor-pnr), [parameter conventions](conventions.md) |
| Generate native T / THM / TP / TPHM time series | [T-family generation guide](imrphenomt.md#generate-a-sampled-waveform); these models require `get_td_waveform` |
| Convert a supported frequency-domain model to a time series | [Time-domain generation](guides/waveform-generation.md#time-domain-waveforms-get_td_waveform) using a conditioned inverse Fourier transform |

The catalog also includes model classes and diagnostic tools, which have their
own entry points. Consult the [PyTorch](api/torchwave.md) or [JAX](api/jaxwave.md)
API reference for these; a catalog entry does not imply support through both
`get_fd_waveform` and `get_td_waveform`.

## Execution restrictions

Generation, batching, compilation and differentiation are separate capabilities.
Use the [execution guide](guides/execution.md) for device, precision and transform
setup, then check the restrictions of the model and options you select:

- **T family:** native time-domain evaluation only. Parameter batches share a
  time grid. Fixed grids support first derivatives; higher derivatives through
  frequency inversion are unsupported. Automatic duration selection is eager;
  supply a fixed duration inside JAX transformations. See the
  [grid and derivative restrictions](imrphenomt.md#arbitrary-grids-and-derivatives).
- **SEOBNR_ROM / SEOBNRv4_ROM:** native evaluation requires a selected
  [external data asset](external-data.md) and the `rom-official` extra for
  HDF5 access. The JAX evaluator can locate the tables without PyTorch
  starting in 0.1.0. RC2 requires both backends for this model.
- **IMRPhenomHM and IMRPhenomXHM** accept the positive-$m$ mode labels shown
  above. The projection accounts for their partners. Only IMRPhenomHM
  accepts $(4,3)$ in this pair of models.
- **Precessing and higher-mode paths:** mode selection and the precession
  prescription can change batching and derivative support. Check the
  [precession examples](guides/waveform-generation.md#generic-3d-precessing-spins-msa-spintaylor-pnr)
  and [numerical-precession restrictions](comparison.md#numerical-precession-spintaylor-and-pnr).
- **Precision and devices:** PyTorch MPS does not support the FP64 examples;
  use CPU on Apple Silicon. JAX's [Kerr spectral solver](math/kerr-ringdown-source-angular-gate.md)
  uses differentiable inverse iteration. See [hardware guidance](guides/execution.md#hardware-acceleration-and-precision)
  and [model-specific limitations](comparison.md#model-specific-differences).

<a id="differentiation-and-hardware"></a>

## Validation coverage

Evidence answers **what was checked, with which settings**. It does not define
which waveforms can be generated. The published timing campaigns cover selected
models and settings; that is a measurement scope, not the full supported catalog.

- **Measured execution and waveform agreement:** the
  [FP64 campaign](package_benchmarks.md) covers `TaylorF2`, `IMRPhenomD` and
  `IMRPhenomXAS` with Torch eager/compiled and JAX JIT on CPU/CUDA for specified
  grids and populations. Its [accuracy qualifications](package_benchmarks.md#accuracy-across-the-measured-configurations)
  include failed configurations. These measurements do not establish other
  models' performance or support on other accelerators. A separate
  [PhenomXPy comparison](package_benchmarks.md#phenomxpy-time-domain-comparison-22-september-2026)
  measures T/THM on CPU with Torch eager and JAX JIT; failed strict agreement
  checks are marked as diagnostic timings.
- **Model-specific reference agreement:** [Differences from LAL](comparison.md#model-specific-differences)
  records configurations, deliberate differences and unresolved discrepancies,
  including XP's precession, final-spin and reference-phase choices. Independent
  all-eight leading amplitudes for `TaylorF2_HM` agree with a checksum-pinned
  author supplement. Its signed leading terms, nonspinning phase, and Eq. (11)
  normalization also agree for an all-eight unwindowed complex raw-mode slice
  with `f_ref=None`. An independent [eight-mode complex waveform comparison](math/taylorf2-hm.md)
  remains open. The supplement leaves the aligned-spin phase, projection,
  reference-frequency and cutoff conventions to the caller. Physical
  validation remains unavailable.
  ROM evidence applies to the selected asset. The [T-family report](validation/phenomt.md)
  is a separate record.
- **Derivatives:** [derivative support and evidence](validation.md#derivative-support-and-evidence)
  states the checked parameters, derivative orders and restrictions. Waveform-value
  agreement and framework autodiff do not establish derivative accuracy.

The [validation overview](validation.md) distinguishes mathematical-reference
checks, frontend consistency, external-reference agreement and physical validation.
The [manifest](model_manifest.json) records selected configurations, not a complete
support matrix; it does not yet include the T family. Treat a missing check as
unestablished evidence, not as evidence that generation is unavailable.

The unvalidated native SEOBNR surrogate, `SEOBNR_ODE` / `SEOBNRv4Published`
assemblies, `TEOBResumS` waveform, `SpinPrecessionODE` and experimental XHM
phase connections are development-branch work and are unavailable in releases.
The [retired-route record](waveforms/research/retired-release-surface.md)
preserves former names, manifest metadata, and research provenance.
`SEOBNR_ROM`, including direct class construction, consistently selects the
official external-data evaluator. Independently tested EOB equation components
have a separate scope: the retained generic 3PN and TEOB Hamiltonians are
nonspinning; the TEOB component supports vacuum parameters only. These
components do not constitute validated complete EOB waveform models.

## Parameter domains and conventions

The [campaign populations](package_benchmarks.md#workload-and-environment) are
**tested domains**, not calibration boundaries. Restricted cases and component
checks must not be extrapolated to a model's entire physical domain. Where a
calibration range or option is not established by the linked model documentation
and provenance, this catalog makes no domain-wide accuracy claim.

The [waveform guide](guides/waveform-generation.md)
describes generation. The [parameters and conventions reference](conventions.md)
covers units, reference phase/frequency, spin frames, sampling and mode selection. The
[T-family guide](imrphenomt.md) specifies its time origin, duration, conventions
and rejected options. Other model-specific conventions are recorded in the
[manifest](model_manifest.json) and [differences from LAL](comparison.md#model-specific-differences).
