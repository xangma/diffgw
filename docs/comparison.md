# DiffGW and related waveform packages

This page is a dated coverage map for DiffGW, LALSimulation, Ripple, PhenomXPy
and GWFAST. It records named models and execution boundaries documented by each
project; a shared name does not establish identical physics, conventions,
parameter domains or validation. See [differences from LAL](#model-specific-differences-from-lal)
for model-specific numerical and convention differences, [validation](validation.md)
for evidence, and [performance](performance.md) for measured benchmark
workloads.

## Waveform coverage

<a id="reading-the-coverage-table"></a>

Checked **22 September 2026**; see [sources and versions](#sources-and-versions).
The table covers DiffGW's catalog and selected alternatives, not every model in
other packages. Entries identify named models or explicitly grouped variants.
LAL denotes LALSimulation.

**Legend**

- **✓** (native): the package documents an implementation of the named model.
- **✓ + asset** (native with an external asset): evaluation requires separately acquired model or calibration data.
- **E** (external wrapper): the package calls another library's implementation.
- **-** (not listed): the checked documentation does not name the variant; this does not establish that it is unsupported.
- **?** (unverified): the documentation is insufficient to assign a status.
- **W?** (wrapper unverified): GWFAST documents a generic LAL interface, but support for this model and its options is unconfirmed.

These statuses describe documented availability, not accuracy or calibration.
Notes below each group explain model-specific qualifications. For DiffGW's
frontend scope and validation evidence, see the [model catalogue](models.md).

<div class="waveform-coverage" markdown="1">

### Post-Newtonian

| Model or variant | DiffGW | LAL | Ripple | Phenom<wbr>XPy | GWFAST |
| --- | --- | --- | --- | --- | --- |
| `TaylorF2` <sup>1</sup> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native (tidal-capable)" aria-label="Native (tidal-capable)">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Native (TaylorF2_RestrictedPN)" aria-label="Native (TaylorF2_RestrictedPN)">✓</abbr> |
| `TaylorF2_HM` <sup>2</sup> | <abbr title="Native (eight modes)" aria-label="Native (eight modes)">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> |
| `TaylorF2_Eccentric` <sup>3</sup> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native (TaylorF2Ecc)" aria-label="Native (TaylorF2Ecc)">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Native (eccentric option)" aria-label="Native (eccentric option)">✓</abbr> |

<div class="coverage-notes" markdown="1">

- **1.** Ripple: Native (tidal-capable). GWFAST: Native (`TaylorF2_RestrictedPN`).
- **2.** DiffGW: Native (eight modes).
- **3.** LALSimulation: Native (`TaylorF2Ecc`). GWFAST: Native (eccentric option).

</div>

### Aligned-spin IMR

| Model or variant | DiffGW | LAL | Ripple | Phenom<wbr>XPy | GWFAST |
| --- | --- | --- | --- | --- | --- |
| `IMRPhenomD` | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> |
| `IMRPhenomHM` | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> |
| `IMRPhenomXAS` | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> |
| `IMRPhenomXHM` | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Wrapper unverified" aria-label="Wrapper unverified">W?</abbr> |

### Tidal models

| Model or variant | DiffGW | LAL | Ripple | Phenom<wbr>XPy | GWFAST |
| --- | --- | --- | --- | --- | --- |
| `IMRPhenomD_NRTidal` | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> |
| `IMRPhenomD_NRTidalv2` | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> |
| `IMRPhenomNSBH` | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> |
| `IMRPhenomXAS_NRTidalv2` | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Wrapper unverified" aria-label="Wrapper unverified">W?</abbr> |
| `IMRPhenomXAS_NRTidalv3`, `IMRPhenomXP_NRTidalv3` | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Wrapper unverified" aria-label="Wrapper unverified">W?</abbr> |

### Precessing IMR

| Model or variant | DiffGW | LAL | Ripple | Phenom<wbr>XPy | GWFAST |
| --- | --- | --- | --- | --- | --- |
| `IMRPhenomP` | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Wrapper unverified" aria-label="Wrapper unverified">W?</abbr> |
| `IMRPhenomPv2` | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Wrapper unverified" aria-label="Wrapper unverified">W?</abbr> |
| `IMRPhenomXP`, `IMRPhenomXPHM` | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Wrapper unverified" aria-label="Wrapper unverified">W?</abbr> |
| XPHM MSA, SpinTaylor and PNR options <sup>4</sup> | <abbr title="Native (documented options)" aria-label="Native (documented options)">✓</abbr> | <abbr title="Unverified (options not enumerated here)" aria-label="Unverified (options not enumerated here)">?</abbr> | <abbr title="Unverified (options not enumerated here)" aria-label="Unverified (options not enumerated here)">?</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Wrapper unverified" aria-label="Wrapper unverified">W?</abbr> |

<div class="coverage-notes" markdown="1">

- **4.** DiffGW: Native (documented options). LALSimulation: Unverified (options not enumerated here). Ripple: Unverified (options not enumerated here).

</div>

### Time-domain IMR

| Model or variant | DiffGW | LAL | Ripple | Phenom<wbr>XPy | GWFAST |
| --- | --- | --- | --- | --- | --- |
| `IMRPhenomT`, `IMRPhenomTHM`, `IMRPhenomTP`, `IMRPhenomTPHM` | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Wrapper unverified" aria-label="Wrapper unverified">W?</abbr> |

### Effective-one-body

| Model or variant | DiffGW | LAL | Ripple | Phenom<wbr>XPy | GWFAST |
| --- | --- | --- | --- | --- | --- |
| `SEOBNR_ROM`, `SEOBNRv4_ROM` <sup>5</sup> | <abbr title="Native + external asset" aria-label="Native + external asset">✓ + asset</abbr> | <abbr title="Native (SEOBNRv4_ROM)" aria-label="Native (SEOBNRv4_ROM)">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Wrapper unverified" aria-label="Wrapper unverified">W?</abbr> |
| `SEOBNRv4HM`, `SEOBNRv4P`, `SEOBNRv4PHM` | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Wrapper unverified" aria-label="Wrapper unverified">W?</abbr> |
| `SEOBNRv4_ROM_NRTidalv2`, `SEOBNRv4_ROM_NRTidalv2_NSBH`, `SEOBNRv4T_surrogate` | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Wrapper unverified" aria-label="Wrapper unverified">W?</abbr> |
| `SEOBNRv5_ROM`, `SEOBNRv5HM_ROM`, `SEOBNRv5_ROM_NRTidalv3` | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Wrapper unverified" aria-label="Wrapper unverified">W?</abbr> |
| `TEOBResumS` | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Wrapper unverified" aria-label="Wrapper unverified">W?</abbr> |
| `TEOBResumSPA` | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="External" aria-label="External">E</abbr> |

<div class="coverage-notes" markdown="1">

- **5.** LALSimulation: Native (`SEOBNRv4_ROM`).

</div>

### NR surrogate

| Model or variant | DiffGW | LAL | Ripple | Phenom<wbr>XPy | GWFAST |
| --- | --- | --- | --- | --- | --- |
| `NRSur4d2s`, `NRSur7dq4` | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Wrapper unverified" aria-label="Wrapper unverified">W?</abbr> |

### Ringdown and bursts

| Model or variant | DiffGW | LAL | Ripple | Phenom<wbr>XPy | GWFAST |
| --- | --- | --- | --- | --- | --- |
| `KerrRingdown` | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Unverified" aria-label="Unverified">?</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> |
| `SineGaussian` <sup>6</sup> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Native (burst routines)" aria-label="Native (burst routines)">✓</abbr> | <abbr title="Native (time domain)" aria-label="Native (time domain)">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> |
| `MemoryWaveform` | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> |

<div class="coverage-notes" markdown="1">

- **6.** LALSimulation: Native (burst routines). Ripple: Native (time domain).

</div>

### Continuous waves

| Model or variant | DiffGW | LAL | Ripple | Phenom<wbr>XPy | GWFAST |
| --- | --- | --- | --- | --- | --- |
| `ContinuousWave` <sup>7</sup> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Unverified" aria-label="Unverified">?</abbr> | <abbr title="Not listed under this name" aria-label="Not listed under this name">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> |
| `ExactPulsarSignal`, `PulsarSignal`, `BinaryPulsarSignal` <sup>8</sup> | <abbr title="Not listed under these names" aria-label="Not listed under these names">-</abbr> | <abbr title="Unverified" aria-label="Unverified">?</abbr> | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> |

<div class="coverage-notes" markdown="1">

- **7.** Ripple: Not listed under this name.
- **8.** DiffGW: Not listed under these names.

</div>

### Specialized

| Model or variant | DiffGW | LAL | Ripple | Phenom<wbr>XPy | GWFAST |
| --- | --- | --- | --- | --- | --- |
| `EMRIKludge`, `ParameterizedPostEinstein`, `HybridMECO` | <abbr title="Native" aria-label="Native">✓</abbr> | <abbr title="Unverified" aria-label="Unverified">?</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> | <abbr title="Not listed" aria-label="Not listed">-</abbr> |

</div>

The LAL column is based on the [LALSimInspiral approximant API][lal-inspiral]
and [LALSimulation module index][lal-modules]. The Ripple column uses the
project's [current waveform catalogue][ripple-catalogue]. PhenomXPy's official
repository documents the four T-family entries in its [README][phenomxpy].
GWFAST's [waveform documentation][gwfast-waveforms] identifies its native Python
models and its separate [LAL and TEOBResumS wrappers][gwfast-waveforms].

`Native` does not mean the implementation is independent of published
calibration data. `External` identifies a runtime wrapper; it
also does not imply numerical equivalence. For all columns, omitted options,
modes, domains and derivative orders remain unverified.

`TEOBResumSPA` is a separately named frequency-domain
variant, not a claim of identical behavior to `TEOBResumS`.

<a id="what-diffgw-provides"></a>
<a id="how-diffgw-differs"></a>

## Execution capabilities

Model coverage and execution capabilities are separate questions. The following
summary records the interfaces documented on the same date; it does not infer
support for every model in a package's catalogue.

| Package | Native execution interfaces | Batching and compilation | Differentiation and external boundaries |
| --- | --- | --- | --- |
| **DiffGW** | Native PyTorch (`torchwave`) and JAX (`jaxwave`) frontends under `diffgw`; frequency- and time-domain models are listed in the [catalogue](models.md). | Waveforms expose batch-shaped tensor evaluation. Supported paths document `torch.compile` and `jax.jit`; measured CPU/CUDA scope is in [performance](performance.md). | Automatic differentiation is model- and path-specific. Native evaluation does not call LAL; ROMs and explicitly documented data assets remain external. See [validation](validation.md). |
| **LALSimulation** | LAL's documented high-level routines generate time- or frequency-domain waveforms for named approximants. | The checked API documents scalar waveform-generation entry points and sequence/grid variants; this page makes no blanket claim about tensor batching or autodiff. | No general native PyTorch/JAX autodiff interface is documented in the checked LAL pages. |
| **Ripple** | Differentiable JAX waveform functions; the current catalogue lists frequency-domain CBC models, time-domain bursts and continuous waves. | JAX execution supports compilation and accelerator use; see the [project documentation][ripple-readme]. | Support depends on the model and transformed path. The current catalogue does not list the T family. |
| **PhenomXPy** | Python T, THM, TP and TPHM implementations, with time-domain and Fourier-transformed polarizations. | The README documents Numba CPU acceleration and CuPy GPU execution, parallelized over time samples. [T/THM CPU timings](package_benchmarks.md#phenomxpy-time-domain-comparison-22-september-2026) compare it with DiffGW. | The README does not document a native PyTorch/JAX autodiff interface. |
| **GWFAST** | Vectorised Python waveform models plus detector/Fisher analysis; native model list is in the [waveform documentation](https://gwfast.readthedocs.io/en/latest/waveforms.html). | Native models are documented as vectorised; the package uses JAX for automatic differentiation. | LAL and TEOBResumS are explicit wrappers; the documentation states that derivatives through wrapped models use numerical differentiation. |

For DiffGW's actual model options, derivative order, device limits and
unresolved cases, use the [model catalogue](models.md), [usage guidance](usage.md)
and [validation evidence](validation.md). For LAL-reference differences, use
[model-specific differences](#model-specific-differences-from-lal).

## Related analysis and waveform projects

[Jim](https://github.com/GW-JAX-Team/Jim) provides JAX Bayesian inference using
Ripple. [Bilby](https://bilby-dev.github.io/bilby/api/bilby.gw.source.html) and
[PyCBC](https://pycbc.org/pycbc/latest/html/waveform.html) provide analysis
frameworks that integrate waveform providers. [WF4Py](https://github.com/CosmoStatGW/WF4Py)
supplies standalone Python waveform models associated with GWFAST.
[pySEOBNR](https://waveforms.docs.ligo.org/software/pyseobnr),
[TEOBResumS](https://teobresums.bitbucket.io/) and
[GWSurrogate](https://github.com/sxs-collaboration/gwsurrogate) are related
model and data projects with their own calibration domains and assets.

## Sources and versions

Coverage was checked on **22 September 2026**. The DiffGW column describes this
checkout; timing receipts separately pin their own source revision. The LAL
approximant list is pinned to **LALSuite 7.26 / LALSimulation 6.2.1**; its module
index is rolling documentation. Ripple's stable catalogue, PhenomXPy's main-branch
README and GWFAST's latest documentation are moving targets. The GWFAST page
identifies itself as **1.1.2**. These are documentation observations, not fresh
execution tests of every entry. Recheck sources when updating this table.

<a id="measured-batch-performance"></a>

Published timing results are in [Performance](performance.md).

<a id="physics-coverage-and-scientific-agreement"></a>

## Model-specific differences from LAL

When substituting a diffGW model for a LAL waveform, first match the
[inputs](models.md) and [parameter conventions](conventions.md).
The table separates intentional modeling choices from unresolved differences.
Follow each link for the tested configuration, revision and thresholds.

| Model or path | Nature of the difference | What to do before using it |
| --- | --- | --- |
| TaylorF2 | The dated FP64 campaign misses its strict direct-error gate, despite very small mismatch. The [electric-tidal oracle](validation/waveform-checks-2026-09.md#taylorf2-electric-tides-against-lalsuite-23-september-2026) agrees for nonspinning binaries, but a spinning binary with nonzero deformabilities shows an additional response in the LAL call even at tidal PN order zero. | Inspect [both metrics and thresholds](package_benchmarks.md#accuracy-across-the-measured-configurations); treat spinning-tidal LAL substitution as unqualified. |
| IMRPhenomD / XAS | Agreement is established for the campaign's configurations, with explicit phase and time conventions. | Match options and grids; do not extrapolate the campaign to untested parameters or derivatives. |
| IMRPhenomXP | Agreement depends on precession and reference-phase options; aligned and small-spin residuals remain. | Use the recorded option set below and check your configuration independently. |
| IMRPhenomXHM / XPHM, including SpinTaylor / PNR | Independent higher-mode calibration is intentional. Numerical precession and attachment introduce additional differences. | Treat the carrier and angle prescriptions as scientific model choices; inspect the component checks and their limits below. |
| IMRPhenomT / THM / TP / TPHM | Sampling and epoch conventions differ; comparisons require matching precession and remnant-spin options. Numerical-precession residuals remain unresolved. | Use the [model guide](imrphenomt.md) and [reference report](validation/phenomt.md); the strongly spinning 10:1 case is a known concern. |
| TaylorF2_HM | Leading-order higher modes extend the dominant-mode reference. Paper/scalar checks cover all eight; pinned LAL checks the angular basis and only the `(2,2)` waveform. | Do not describe angular agreement or the dominant-mode case as exact all-eight external waveform parity. |
| SEOBNR_ROM | The selected data asset defines the surrogate. | Match and record the asset before interpreting a reference comparison. |


### Model-specific differences

DiffGW implements waveform physics in its own tensor backends. The following
details explain how its coefficients, conventions, calibration and numerical
methods relate to LAL, and summarize the available reference evidence.

| Model or family | DiffGW implementation | Reference evidence |
| --- | --- | --- |
| **IMRPhenomD / IMRPhenomXAS** | Published models with explicit coefficient precision, reference-phase and time-origin conventions. XAS uses the author-supplied symbolic calibration deposit identified in the provenance ledger. | Both DiffGW frontends pass the strict LAL gate for all measured D/XAS configurations in the [FP64 campaign](package_benchmarks.md#accuracy-across-the-measured-configurations). |
| **IMRPhenomXP** | The clean MSA version-223, `final_spin_mod=3` route uses a paper-derived physical opening on one-spin-aligned rows. Valid unequal-mass generic two-spin rows also use the clean source chart at nonzero `phi0`; the observer-azimuth map is derived from the published frame conventions. Convention 6 applies its quadrupole output phase to clean convention 1. | Frozen generic convention-1 cases agree closely. The declared generic nonzero-`phi0` fixture passes the unchanged strict public-binary gate for conventions 0/1/6. Equal-mass and near-aligned v223 boundary comparisons still fail; the physical aligned convention-6 waveform has a measured residual of (10^{-5})–(5\times10^{-5}). See the [boundary qualification](validation/xp_xphm_boundary_qualification_20260925.md) and [boundary analysis](waveforms/research/xp-v223-reference-closure.md#physical-zero-nutation-continuation-2026-09-24). |
| **IMRPhenomXHM / IMRPhenomXPHM** | Five modes: `(2,2)`, `(2,1)`, `(3,3)`, `(3,2)` and `(4,4)`. The four higher modes use independent SXS-based ringdown fits and native Kerr QNM calculations; XPHM adds the [paper-backed rotation layer](waveforms/research/xphm-precession-reference-closure.md) to this declared carrier dependency. | The calibration differs from LAL's. A [2026-09-25 binary-oracle receipt](validation/xhm_xphm_binary_oracle_20260925.json) records four frozen public-binary diagnostics; every strict catalog and holdout gate remains failed. Executable paper-derived math/reference gates are maintained separately in the test suite. |
| **TaylorF2_HM** | Literature-based frequency-domain PN extension with eight leading-order modes through `l=4`: `(2,2)`, `(2,1)`, `(3,1)`, `(3,2)`, `(3,3)`, `(4,2)`, `(4,3)`, `(4,4)`. | Published equations and an independent scalar kernel cover all eight. Pinned LAL externally checks the angular basis, but its TaylorF2 waveform API supplies only the dominant carrier. Exact all-eight external waveform parity, higher-PN completeness, spin-amplitude completeness, and physical accuracy remain unresolved in the manifest. |
| **SEOBNR_ROM** | Data-backed reduced-order evaluation; the chosen surrogate and calibration asset define the model. Official SEOBNRv4ROM data are external. | Validation applies to the selected asset. See [external data](external-data.md) for acquisition and [third-party notices](../THIRD_PARTY_NOTICES.md) for unresolved redistribution terms. |

The EOB [peak locator](../src/torchwave/approximants/eob/continuous_matching.py)
solves a natural cubic spline's derivative on accepted samples, selecting an
interior maximum and rejecting unresolved or tied maxima. The selected root is
locally differentiable, while interval and maximum selection remain piecewise;
continuous attachment does not remove integration-step dependence.
The [Kerr 220 angular convention](math/kerr-ringdown-public-clean-gate.md)
depends on the call. The named frequency-domain dispatcher retains
`public_compat` for the 220 energy route. The direct `kerr220_td` and
`kerr220_fd` functions use the spectral angular solution by default.
Pass `angular_convention` explicitly to select the same convention on both.

### Numerical precession, SpinTaylor and PNR

`IMRPhenomXPHM-SpinTaylor` (`prec_version=320`) integrates spin-precession
equations with fixed-grid RK4 in velocity space. `IMRPhenomXPNR`
(`prec_version=330`, `final_spin_mod=2`) is presently a provisional composition
of partially NR-tuned PNR angles with DiffGW's native symmetric XHM
coprecessing carrier. It is not the full 2025 XPNR prescription: transition-spin
mapping, published angle attachment/continuation, XHM-CP coefficient
deformations, effective ringdown frequencies and dominant-mode asymmetry remain
open. The exact component evidence and reduction relationships are in the
[XPNR ledger](waveforms/research/imrphenomxpnr.md).

The [SpinTaylor tests](https://github.com/xangma/diffgw/blob/5226141/tests/test_imrphenom_xphm_spintaylor.py)
and [PNR tests](https://github.com/xangma/diffgw/blob/5226141/tests/test_imrphenom_xpnr.py)
use optimized plus-polarization overlaps with model-specific tolerances.
Their scope differs from the direct, both-polarization gate in the
[FP64 campaign](package_benchmarks.md#numerical-qualification); these variants
were not timed in that campaign. The [September XPNR checks](math/imrphenomxpnr-components.md#evidence-and-limitations)
report four passes at the `0.99` acceptance threshold. This result applies
only to the tested cases and the optimized overlap metric.

### Native IMRPhenomT family

T, THM, TP and TPHM have native time-domain evaluation in both frontends.
The precessing variants offer NNLO (default), MSA and numerical prescriptions;
reference comparisons must match angle and remnant-spin options. Fixed-grid
first derivatives are supported, with restrictions on frequency inversion and
automatic duration selection described in the [model guide](imrphenomt.md).

The [reference-validation report](validation/phenomt.md) records author checks,
LAL regression criteria, measured residuals and diagnostic experiments. Numerical
precession retains unresolved reference differences, including the strongly
spinning 10:1 case; agreement in the documented cases does not establish accuracy
throughout parameter space or independent physical accuracy.

### Reproducing model checks

To reproduce the [CI comparisons](https://github.com/xangma/diffgw/blob/main/.github/workflows/ci.yml)
with LAL, use a Git checkout and a Python 3.11 environment. The fetch
command downloads the [external SEOBNRv4 ROM data](external-data.md)
if missing and verifies the checksum.

```sh
python -m pip install -e '.[reference,all,dev]' lalsuite==7.26.15 pycbc==2.11.0
export LAL_DATA_PATH="$HOME/.cache/diffgw/lal-oracle-data"
python scripts/fetch_lal_oracle_data.py "$LAL_DATA_PATH"
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m scripts.run_oracle_ci
```

The [CI script](https://github.com/xangma/diffgw/blob/main/scripts/run_oracle_ci.py)
checks 19 frozen catalog cases and 16 holdouts. It writes
`parity_results.json`, `parity_holdout_results.json` and
`parity_ci_summary.json` in the working directory. The summary reports
case results and gaps in whole-catalog coverage separately. The harness
compares PyTorch waveforms with the external binary. Additional tests
exercise both frontends, including the [six-mode IMRPhenomHM comparison](validation/imrphenomhm_lal_six_modes_20260927.md).

For individual reports, run the harness directly in the same environment.

```sh
PYTHONPATH=src python tests/parity_harness.py --scope=analytic --strict
PYTHONPATH=src python tests/parity_harness.py --scope=catalog --strict
```

The catalog command exits with a failure when coverage is incomplete,
even if every executable comparison passes. Each result records its
reference identity, metrics and scope.
The [benchmark protocol](benchmarking_protocol.md#12-the-gatekeeper-rule-parity-first)
sets out how those checks qualify performance results, and the
[package benchmark report](package_benchmarks.md#reproduction-and-receipts)
provides timing receipts and reproduction commands.

[lal-inspiral]: https://lscsoft.docs.ligo.org/lalsuite/7.26/lalsimulation/group___l_a_l_sim_inspiral__h.html
[lal-modules]: https://lscsoft.docs.ligo.org/lalsuite/lalsimulation/modules.html
[ripple-readme]: https://github.com/GW-JAX-Team/ripple
[ripple-catalogue]: https://gw-jax-team.github.io/ripple/stable/guides/catalogue/
[phenomxpy]: https://gitlab.com/imrphenom-dev/phenomxpy/-/blob/main/README.md
[gwfast-waveforms]: https://gwfast.readthedocs.io/en/latest/waveforms.html
