# Accuracy and validation

DiffGW provides native tensor waveform models and inference tools. Each result
below supports a particular implementation, configuration, and numerical check.
A model name or available API does not establish accuracy throughout its
parameter space.

For a specific analysis, first find the [model and its restrictions](models.md).
Next, choose the appropriate comparison. See the [0.1.0 release notes](releases/0.1.0.md)
for the installation checks and the [0.1.0rc1 results](releases/0.1.0rc1.md#what-the-numbers-mean)
for earlier CPU, GPU and proof evidence.

- **Does the code evaluate the specified equation?** Start with the
  [versioned definitions](waveforms/index.md) and [Lean checks](lean.md).
- **Can I substitute one waveform implementation for another?** Match
  [LAL conventions and reference settings](comparison.md#model-specific-differences-from-lal)
  and compare the complex polarizations.
- **Will the model describe an independent signal?** Check the tested
  [physical domain](#waveform-agreement-and-physical-validation) and any
  [remaining limitations](waveforms/qualification-status.md).
- **Can I trust an inference result?** Review the
  [parameter-estimation results](validation/inference/parameter-estimation-results.md)
  for the likelihood and sampled parameters.

## What each check establishes

| Check | Evidence | Scope |
| --- | --- | --- |
| Parameter-estimation validation | [Current results and interpretation](validation/inference/parameter-estimation-results.md), [protocol](validation/inference.md#parameter-estimation-campaign) | Restricted two-parameter references and sampler cases. Original grid outcomes, later noisy studies and incomplete ensemble calibration are reported separately; same-model recovery does not establish physical accuracy. |
| Independent mathematical reference | [Definitions and theorems](math/lean-proofs.md), [run the checks](lean.md) | The tests use Lean exports for expected values and derivatives at selected points. Each specification states the covered inputs and assumptions. |
| Waveform performance and LAL agreement | [FP64 package benchmarks](package_benchmarks.md), with committed CPU/CUDA receipts | Forward evaluation of TaylorF2, IMRPhenomD and IMRPhenomXAS on declared grids and binary samples. Both polarizations are checked; failed configurations remain visible. |
| PyTorch/JAX consistency | [Parity tests](https://github.com/xangma/diffgw/tree/main/tests/parity) | Agreement between two implementations for specified inputs and per-test tolerances. Shared coefficients or shared mistakes can produce agreement. |
| Time-domain performance and PhenomXPy agreement | [T/THM CPU comparison](package_benchmarks.md#phenomxpy-time-domain-comparison-22-september-2026), with a pinned author reference and receipt | Both polarizations on a fixed time segment; every binary checked, with strict-gate failures retained as diagnostic timings. Shared author fits mean this is not independent physical validation. |
| Broader model reference checks | [Differences from LAL](comparison.md#model-specific-differences), [manifest](model_manifest.json), linked archived runs, and CI `parity-oracle-report` artifacts | The [archived runs](provenance_ledger.md#3-reference-evidence-by-model) passed 17/21 catalog cases and 11/13 holdouts. The [current CI inventory](comparison.md#reproducing-model-checks) contains 19 catalog cases and 16 holdouts. Reports separate comparisons with LAL, checks of independently calibrated models and gaps in coverage. |
| Derivatives and Fisher matrices | [Inference parity tests](https://github.com/xangma/diffgw/blob/main/tests/parity/test_inference_parity.py), [Fisher example](../examples/02_fisher_analysis.py) | Selected parameters, models and derivative orders. Waveform-value agreement alone does not validate derivatives or posterior uncertainties. |
| Relative-binning likelihood | [Numerical tests](https://github.com/xangma/diffgw/blob/main/tests/test_relative_binning.py) and inference parity tests | [Local approximation and gradient checks](validation/inference.md#relative-binning). There is no published DiffGW timing campaign establishing a general likelihood speedup. |
| Physical calibration and provenance | [Provenance ledger](provenance_ledger.md) and [third-party notices](../THIRD_PARTY_NOTICES.md) | Literature, calibration sources, component checks, and unresolved asset provenance. A reference implementation check is distinct from independent physical validation. |

## Waveform agreement and physical validation

Start with [execution restrictions](models.md#execution-restrictions) for the
configuration you intend to use. The [differences from LAL](comparison.md#model-specific-differences)
summarize deliberate model differences and unresolved reference failures.
The [PhenomT report](validation/phenomt.md) contains its measured errors,
regression thresholds and component diagnostics.

The [dated FP64 campaign](package_benchmarks.md#numerical-qualification) checks
both polarizations of every timed binary, with direct errors and an explicitly
defined mismatch. Its strict thresholds differ from the model-specific catalog
and precession checks. Each threshold belongs to its stated reference and
configuration; a passing label from one check cannot qualify another.

To assess physical accuracy, check the model against independent signals.
For example, IMRPhenomHM passed a [six-mode LAL comparison](validation/imrphenomhm_lal_six_modes_20260927.md)
on three systems. Separate [numerical-relativity holdouts](waveforms/qualification-status.md#hm-physical-holdouts)
include failures in mode amplitudes and projected strain. Check the calibration,
mode set, viewing angle and alignment used in each comparison.

The [XHM/XPHM phase checks](provenance_ledger.md#210-native-sxs-nr-higher-harmonic-calibrations-imrphenomxhm-xphm)
use reference amplitudes in a restricted ringdown band. They leave the
full waveform's amplitude and phase accuracy open.

## Derivative support and evidence

| Path | Documented support or check | Scope and missing evidence |
| --- | --- | --- |
| Torch/JAX waveform derivatives and Fisher matrices | [Fisher tutorial](tutorials/02_fisher_analysis.md) and [inference parity tests](https://github.com/xangma/diffgw/blob/main/tests/parity/test_inference_parity.py) | Selected models, parameters and orders. Cross-framework agreement is not an independent derivative reference or validation throughout parameter space. |
| IMRPhenomT family on fixed grids | First-order AD; implicit first derivative through frequency inversion | Higher orders through inversion are unsupported; automatic duration is eager and the start mask can be discontinuous. See [model restrictions](imrphenomt.md#arbitrary-grids-and-derivatives). |
| IMRPhenomD relative-binning likelihood | CPU FP64 gradient-vector check for distance and phase, with relative error below `1e-2` required by the test | One perturbation on the stated grid; no posterior-wide mass/spin gradient claim. See [exact test scope](validation/inference.md#relative-binning). |
| Other model/option/parameter combinations | Use model-specific documentation and tests | No complete model-by-parameter derivative qualification matrix is published here. Waveform-value checks and framework autodiff availability do not supply it. |

Automatic differentiation follows the implemented numerical operations. Precision,
interpolation, piecewise branches, solver tolerances and derivative order affect
the result. Independently check the required parameter path, for example against
converged finite differences. Published forward-only timings do not measure
[derivative performance](performance.md#workloads-without-published-measurements).

## Relative binning

The [inference validation report](validation/inference.md#relative-binning)
records the dense-versus-binned likelihood and gradient checks, their grids,
parameters and acceptance criteria. Its approximation must be checked over the
region used for inference; no general likelihood speedup is established by the
waveform campaign.

## Gradients and statistical interpretation

Fisher forecasts and MCMC results require statistical checks beyond derivative
agreement. Read the [inference report](validation/inference.md#gradients-and-statistical-interpretation)
for covariance regularization and interpretation. The [NUTS API walkthrough](tutorials/03_parameter_estimation_nuts.md)
enforces hard prior bounds. Its short chains disagree, so use the example to
learn the API and check convergence separately.

## Reproducing the inference checks

Use the [inference check commands](validation/inference.md#reproducing-the-inference-checks).
The [catalog commands](comparison.md#reproducing-model-checks) and
[PhenomT report](validation/phenomt.md) cover waveform checks. Record revisions,
configurations, results and skips; tests linked on `main` describe the current
checks, whereas dated reports describe their recorded runs. A skipped optional
reference test supplies no agreement evidence.

## Historical waveform checks

The [September 2026 results](validation/waveform-checks-2026-09.md) preserve
the inputs, package versions, failures and measured errors for these comparisons.

- <a id="imrphenomd-intrinsic-derivatives-against-lalsuite-23-september-2026"></a>[IMRPhenomD intrinsic derivatives against LALSuite](validation/waveform-checks-2026-09.md#imrphenomd-intrinsic-derivatives-against-lalsuite-23-september-2026)
- <a id="taylorf2-electric-tides-against-lalsuite-23-september-2026"></a>[TaylorF2 electric tides against LALSuite](validation/waveform-checks-2026-09.md#taylorf2-electric-tides-against-lalsuite-23-september-2026)
- <a id="taylorf2-spin-induced-quadrupoles-against-lalsuite-23-september-2026"></a>[TaylorF2 spin-induced quadrupoles against LALSuite](validation/waveform-checks-2026-09.md#taylorf2-spin-induced-quadrupoles-against-lalsuite-23-september-2026)
