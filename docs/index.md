# diffGW

diffGW generates gravitational-wave signals and their derivatives in native
PyTorch and JAX. You can use either backend to evaluate a single source,
batch a population or connect a supported waveform to a likelihood.

[Version 0.1.0rc1 release notes and validation results](releases/0.1.0rc1.md)

<a id="installation"></a>
<a id="quickstart"></a>

## Your first waveform

1. [Install one backend](installation.md) from source or a local wheel.
2. [Generate an aligned-spin binary](tutorials/01_quickstart_and_parity.md) with
   IMRPhenomD. Inspect the plus amplitude at 100 Hz, then differentiate it with respect to the primary mass.
3. [Choose a model](models.md) for your system. Check its
   [units, spin conventions and frequency grid](conventions.md) before
   changing the example.

<a id="documentation-navigation"></a>

## Plan an analysis

| Goal | Where to start |
| --- | --- |
| Generate time or frequency samples, select modes or add tides | [Waveform generation](guides/waveform-generation.md) |
| Batch sources and differentiate through a waveform | [Execution and gradients](guides/execution.md) |
| Project onto a detector or construct a likelihood | [Inference tools](guides/inference.md) and [Fisher tutorial](tutorials/02_fisher_analysis.md) |
| Sample a posterior and interpret diagnostics | [Parameter estimation](guides/parameter-estimation.md) and [tested examples](validation/inference/parameter-estimation-results.md) |
| Estimate runtime for a workload | [Performance](performance.md) and [benchmark protocol](benchmarking_protocol.md) |
| Find a function or command | [Unified API](api/diffgw.md), [PyTorch](api/torchwave.md), [JAX](api/jaxwave.md) and [CLI](guides/cli.md) |

<a id="waveform-models-framework-parity"></a>

## Check the evidence

[Validation](validation.md) distinguishes agreement between backends,
comparisons with external implementations and tests of the physical model.
For a particular waveform, check the [qualification status](waveforms/qualification-status.md)
for the tested parameters and limitations. The [package comparison](comparison.md)
and [differences from LAL](differences_from_lal.md) explain how model choices
affect comparisons.

The [waveform library](waveforms/index.md) links versioned specifications to
their sources. The [mathematical reference](math/index.md) describes the
equation checks. You can [rerun the Lean proofs](lean.md) separately from
ordinary waveform generation.

diffGW's original software is MIT-licensed. Consult the
[provenance ledger](provenance_ledger.md), [external datasets](external-data.md),
[citations](../CITATIONS.md) and [third-party notices](../THIRD_PARTY_NOTICES.md)
for the sources and terms that apply to your model.
