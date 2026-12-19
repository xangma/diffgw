# diffGW

Generate gravitational-wave signals and their derivatives in native
PyTorch or JAX. Use either backend to evaluate a single source, batch a
population or connect a waveform to a likelihood.

<div class="start-links" markdown>

[Install diffGW](installation.md){ .md-button .md-button--primary }
[Generate a waveform](tutorials/01_quickstart_and_parity.md){ .md-button }

</div>

[PyPI](https://pypi.org/project/diffgw/) · [0.1.0 release notes](releases/0.1.0.md) ·
[Compatibility and checks](releases/0.1.0.md#compatibility-and-checks)

<a id="installation"></a>
<a id="quickstart"></a>
<a id="documentation-navigation"></a>

## Your first waveform

The [first tutorial](tutorials/01_quickstart_and_parity.md) starts with
two black holes of 30 and 25 solar masses. Compute both polarizations,
then differentiate the plus amplitude at 100 Hz. You can run the example
on a CPU. To adapt it, choose a [waveform model](models.md) and check its
[units and conventions](conventions.md).

## Plan an analysis

<div class="grid cards" markdown>

-   :material-waveform: **Generate a signal**

    Select the grid, modes and spins, then evaluate one source or a batch.

    [Model options](guides/waveform-generation.md) · [Gradients](guides/execution.md)

-   :material-chart-bell-curve: **Infer source parameters**

    Project onto a detector, construct a likelihood and check a posterior.

    [Inference](guides/inference.md) · [Sampling](guides/parameter-estimation.md)

-   :material-function-variant: **Check the mathematics**

    Find an equation, follow its sources and inspect its proof assumptions.

    [Specifications](waveforms/index.md) · [Optional Lean checks](lean.md)

-   :material-chart-line: **Assess a result**

    Compare numerical evidence or estimate runtime for your workload.

    [Validation](validation.md) · [Performance](performance.md)

</div>

<a id="waveform-models-framework-parity"></a>

## Reference

- [Unified API](api/diffgw.md) · [PyTorch](api/torchwave.md) · [JAX](api/jaxwave.md) · [Command-line tools](guides/cli.md)
- [Model support](models.md) · [Qualification status](waveforms/qualification-status.md) · [Package comparisons](comparison.md)
- [Fisher tutorial](tutorials/02_fisher_analysis.md) · [Inference results](validation/inference/parameter-estimation-results.md)

diffGW's original software is MIT-licensed. Consult the
[provenance ledger](provenance_ledger.md), [external datasets](external-data.md),
[citations](../CITATIONS.md) and [third-party notices](../THIRD_PARTY_NOTICES.md)
for the sources and terms that apply to your model.
