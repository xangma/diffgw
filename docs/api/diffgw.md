# `diffgw` API

Call `diffgw.get_fd_waveform` or `diffgw.get_td_waveform` with
`backend="torch"` (the default) or `backend="jax"`. The dispatcher forwards
the other arguments to [torchwave](torchwave.md) or [jaxwave](jaxwave.md).
Use the [first waveform](../tutorials/01_quickstart_and_parity.md) to check
the grid, output shape and mass derivative.

For physical coverage and execution restrictions, see [model support](../models.md).
For numerical qualification, see [accuracy and validation](../validation.md).
For source-backed model and component relationships, see the
[waveform library](../waveforms/index.md).

---

## Unified Waveform Dispatch

::: diffgw.get_fd_waveform
    options:
      show_root_heading: true
      heading_level: 3

::: diffgw.get_td_waveform
    options:
      show_root_heading: true
      heading_level: 3

::: diffgw.WaveformGenerator
    options:
      show_root_heading: true
      heading_level: 3

::: diffgw.list_approximants
    options:
      show_root_heading: true
      heading_level: 3

## Parameter estimation

The [parameter estimation guide](../guides/parameter-estimation.md) shows
how to combine these objects on CPU or GPU. Use `torch` for native
PyTorch sampling or `pe-jax` for JAX with NumPyro. The
[IMRPhenomD example](../tutorials/04_public_parameter_estimation.md)
combines a dense detector likelihood and two uniform mass priors.

::: diffgw.inference.WhittleLikelihood
    options:
      show_root_heading: true
      heading_level: 3

::: diffgw.inference.UniformBoxPrior
    options:
      show_root_heading: true
      heading_level: 3
      members: [bounds]

::: diffgw.inference.Posterior
    options:
      show_root_heading: true
      heading_level: 3
      members: [asarray, parameters, log_prob, to_unconstrained, from_unconstrained, log_prob_unconstrained]

::: diffgw.inference.run_nuts
    options:
      show_root_heading: true
      heading_level: 3

::: diffgw.inference.PEResult
    options:
      show_root_heading: true
      heading_level: 3
      members: [posterior_samples, to_numpy]

## Waveform library metadata

`diffgw.waveforms` describes the models, components and versioned scopes in the
[waveform library](../waveforms/index.md). Use `list_waveforms()` to inspect the
catalog with a base installation. Each definition links to the equations,
options and evidence for its scope. For example, the [TaylorF2 specification](../math/taylorf2.md)
covers the nonspinning reference and links to its spin, tidal and quadrupole
extensions. The [dispatch inventory](../waveforms/coverage.md) gives the public
route for each model or extension.

```python
from diffgw.waveforms import describe_waveform, get_waveform, list_waveforms

models = list_waveforms()
definition = get_waveform("TaylorF2")
summary = describe_waveform("TaylorF2")  # JSON-safe dictionary
```

`definition.spec_page` identifies the canonical page under `docs/`.
The identity and option tables on that page come from this record. An
option's `choices` include mathematical reference variants, while
`native_choices` (when present) names the subset implemented by both Torch
and JAX. For example, XAS's paper fifth-order amplitude remains a
reference-only choice.

::: diffgw.waveforms.list_waveforms
    options:
      show_root_heading: true
      heading_level: 3

::: diffgw.waveforms.get_waveform
    options:
      show_root_heading: true
      heading_level: 3

::: diffgw.waveforms.describe_waveform
    options:
      show_root_heading: true
      heading_level: 3

The optional [reference extra](../installation.md#reference-only) exposes
scalar calculations for the model and its components. For example, look up
the IMRPhenomXAS reference module by its versioned ID.

```python
from diffgw.reference import get_reference_module
from diffgw.waveforms import get_waveform

definition = get_waveform("IMRPhenomXAS")
reference = get_reference_module(definition.id)
component = get_reference_module(definition.id, component_id=definition.components[0].id)
```

The returned modules include symbolic expressions and scalar evaluators.
For the mathematical definitions and expected derivatives used by the
frontend tests, see [Lean exports and checks](../lean.md).

::: diffgw.reference.get_reference_module
    options:
      show_root_heading: true
      heading_level: 3
