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

`definition.spec_page` identifies the canonical page under `docs/`; that
page's identity and option tables are generated from this same record. An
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
