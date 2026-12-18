# `torchwave` API

Use `torchwave` for the native PyTorch interface. Start with the
[PyTorch example](../tutorials/01_quickstart_and_parity.md#pytorch)
or look up [batching, devices and gradients](../guides/execution.md).

For physical coverage and execution restrictions, see [model support](../models.md).
For numerical qualification, see [accuracy and validation](../validation.md).

---

## Core Waveform Functions

::: torchwave.get_fd_waveform
    options:
      show_root_heading: true
      heading_level: 3

::: torchwave.get_td_waveform
    options:
      show_root_heading: true
      heading_level: 3

::: torchwave.WaveformGenerator
    options:
      show_root_heading: true
      heading_level: 3

## Native Time-Domain Models

See the [IMRPhenomT guide](../imrphenomt.md) for examples and conventions.

::: torchwave.IMRPhenomT
    options:
      members: [time_domain, frequency, time_at_frequency]
      heading_level: 3

::: torchwave.IMRPhenomTHM
    options:
      members: [time_domain, modes]
      heading_level: 3

::: torchwave.IMRPhenomTP
    options:
      members: [time_domain]
      heading_level: 3

::: torchwave.IMRPhenomTPHM
    options:
      members: [time_domain]
      heading_level: 3

---

## Bayesian Inference & Differentiable Likelihoods

::: torchwave.inference.fisher.fisher_information_matrix
    options:
      show_root_heading: true
      heading_level: 3

::: torchwave.inference.fisher.covariance_matrix
    options:
      show_root_heading: true
      heading_level: 3

::: torchwave.inference.likelihood.WhittleLikelihood
    options:
      show_root_heading: true
      heading_level: 3

::: torchwave.inference.relative_binning.RelativeBinningLikelihood
    options:
      show_root_heading: true
      heading_level: 3

::: torchwave.inference.mcmc.NUTS
    options:
      show_root_heading: true
      heading_level: 3

::: torchwave.inference.mcmc.gelman_rubin
    options:
      show_root_heading: true
      heading_level: 3
