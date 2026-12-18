# diffGW

Generate gravitational-wave polarizations in **PyTorch** or **JAX**, batch source
parameters and differentiate supported waveforms for inference. The `diffgw`
interface returns native tensors or arrays. You can install either backend on
its own.

[Documentation](https://xangma.github.io/diffgw/) · [Waveform catalog](docs/models.md) · [0.1.0rc1 release notes and checks](docs/releases/0.1.0rc1.md)

## Installation

Use Python 3.10 or newer with a compatible build of your chosen backend.
For a development checkout on macOS or Linux, run

```sh
git clone https://github.com/xangma/diffgw.git
cd diffgw
python -m venv .venv
. .venv/bin/activate
```

Choose **one** install command from the repository root.

| Backend | Command |
| --- | --- |
| PyTorch | `python -m pip install -e ".[torch]"` |
| JAX | `python -m pip install -e ".[jax]"` |
| Both | `python -m pip install -e ".[torch,jax]"` |

For a specific release candidate, use the [local wheel or source archive](docs/installation.md).
Waveform generation and automatic differentiation run without Lean or the
optional `reference` extra.

## Quickstart

This example generates the plus and cross polarizations of an aligned-spin
binary black hole at 100 Mpc. The component masses are 30 and 25 solar masses.

```python
import diffgw

hp, hc = diffgw.get_fd_waveform(
    "IMRPhenomD",
    backend="torch",  # Use "jax" for a JAX installation.
    mass1=30.0, mass2=25.0,
    spin1z=0.2, spin2z=-0.1,
    distance=100.0,
    f_lower=20.0, f_final=512.0, delta_f=0.25,
)
print(tuple(hp.shape), hp.dtype)
print("Plus amplitude at 100 Hz", abs(hp[320]).item())
```

Each polarization has 1,969 complex samples. The grid starts at 20 Hz and
advances by 0.25 Hz. The sample at the upper cutoff of 512 Hz is zero.

The [first tutorial](docs/tutorials/01_quickstart_and_parity.md) shows how to
differentiate this amplitude and evaluate three binaries in one batch. With
both backends installed, run `python examples/01_quickstart_and_parity.py`
to check their agreement for this example.

## Use diffGW in an analysis

| Task | Guides |
| --- | --- |
| Choose a model and its inputs | [Model support](docs/models.md), [units and conventions](docs/conventions.md), [waveform generation](docs/guides/waveform-generation.md) |
| Work with detectors and likelihoods | [Inference](docs/guides/inference.md), [Fisher analysis](docs/tutorials/02_fisher_analysis.md), [relative binning](docs/validation/inference.md#relative-binning) |
| Estimate source parameters | [Parameter estimation](docs/guides/parameter-estimation.md), [NUTS tutorial](docs/tutorials/03_parameter_estimation_nuts.md), [validation results](docs/validation/inference/parameter-estimation-results.md) |
| Check accuracy and scope | [Validation](docs/validation.md), [differences from LAL](docs/differences_from_lal.md), [package comparison](docs/comparison.md) |
| Inspect equations and proofs | [Waveform specifications](docs/waveforms/index.md), [mathematical reference](docs/math/index.md), [optional Lean checks](docs/lean.md) |
| Measure performance | [Batching and gradients](docs/guides/execution.md), [benchmarks](docs/package_benchmarks.md), [benchmark protocol](docs/benchmarking_protocol.md) |
| Look up a function or command | [Unified API](docs/api/diffgw.md), [PyTorch](docs/api/torchwave.md), [JAX](docs/api/jaxwave.md), [command-line tools](docs/guides/cli.md) |

## Sources and licensing

diffGW's original software uses the [MIT license](LICENSE). The
[provenance ledger](docs/provenance_ledger.md) records the literature and
calibration sources, including the authors' MIT-licensed
[IMRPhenomT calibration](docs/imrphenomt.md). Some models require
[external datasets](docs/external-data.md) with separate terms.

See [citations](CITATIONS.md), [third-party notices](THIRD_PARTY_NOTICES.md)
and [contributing](CONTRIBUTING.md).
