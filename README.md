# diffGW

Generate gravitational-wave polarizations in **PyTorch** or **JAX**, batch source
parameters and differentiate supported waveforms for inference. The `diffgw`
interface returns native tensors or arrays. You can install either backend on
its own.

[Documentation](https://xangma.github.io/diffgw/) · [Waveform catalog](https://xangma.github.io/diffgw/models/) · [0.1.0rc2 release notes and checks](https://xangma.github.io/diffgw/releases/0.1.0rc2/)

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

For the TestPyPI rehearsal, select `0.1.0rc2` in the
[release history](https://test.pypi.org/project/diffgw/#history) and open
**Download files**. Follow the [local wheel or source archive instructions](https://xangma.github.io/diffgw/installation/)
and keep pip on your usual package index for dependencies.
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
advances by 0.25 Hz. The plus amplitude at 100 Hz is about
`3.93209e-23`. The sample at the upper cutoff of 512 Hz is zero.

The [first tutorial](https://xangma.github.io/diffgw/tutorials/01_quickstart_and_parity/) shows how to
differentiate this amplitude and evaluate three binaries in one batch. With
both backends installed, run `python examples/01_quickstart_and_parity.py`
from a Git checkout to check their agreement for this example.

## Use diffGW in an analysis

| Task | Guides |
| --- | --- |
| Choose a model and its inputs | [Model support](https://xangma.github.io/diffgw/models/), [units and conventions](https://xangma.github.io/diffgw/conventions/), [waveform generation](https://xangma.github.io/diffgw/guides/waveform-generation/) |
| Work with detectors and likelihoods | [Inference](https://xangma.github.io/diffgw/guides/inference/), [Fisher analysis](https://xangma.github.io/diffgw/tutorials/02_fisher_analysis/), [relative binning](https://xangma.github.io/diffgw/validation/inference/#relative-binning) |
| Estimate source parameters | [Parameter estimation](https://xangma.github.io/diffgw/guides/parameter-estimation/), [IMRPhenomD mass recovery](https://xangma.github.io/diffgw/tutorials/04_public_parameter_estimation/), [validation results](https://xangma.github.io/diffgw/validation/inference/parameter-estimation-results/) |
| Check accuracy and scope | [Validation](https://xangma.github.io/diffgw/validation/), [differences from LAL](https://xangma.github.io/diffgw/comparison/#model-specific-differences-from-lal), [package comparison](https://xangma.github.io/diffgw/comparison/) |
| Inspect equations and proofs | [Waveform specifications](https://xangma.github.io/diffgw/waveforms/), [mathematical reference](https://xangma.github.io/diffgw/math/), [optional Lean checks](https://xangma.github.io/diffgw/lean/) |
| Measure performance | [Batching and gradients](https://xangma.github.io/diffgw/guides/execution/), [benchmarks](https://xangma.github.io/diffgw/package_benchmarks/), [benchmark protocol](https://xangma.github.io/diffgw/benchmarking_protocol/) |
| Look up a function or command | [Unified API](https://xangma.github.io/diffgw/api/diffgw/), [PyTorch](https://xangma.github.io/diffgw/api/torchwave/), [JAX](https://xangma.github.io/diffgw/api/jaxwave/), [command-line tools](https://xangma.github.io/diffgw/guides/cli/) |

## Sources and licensing

diffGW's original software uses the [MIT license](https://github.com/xangma/diffgw/blob/main/LICENSE). The
[provenance ledger](https://xangma.github.io/diffgw/provenance_ledger/) records the literature and
calibration sources, including the authors' MIT-licensed
[IMRPhenomT calibration](https://xangma.github.io/diffgw/imrphenomt/). Some models require
[external datasets](https://xangma.github.io/diffgw/external-data/) with separate terms.

See [citations](https://github.com/xangma/diffgw/blob/main/CITATIONS.md), [third-party notices](https://github.com/xangma/diffgw/blob/main/THIRD_PARTY_NOTICES.md)
and [contributing](https://github.com/xangma/diffgw/blob/main/CONTRIBUTING.md).
