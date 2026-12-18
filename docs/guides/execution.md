# Execution and differentiation

The [first waveform tutorial](../tutorials/01_quickstart_and_parity.md) covers
a single binary, a three-source batch and the derivative of one frequency bin.
Here we use the whole frequency grid to differentiate a real scalar with
respect to both component masses. Each example runs independently.

<a id="3-hardware-acceleration-precision"></a>

## Hardware acceleration and precision

The [FP64 benchmarks](../package_benchmarks.md) cover CPU and NVIDIA CUDA
on both backends. Other targets need separate testing. PyTorch MPS lacks
FP64 support, so use the CPU for these examples on Apple Silicon.

<a id="pytorch-device-precision"></a>

Choose a PyTorch device with `device=` and pass matching tensors. Set
`dtype=torch.float64` for double precision. The JAX frontend enables 64-bit
arithmetic on import. To run it on CPU, set `JAX_PLATFORMS=cpu` before
starting Python.

<a id="unified-dispatch-via-diffgw"></a>

Both [native frontends](waveform-generation.md#quickstart) and the
[unified dispatcher](../tutorials/01_quickstart_and_parity.md#compare-the-backends)
need a frequency grid. Supply `f_lower`, `f_final` and `delta_f` together, or
use `sample_frequencies` on supported models.

<a id="9-automatic-differentiation-in-pytorch"></a>

## Automatic differentiation in PyTorch

The objective below sums $|h_+(f)|^2$ over the sampled bins. It has no
detector noise weighting or bin-width factor. Use the
[Fisher tutorial](../tutorials/02_fisher_analysis.md) for noise-weighted
derivatives.

```python
import torch
import torchwave

device = "cuda" if torch.cuda.is_available() else "cpu"
masses = torch.tensor([30.0, 25.0], dtype=torch.float64, device=device, requires_grad=True)
hp, _ = torchwave.get_fd_waveform(
    "IMRPhenomD", mass1=masses[0], mass2=masses[1],
    spin1z=0.2, spin2z=-0.1, distance=100.0,
    f_lower=20.0, f_final=512.0, delta_f=0.25,
    device=device, dtype=torch.float64,
)
power = hp.abs().square().sum()
gradient, = torch.autograd.grad(power, masses)
print(gradient)  # dPower/dm1, dPower/dm2
```

<a id="jax-compilation-batching-and-transforms"></a>
<a id="5-jax-frontend-acceleration-jaxwave"></a>
<a id="jax-frontend-and-acceleration-jaxwave"></a>

## JAX compilation, batching and gradients

<a id="waveform-generation-waveformgenerator"></a>

For repeated evaluations on one grid, the [JAX tutorial](../tutorials/01_quickstart_and_parity.md#jax)
uses `WaveformGenerator(use_jit=True)`. Masses and `f_ref` can vary between
calls. Overriding the grid or a static model option uses eager dispatch for
that call. In both backends, keyword arguments override a supplied parameter
mapping, which overrides generator defaults. This also applies to aliases
such as `distance` and `luminosity_distance`.

<a id="just-in-time-compilation-jaxjit"></a>
<a id="vectorized-batch-evaluation-jaxvmap"></a>
<a id="autodiff-parameter-gradients-jaxgrad"></a>

### Differentiate a batch of binaries

For more control, compose JAX transformations around a single-source
function. Here `grad` differentiates the same scalar as the PyTorch example,
`vmap` pairs the two mass arrays row by row, and `jit` compiles the whole
calculation. Each output has one derivative per binary.

```python
import jax
import jax.numpy as jnp
import jaxwave

def power(m1, m2):
    hp, _ = jaxwave.get_fd_waveform(
        "IMRPhenomD", mass1=m1, mass2=m2,
        spin1z=0.2, spin2z=-0.1, distance=100.0,
        f_lower=20.0, f_final=512.0, delta_f=0.25,
    )
    return jnp.sum(jnp.abs(hp) ** 2)

gradients = jax.jit(jax.vmap(jax.grad(power, argnums=(0, 1))))
dm1, dm2 = gradients(jnp.array([30.0, 40.0]), jnp.array([25.0, 35.0]))
print(dm1[0], dm2[0])  # The same binary as in the PyTorch example
```

<a id="shape-bucketing-for-mcmc-sampling-bucketedwaveformevaluator"></a>

### Reuse compiled shapes during sampling

JAX may compile again when the batch size, dtype or other traced shapes
change. `BucketedWaveformEvaluator` pads variable batches to a few fixed
sizes and caches a compiled function per size. Call the evaluator with a
parameter dictionary. Set `parameter_order` to the fields that vary and
supply fixed values such as distance at construction.

```python
import jax.numpy as jnp
from jaxwave.inference import BucketedWaveformEvaluator

evaluate = BucketedWaveformEvaluator(
    "IMRPhenomD", f_lower=20.0, f_final=512.0, delta_f=0.5,
    buckets=(1, 4, 8, 16, 32, 64), parameter_order=("mass1", "mass2"),
    distance=100.0, spin1z=0.2, spin2z=-0.1,
)
hp, hc = evaluate({
    "mass1": jnp.linspace(30.0, 42.0, 13),
    "mass2": jnp.full((13,), 25.0),
})
print(hp.shape)  # (13, 985)
```

This call evaluates 16 rows and returns the 13 requested rows. The first
call for a given size includes compilation time. See the
[benchmark protocol](../benchmarking_protocol.md) for timing comparisons.

## Interpreting a derivative

Autodiff follows the numerical model, including its interpolation, branch
choices and solver settings. Check [derivative support](../validation.md#derivative-support-and-evidence)
for the parameter and derivative order you need. External-data callbacks
and iterative solvers require individual checks. For example, the
[Kerr spectral solver](../math/kerr-ringdown-source-angular-gate.md)
uses native inverse iteration in JAX and supports JIT and spin differentiation.
