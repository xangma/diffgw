# Generate and differentiate a binary black hole waveform

[Install PyTorch or JAX](../installation.md) and run the matching example
below. Each example runs independently. You need both backends only for the
[comparison](#compare-the-backends).

We use IMRPhenomD for a face-on binary at 100 Mpc. The component masses are
30 and 25 solar masses. Their dimensionless spins along the orbital angular
momentum are 0.2 and −0.1.

The two outputs, `hp` and `hc`, are the complex plus and cross polarizations
in the frequency domain. The grid has 1,969 samples from 20 to 512 Hz in
steps of 0.25 Hz. Both frontends set the final sample at the upper cutoff
to zero. Index 320 corresponds to 100 Hz because `20 + 320 * 0.25 = 100`.

## PyTorch

Differentiate the magnitude of the plus polarization at 100 Hz. Only the
primary mass varies, so the gradient is the change in that magnitude per
solar mass at the selected binary.

```python
import torch
import torchwave

def waveform(mass1):
    return torchwave.get_fd_waveform(
        "IMRPhenomD", mass1=mass1, mass2=25.0,
        spin1z=0.2, spin2z=-0.1, distance=100.0,
        f_lower=20.0, f_final=512.0, delta_f=0.25,
    )

mass = torch.tensor(30.0, dtype=torch.float64, requires_grad=True)
hp, hc = waveform(mass)
amplitude = hp[320].abs()
slope, = torch.autograd.grad(amplitude, mass)
print(tuple(hp.shape), hp.dtype)
print(amplitude.item(), slope.item())

masses = torch.tensor([30.0, 35.0, 40.0], dtype=torch.float64)
hp_batch, hc_batch = waveform(masses)
print(tuple(hp_batch.shape))  # (3, 1969)
```

## JAX

Use a generator to keep the frequency grid fixed. JAX compiles the first
call with `use_jit=True`. The derivative uses the same primary mass and
frequency as the PyTorch example.

```python
import jax
import jax.numpy as jnp
import jaxwave

generator = jaxwave.WaveformGenerator(
    "IMRPhenomD", f_lower=20.0, f_final=512.0, delta_f=0.25, use_jit=True,
)

def waveform(mass1):
    return generator.generate_fd_waveform(
        mass1=mass1, mass2=25.0, spin1z=0.2, spin2z=-0.1, distance=100.0,
    )

def amplitude(mass1):
    hp, _ = waveform(mass1)
    return jnp.abs(hp[320])

hp, hc = waveform(30.0)
print(hp.shape, hp.dtype)
print(amplitude(30.0).item(), jax.grad(amplitude)(30.0).item())

masses = jnp.array([30.0, 35.0, 40.0], dtype=jnp.float64)
hp_batch, hc_batch = jax.vmap(waveform)(masses)
print(hp_batch.shape)  # (3, 1969)
```

## Check your output

| Quantity | Expected result in double precision |
| --- | --- |
| Plus amplitude at 100 Hz | Approximately `3.93209e-23` |
| Derivative with respect to the primary mass | Approximately `5.41529e-25` per solar mass |
| Shape for three binaries | `(3, 1969)` |

For both backends, each row of the batch corresponds to a primary mass.
Each column corresponds to one frequency. The scalar waveform has shape
`(1969,)` and dtype `complex128`. See [execution and gradients](../guides/execution.md)
for other batching and differentiation options.

## Compare the backends

With both backends installed, the unified API lets you hold all physical
and sampling parameters fixed and change only `backend`.

```python
import numpy as np
import diffgw

params = dict(
    mass1=30.0, mass2=25.0, spin1z=0.2, spin2z=-0.1, distance=100.0,
    f_lower=20.0, f_final=512.0, delta_f=0.25,
)
hp_t, _ = diffgw.get_fd_waveform("IMRPhenomD", backend="torch", **params)
hp_j, _ = diffgw.get_fd_waveform("IMRPhenomD", backend="jax", **params)
a, b = hp_t.detach().cpu().numpy(), np.asarray(hp_j)
relative_error = np.linalg.norm(a - b) / np.linalg.norm(b)
print("Relative L2 error", relative_error)
```

For a reproducible check with the [tutorial scripts](../installation.md#get-the-tutorial-scripts), run the
[companion script](../../examples/01_quickstart_and_parity.py).

```sh
python examples/01_quickstart_and_parity.py
```

The script requires a relative L2 error below `1e-11` and a mismatch below
`1e-14` for this plus polarization in double precision. It computes the
mismatch as one minus the normalized real inner product, with equal weight
per bin and no time or phase adjustment. It also checks a JAX chirp-mass
derivative against a finite difference at fixed mass ratio.

These thresholds measure agreement for one input. See [validation](../validation.md)
for independent equation checks, comparisons with external implementations
and evidence about physical accuracy. To use waveform derivatives with a
detector noise spectrum, continue to [Fisher analysis](02_fisher_analysis.md).
