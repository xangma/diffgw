# Estimate two masses with the public NUTS API

Run the [IMRPhenomD example](../../examples/04_public_parameter_estimation.py)
from a [Git checkout](../installation.md#install-from-source). Choose one
backend and run the matching command from the repository root. PyTorch uses
the `torch` extra. The JAX sampler requires `pe-jax`, which includes NumPyro.

=== "PyTorch"

    ```sh
    python examples/04_public_parameter_estimation.py --backend torch --device cpu \
      --draws 500 --warmup 300 --output diffgw-pe-torch.npz
    ```

=== "JAX"

    ```sh
    python examples/04_public_parameter_estimation.py --backend jax --device cpu \
      --draws 500 --warmup 300 --output diffgw-pe-jax.npz
    ```

To check the installation quickly, use `--draws 2 --warmup 2` and omit
`--output`. For GPU execution, use `--device cuda` for PyTorch or
`--device gpu` for JAX after [setting up the runtime](../guides/parameter-estimation.md#install-and-choose-a-device).

!!! tip "If NumPyro fails to import xla_pmap_p"
    This import failed with NumPyro 0.19.0 and JAX 0.12.0. Check the
    installed versions with `python -m pip show jax jaxlib numpyro`.
    Try the tested pair in a clean environment. JAX 0.12.1 and NumPyro
    0.22.0 completed the short CPU installation check with the 0.1.0rc1
    TestPyPI wheel.

## Understand the injection and prior

The example generates a zero-noise IMRPhenomD injection with component
masses of 30 and 25 solar masses, zero aligned spins, distance 1,000 Mpc
and inclination 0.4 radians. H1 and L1 use fixed sky coordinates,
polarization and epoch, with the analytic Advanced LIGO design PSD.
The grid runs from 20 to 128 Hz in 2 Hz steps with rectangular integration.

`diffgw.inference.WhittleLikelihood` compares projected templates with the
injection. `UniformBoxPrior` gives the two masses independent uniform
priors over 29.5–30.5 and 24.5–25.5 solar masses, respectively.
`Posterior` combines them and `run_nuts` starts two chains at
`(29.9, 25.1)` and `(30.1, 24.9)`. Waveforms, likelihoods and parameter
transforms use double precision.

## Inspect the output

The script prints sampler metadata and posterior means. With `--output`
it saves samples, parameter names, diagnostics and JSON metadata in a
compressed NumPy archive. For the 500-draw example, inspect the results
in the same directory.

```python
import numpy as np

with np.load("diffgw-pe-torch.npz") as result:  # For JAX use diffgw-pe-jax.npz
    print(result["names"].tolist())  # ['mass1', 'mass2']
    print(result["samples"].shape)   # (2 chains, 500 draws, 2 parameters)
```

These short runs demonstrate execution. For scientific results, compare
against a refined dense reference and check mixing and Monte Carlo uncertainty.
See the [sampler diagnostics](../guides/parameter-estimation.md#interpret-results)
and the separate [qualification protocol](../validation/inference.md#parameter-estimation-campaign).
