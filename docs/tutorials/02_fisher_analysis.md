# Forecast local uncertainties with a Fisher matrix

Use forward-mode automatic differentiation to compute a noise-weighted
Fisher matrix for the two masses and two aligned spins of an IMRPhenomD
binary. [Install PyTorch or JAX](../installation.md) and run the setup
followed by your backend's example. Comparing results requires both.

## From waveform derivatives to a forecast

For a signal $h(f;\theta)$ in stationary Gaussian noise with one-sided
power spectral density $S_n(f)$, the Fisher information matrix is

$$
\Gamma_{ij} = 4 \Re \int_{f_{\text{low}}}^{f_{\text{high}}}
\frac{\partial_i h^*(f)\,\partial_j h(f)}{S_n(f)}\,df.
$$

Under the regularity assumptions of the Cramér–Rao inequality and for
invertible $\Gamma$, an unbiased estimator obeys the matrix bound

$$\operatorname{Cov}(\hat\theta) \succeq \Gamma^{-1}.$$

Interpreting $\Gamma^{-1}$ as a posterior covariance requires a local
Gaussian approximation. Check conditioning, signal strength, parameter
degeneracies and priors before interpreting $\sqrt{(\Gamma^{-1})_{ii}}$ as
an uncertainty. See [Vallisneri (2008)](https://arxiv.org/abs/gr-qc/0703086).

## Set the parameters and grid

We use the plus polarization of a face-on binary at 100 Mpc with the
Advanced LIGO design noise curve. The masses are in solar masses and
`chi1` and `chi2` are dimensionless aligned spins. For projected detector
strains, see the [network example](../guides/inference.md).

```python
params = {"mass1": 30.0, "mass2": 25.0, "chi1": 0.1, "chi2": -0.05}
param_order = list(params)
flow, fhigh, n_freqs = 20.0, 512.0, 500
df = (fhigh - flow) / (n_freqs - 1)
```

Both examples differentiate one parameter at a time and use `df` for
rectangular integration. The returned names give the row and column order
of the $4 \times 4$ matrix.

## PyTorch

PyTorch uses dual tensors through `torch.autograd.forward_ad`.

```python
import torch
import torchwave
from torchwave.detectors import aLIGOZeroDetHighPower
from torchwave.inference import covariance_matrix, fisher_information_matrix

freqs = torch.linspace(flow, fhigh, n_freqs, dtype=torch.float64)
psd = aLIGOZeroDetHighPower(freqs)

def waveform_model(p):
    hp, _ = torchwave.get_fd_waveform("IMRPhenomD", sample_frequencies=freqs, **p)
    return hp

gamma, names = fisher_information_matrix(
    params, waveform_model, psd, df=df, parameter_order=param_order,
)
sigmas = torch.sqrt(torch.diag(covariance_matrix(gamma)))
print("Condition number", torch.linalg.cond(gamma).item())
for name, sigma in zip(names, sigmas):
    print(name, sigma.item())
```

## JAX

JAX computes directional derivatives with `jax.jvp`.

```python
import jax.numpy as jnp
import jaxwave
from jaxwave.detectors import aLIGOZeroDetHighPower
from jaxwave.inference import covariance_matrix, fisher_information_matrix

freqs_j = jnp.linspace(flow, fhigh, n_freqs, dtype=jnp.float64)
psd_j = aLIGOZeroDetHighPower(freqs_j)

def jax_waveform(p):
    hp, _ = jaxwave.get_fd_waveform("IMRPhenomD", sample_frequencies=freqs_j, **p)
    return hp

gamma_jax, names_j = fisher_information_matrix(
    params, jax_waveform, psd_j, df=df, parameter_order=param_order,
)
sigmas_j = jnp.sqrt(jnp.diag(covariance_matrix(gamma_jax)))
print("Condition number", jnp.linalg.cond(gamma_jax).item())
for name, sigma in zip(names_j, sigmas_j):
    print(name, sigma.item())
```

## Interpret the result

For this binary, expect a condition number of about $3.69 \times 10^8$
and a local forecast of about 0.413 solar masses for the primary mass.
The large condition number means small changes to the matrix can
materially change the inverse. Both `covariance_matrix` helpers floor
small eigenvalues before inversion. Forecasts in those directions
depend on that choice.

If you ran both examples in the same session, compare the matrices before
inversion.

```python
import numpy as np

a = gamma.detach().cpu().numpy()
b = np.asarray(gamma_jax)
print("Relative matrix norm difference", np.linalg.norm(a - b) / np.linalg.norm(b))
```

With the [tutorial scripts](../installation.md#get-the-tutorial-scripts) and both backends, run the
[companion script](../../examples/02_fisher_analysis.py) with
`python examples/02_fisher_analysis.py`. It checks a separate maximum
elementwise relative-error tolerance of `1e-10` for the Fisher matrix.
This tests agreement at one binary and grid. The script uses a direct
inverse for the JAX forecast, so regularization can affect the comparison
of uncertainties.
