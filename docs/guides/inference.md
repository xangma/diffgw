# Inference and detector analysis

Project an IMRPhenomD binary onto three detectors, compute the network
signal-to-noise ratio and compare two likelihoods. [Install one
backend](../installation.md), run its setup below, then run the remaining
blocks in order in the same Python session. For priors and sampling, see
[parameter estimation](parameter-estimation.md).

<a id="10-detector-networks-projections"></a>

## Detector networks and projections

<a id="ground-based-networks-h1-l1-v1-k1-et-ce"></a>

### Ground-based networks

Use 1,969 frequencies from 20 to 512 Hz in steps of 0.25 Hz.

=== "PyTorch"

    ```python
    import torch
    from torchwave import detectors, get_fd_waveform, inference

    f_grid = torch.linspace(20.0, 512.0, 1969, dtype=torch.float64)
    ```

=== "JAX"

    ```python
    import jax.numpy as jnp
    from jaxwave import detectors, get_fd_waveform, inference

    f_grid = jnp.linspace(20.0, 512.0, 1969, dtype=jnp.float64)
    ```

`DetectorNetwork` recognizes Hanford (`H1`), Livingston (`L1`), Virgo (`V1`)
and KAGRA (`K1`). This example uses the first three. The projection includes
the antenna response and arrival time delay at each site. Use radians for
right ascension (`ra`), declination (`dec`) and polarization angle (`psi`),
and GPS seconds for `t_gps`.

```python
network = detectors.DetectorNetwork(["H1", "L1", "V1"])
df = 0.25

def templates(p, f=f_grid):
    hp, hc = get_fd_waveform(
        "IMRPhenomD", mass1=p["mass1"], mass2=p["mass2"],
        distance=1000.0, inclination=0.4, sample_frequencies=f,
    )
    return network.project_fd_strain(
        f=f, h_plus=hp, h_cross=hc,
        ra=1.5, dec=0.3, psi=0.8, t_gps=1126259462.0,
    )

truth = {"mass1": 30.0, "mass2": 25.0}
data = templates(truth)
print(tuple(data["H1"].shape))  # (1969,)
```

### Power spectral densities (PSDs)

Use the projected signal as zero-noise data. Supply a one-sided noise PSD
on the same frequency grid for each detector.

```python
ligo = detectors.aLIGOZeroDetHighPower(f_grid)
psds = {"H1": ligo, "L1": ligo, "V1": detectors.AdvancedVirgo(f_grid)}
```

<a id="space-based-interferometers-lisanetwork"></a>
<a id="pulsar-timing-arrays-ptanetwork"></a>

Both frontends also provide `aLIGOEarlyHighPower`, `KAGRA`,
`EinsteinTelescope` and `CosmicExplorer` noise curves. The last two
provide PSDs only. For other types of observations, `detectors.LISANetwork`
models time-delay interferometry channels $A,E,T$ and
`detectors.PTANetwork` provides a Hellings–Downs covariance for pulsar
timing arrays.

<a id="11-bayesian-inference-suite"></a>

## Bayesian inference suite

### Signal-to-noise ratio (SNR)

For independent detectors the squared optimal network SNR is the sum
of the squared individual SNRs. Passing a single strain and PSD gives the
single-detector result.

```python
rho_h1 = inference.optimal_snr(data["H1"], psds["H1"], df=df)
rho_net = inference.optimal_snr(data, psds, df=df)
print("H1 and network SNR", rho_h1.item(), rho_net.item())
```

For this example, expect an SNR of about 18.50 at H1 and 35.67 across
the network.

### Whittle Gaussian likelihood

For stationary Gaussian noise with a fixed PSD, the log likelihood up to
a parameter-independent constant is

$$\ln \mathcal{L}(\theta) = -\frac{1}{2} \sum_{k} \langle d_k - h_k(\theta) \mid d_k - h_k(\theta) \rangle.$$

Here `df` selects a rectangular sum. The residual vanishes for the injected
masses. Change the masses slightly and the log likelihood falls below zero.

```python
dense = inference.WhittleLikelihood(data=data, psds=psds, df=df)
trial = {"mass1": 30.05, "mass2": 24.95}
candidate = templates(trial)
log_lik = dense(candidate)
print("Injection and trial", dense(data).item(), log_lik.item())
```

For a template whose unknown phase acts as one common complex rotation,
`dense.phase_marginalized_log_likelihood(candidate)` averages the likelihood
over a uniform phase before taking its logarithm.

<a id="accelerated-relative-binning-likelihood"></a>

### Relative binning likelihood

[Relative binning](https://arxiv.org/abs/1806.08792) approximates the ratio
of the trial waveform to a fiducial waveform within each bin. Here the
fiducial signal equals the zero-noise data. For noisy observations, supply
a separate model waveform as `h0`. Use the same detector projection on
the dense grid and at the bin centers.

```python
binned = inference.RelativeBinningLikelihood(
    data=data, psds=psds, h0=data, frequencies=f_grid, n_bins=40, df=df,
)
approx = binned(templates(trial, f=binned.bin_centers))
print("Absolute log-likelihood error", abs(approx - log_lik).item())
```

A small error at one point can grow as the trial moves away from the
fiducial signal. Check likelihood and gradient errors over the intended
parameter region. The [validation results](../validation/inference.md#relative-binning)
explain how to compare accuracy and runtime.

<a id="fisher-information-matrix-sky-localization"></a>

### Fisher information matrix

Reuse the projected templates to differentiate the signal with respect to
both masses. The Fisher matrix sums noise-weighted products of these
derivatives across detectors.

```python
gamma, names = inference.fisher_information_matrix(truth, templates, psds, df=df)
cov = inference.covariance_matrix(gamma)
print(names, tuple(gamma.shape))  # ['mass1', 'mass2'] (2, 2)
print("Local mass1 uncertainty in solar masses", cov[0, 0].item() ** 0.5)
```

This forecast fixes sky position and all other parameters. Check the
conditioning and regularization of the matrix before interpreting local
uncertainties. The [Fisher tutorial](../tutorials/02_fisher_analysis.md)
adds spin derivatives and compares both backends.

### Gradient-based MAP optimization

`optimize_map` aims to maximize the likelihood using Adam. With box bounds,
the objective corresponds to a uniform prior inside those bounds. The
helper accepts no general prior.

```python
best_params, loss_history = inference.optimize_map(
    data=data, psd=psds, initial_params=trial, waveform_fn=templates,
    bounds={"mass1": (29.5, 30.5), "mass2": (24.5, 25.5)},
    df=df, steps=10, lr=0.01,
)
print(best_params)
```

This short run demonstrates the call. Inspect the loss history and
gradients and check the returned point against the dense likelihood
before treating it as an optimum.

### No-U-Turn Sampler (NUTS) MCMC

For a normalized prior and a dense detector likelihood, continue to the
[public sampler guide](parameter-estimation.md) or run the
[two-detector example](../tutorials/04_public_parameter_estimation.md).
The [native PyTorch walkthrough](../tutorials/03_parameter_estimation_nuts.md)
illustrates sequential chains and a basic Gelman–Rubin diagnostic with
a separate approximate likelihood.
