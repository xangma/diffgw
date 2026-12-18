# Waveform generation

<a id="1-quickstart"></a>
<a id="pytorch-quickstart-torchwave"></a>
<a id="jax-quickstart-jaxwave"></a>

## Quickstart

Start with the same aligned-spin binary in
[PyTorch](../tutorials/01_quickstart_and_parity.md#pytorch) or
[JAX](../tutorials/01_quickstart_and_parity.md#jax). The tutorial also
shows how to batch sources and differentiate the waveform.

Use this guide to change the grid, spin model, modes or sampling method.
Each code block runs independently. Calls to `diffgw` below specify a
backend. You can switch `"torch"` and `"jax"` where the model supports both.
Masses are in solar masses, distances in Mpc, angles in radians, frequencies
in Hz and times in seconds. See [parameter conventions](../conventions.md).

<a id="2-model-availability-cross-framework-parity"></a>

## Model availability and cross-framework parity

Check the [model catalog](../models.md) for backend and derivative support,
external data and model restrictions. [Validation](../validation.md) explains
which comparisons test frontend consistency, external implementations or
physical accuracy. Before comparing with LAL, check the
[model-specific differences](../comparison.md#model-specific-differences-from-lal).

<a id="4-frequency-domain-waveforms-get_fd_waveform"></a>

## Frequency-domain waveforms (`get_fd_waveform`)

<a id="basic-evaluation-frequency-grids"></a>

### Frequency grids

For uniform spacing, supply `f_lower`, `f_final` and `delta_f` together.
To evaluate a supported model at specific frequencies, pass
`sample_frequencies`. This example samples IMRPhenomXAS at six positive
frequencies.

```python
import diffgw

hp, hc = diffgw.get_fd_waveform(
    "IMRPhenomXAS", backend="jax",
    mass1=36.0, mass2=29.0, spin1z=0.32, spin2z=-0.15,
    sample_frequencies=[20.0, 28.0, 42.0, 80.0, 160.0, 320.0],
)
print(tuple(hp.shape))  # (6,)
```

<a id="batched-waveform-generation"></a>

### Pair parameters across a batch

With a shared one-dimensional frequency grid, the first axis of each
output below indexes binaries and the last indexes frequencies. Parameter
arrays of equal length pair corresponding entries.

```python
import torch
import torchwave

hp, hc = torchwave.get_fd_waveform(
    "IMRPhenomD",
    mass1=torch.tensor([20.0, 30.0, 45.0, 60.0], dtype=torch.float64),
    mass2=torch.tensor([15.0, 25.0, 30.0, 40.0], dtype=torch.float64),
    spin1z=torch.tensor([0.0, 0.2, -0.4, 0.8], dtype=torch.float64),
    spin2z=torch.tensor([0.0, -0.1, 0.1, -0.5], dtype=torch.float64),
    f_lower=20.0, f_final=512.0, delta_f=1.0,
)
print(tuple(hp.shape))  # (4, 493)
```

For JAX, see [vectorization and variable batch sizes](execution.md#jax-compilation-batching-and-transforms).

### IMRPhenomXP

For precession, specify Cartesian spin components for both bodies together
with the reference frequency. Both backends accept the following inputs.

```python
import diffgw

hp, hc = diffgw.get_fd_waveform(
    "IMRPhenomXP", backend="torch",
    mass1=40.0, mass2=25.0,
    spin1x=0.3, spin1y=0.1, spin1z=0.2,
    spin2x=0.0, spin2y=-0.2, spin2z=-0.1,
    distance=410.0, inclination=0.5,
    f_ref=20.0, f_lower=20.0, f_final=512.0, delta_f=0.5,
)
```

<a id="generic-3d-precessing-spins-msa-spintaylor-pnr"></a>

### Choose a precession prescription for IMRPhenomXPHM

The default multiscale analysis (MSA) uses `prec_version=223`,
`convention=1` and `final_spin_mod=3`. To change the angle prescription,
select a method below. An explicit `prec_version` takes precedence over
the method label.

| `precession_method` | Default version | Prescription |
| --- | --- | --- |
| `"msa"` | 223 | Analytical multiscale analysis |
| `"nnlo"` | 102 | Post-Newtonian angles |
| `"spintaylor"` | 320 | Numerical SpinTaylor integration |
| `"pnr"` | 330 | Numerical-relativity-informed precession |

```python
import diffgw

hp, hc = diffgw.get_fd_waveform(
    "IMRPhenomXPHM", backend="torch", precession_method="spintaylor",
    mass1=40.0, mass2=25.0,
    spin1x=0.3, spin1y=0.1, spin1z=0.2,
    spin2x=0.0, spin2y=-0.2, spin2z=-0.1,
    f_ref=20.0, f_lower=20.0, f_final=512.0, delta_f=0.5,
)
```

The names `IMRPhenomXPHM-SpinTaylor` and `IMRPhenomXPNR` also select
the SpinTaylor and PNR defaults, respectively.

<a id="higher-order-multipoles-ell-m"></a>

### Higher-order multipoles

Select modes with a list of $(\ell,m)$ pairs.

```python
import diffgw

hp, hc = diffgw.get_fd_waveform(
    "IMRPhenomXPHM", backend="torch",
    mass1=50.0, mass2=15.0, spin1z=0.4, spin2z=0.1,
    inclination=1.0, modes=[(2, 2), (2, 1), (3, 3), (4, 4)],
    f_lower=20.0, f_final=512.0, delta_f=0.5,
)
```

For `IMRPhenomHM` with the native IMRPhenomD carrier, both backends
provide two independent phase options. Each defaults to `"legacy"`.

- `hm_reference_phase="orbital"` with a positive `f_ref` sets a common
  orbital phase origin across modes.
- `hm_phase_convention="spa_sxs_v1"` applies the leading stationary-phase
  factor in the SXS basis to each mode before projection. It leaves both
  $m=2$ modes and all intrinsic mode magnitudes unchanged. Extending this
  convention through merger and ringdown carries no claim of agreement
  with numerical relativity or of a physical polarization rotation.

See the [HM specification](../math/imrphenomhm-waveform.md) for calibration
choices, phase conventions and validation limits.

### Tidal deformability for neutron stars

Supply the dimensionless deformabilities `lambda1` and `lambda2` in the
same order as the component masses.

```python
import diffgw

hp, hc = diffgw.get_fd_waveform(
    "IMRPhenomD_NRTidalv2", backend="jax",
    mass1=1.4, mass2=1.3, spin1z=0.02, spin2z=-0.01,
    lambda1=450.0, lambda2=520.0,
    f_lower=30.0, f_final=1024.0, delta_f=0.5,
)
```

### Orbital eccentricity

For `TaylorF2_Eccentric`, pair `eccentricity` with its reference frequency
`f0_ecc`. Here the eccentricity is 0.15 at 20 Hz.

```python
import diffgw

hp, hc = diffgw.get_fd_waveform(
    "TaylorF2_Eccentric", backend="torch",
    mass1=15.0, mass2=10.0, eccentricity=0.15, f0_ecc=20.0,
    f_lower=20.0, f_final=400.0, delta_f=0.25,
)
```

<a id="6-time-domain-waveforms-get_td_waveform"></a>

## Time-domain waveforms (`get_td_waveform`)

For frequency-domain models, both frontends condition the spectrum and
apply an inverse Fourier transform. Set `return_times=True` to receive the
sample times after the two polarizations.

```python
import diffgw

delta_t = 1.0 / 2048.0
hp, hc, times = diffgw.get_td_waveform(
    "IMRPhenomD", backend="torch",
    mass1=30.0, mass2=25.0, spin1z=0.2, spin2z=-0.1,
    delta_t=delta_t, f_lower=20.0, duration=4.0, return_times=True,
)
print(len(times), len(times) * delta_t)  # 8192 samples, 4 seconds
```

For a requested duration, the inverse FFT uses
$N=\lceil\mathrm{duration}/\Delta t\rceil$ samples and frequency spacing
$1/(N\Delta t)$. With centering enabled, each binary's `tc` shifts its own
waveform by the nearest whole sample.

### Native IMRPhenomT

The T family evaluates the waveform directly in time.

```python
import diffgw

hp, hc, times = diffgw.get_td_waveform(
    "IMRPhenomT", backend="jax", mass1=30.0, mass2=25.0,
    spin1z=0.2, spin2z=-0.1, distance=100.0, inclination=0.5,
    f_lower=20.0, f_ref=20.0, delta_t=1 / 2048,
    duration=2.0, return_times=True,
)
```

`IMRPhenomT` includes inspiral, merger and ringdown of the aligned-spin
dominant $(2,\pm2)$ modes. `IMRPhenomTHM` adds higher harmonics.
`IMRPhenomTP` and `IMRPhenomTPHM` offer
`precession_method="nnlo"` (default), `"msa"` or `"numerical"`. The
[T-family guide](../imrphenomt.md#higher-modes-and-precession) details
versions and domain restrictions. `phic` sets the orbital phase at `f_ref`,
which defaults to `f_lower` when omitted or zero.

With `center_coalescence=True`, the returned time grid ends near `t_pad`
and the amplitude peak is at `tc`. Samples before the intrinsic frequency
reaches `f_lower` are zero. An explicit `duration` can truncate the inspiral.
Otherwise the model estimates the duration from the frequency evolution.
With `center_coalescence=False`, the grid starts at zero and `tc` sets the
peak location. There is no periodic wrapping or Fourier taper.

For a fixed arbitrary time grid, use the lower-level `IMRPhenomT().time_domain`
method described in the [T-family guide](../imrphenomt.md). It omits the
`f_lower` mask and broadcasts batches with time last. The frequency inversion
supports first derivatives only. For JAX `jit` and `vmap`, use a fixed grid
or duration. Automatic duration selection changes array shape and requires
eager evaluation.

All T-family models reject `get_fd_waveform`, nonzero tidal deformabilities,
`f_final` and unrecognized options. Only TP and TPHM accept transverse spins.

<a id="7-black-hole-ringdown-kerr-quasinormal-modes"></a>

## Black hole ringdown and Kerr quasinormal modes

<a id="ringdown-waveforms-get_ringdown_waveform"></a>

### Specify mode amplitudes and phases

Use `get_ringdown_waveform` with dictionaries keyed by $(\ell,m,n)$ to
choose amplitudes and phases independently for each damped mode.

```python
import torchwave

hp, hc = torchwave.get_ringdown_waveform(
    final_mass=65.0, final_spin=0.68,
    amplitudes={(2, 2, 0): 1.0, (3, 3, 0): 0.2},
    phases={(2, 2, 0): 0.0, (3, 3, 0): 0.5},
    delta_t=1.0 / 4096.0, duration=0.1,
)
```

For a physical-energy $(2,2,0)$ signal, the direct `kerr220_td` and
`kerr220_fd` functions default to the [spectral angular solution](../math/kerr-ringdown-source-angular-gate.md).
The `"KerrRingdown"` frequency-domain dispatcher with no explicit mode
amplitudes, phases or `energy_mode` retains `angular_convention="public_compat"`.
Pass `angular_convention="source_spectral"` there to select the same angular
solution as the direct functions.

<a id="programmatic-kerr-qnm-eigensolver-torchwaveqnmsolve"></a>

### Solve for a complex mode frequency

The dimensionless damping rate is the negative imaginary part of the complex
frequency.

```python
from torchwave.qnm import solve

root = solve(a=0.7, ell=2, m=2, n=0)
print("Complex frequency M*omega", root.omega)
print("Dimensionless oscillation frequency", root.omega.real)
print("Dimensionless damping rate", -root.omega.imag)
```

<a id="8-specialized-astrophysical-models"></a>

## Specialized astrophysical models

See the [catalog](../models.md) for the `EMRIKludge` model with Kerr
geodesic orbital frequencies and `ParameterizedPostEinstein` for
parameterized post-Newtonian phase modifications.
