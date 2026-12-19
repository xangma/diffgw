# Walk through the native PyTorch NUTS API

This example uses TaylorF2 to demonstrate relative binning, Adam optimization
and the No-U-Turn Sampler (NUTS). To estimate masses with a normalized prior
and a dense detector likelihood, start with the
[public parameter estimation tutorial](04_public_parameter_estimation.md)
for PyTorch or JAX.

[Install the PyTorch extra](../installation.md) and run the blocks below
in order. With the [tutorial scripts](../installation.md#get-the-tutorial-scripts), you can also run the
[companion script](../../examples/03_parameter_estimation_nuts.py) with
`python examples/03_parameter_estimation_nuts.py`.

## Generate the synthetic signal

The injection has chirp mass $\mathcal M=28.16$ solar masses and symmetric
mass ratio $\eta=0.248$. We convert these to component masses, generate
the plus polarization at 400 Mpc and add a small real Gaussian perturbation.
`H1` labels a single data stream. This example omits detector projection
and a full complex detector-noise simulation.

```python
import torch
from torchwave.approximants import TaylorF2
from torchwave.detectors import aLIGOZeroDetHighPower
from torchwave.inference import RelativeBinningLikelihood

torch.manual_seed(42)
f_dense = torch.linspace(30.0, 200.0, 1024, dtype=torch.float64)
df = float(f_dense[1] - f_dense[0])
psd_vals = aLIGOZeroDetHighPower(f_dense)
mc_true, eta_true = 28.16, 0.248
model = TaylorF2()

def signal(f, mc, eta):
    total = mc / eta**0.6
    delta = torch.sqrt(1.0 - 4.0 * eta)
    hp, _ = model(
        f=f, mass1=0.5 * total * (1 + delta),
        mass2=0.5 * total * (1 - delta), distance=400.0,
    )
    return hp

hp_true = signal(f_dense, mc_true, f_dense.new_tensor(eta_true))
noise_std = torch.sqrt(psd_vals / (4.0 * df))
data_fd = hp_true + torch.randn_like(f_dense) * noise_std * 0.1
```

## Approximate the likelihood

[Relative binning](https://arxiv.org/abs/1806.08792) uses a local linear
approximation to the ratio of a candidate waveform to a fiducial waveform
$h_0$ near each bin center $f_b$.

$$
r(f;\theta) = \frac{h(f;\theta)}{h_0(f)}
\approx r_0(f_b) + r_1(f_b)(f - f_b).
$$

Here we use the injected signal as the fiducial waveform and evaluate
candidates at 20 bin centers. The approximation depends on how smoothly
the ratio varies within each bin.

```python
rel_lik = RelativeBinningLikelihood(
    data={"H1": data_fd}, psds={"H1": psd_vals}, h0={"H1": hp_true},
    frequencies=f_dense, n_bins=20, df=df,
)
```

## Define a log posterior in scaled coordinates

We vary the chirp mass in steps of 0.05 solar masses per unit of `u[0]`
and the symmetric mass ratio by 0.005 per unit of `u[1]`. Use independent
uniform priors within the bounds below. The linear rescaling has a
constant Jacobian, so the log posterior equals the log likelihood up
to an additive constant inside the box. Outside, return negative infinity.

```python
def log_posterior(u):
    mc = mc_true + u[0] * 0.05
    eta = eta_true + u[1] * 0.005
    if eta > 0.2499 or eta < 0.20 or mc < 27.0 or mc > 29.5:
        return u.new_tensor(-torch.inf)
    hp = signal(rel_lik.bin_centers, mc, eta)
    return rel_lik({"H1": hp}).squeeze()
```

The hard cutoff can interrupt sampler trajectories at the boundary.
Watch for divergences and draws accumulating near the edges. The
[public sampler guide](../guides/parameter-estimation.md) shows how to
use `UniformBoxPrior` with a smooth transform for bounded sampling.

## Optimize with Adam

Autograd differentiates the approximate likelihood inside the box.
These 30 steps give an optimization candidate. Check convergence separately.

```python
u_param = torch.tensor([0.05, -0.05], dtype=torch.float64, requires_grad=True)
optimizer = torch.optim.Adam([u_param], lr=0.01)

for step in range(30):
    optimizer.zero_grad()
    loss = -log_posterior(u_param)
    loss.backward()
    optimizer.step()

print("Candidate in scaled coordinates", u_param.detach().numpy())
```

## Run four short chains

The [NUTS algorithm](https://jmlr.org/papers/v15/hoffman14a.html)
adapts its step size during warmup. Here `sample_parallel` runs the chains
sequentially from fixed initial positions, independent of the Adam result.

```python
from torchwave.inference import NUTS, gelman_rubin

sampler = NUTS(log_posterior, target_accept=0.65, max_depth=5)
init_positions = torch.tensor([
    [0.05, -0.05],
    [-0.05, 0.05],
    [0.02, 0.02],
    [-0.02, -0.02],
], dtype=torch.float64)
chains_u = sampler.sample_parallel(init_positions, n_samples=50, n_warmup=30)
print(tuple(chains_u.shape))  # (4, 50, 2)
```

## Inspect the chains

Convert the retained draws back to physical coordinates. The basic,
unsplit Gelman–Rubin statistic $\hat R$ compares between-chain and
within-chain variation for each parameter.

```python
chains_mc = mc_true + chains_u[:, :, 0] * 0.05
chains_eta = eta_true + chains_u[:, :, 1] * 0.005
chains = torch.stack([chains_mc, chains_eta], dim=-1)
r_hat = gelman_rubin(chains)
print("R_hat for chirp mass and eta", r_hat.tolist())
```

In a CPU run with the seed above and PyTorch 2.14.0, the four short
chains gave $\hat R$ of 1.63 for chirp mass and 1.19 for symmetric mass
ratio. The chains disagree. Do not use their spread to report uncertainties.

Even values near one need further checks. Inspect effective sample sizes,
divergences and stability across runs. Separately
[compare likelihood and gradient errors against
dense evaluation](../guides/inference.md#relative-binning-likelihood) over
the relevant parameter region.
