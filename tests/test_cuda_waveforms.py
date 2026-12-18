"""Exercise native CUDA batching and spin differentiation against frozen Lean jets."""

import numpy as np
import pytest

from diffgw_core.constants import MSUN_SEC
from scripts import lean_phenomd_waveform_vectors as lean


CASES = ((45., 15., .45, -.25), (40., 20., -.6, -.3))


@pytest.mark.parametrize("backend", ("torch", "jax"))
@pytest.mark.parametrize("convention", ("coalescence", "reference_frequency"))
def test_cuda_batched_strain_and_spin(reference_device, backend, convention):
    if reference_device != "cuda":
        pytest.skip("opt in with --reference-device=cuda")

    if backend == "torch":
        import torch
        from torchwave.approximants.imrphenomd import IMRPhenomD

        assert torch.version.cuda and torch.cuda.is_available()
        evaluate = IMRPhenomD()
        stack = torch.stack

        def array(x):
            return torch.as_tensor(x, dtype=torch.float64, device="cuda")
    else:
        import jax
        import jax.numpy as jnp
        from jaxwave.approximants.imrphenomd import IMRPhenomD

        jax.config.update("jax_enable_x64", True)
        gpu = jax.devices("gpu")[0]
        assert "cuda" in gpu.client.platform_version.lower()
        evaluate = IMRPhenomD.evaluate
        stack = jnp.stack

        def array(x):
            return jax.device_put(np.asarray(x, dtype=np.float64), gpu)

    # Equal total masses let the two systems share one grid in Hz.
    seconds = sum(CASES[0][:2]) * MSUN_SEC
    m1, m2, chi1, chi2 = map(array, np.asarray(CASES).T)
    freqs = array(np.asarray(lean.SMOOTH) / seconds)
    ref = array(.024 / seconds) if convention == "reference_frequency" else None

    def strain(spin):
        hp, hc = evaluate(f=freqs, mass1=m1, mass2=m2, chi1=spin, chi2=chi2,
                          distance=array(400.), inclination=array(.7), tc=array(.003),
                          phic=array(.23), phasing_convention=convention, f_ref=ref)
        return stack((hp, hc), -1)

    if backend == "torch":
        results = torch.autograd.functional.jvp(strain, chi1, torch.ones_like(chi1))
        assert all(x.is_cuda and x.dtype == torch.complex128 for x in results)
        results = [x.detach().cpu().numpy() for x in results]
    else:
        with jax.default_device(gpu):
            results = jax.jvp(strain, (chi1,), (jnp.ones_like(chi1),))
        assert all(x.devices() == {gpu} and x.dtype == jnp.complex128 for x in results)

    for actual, parameter in zip(results, (None, "chi1"), strict=True):
        expected = [[lean.strain(case, "smooth", u, convention, parameter)[:2]
                     for u in lean.SMOOTH] for case in CASES]
        np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-31,
                                   rtol=2e-6 if parameter else 3e-8)
