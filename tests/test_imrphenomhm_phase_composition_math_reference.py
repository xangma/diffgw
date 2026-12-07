"""Public HM intrinsic phase against composed London/Khan scalar components."""

import importlib

import numpy as np
import pytest

mp = pytest.importorskip("mpmath")

from diffgw_reference import imrphenomhm_phase_composition as ref


MODES = ((2, 1), (3, 3), (3, 2), (4, 4), (4, 3))
from scripts import lean_phenomhm_component_vectors as lean


CASES = ((35.0, 20.0, 0.2, -0.1), (50.0, 10.0, 0.7, -0.3))


@pytest.fixture(params=("torch", "jax"))
def backend(request, reference_device):
    if reference_device != "cpu":
        pytest.fail("This component's frozen FP64 qualification is CPU-only")
    name = request.param
    module = pytest.importorskip(f"{name}wave.approximants.imrphenom_hm")
    if name == "torch":
        torch = pytest.importorskip("torch")

        def array(value):
            return torch.as_tensor(value, dtype=torch.float64)

        yield name, module, array
        return

    jax = pytest.importorskip("jax")
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    try:
        import jax.numpy as jnp

        device = jax.devices("cpu")[0]
        with jax.default_device(device):
            def array(value):
                return jax.device_put(jnp.asarray(value, dtype=jnp.float64), device)

            yield name, module, array
    finally:
        jax.config.update("jax_enable_x64", previous)


def test_source_bindings_resolve():
    assert set(ref.COMPONENT_BINDINGS) == set(ref.COMPONENT_SOURCES)
    binding = ref.COMPONENT_BINDINGS[ref.COMPONENT]
    assert callable(getattr(ref, binding["reference"]))
    for name in ("torch", "jax"):
        module, cls = binding[name]
        assert callable(getattr(importlib.import_module(module), cls))
    assert all(callable(globals()[name]) for name in binding["tests"])


@pytest.mark.parametrize("variant", ("phenomd_runtime", "london_2018"))
@pytest.mark.parametrize("case", CASES)
def test_public_phase_values_and_one_sided_slopes(backend, variant, case):
    name, module, array = backend
    m1, m2, chi1, chi2 = case
    m_seconds = (m1 + m2) * float(module.MSUN_SEC)
    public_args = dict(mass1=m1, mass2=m2, chi1=chi1, chi2=chi2,
                       distance=100.0, inclination=0.0, phic=0.0,
                       tc=0.0, f_ref=None)
    h = 1e-7
    model = module.IMRPhenomHM(modes=MODES)

    for ell, m in MODES:
        def record(part):
            return lean.physical(case,(ell,m),variant,part)
        x = np.asarray(record("phaseGrid"))
        expected = np.asarray(record("phase"))
        mode = np.asarray(model(
            f=array(x / m_seconds), hm_mapping_transitions=variant,
            modes=((ell, m),), return_unprojected_modes=True,
            **public_args)[2][(ell, m)])
        assert np.all(np.isfinite(mode)) and np.all(np.abs(mode) > 0)

        # m1>m2 fixtures, the signed odd-m amplitude factor is positive.
        np.testing.assert_allclose(mode / np.abs(mode), np.exp(-1j * expected),
                                   rtol=2e-9, atol=2e-9)
        tangents = np.asarray(record("phaseSlopes")).reshape(3, 2)
        for center, pair in zip((2, 6, 10), tangents, strict=True):
            observed_slopes = np.array((
                -np.angle(mode[center] * mode[center - 1].conjugate()) / h,
                -np.angle(mode[center + 1] * mode[center].conjugate()) / h,
            ))
            np.testing.assert_allclose(observed_slopes, pair,
                                       rtol=3e-5, atol=3e-4)
            np.testing.assert_allclose(observed_slopes[0], observed_slopes[1],
                                       rtol=3e-5, atol=3e-4)
