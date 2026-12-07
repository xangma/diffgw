"""London HM phase offsets against an independent scalar and branch calculus."""

import importlib

import numpy as np
import pytest

mp = pytest.importorskip("mpmath")

from diffgw_reference import imrphenomhm_phase_offsets as ref


MODES = ((2, 1, .035), (3, 3, .072), (3, 2, .060), (4, 4, .090), (4, 3, .080))
from scripts import lean_phenomhm_component_vectors as lean

F22 = .050


def carrier(x):
    return 1 + 2 * x + x * x


@pytest.fixture(params=("torch", "jax"))
def backend(request, reference_device):
    if reference_device == "mps":
        pytest.fail("FP64 math-reference qualification is unavailable on MPS")
    name = request.param
    module = pytest.importorskip(f"{name}wave.approximants.imrphenom_hm")
    if name == "torch":
        torch = pytest.importorskip("torch")
        if reference_device == "cuda" and not torch.cuda.is_available():
            pytest.fail("Torch CUDA unavailable")

        def array(x):
            return torch.as_tensor(x, dtype=torch.float64, device=reference_device)

        yield name, module._production_mapped_phase_c1, array
        return

    jax = pytest.importorskip("jax")
    old_x64 = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    try:
        import jax.numpy as jnp

        platform = "gpu" if reference_device == "cuda" else "cpu"
        try:
            device = jax.devices(platform)[0]
        except (RuntimeError, IndexError) as exc:
            pytest.fail(f"JAX {platform} unavailable: {exc}")
        with jax.default_device(device):
            def array(x):
                return jax.device_put(jnp.asarray(x, dtype=jnp.float64), device)

            yield name, module._production_mapped_phase_c1, array
    finally:
        jax.config.update("jax_enable_x64", old_x64)


def test_component_bindings_resolve():
    assert set(ref.COMPONENT_BINDINGS) == set(ref.COMPONENT_SOURCES)
    for binding in ref.COMPONENT_BINDINGS.values():
        assert callable(getattr(ref, binding["reference"]))
        for backend_name in ("torch", "jax"):
            module_name, function_name = binding[backend_name]
            assert callable(getattr(importlib.import_module(module_name), function_name))
        assert all(callable(globals()[name]) for name in binding["tests"])


def test_hand_reduced_low_branch_and_domain():
    with mp.workdps(70):
        expected = mp.mpf(3) / 2 * (mp.mpf(151) / 150) ** 2 + 7 * mp.pi / 2
        actual = ref.mapped_phase(".01", ".02", ".06", ".05", 3, 3, carrier)
        assert abs(actual - expected) < mp.mpf("1e-65")
        assert ref.low_frequency_offset(3, 3) == 7 * mp.pi / 2
    with pytest.raises(ValueError, match="f_rd_22"):
        ref.mapped_phase(.01, .02, .06, .001, 3, 3, carrier)


@pytest.mark.parametrize("ell,m,fr", MODES)
def test_frontend_phase_values(backend, ell, m, fr):
    _, fn, array = backend
    f0 = .014 * fr / F22
    eps = 1e-8
    frequencies = np.array((f0 / 2, f0 - eps, f0, f0 + eps,
                            (f0 + fr) / 2, fr - eps, fr, fr + eps, fr * 1.3))
    actual = np.asarray(fn(array(frequencies), array(f0), array(fr), array(F22),
                           m, ell, carrier))
    expected = lean.records()[f"{lean.MODES.index((ell,m))}.offset"]
    np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=3e-14)


@pytest.mark.parametrize("ell,m,fr", MODES)
def test_one_sided_join_frequency_derivatives(backend, ell, m, fr):
    name, fn, array = backend
    f0 = .014 * fr / F22
    # The lower branch owns each join. Its binary64 successor selects the
    # upper branch while keeping both evaluations within one ulp of the join.
    points = array((f0, np.nextafter(f0, np.inf), fr, np.nextafter(fr, np.inf)))

    def phase(f):
        return fn(f, array(f0), array(fr), array(F22), m, ell, carrier)

    if name == "torch":
        import torch

        points.requires_grad_()
        slopes = torch.autograd.grad(phase(points).sum(), points)[0].detach().cpu().numpy()
    else:
        import jax

        slopes = jax.vmap(jax.grad(phase))(points)
    # Lean's exact transferJoinSlopes theorem fixes each limit to Φ′ at its
    # mapped anchor; the fixture evaluates just that independent carrier jet.
    expected = lean.records()[f"{lean.MODES.index((ell, m))}.joinSlopes"]
    np.testing.assert_allclose(slopes, np.repeat(expected, 2), rtol=3e-12, atol=3e-12)


@pytest.mark.parametrize("ell,m,fr", MODES)
def test_frontend_phase_derivatives(backend, ell, m, fr):
    name, fn, array = backend
    f0 = .014 * fr / F22
    for branch, f in enumerate((f0 / 2, (f0 + fr) / 2, fr * 1.3)):
        values = (f,f0,fr,F22)
        expected = lean.records()[f"{lean.MODES.index((ell,m))}.offset.{branch}"]
        if name == "torch":
            import torch

            args = tuple(array(v).requires_grad_() for v in values)
            actual = torch.autograd.grad(fn(*args, m, ell, carrier), args,
                                         allow_unused=True)
            actual = [0.0 if grad is None else float(grad) for grad in actual]
        else:
            import jax

            args = tuple(array(v) for v in values)
            actual = jax.grad(lambda *xs: fn(*xs, m, ell, carrier),
                              argnums=(0, 1, 2, 3))(*args)
            actual = [float(grad) for grad in actual]
        np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=3e-12)
