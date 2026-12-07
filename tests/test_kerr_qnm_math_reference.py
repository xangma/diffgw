"""CPU FP64 220 QNM values and spin gradients from a Lean-equation scalar solve.

The gates were declared in docs/math/kerr-qnm-scalar-qualification.md before
native-output comparison: |delta omega| <= 1e-8, |delta A| <= 1e-10,
|delta d omega/da| <= 2e-5. See that document for truncation gates.
"""

from functools import lru_cache

import pytest

mp = pytest.importorskip("mpmath")

from diffgw_reference import kerr_qnm
from diffgw_reference.kerr_qnm import ScalarQNM220


# From scalar n=0 continued-fraction roots, depth 400, angular ell_max=10,
# 32-point Gauss--Legendre quadrature, 40 MP decimal digits.
ROOTS = {
    0.0: (0.3736716844180418 - 0.0889623156889357j, 4.0 + 0j),
    0.35: (0.4292636831773215 - 0.0873453099742386j,
           3.583266782196927 + 0.08839683825996633j),
    0.417: (0.4436541891564515 - 0.0867032854255785j,
            3.4821195962788583 + 0.10646506742509051j),
    0.7: (0.532600243551018 - 0.08079287315500766j,
          2.903166981873936 + 0.18315825271747033j),
    0.733: (0.5481090795307211 - 0.07941895882864333j,
            2.8089227767475298 + 0.1912267808558153j),
}
# Centered scalar-root differences with h=1e-4, same depth/basis/precision.
SPIN_DERIVATIVES = {
    0.35: 0.20273475343863015 + 0.008420932385907139j,
    0.7: 0.4448991263254646 + 0.037942904159581646j,
}


@pytest.fixture(scope="module")
def scalar():
    return ScalarQNM220(ell_max=10, order=32, dps=40)


@pytest.fixture(scope="module")
def root(scalar):
    return lru_cache(maxsize=None)(scalar.root)


@pytest.fixture(scope="module")
def implicit_slope(scalar, root):
    @lru_cache(maxsize=None)
    def slope(spin):
        omega, _ = root(spin, depth=400)
        return scalar.spin_derivative(spin, omega, depth=400)

    return slope


def _centered_spin_derivative(root, spin):
    h = 1e-4
    wp, _ = root(spin + h, depth=400)
    wm, _ = root(spin - h, depth=400)
    return complex((wp - wm) / (2 * h))


@pytest.mark.parametrize("spin", ROOTS)
def test_scalar_root_reproduces_frozen_values_and_depth(scalar, root, spin):
    expected_w, expected_a = ROOTS[spin]
    w200, _ = root(spin, depth=200)
    w400, angular = root(spin, depth=400)
    assert abs(complex(w400) - expected_w) <= 2e-14
    assert abs(complex(angular) - expected_a) <= 2e-13
    assert abs(w400 - w200) <= mp.mpf("2e-12")
    assert abs(scalar.radial_residual(spin, w400, depth=400)) <= mp.mpf("1e-22")


@pytest.mark.parametrize("spin", (0.35, 0.7))
def test_scalar_angular_basis_converges(root, spin):
    coarse = ScalarQNM220(ell_max=8, order=32, dps=40)
    _, ac = coarse.root(spin, depth=400)
    _, af = root(spin, depth=400)
    assert abs(ac - af) <= mp.mpf("2e-11")


@pytest.mark.parametrize("spin", (0.35, 0.7))
def test_scalar_centered_derivative_reproduces_frozen_values(root, implicit_slope, spin):
    derivative = _centered_spin_derivative(root, spin)
    assert abs(derivative - SPIN_DERIVATIVES[spin]) <= 2e-12
    assert abs(implicit_slope(spin) - SPIN_DERIVATIVES[spin]) <= 2e-5


def _residual_along_slope(scalar, a, w, slope, step):
    above = scalar.radial_residual(a + step, w + step * slope)
    below = scalar.radial_residual(a - step, w - step * slope)
    return (above - below) / (2 * step)


@pytest.mark.parametrize("spin", SPIN_DERIVATIVES)
def test_implicit_derivative_closes_the_coupled_residual(scalar, root, implicit_slope, spin):
    with mp.workdps(scalar.dps):
        a, h = mp.mpf(spin), mp.mpf("1e-6")
        w, _ = root(spin, depth=400)
        slope = implicit_slope(spin)
        r_a, r_w = scalar.radial_partials(a, w)
        # Use an imaginary frequency step to check the complex angular response.
        a_fd = (scalar.radial_residual(a + h, w) - scalar.radial_residual(a - h, w)) / (2 * h)
        ih = mp.j * h
        w_fd = (scalar.radial_residual(a, w + ih) - scalar.radial_residual(a, w - ih)) / (2 * ih)
        assert abs(r_a - a_fd) < mp.mpf("2e-9")
        assert abs(r_w - w_fd) < mp.mpf("2e-9")
        assert abs(_residual_along_slope(scalar, a, w, slope, h)) < mp.mpf("2e-10")
        above, _ = root(a + h, depth=400, seed=w)
        below, _ = root(a - h, depth=400, seed=w)
        assert abs(slope - (above - below) / (2 * h)) < mp.mpf("2e-11")


def test_omitting_the_radial_tail_tangent_breaks_closure(monkeypatch, scalar, root):
    evaluate = kerr_qnm.numeric_direction

    def omit_ratio_tangent(name, values, tangents):
        if name == "radial_step":
            tangents = dict(tangents, ratio=0)
        return evaluate(name, values, tangents)

    monkeypatch.setattr(kerr_qnm, "numeric_direction", omit_ratio_tangent)
    with mp.workdps(scalar.dps):
        spin = 0.35
        w, _ = root(spin, depth=400)
        bad = scalar.spin_derivative(spin, w)
        assert abs(bad - SPIN_DERIVATIVES[spin]) > 2e-5
        assert abs(_residual_along_slope(scalar, spin, w, bad, mp.mpf("1e-6"))) > mp.mpf("0.1")


@pytest.mark.parametrize("backend", ("torch", "jax"))
@pytest.mark.parametrize("spin", ROOTS)
def test_native_frequency_and_angular_input(backend, spin, reference_device, root):
    if reference_device != "cpu":
        pytest.fail("Scalar QNM qualification is CPU FP64 only")
    expected_w, expected_a = root(spin, depth=400)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        from torchwave.approximants.kerr_qnm_generated import dimensionless_qnm
        from torchwave.approximants.kerr_angular import spheroidal_coefficients
        value = torch.tensor(spin, dtype=torch.float64)
        real, decay = dimensionless_qnm(2, 2, 0, value)
        omega = complex(float(real), -float(decay))
        angular, _ = spheroidal_coefficients(
            2, 2, torch.tensor(spin * omega, dtype=torch.complex128))
        actual_a = complex(angular.item())
    else:
        jax = pytest.importorskip("jax")
        previous = jax.config.x64_enabled
        jax.config.update("jax_enable_x64", True)
        try:
            import jax.numpy as jnp
            from jaxwave.approximants import kerr_qnm_interp
            from jaxwave.approximants.kerr_ringdown import spheroidal_coefficients
            assert kerr_qnm_interp._KNOTS_220.dtype == jnp.float64, (
                "Kerr QNM spline data were imported before JAX FP64 was enabled"
            )
            with jax.default_device(jax.devices("cpu")[0]):
                real, decay = kerr_qnm_interp.evaluate_kerr_qnm_220(
                    jnp.asarray(spin, dtype=jnp.float64))
                omega = complex(float(real), -float(decay))
                angular, _ = spheroidal_coefficients(
                    2, 2, jnp.asarray(spin * omega, dtype=jnp.complex128))
                actual_a = complex(angular)
        finally:
            jax.config.update("jax_enable_x64", previous)
    assert abs(omega - expected_w) <= 1e-8
    assert abs(actual_a - expected_a) <= 1e-10


@pytest.mark.parametrize("backend", ("torch", "jax"))
@pytest.mark.parametrize("spin", SPIN_DERIVATIVES)
def test_native_spin_derivative_matches_scalar_root(backend, spin, reference_device, implicit_slope):
    if reference_device != "cpu":
        pytest.fail("Scalar QNM qualification is CPU FP64 only")
    if backend == "torch":
        torch = pytest.importorskip("torch")
        from torchwave.approximants.kerr_qnm_generated import dimensionless_qnm
        value = torch.tensor(spin, dtype=torch.float64, requires_grad=True)
        real, decay = dimensionless_qnm(2, 2, 0, value)
        dre = torch.autograd.grad(real, value, retain_graph=True)[0]
        ddecay = torch.autograd.grad(decay, value)[0]
        actual = complex(float(dre), -float(ddecay))
    else:
        jax = pytest.importorskip("jax")
        previous = jax.config.x64_enabled
        jax.config.update("jax_enable_x64", True)
        try:
            import jax.numpy as jnp
            from jaxwave.approximants import kerr_qnm_interp
            assert kerr_qnm_interp._KNOTS_220.dtype == jnp.float64, (
                "Kerr QNM spline data were imported before JAX FP64 was enabled"
            )
            with jax.default_device(jax.devices("cpu")[0]):
                value = jnp.asarray(spin, dtype=jnp.float64)
                dre = jax.grad(lambda a: kerr_qnm_interp.evaluate_kerr_qnm_220(a)[0])(value)
                ddecay = jax.grad(lambda a: kerr_qnm_interp.evaluate_kerr_qnm_220(a)[1])(value)
                actual = complex(float(dre), -float(ddecay))
        finally:
            jax.config.update("jax_enable_x64", previous)
    assert abs(actual - implicit_slope(spin)) <= 2e-5
