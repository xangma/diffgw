"""Independent Lean Wigner-sum and mpmath angular checks for native Kerr modes.

Fixed CPU FP64 gates: spherical values 3e-13, angle derivatives 2e-12;
spheroidal values 3e-10, angle derivatives 2e-9, real-c derivatives 3e-6.
These thresholds were declared before evaluating the new reference checks.
"""

import pytest

mp = pytest.importorskip("mpmath")

from diffgw_reference import kerr_angular as ref


SPHERICAL_MODES = ((2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (4, 3))
SPHEROIDAL_CASES = ((2, 2, .42 - .10j), (3, 2, .58 - .12j))


def test_qualified_basis_and_signed_mirror_against_optional_wigner(monkeypatch):
    pytest.importorskip("sympy")
    wigner = ref.sympy_spherical_harmonic

    def unexpected_fallback(*args):
        pytest.fail(f"Missing Lean spherical basis for {args[:2]}")

    monkeypatch.setattr(ref, "sympy_spherical_harmonic", unexpected_fallback)
    modes = [(ell, 2) for ell in range(2, 13)] + [(2, 1), (3, 3), (4, 3), (4, 4)]
    with mp.workdps(45):
        theta, phi = mp.mpf("1.11"), mp.mpf(".31")
        for ell, m in modes:
            for signed_m in (m, -m):
                args = (ell, signed_m, theta, phi)
                assert abs(ref.spherical_harmonic(*args) - wigner(*args)) < mp.mpf("1e-41")


def _complex(value):
    return complex(value)


def test_signed_mode_pole_and_azimuth_derivatives():
    with mp.workdps(50):
        phi = mp.mpf("0.31")
        # d²_{2,1} = 2 cos³(θ/2) sin(θ/2). The reflected direction reverses its slope.
        slope = mp.sqrt(5 / (4 * mp.pi)) * mp.exp(1j * phi)
        assert mp.almosteq(ref.spherical_harmonic(2, 1, 0, phi, derivative="theta"), slope)
        assert mp.almosteq(ref.spherical_harmonic(2, -1, mp.pi, phi, derivative="theta"), -mp.conj(slope))
        for ell, m in ((2, -1), (3, 3), (4, -3), (12, 2)):
            args = ell, m, mp.mpf("1.11"), phi
            assert mp.almosteq(ref.spherical_harmonic(*args, derivative="phi"),
                               1j * m * ref.spherical_harmonic(*args))


def test_real_oblateness_spherical_limit():
    # At c=0, the only off-diagonal coupling from ell=2 is to ell=3.
    # Its angular gap is 10−4, and <3|cos θ|2> = sqrt(5/63).
    with mp.workdps(45):
        theta, phi = mp.mpf("1.07"), mp.mpf("-.31")
        actual = ref.spheroidal_projection(2, 2, 0, theta, phi, derivative="c", ell_max=5, order=12)
        slope = 4 * mp.sqrt(mp.mpf(5) / 63) / 6
        for component, y3 in zip(actual, ref.spherical_projection(3, 2, theta, phi)):
            assert mp.almosteq(component, slope * y3)


@pytest.fixture(params=("torch", "jax"))
def backend(request, reference_device):
    if reference_device != "cpu":
        pytest.fail("This scalar angular reference is qualified on CPU FP64 only")
    if request.param == "torch":
        torch = pytest.importorskip("torch")
        from torchwave.approximants.kerr_ringdown import _ringdown_projection
        from torchwave.approximants.kerr_angular import spheroidal_coefficients

        def array(value):
            return torch.tensor(value, dtype=torch.complex128 if isinstance(value, complex)
                                else torch.float64)

        def derivative(fun, theta, phi, wrt):
            angle = array(theta).requires_grad_(True)
            azimuth = array(phi).requires_grad_(True)
            values = fun(angle, azimuth)
            variable = (angle, azimuth)[wrt]
            return tuple(complex(
                torch.autograd.grad(value.real, variable, retain_graph=True)[0],
                torch.autograd.grad(value.imag, variable, retain_graph=True)[0],
            ) for value in values)

        yield request.param, array, _ringdown_projection, derivative, spheroidal_coefficients
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp
        from jaxwave.approximants.kerr_ringdown import (
            _ringdown_projection, spheroidal_coefficients,
        )
        previous = jax.config.x64_enabled
        jax.config.update("jax_enable_x64", True)
        try:
            with jax.default_device(jax.devices("cpu")[0]):
                def array(value):
                    return jnp.asarray(value, dtype=jnp.complex128 if isinstance(value, complex)
                                       else jnp.float64)

                def derivative(fun, theta, phi, wrt):
                    tangent = ((1., 0.) if wrt == 0 else (0., 1.))
                    return tuple(map(complex, jax.jvp(
                        fun, (array(theta), array(phi)), tuple(map(array, tangent))
                    )[1]))

                yield request.param, array, _ringdown_projection, derivative, spheroidal_coefficients
        finally:
            jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize("ell,m", SPHERICAL_MODES)
@pytest.mark.parametrize("theta,phi", ((.43, -.37), (1.19, .28), (2.24, .61)))
def test_spherical_projection_values_and_angle_derivatives(
    backend, ell, m, theta, phi,
):
    _, array, projection, derivative, _ = backend
    with mp.workdps(55):
        expected = ref.spherical_projection(ell, m, mp.mpf(theta), mp.mpf(phi))
        d_theta = ref.spherical_projection(ell, m, mp.mpf(theta), mp.mpf(phi), derivative="theta")
        d_phi = ref.spherical_projection(ell, m, mp.mpf(theta), mp.mpf(phi), derivative="phi")
    actual = projection(ell, m, array(0j), array(theta), array(phi), "spherical")
    for observed, target in zip(actual, expected):
        assert abs(_complex(observed) - complex(target)) < 3e-13
    def fun(angle, azimuth):
        return projection(ell, m, array(0j), angle, azimuth, "spherical")

    for observed, target in zip(derivative(fun, theta, phi, 0), d_theta):
        assert abs(observed - complex(target)) < 2e-12
    for observed, target in zip(derivative(fun, theta, phi, 1), d_phi):
        assert abs(observed - complex(target)) < 2e-12


@pytest.mark.parametrize("ell,m,c", SPHEROIDAL_CASES)
def test_spheroidal_projection_and_angle_derivatives(backend, ell, m, c):
    _, array, projection, derivative, native_coefficients = backend
    theta, phi = 1.07, -.31
    with mp.workdps(50):
        eigenvalue, coefficients = ref.spheroidal_coefficients(
            ell, m, mp.mpc(c), ell_max=10, order=32)
        expected = ref.projection_from_coefficients(
            ell, m, coefficients, mp.mpf(theta), mp.mpf(phi))
        d_theta = ref.projection_from_coefficients(
            ell, m, coefficients, mp.mpf(theta), mp.mpf(phi), derivative="theta")
        d_phi = ref.projection_from_coefficients(
            ell, m, coefficients, mp.mpf(theta), mp.mpf(phi), derivative="phi")
    native_eigenvalue, _ = native_coefficients(ell, m, array(c))
    assert abs(_complex(native_eigenvalue) - complex(eigenvalue)) < 3e-10
    def fun(angle, azimuth):
        return projection(ell, m, array(c), angle, azimuth, "spheroidal")

    actual = fun(array(theta), array(phi))
    for observed, target in zip(actual, expected):
        assert abs(_complex(observed) - complex(target)) < 3e-10
    for observed, target in zip(derivative(fun, theta, phi, 0), d_theta):
        assert abs(observed - complex(target)) < 2e-9
    for observed, target in zip(derivative(fun, theta, phi, 1), d_phi):
        assert abs(observed - complex(target)) < 2e-9


def _real_c_derivative(ell, m, c, theta, phi, eigenvalue, coefficients):
    """Use the Lean matrix partial and independently check the continued branch."""
    d_value, d_coefficients = ref.spheroidal_coefficient_derivative(
        ell, m, c, eigenvalue, coefficients, order=32)
    expected = ref.projection_from_coefficients(ell, m, d_coefficients, theta, phi)
    ell_min = max(2, abs(m))
    ell_max = ell_min + len(coefficients) - 1
    assert abs(mp.im(d_coefficients[ell - ell_min])) < mp.mpf("1e-45")
    assert abs(mp.re(sum(mp.conj(b) * d for b, d in zip(coefficients, d_coefficients)))) < mp.mpf("1e-45")

    # A centered perturbation of two independent eigensolves checks the local branch and gauge.
    h = mp.mpf("0.00001")

    def solve_at(oblat):
        value, b = ref.spheroidal_coefficients(ell, m, oblat, ell_max=ell_max, order=32)
        return (value, *ref.projection_from_coefficients(ell, m, b, theta, phi))

    upper, lower = solve_at(c + h), solve_at(c - h)
    for analytic, high, low in zip((d_value, *expected), upper, lower):
        assert abs(analytic - (high - low) / (2 * h)) < 3e-6
    return expected


@pytest.mark.parametrize("ell,m,c", SPHEROIDAL_CASES)
def test_torch_spheroidal_real_oblateness_derivative(ell, m, c, reference_device):
    if reference_device != "cpu":
        pytest.fail("This scalar angular reference is qualified on CPU FP64 only")
    torch = pytest.importorskip("torch")
    from torchwave.approximants.kerr_ringdown import _ringdown_projection

    theta, phi = .89, .23
    with mp.workdps(50):
        eigenvalue, coefficients = ref.spheroidal_coefficients(ell, m, mp.mpc(c), ell_max=10, order=32)
        expected = _real_c_derivative(ell, m, mp.mpc(c), mp.mpf(theta), mp.mpf(phi), eigenvalue, coefficients)
    real_c = torch.tensor(c.real, dtype=torch.float64, requires_grad=True)
    native_c = torch.complex(real_c, torch.tensor(c.imag, dtype=torch.float64))
    actual = _ringdown_projection(
        ell, m, native_c, torch.tensor(theta, dtype=torch.float64),
        torch.tensor(phi, dtype=torch.float64), "spheroidal")
    for observed, target in zip(actual, expected):
        gradient = complex(
            torch.autograd.grad(observed.real, real_c, retain_graph=True)[0],
            torch.autograd.grad(observed.imag, real_c, retain_graph=True)[0],
        )
        assert abs(gradient - complex(target)) < 3e-6


@pytest.mark.parametrize("c", (1.5 + 0j, 1.9 - .25j))
def test_jax_spheroidal_continuation_reference(c, reference_device):
    """Follow the ell=2 branch even after it leaves the initial shift's basin."""
    if reference_device != "cpu":
        pytest.fail("This scalar angular reference is qualified on CPU FP64 only")
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jaxwave.approximants.kerr_ringdown import (
        _ringdown_projection, spheroidal_coefficients,
    )

    theta, phi = 1.07, -.31
    with mp.workdps(50):
        eigenvalue, coefficients = ref.spheroidal_coefficients(
            2, 2, mp.mpc(c), ell_max=12, order=32)
        expected = ref.projection_from_coefficients(
            2, 2, coefficients, mp.mpf(theta), mp.mpf(phi))
        spherical = ref.spherical_projection(2, 2, mp.mpf(theta), mp.mpf(phi))
        expected_derivative = _real_c_derivative(
            2, 2, mp.mpc(c), mp.mpf(theta), mp.mpf(phi), eigenvalue, coefficients)

    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    try:
        with jax.default_device(jax.devices("cpu")[0]):
            actual_eigenvalue, _ = spheroidal_coefficients(2, 2, jnp.asarray(c))
            assert abs(complex(actual_eigenvalue) - complex(eigenvalue)) < 3e-10
            batched_c = jnp.asarray([c, 0j])
            eigenvalues = jax.jit(lambda values: spheroidal_coefficients(
                2, 2, values)[0])(batched_c)
            assert jnp.max(jnp.abs(eigenvalues - jnp.asarray(
                [complex(eigenvalue), 4.0]))) < 3e-10

            def projection(value):
                return jnp.stack(_ringdown_projection(
                    2, 2, value, jnp.asarray(theta), jnp.asarray(phi), "spheroidal"))

            targets = jnp.asarray([[complex(e), complex(s)]
                                   for e, s in zip(expected, spherical)])
            assert jnp.max(jnp.abs(projection(batched_c) - targets)) < 3e-10
            assert jnp.max(jnp.abs(jax.jit(projection)(batched_c) - targets)) < 3e-10

            def real_components(real_c):
                values = projection(real_c + 1j * c.imag)
                return jnp.stack((values[0].real, values[0].imag,
                                  values[1].real, values[1].imag))

            derivative = jax.jit(jax.jacrev(real_components))(jnp.asarray(c.real))
            target_derivative = jnp.asarray([
                float(component) for value in expected_derivative
                for component in (value.real, value.imag)])
            assert jnp.max(jnp.abs(derivative - target_derivative)) < 3e-6
    finally:
        jax.config.update("jax_enable_x64", previous)
