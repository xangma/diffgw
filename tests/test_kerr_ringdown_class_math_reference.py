"""Bounded direct-class 220 physical-energy whole-waveform qualification.

The scalar QNM and Galerkin projection use the exported angular and radial
equations. Lean's energy, time and Fourier equations give both polarizations
and their extrinsic derivatives. CPU FP64 is required.
"""

from functools import lru_cache

import mpmath as mp
import numpy as np
import pytest

from diffgw_reference import kerr_lean as lean
from diffgw_reference.kerr_ringdown import direct_class_220_factors
from diffgw_reference.lean_expressions import numeric, numeric_partial


CASES = (
    (0.35, 53.0, 230.0, 0.017, 1.1, 0.41, 0.002),
    (0.7, 92.0, 430.0, 0.005, 0.55, -0.27, -0.001),
)
FREQUENCIES = np.array([-130.0, 0.0, 35.0, 110.0, 270.0])
VALUE_TOL = 2e-10
GRAD_TOL = 3e-8


@lru_cache(maxsize=2)
def _intrinsic(index):
    spin, mass, _, _, angle, phi, _ = CASES[index]
    with mp.workdps(40):
        mass_seconds = mass * numeric("solar_seconds")
        return mass_seconds, direct_class_220_factors(mass_seconds, spin, angle, phi)


def _response(index, domain, sample, *, derivative=None):
    _, _, distance, energy, _, _, onset = CASES[index]
    mass_seconds, factors = _intrinsic(index)
    return lean.direct_class_polarizations(
        domain, sample, onset, mass_seconds, distance, energy, *factors, derivative=derivative)


@lru_cache(maxsize=2)
def _scalar_case(index):
    onset = CASES[index][-1]
    with mp.workdps(40):
        times = np.array([onset - 0.001, onset, onset + 0.002, onset + 0.008])
        td = np.array([_response(index, "time", t) for t in times], dtype=float).T
        fd = np.array([_response(index, "frequency", f) for f in FREQUENCIES], dtype=complex).T
    return times, td, fd


def _kwargs(index):
    spin, mass, distance, energy, angle, phi, onset = CASES[index]
    return dict(final_mass=mass, final_spin=spin, distance=distance,
                energy_fraction=energy, inclination=angle, phi=phi, t0=onset,
                energy_mode=(2, 2, 0), angular_basis="spheroidal",
                qnm_backend="independent")


def _backend(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        from torchwave.approximants.kerr_ringdown import KerrRingdown
        return torch, KerrRingdown, lambda x: torch.as_tensor(x, dtype=torch.float64)
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jaxwave.approximants.kerr_ringdown import KerrRingdown
    return jax, KerrRingdown, lambda x: jnp.asarray(x, dtype=jnp.float64)


@pytest.mark.parametrize("backend", ("torch", "jax"))
@pytest.mark.parametrize("case_index", (0, 1))
def test_direct_class_220_entire_td_fd_against_scalar(backend, case_index):
    _, klass, array = _backend(backend)
    times, expected_td, expected_fd = _scalar_case(case_index)
    kwargs = _kwargs(case_index)
    for method, grid, expected in (
        (klass.time_domain, times, expected_td),
        (klass.frequency_domain, FREQUENCIES, expected_fd),
    ):
        actual = np.stack([np.asarray(x) for x in method(array(grid), **kwargs)])
        reference = np.stack(expected)
        relative_l2 = np.linalg.norm(actual - reference) / np.linalg.norm(reference)
        assert relative_l2 < VALUE_TOL


@pytest.mark.parametrize("backend", ("torch", "jax"))
@pytest.mark.parametrize("domain,quadrature", (("time", "real"), ("frequency", "real"), ("frequency", "imag")))
@pytest.mark.parametrize("parameter", ("distance", "energy_fraction"))
def test_direct_class_220_extrinsic_gradient(backend, domain, quadrature, parameter):
    library, klass, array = _backend(backend)
    times, _, _ = _scalar_case(0)
    grid = times if domain == "time" else FREQUENCIES
    method = klass.time_domain if domain == "time" else klass.frequency_domain
    kwargs = _kwargs(0)
    value = kwargs[parameter]

    def signal(x):
        args = dict(kwargs, **{parameter: x})
        plus, cross = method(array(grid), **args)
        if domain == "frequency":
            plus, cross = getattr(plus, quadrature), getattr(cross, quadrature)
        return 1e20 * (plus[2] + 0.3 * cross[3])

    if backend == "torch":
        x = library.tensor(value, dtype=library.float64, requires_grad=True)
        derivative = float(library.autograd.grad(signal(x), x)[0])
    else:
        x = array(value)
        derivative = float(library.grad(signal)(x))

    with mp.workdps(45):
        plus = _response(0, domain, grid[2], derivative=parameter)[0]
        cross = _response(0, domain, grid[3], derivative=parameter)[1]
        component = mp.re if quadrature == "real" else mp.im
        expected = float(mp.mpf("1e20") * component(plus + mp.mpf("0.3") * cross))
    assert np.isclose(derivative, expected, rtol=GRAD_TOL, atol=1e-12)


def test_extrinsic_partials_include_causal_support_and_complex_polarizations():
    with mp.workdps(50):
        onset, energy, distance = mp.mpf("0.002"), mp.mpf(".017"), mp.mpf(230)
        inputs = (onset, mp.mpf(".0003"), distance, energy, 850, 190, .3 - .2j, .09 + .12j)
        amplitude_inputs = dict(mass=inputs[1], distance=distance, energy=energy, omega=850, decay=190)
        amplitude = numeric("kerr_pair_amplitude", **amplitude_inputs)
        scales = {"energy_fraction": 1 / (2 * energy), "distance": -1 / distance}
        for key, axis in (("energy", "energy_fraction"), ("distance", "distance")):
            slope = numeric_partial("kerr_pair_amplitude", key, **amplitude_inputs)
            assert mp.almosteq(slope / (scales[axis] * amplitude), 1)
        for domain, sample in (("time", 0), ("time", onset), ("frequency", -130)):
            h = lean.direct_class_polarizations(domain, sample, *inputs)
            for axis, scale in scales.items():
                gradient = lean.direct_class_polarizations(domain, sample, *inputs, derivative=axis)
                if domain == "time" and sample < onset:
                    assert h == gradient == (0, 0)
                else:
                    for value, derivative in zip(h, gradient):
                        assert mp.almosteq(derivative / (scale * value), 1)
