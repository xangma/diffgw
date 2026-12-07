"""Paper-derived CPU float64 gate for the TaylorF2 eccentric phase.

This checks Moore et al. Eq. (6.26) in isolation and the project's separate
f_ref phase gauge. It does not qualify the optional amplitude adapter, the
quasicircular carrier, or physical accuracy over the full parameter domain.
"""

import cmath

import numpy as np
import pytest

pytest.importorskip("mpmath")


@pytest.fixture(scope="module")
def lean():
    pytest.importorskip("sympy")
    import taylor_lean_oracle
    return taylor_lean_oracle


@pytest.fixture(params=("torch", "jax"))
def backend(request, reference_device):
    if reference_device != "cpu":
        pytest.fail("The eccentric phase math-reference gate is qualified on CPU float64 only")
    if request.param == "torch":
        torch = pytest.importorskip("torch")
        from torchwave.approximants.taylorf2 import TaylorF2 as Circular
        from torchwave.approximants.taylorf2_eccentric import TaylorF2_Eccentric as Eccentric
        yield Eccentric, Circular, lambda x: torch.as_tensor(x, dtype=torch.float64), "torch"
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp
        from jaxwave.approximants.taylorf2 import TaylorF2 as Circular
        from jaxwave.approximants.taylorf2_eccentric import TaylorF2_Eccentric as Eccentric
        previous = jax.config.x64_enabled
        jax.config.update("jax_enable_x64", True)
        try:
            with jax.default_device(jax.devices("cpu")[0]):
                yield Eccentric, Circular, lambda x: jnp.asarray(x, dtype=jnp.float64), "jax"
        finally:
            jax.config.update("jax_enable_x64", previous)


def phase(backend, f, m1, m2, e0, f0, order):
    model, _, array, _ = backend
    result = model.eccentric_phase_correction(
        f=array(f), mass1=array(m1), mass2=array(m2), e0=array(e0),
        f0=array(f0), ecc_order=order,
    )
    assert result.dtype == array(1.0).dtype
    return np.asarray(result)


@pytest.mark.parametrize("m1,m2,e0,f0", (
    (1.4, 1.4, 0.03, 20.0),
    (1.7, 1.2, 0.07, 30.0),
    (19.0, 7.0, 0.02, 25.0),
))
@pytest.mark.parametrize("order", (0, 2, 3, 4, 5, 6))
def test_each_pn_truncation_against_paper_scalar(lean, backend, m1, m2, e0, f0, order):
    frequencies = (f0, 1.35*f0, 2.4*f0)
    expected = [float(lean.eccentric_phase(f, m1, m2, e0, f0, order))
                for f in frequencies]
    np.testing.assert_allclose(phase(backend, frequencies, m1, m2, e0, f0, order),
                               expected, rtol=2e-12, atol=2e-11)


def test_individual_pn_increments_and_eccentricity_scaling(lean, backend):
    m1, m2, f0, f = 1.6, 1.1, 27.0, 54.0
    previous = 0
    for order in (2, 3, 4, 5, 6):
        actual = float(phase(backend, f, m1, m2, 0.08, f0, order)
                       - phase(backend, f, m1, m2, 0.08, f0, previous))
        expected = float(lean.eccentric_phase(f, m1, m2, 0.08, f0, order)
                         - lean.eccentric_phase(f, m1, m2, 0.08, f0, previous))
        np.testing.assert_allclose(actual, expected, rtol=3e-9, atol=3e-12)
        previous = order
    assert float(phase(backend, f, m1, m2, 0.0, f0, 6)) == 0.0
    one = float(phase(backend, f, m1, m2, 0.04, f0, 6))
    two = float(phase(backend, f, m1, m2, 0.08, f0, 6))
    np.testing.assert_allclose(two, 4*one, rtol=3e-15)


@pytest.mark.parametrize("f0,f_ref", ((20.0, 37.0), (37.0, 20.0), (30.0, 30.0)))
def test_project_reference_frequency_gauge_on_both_polarizations(lean, backend, f0, f_ref):
    eccentric, circular, array, name = backend
    f = (23.0, f_ref, 53.0, 82.0)
    common = dict(f=array(f), mass1=array(1.6), mass2=array(1.2),
                  chi1=array(0.03), chi2=array(-0.02), distance=array(150.0),
                  inclination=array(0.7), phic=array(0.3), tc=array(0.001),
                  f_ref=array(f_ref), phasing_convention="reference_frequency",
                  f_isco_cutoff=False)
    if name == "torch":
        hp_e, hc_e = eccentric()(**common, e0=array(0.025), f0_ecc=array(f0))
        hp_c, hc_c = circular()(**common)
    else:
        hp_e, hc_e = eccentric.evaluate(**common, e0=array(0.025), f0_ecc=array(f0))
        hp_c, hc_c = circular.evaluate(**common)
    for index, frequency in enumerate(f):
        expected = cmath.exp(-1j*float(lean.eccentric_shift(
            frequency, 1.6, 1.2, 0.025, f0, f_ref)))
        for ecc, circ in ((hp_e, hp_c), (hc_e, hc_c)):
            actual = complex(ecc[index])/complex(circ[index])
            assert abs(actual - expected) < 3e-10
    # The explicit f_ref gauge sets the eccentric correction to zero here.
    assert float(lean.eccentric_shift(f_ref, 1.6, 1.2, 0.025, f0, f_ref)) == 0.0


@pytest.mark.parametrize("m1,m2,e0,f0,f_ref,frequency", (
    (1.55, 1.25, .06, 28., 43., 70.),
    (1.85, 1.15, .035, 32., 48., 110.),
))
def test_nonspinning_composed_scalar_waveform(lean, backend, m1, m2, e0, f0, f_ref, frequency):
    """Compare complete amplitude-off polarizations to the paper/base composition."""
    from diffgw_core.constants import C_SI, MPC_SI, MSUN_SEC

    model, _, array, name = backend
    distance = 160.
    expected = lean.eccentric_waveform(
        frequency=frequency, mass_seconds=(m1+m2)*MSUN_SEC,
        eta=m1*m2/(m1+m2)**2, distance_seconds=distance*MPC_SI/C_SI,
        e0=e0, f0_ecc=f0, f_ref=f_ref, inclination=.65, phic=.4,
    )
    kwargs = dict(
        f=array([frequency]), mass1=array(m1), mass2=array(m2),
        chi1=array(0.), chi2=array(0.), e0=array(e0),
        f0_ecc=array(f0), f_ref=array(f_ref), distance=array(distance),
        inclination=array(.65), phic=array(.4), tc=array(0.),
        ecc_order=6, include_amplitude_correction=False,
        phasing_convention="reference_frequency", f_isco_cutoff=True,
    )
    actual = model()(**kwargs) if name == "torch" else model.evaluate(**kwargs)
    for value, key in zip(actual, ("h_plus", "h_cross")):
        np.testing.assert_allclose(complex(value[0]), complex(expected[key]), rtol=3e-10)


def test_eccentricity_epoch_and_reference_derivatives(backend):
    """Hold the eccentricity epoch fixed when differentiating the phase gauge."""
    from diffgw_reference import taylor_gradients

    model, _, array, name = backend
    axes = ("e0", "f0_ecc", "f_ref")
    point = dict(mass1=1.55, mass2=1.25, distance=160., inclination=.65, phic=.4,
                 e0=.06, f0_ecc=28., f_ref=43.)
    frequencies = (point["f_ref"], 70.)
    values = array([point[key] for key in axes])

    def response(x):
        args = dict(f=array(frequencies), **{key: array(value) for key, value in point.items() if key not in axes})
        args.update(zip(axes, x, strict=True))
        args.update(ecc_order=6, include_amplitude_correction=False, phasing_convention="reference_frequency")
        hp, hc = model()(**args) if name == "torch" else model.evaluate(**args)
        return stack((hp.real, hp.imag, hc.real, hc.imag))

    if name == "torch":
        import torch
        stack = torch.stack
        actual = torch.autograd.functional.jacobian(response, values).detach().cpu().numpy()
    else:
        import jax
        import jax.numpy as jnp
        stack = jnp.stack
        actual = np.asarray(jax.jacfwd(response)(values))
    for i, frequency in enumerate(frequencies):
        value, jac = taylor_gradients.waveform(dict(point, f=frequency), family="eccentric", anchored=True, axes=axes)
        plus, cross = (np.array([complex(jac[key][axis]) for axis in axes]) for key in ("h_plus", "h_cross"))
        expected = np.stack((plus.real, plus.imag, cross.real, cross.imag))
        scale = float(value["amplitude"])
        np.testing.assert_allclose(actual[:, i, :] / scale, expected / scale, rtol=3e-9, atol=3e-9)
