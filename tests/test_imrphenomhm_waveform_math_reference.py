"""Published HM composition and shared qualification against independent vectors."""

import numpy as np
import pytest

pytest.importorskip("mpmath")
pytest.importorskip("sympy")

from scripts import lean_phenomhm_waveform_vectors as lean
from diffgw_reference import imrphenomhm_waveform as ref

MODES = ref.SUPPORTED_MODES
CASES = ((35., 20., .2, -.1), (30., 30., .35, -.2))
EXTRINSIC = dict(inclination=.93, phi0=.27, phic=.37, tc=.008)


@pytest.fixture(name="backend", params=("torch", "jax"))
def hm_backend(request, reference_device):
    if reference_device != "cpu":
        pytest.fail("The maintained independent HM qualification is FP64 CPU")
    name = request.param
    module = pytest.importorskip(f"{name}wave.approximants.imrphenom_hm")
    if name == "torch":
        torch = pytest.importorskip("torch")
        yield name, module.IMRPhenomHM(), lambda x: torch.as_tensor(x, dtype=torch.float64)
        return
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    try:
        with jax.default_device(jax.devices("cpu")[0]):
            yield name, module.IMRPhenomHM.evaluate, lambda x: jnp.asarray(x, dtype=jnp.float64)
    finally:
        jax.config.update("jax_enable_x64", previous)


def _arguments(case, transition, reference_frequency):
    return dict(zip(("mass1", "mass2", "chi1", "chi2"), case)) | dict(
        distance=100., calibration="published", f_ref=reference_frequency,
        hm_mapping_transitions=transition, return_unprojected_modes=True,
        **EXTRINSIC, **ref.SOURCE_PN_VARIANTS)


def _assert_close(actual, expected, rtol=3e-8):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert np.all(np.isfinite(actual))
    scale = max(float(np.max(np.abs(expected))), 1e-100)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=scale * 2e-10)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("transition", ("london_2018", "phenomd_runtime"))
@pytest.mark.parametrize("reference_frequency", (None, 40.))
def test_published_complete_modes_and_projection(backend, case, transition, reference_frequency):
    _complete_modes_and_projection(backend, case, transition, reference_frequency, "legacy")


def _complete_modes_and_projection(backend, case, transition, reference_frequency, phase,
                                   convention="legacy", inclination=None):
    _, native, array = backend
    inc = EXTRINSIC["inclination"] if inclination is None else inclination
    arguments = _arguments(case, transition, reference_frequency) | dict(
        hm_reference_phase=phase, hm_phase_convention=convention, inclination=inc)
    choice = lean.OPTIONS.index((phase, convention, inc))
    records = lean.records()
    for group, modes in enumerate([*( (m,) for m in MODES), MODES]):
        label = lean.key(case, transition, reference_frequency, group)
        frequencies = records[label + ".grid"]
        expected = np.array([lean.strain(records[f"{label}.{j}.{choice}"])
                             for j in range(len(frequencies))])
        hp, hc, raw = native(f=array(frequencies), modes=modes, **arguments)
        _assert_close(hp, expected[:,0])
        _assert_close(hc, expected[:,1])
        assert set(raw) == set(modes)
        for i, mode in enumerate(modes):
            _assert_close(raw[mode], expected[:, 2+i])


def test_published_symmetry_zeros(backend):
    _, native, array = backend
    case = (30., 30., .2, .2)
    frequencies = np.array((20., 100., 400.))
    hp, hc, modes = native(f=array(frequencies), modes=MODES,
                          **_arguments(case, "london_2018", 40.))
    expected = np.asarray([lean.strain(lean.records()[f"symmetric.{i}"]) for i in range(3)])
    for mode in ((2, 1), (3, 3), (4, 3)):
        assert np.array_equal(np.asarray(modes[mode]), np.zeros(3))
        assert np.all(expected[:,2+MODES.index(mode)] == 0)
    _assert_close(hp, expected[:,0])
    _assert_close(hc, expected[:,1])


@pytest.mark.parametrize("geometric_frequency", (.005, .035, .12))
@pytest.mark.parametrize("transition", ("london_2018", "phenomd_runtime"))
def test_published_smooth_derivatives(backend, geometric_frequency, transition):
    _smooth_derivatives(backend, geometric_frequency, transition)


def _smooth_derivatives(backend, geometric_frequency, transition, convention="legacy"):
    name, native, array = backend
    case = CASES[0]
    point = [geometric_frequency / lean.records()["0.secs"][0], EXTRINSIC["inclination"],
             EXTRINSIC["phi0"], EXTRINSIC["phic"], EXTRINSIC["tc"], 100.]
    arguments = _arguments(case, transition, 40.) | dict(hm_phase_convention=convention)
    for key in ("inclination", "phi0", "phic", "tc", "distance"):
        arguments.pop(key)
    if name == "torch":
        import torch
        def function(x):
            hp, hc, modes = native(f=x[0:1], inclination=x[1], phi0=x[2],
                                  phic=x[3], tc=x[4], distance=x[5], modes=MODES,
                                  **arguments)
            complex_values = torch.cat((hp.reshape(-1), hc.reshape(-1),
                                         *(modes[lm].reshape(-1) for lm in MODES)))
            return torch.view_as_real(complex_values).reshape(-1)
        actual = torch.autograd.functional.jacobian(function, array(point)).detach().numpy()
    else:
        import jax
        import jax.numpy as jnp
        def function(x):
            hp, hc, modes = native(f=x[0:1], inclination=x[1], phi0=x[2],
                                  phic=x[3], tc=x[4], distance=x[5], modes=MODES,
                                  **arguments)
            values = jnp.concatenate((hp.reshape(-1), hc.reshape(-1),
                                      *(modes[lm].reshape(-1) for lm in MODES)))
            return jnp.stack((values.real, values.imag), axis=-1).reshape(-1)
        actual = np.asarray(jax.jacfwd(function)(array(point)))
    label = f"smooth.{lean.TRANSITIONS.index(transition)}.{(.005,.035,.12).index(geometric_frequency)}.{int(convention != 'legacy')}"
    expected = np.asarray([lean.records()[f"{label}.{i}"] for i in range(6)]).T
    # Scale each physical derivative separately; tiny components near zero
    # must not inherit the much larger time-derivative absolute tolerance.
    for index in range(len(point)):
        _assert_close(actual[:, index], expected[:, index], rtol=3e-6)


def _orbital_reference_derivatives(backend, convention="legacy"):
    name, native, array = backend
    arguments = _arguments(CASES[0], "london_2018", 40.) | dict(
        hm_reference_phase="orbital", hm_phase_convention=convention)
    arguments.pop("mass1")
    arguments.pop("f_ref")
    if name == "torch":
        import torch
        def function(x):
            hp, hc, modes = native(f=array((130.,)), f_ref=x[0], mass1=x[1],
                                  modes=MODES, **arguments)
            values = torch.cat((hp.reshape(-1), hc.reshape(-1),
                                *(modes[lm].reshape(-1) for lm in MODES)))
            return torch.view_as_real(values).reshape(-1)
        actual = torch.autograd.functional.jacobian(function, array((40., CASES[0][0]))).detach().numpy()
    else:
        import jax
        import jax.numpy as jnp
        def function(x):
            hp, hc, modes = native(f=array((130.,)), f_ref=x[0], mass1=x[1],
                                  modes=MODES, **arguments)
            values = jnp.concatenate((hp.reshape(-1), hc.reshape(-1),
                                      *(modes[lm].reshape(-1) for lm in MODES)))
            return jnp.stack((values.real, values.imag), axis=-1).reshape(-1)
        actual = np.asarray(jax.jacfwd(function)(array((40., CASES[0][0]))))
    expected = np.asarray([lean.records()[f"ref.{int(convention != 'legacy')}.{j}"] for j in (6,7)]).T
    for index in range(2):
        _assert_close(actual[:, index], expected[:, index], rtol=3e-6)
