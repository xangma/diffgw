"""Regression checks for public waveform input, grid and generator semantics."""

import numpy as np
import pytest

import diffgw


@pytest.fixture(params=["torch", "jax"])
def backend(request):
    pytest.importorskip(request.param)
    return request.param


def test_td_uses_realized_fourier_bins(backend):
    dt, duration = 1 / 512, 0.399
    params = dict(approximant="TaylorF2", mass1=30.0, mass2=20.0, backend=backend)
    hp, hc, times = diffgw.get_td_waveform(
        **params, delta_t=dt, duration=duration, f_lower=20.0,
        center_coalescence=False, return_times=True,
    )
    assert len(times) == 205
    frequencies = np.fft.rfftfreq(len(times), dt)
    # Interior bins lie above the low-frequency taper and below the ISCO.
    interior = (frequencies >= 23) & (frequencies <= 70)
    expected = diffgw.get_fd_waveform(**params, sample_frequencies=frequencies[interior])
    for strain, spectrum in zip((hp, hc), expected):
        actual = dt * np.fft.rfft(np.asarray(strain))[interior]
        np.testing.assert_allclose(actual, spectrum, rtol=2e-12, atol=0)

    _, _, centered = diffgw.get_td_waveform(
        **params, delta_t=dt, duration=duration, f_lower=20.0,
        t_pad=0.125, return_times=True,
    )
    np.testing.assert_array_equal(centered, np.arange(205) * dt - (205 * dt - 0.125))


@pytest.mark.parametrize("shared_primary", [False, True])
def test_td_batch_keeps_individual_coalescence_times(backend, shared_primary):
    params = dict(approximant="TaylorF2", backend=backend,
                  f_lower=20.0, duration=1.0, delta_t=1 / 512)
    mass2 = np.array([20.0, 19.0])
    tc = np.array([0.0, 0.125])
    batch = diffgw.get_td_waveform(
        **params, mass1=30.0 if shared_primary else np.array([30.0, 30.0]),
        mass2=mass2, tc=tc,
    )
    for i in range(2):
        scalar = diffgw.get_td_waveform(**params, mass1=30.0, mass2=mass2[i], tc=tc[i])
        for batched, expected in zip(batch, scalar):
            np.testing.assert_allclose(batched[i], expected, rtol=2e-12, atol=1e-35)


def test_generator_normalizes_each_input_layer(backend):
    grid = np.array([24.0, 40.0, 62.0])
    params = dict(mass1=30.0, mass2=20.0)
    gen = diffgw.WaveformGenerator("TaylorF2", backend=backend, sample_frequencies=grid, distance=100)
    actual = gen({**params, "luminosity_distance": 200}, distance=400)
    expected = diffgw.get_fd_waveform(
        "TaylorF2", backend=backend, sample_frequencies=grid, **params, distance=400,
    )
    for a, e in zip(actual, expected):
        np.testing.assert_allclose(a, e, rtol=2e-12, atol=0)


def test_jax_td_generator_normalizes_each_input_layer():
    pytest.importorskip("jax")
    gen = diffgw.WaveformGenerator("TaylorF2", backend="jax", distance=100)
    params = dict(mass1=30.0, mass2=20.0, duration=1.0, delta_t=1 / 512)
    actual = gen.generate_td_waveform({**params, "luminosity_distance": 200}, distance=400)
    expected = diffgw.get_td_waveform("TaylorF2", backend="jax", **params, distance=400)
    for a, e in zip(actual, expected):
        np.testing.assert_allclose(a, e, rtol=2e-12, atol=1e-35)


def test_jax_compiled_generator_forwards_call_options():
    pytest.importorskip("jax")
    grid = np.array([25.0, 43.0, 65.0, 110.0])
    gen = diffgw.WaveformGenerator("TaylorF2", backend="jax", sample_frequencies=grid,
                                  f_isco_cutoff=True, use_jit=True)
    params = dict(mass1=30.0, mass2=20.0)
    for options in ({"f_ref": 43.0}, {"f_isco_cutoff": False}, {"f_ref": None},
                    {"sample_frequencies": grid[:2]}, {}):
        actual = gen(**params, **options)
        expected = diffgw.get_fd_waveform(
            "TaylorF2", backend="jax", **params, **({"sample_frequencies": grid} | options),
        )
        for a, e in zip(actual, expected):
            np.testing.assert_allclose(a, e, rtol=2e-12, atol=0)

    ordered = gen.get_compiled_fd_waveform(("mass1", "mass2", "f_ref"))
    np.testing.assert_allclose(ordered(30.0, 20.0, 43.0)[0], gen(**params, f_ref=43.0)[0],
                               rtol=2e-12, atol=0)


@pytest.mark.parametrize("direct", [False, True])
def test_torch_integer_grid_keeps_fractional_phase(direct):
    torch = pytest.importorskip("torch")
    from torchwave import TaylorF2

    f = torch.arange(24, 30)
    params = dict(mass1=30.0, mass2=20.0)

    def waveform(grid, **kwargs):
        if direct:
            return TaylorF2()(grid, **params, **kwargs)[0]
        return diffgw.get_fd_waveform(
            "TaylorF2", sample_frequencies=grid, dtype=torch.float64, **params, **kwargs,
        )[0]

    tc, phic = 0.0125, 0.2
    floating_grid = f.to(torch.float64)
    actual = waveform(f, tc=tc, phic=phic)
    expected = waveform(floating_grid) * torch.exp(-1j * (2 * torch.pi * floating_grid * tc - 2 * phic))
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=0)


@pytest.mark.parametrize("domain", ["fd", "td"])
@pytest.mark.parametrize("vector", ["distance", "inclination", "both"])
def test_taylorf2_public_extrinsic_batch(backend, domain, vector):
    if backend == "torch":
        import torch
        array = torch.from_numpy
        mass_names = {"m1": 30., "m2": 20.}
    else:
        import jax
        array = jax.numpy.asarray
        mass_names = {"mass1": 30., "mass2": 20.}
    generate = diffgw.get_fd_waveform if domain == "fd" else diffgw.get_td_waveform
    grid = ({"sample_frequencies": array(np.arange(23., 71.))}
            if domain == "fd" else {"duration": 0.5, "delta_t": 1 / 256})
    grid["f_isco_cutoff"] = False
    distances = array(np.array([100., 200.]))
    inclinations = array(np.array([0.3, 0.7]))

    def evaluate(distance, inclination):
        return generate("TaylorF2", backend=backend, distance=distance, inclination=inclination,
                        **mass_names, **grid)

    vary_distance = vector != "inclination"
    vary_inclination = vector != "distance"
    batch_distance = distances if vary_distance else 100.
    batch_inclination = inclinations if vary_inclination else 0.3
    batch = evaluate(batch_distance, batch_inclination)
    assert batch[0].ndim == 2 and batch[0].shape[0] == 2
    for i in range(2):
        scalar = generate("TaylorF2", 30., 20., backend=backend,
                          distance=distances[i] if vary_distance else 100.,
                          inclination=inclinations[i] if vary_inclination else 0.3, **grid)
        for actual, expected in zip(batch, scalar):
            np.testing.assert_allclose(actual[i], expected, rtol=2e-12, atol=1e-35)

    def loss(parameter):
        if vary_distance:
            plus = evaluate(parameter, batch_inclination)[0]
        else:
            plus = evaluate(batch_distance, parameter)[0]
        return ((plus.real * 1e22) ** 2).sum()

    wrt = distances if vary_distance else inclinations
    if backend == "torch":
        derivative = torch.autograd.functional.jacobian(loss, wrt)
    else:
        derivative = jax.grad(loss)(wrt)
    derivative = np.asarray(derivative)
    assert np.isfinite(derivative).all() and (derivative != 0).all()


@pytest.mark.parametrize("domain", ["fd", "td"])
def test_torch_public_duplicate_parameter_names(domain):
    torch = pytest.importorskip("torch")
    generate = diffgw.get_fd_waveform if domain == "fd" else diffgw.get_td_waveform
    grid = ({"sample_frequencies": torch.arange(23., 29.)}
            if domain == "fd" else {"duration": 0.5, "delta_t": 1 / 256})
    with pytest.raises(TypeError, match=r"multiple.*mass1"):
        generate("TaylorF2", 30., 20., m1=30., **grid)
    with pytest.raises(TypeError, match=r"multiple.*distance"):
        generate("TaylorF2", 30., 20., distance=100., dist=200., **grid)
    with pytest.raises(TypeError, match=r"multiple.*distance"):
        generate("TaylorF2", 30., 20., dist=100., luminosity_distance=200., **grid)
