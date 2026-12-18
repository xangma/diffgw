import math
import numpy as np
import torch
import pytest
from torchwave.approximants.kerr_ringdown_public_clean import kerr220_td, kerr220_fd

def test_td_fd_shapes_and_broadcast():
    t=torch.linspace(0, .2, 8,dtype=torch.float64)
    hp,hc=kerr220_td(t,65.,.7,100.,inclination=.8,phic=.2)
    assert hp.shape==t.shape and torch.isfinite(hp).all() and torch.isfinite(hc).all()
    fp,fc=kerr220_fd(torch.tensor([0.,10.]),65.,.7,100.,inclination=.8,phic=.2)
    assert fp.shape==(2,) and torch.isfinite(fp.real).all()

def test_scaling_and_phase_and_tc():
    t=torch.tensor([.01,.02],dtype=torch.float64)
    a=kerr220_td(t,65.,.7,100.,energy_fraction=.01,inclination=.8,phic=0.)
    b=kerr220_td(t,65.,.7,200.,energy_fraction=.01,inclination=.8,phic=0.)
    assert torch.allclose(a[0]/b[0],torch.tensor(2.,dtype=torch.float64),rtol=1e-10)
    z=kerr220_td(torch.tensor([-.01,.01]),65.,.7,100.,tc=.01)
    assert z[0][0]==0

def test_autograd_and_float32():
    s=torch.tensor(.3,dtype=torch.float64,requires_grad=True)
    y=kerr220_td(torch.tensor(.02,dtype=torch.float64),65.,s,100.,inclination=.8)[0]
    assert torch.isfinite(torch.autograd.grad(y,s)[0])
    q=kerr220_fd(torch.tensor([10.],dtype=torch.float32),65.,torch.tensor(.3),100.)
    assert q[0].dtype==torch.complex64

def test_parameter_batch_grid_and_safe_preonset():
    t=torch.linspace(-1e6, 1e-2, 8, dtype=torch.float32)
    hp,hc=kerr220_td(t, torch.tensor([65.,70.]), torch.tensor([.3,.7]), 100., tc=1e5)
    assert hp.shape==(2,8) and torch.isfinite(hp).all() and (hp[:,0]==0).all()
    hp,_=kerr220_td(t, torch.ones((2,3))*65, torch.ones((2,3))*.7, 100., tc=1e5)
    assert hp.shape==(2,3,8)

def test_fd_time_shift_law():
    f=torch.tensor([10.,20.],dtype=torch.float64)
    a=kerr220_fd(f,65.,.7,100.,inclination=.8,phic=.2,tc=0.)[0]
    b=kerr220_fd(f,65.,.7,100.,inclination=.8,phic=.2,tc=.01)[0]
    assert torch.allclose(b, a*torch.exp(-2j*math.pi*f*.01), rtol=2e-12, atol=0)


@pytest.fixture(params=("torch", "jax"))
def waveform_api(request):
    if request.param == "torch":
        from torchwave.approximants import kerr_ringdown_public_clean as direct
        from torchwave.waveforms import get_fd_waveform

        return direct, get_fd_waveform, lambda x: torch.as_tensor(x, dtype=torch.float64)
    jnp = pytest.importorskip("jax.numpy")
    from jaxwave.approximants import kerr_ringdown_public_clean as direct
    from jaxwave.waveforms import get_fd_waveform

    return direct, get_fd_waveform, lambda x: jnp.asarray(x, dtype=jnp.float64)


def test_public_dispatch_routes_phic_tc_and_rejects_implicit_modes(waveform_api):
    direct, dispatch, array = waveform_api
    f = array([10., 20.])
    angles = dict(inclination=.8, phic=.2, tc=.01)
    named = dict(spin1z=.7, distance=100., sample_frequencies=f, **angles)
    compat = direct.kerr220_fd(f, 65., .7, 100., **angles, angular_convention="public_compat")
    spectral = direct.kerr220_fd(f, 65., .7, 100., **angles, angular_convention="source_spectral")
    np.testing.assert_array_equal(direct.kerr220_fd(f, 65., .7, 100., **angles), spectral)
    np.testing.assert_array_equal(dispatch("KerrRingdown", 65., 1., **named), compat)
    np.testing.assert_array_equal(
        dispatch("ringdown", 65., 1., **named, angular_convention="source_spectral"), spectral)
    assert np.linalg.norm(np.asarray(spectral) - compat) > 1e-6 * np.linalg.norm(compat)
    with pytest.raises(ValueError, match="explicit amplitudes"):
        dispatch("ringdown", 65., 1., **named, modes=[(2, 2)])
    with pytest.raises(ValueError, match="angular_convention"):
        dispatch("KerrRingdown", 65., 1., **named, angular_convention="unknown")


def test_kerr220_direct_angular_gauge_and_reflection(waveform_api):
    direct, _, array = waveform_api
    # At onset and the equator, both factors are real positive at zero
    # azimuth. A pi/4 change of azimuth rotates each by exp(i*pi/2).
    inc = array([math.pi / 2, math.pi / 2, .8, math.pi - .8])
    phase = array([0., math.pi / 4, .2, .2])
    args = (array(0.), 65., .7, 100., .01, inc, phase)
    default = direct.kerr220_td(*args)
    np.testing.assert_array_equal(default, direct.kerr220_td(*args, angular_convention="source_spectral"))
    hp, hc = np.asarray(default)
    assert hp[0] < 0 and hc[0] == hc[1] == 0
    assert abs(hp[1] / hp[0]) < 1e-14
    np.testing.assert_allclose([hp[2], hc[2]], [hp[3], -hc[3]], rtol=1e-13, atol=0)


def test_kerr220_rejects_invalid_convention_and_spin(waveform_api):
    direct, _, array = waveform_api
    for model in (direct.kerr220_td, direct.kerr220_fd):
        with pytest.raises(ValueError, match="angular_convention"):
            model(array([1.]), 65., .7, 100., angular_convention="unknown")
        with pytest.raises(ValueError, match="QNM spin domain"):
            model(array([1.]), 65., 1., 100.)


def test_waveform_finite_difference_mass_spin_and_inclination():
    """Differentiate the Lean carrier with the public interpolated QNM and angular inputs."""
    import mpmath as mp
    from diffgw_reference import kerr_lean as lean
    from torchwave.approximants.kerr_qnm_generated import signed_qnm_220
    from torchwave.approximants.kerr_angular_table_convention import (
        spin_weighted_spheroidal_harmonic_table_compat as angular,
    )

    f = torch.tensor([30.0], dtype=torch.float64)
    params = (65.0, 0.7, 0.8, 0.37)
    step = 1e-5

    def reference(mass, spin, inclination, phase):
        spin, angle, phi = (torch.tensor(x, dtype=torch.float64)
                            for x in (spin, inclination, phase))
        wr, decay = signed_qnm_220(spin)
        qnm = complex(float(wr), -float(decay))
        positive = complex(angular(spin, angle, phi))
        mirror = complex(angular(spin, math.pi - angle, phi))
        mode = lean.public_220_mode(mass, 100.0, 0.01, qnm, positive, mirror)
        return mp.re(lean.frequency_polarizations(30.0, 0, *mode)[0])

    inputs = tuple(torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in params)
    mass, spin, inclination, phase = inputs
    strain = kerr220_fd(f, mass, spin, 100.0, inclination=inclination, phic=phase,
                        angular_convention="public_compat")[0].real
    gradients = torch.autograd.grad(strain, inputs)
    with mp.workdps(40):
        for idx, (value, actual) in enumerate(zip(params, gradients)):
            plus = (*params[:idx], value + step, *params[idx + 1:])
            minus = (*params[:idx], value - step, *params[idx + 1:])
            expected = (reference(*plus) - reference(*minus)) / (2 * step)
            assert expected != 0
            assert math.isclose(float(actual), float(expected), rel_tol=3e-5)

def test_optional_public_lal_fd_reference():
    """Compare the clean formula with the public TD callable when LAL is present."""
    pytest.importorskip("lal")
    pytest.importorskip("lalsimulation")
    from kerr_public_oracle import public_ringdown_fd_converged
    for spin, inc, phase in ((.7,0.,0.),(.3,.8,.2),(.95,.8,.2),(.9,.8,.2)):
        f, hp_ref, hc_ref, _ = public_ringdown_fd_converged(
            65., spin, 100., inclination=inc, phase=phase,
            sample_rate=32768, max_sample_rate=131072, delta_f=.25,
            comparison_band=(50.,500.), f_max=500.)
        hp, hc = kerr220_fd(torch.from_numpy(f),65.,spin,100.,
                            inclination=inc,phic=phase, angular_convention="public_compat")
        mask=(f>=50.)&(f<=500.)
        def rel(x,y): return np.linalg.norm(x[mask]-y[mask])/np.linalg.norm(y[mask])
        assert rel(hp.detach().numpy(),hp_ref) < 1e-6
        assert rel(hc.detach().numpy(),hc_ref) < 1e-6


def test_fixed_off_axis_energy_onset_holdout():
    pytest.importorskip("lal")
    pytest.importorskip("lalsimulation")
    from tests.parity_harness import get_canonical_holdout_cases, run_oracle_comparison
    case = next(c for c in get_canonical_holdout_cases()
                if c["id"] == "KerrRingdown_holdout_off_axis_energy_onset")
    result = run_oracle_comparison(case, strict=True)
    assert result["status"] == "PASSED", result
