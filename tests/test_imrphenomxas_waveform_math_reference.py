"""Absolute XAS complex-strain checks against the portable Lean specification."""

from pathlib import Path

import numpy as np
import pytest

from scripts.phenomxas_waveform_oracle import compose as lean_compose
from scripts.phenomxas_waveform_oracle import sampled_intrinsic


CASES = ((30., 30., 0., 0.), (50., 10., .5, -.3))


@pytest.fixture(scope="module")
def symbolic_reference():
    sp = pytest.importorskip("sympy")
    from diffgw_reference import imrphenomxas_waveform

    return sp, imrphenomxas_waveform


@pytest.fixture(params=("torch", "jax"))
def backend(request, reference_device):
    if reference_device == "mps":
        pytest.fail("XAS composed reference requires FP64")
    if request.param == "torch":
        torch = pytest.importorskip("torch")
        from torchwave.approximants.imrphenom_xas import XASCarrierState
        if reference_device == "cuda" and not torch.cuda.is_available():
            pytest.fail("Torch CUDA unavailable")
        return "torch", XASCarrierState, lambda x: torch.as_tensor(
            x, dtype=torch.float64, device=reference_device)
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jaxwave.approximants.imrphenom_xas import XASCarrierState
    platform = "gpu" if reference_device == "cuda" else "cpu"
    try:
        device = jax.devices(platform)[0]
    except RuntimeError as exc:
        pytest.fail(f"JAX {platform} unavailable: {exc}")
    return "jax", XASCarrierState, lambda x: jax.device_put(
        jnp.asarray(x, dtype=jnp.float64), device)


def as_numpy(value, name):
    return np.asarray(value.detach().cpu() if name == "torch" else value)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("reference_region", (None, "inspiral", "intermediate", "ringdown"))
def test_full_complex_polarizations(backend, case, reference_region):
    name, carrier, array = backend
    spec = lean_compose(*case, 470.)
    m_sec = spec.m_sec
    p0, p1 = spec.phase_joins
    f_ref = {None: None, "inspiral": .6*p0/m_sec,
             "intermediate": (p0+p1)/(2*m_sec),
             "ringdown": 1.1*p1/m_sec}[reference_region]
    state = carrier(*case[:2], chi1=case[2], chi2=case[3], f_ref=f_ref)
    a0, a1 = spec.amp_joins
    mf = np.array(sorted({
        .008, .8*a0, .999*a0, 1.001*a0,
        .999*a1, 1.001*a1, .999*p0, 1.001*p0,
        .999*p1, 1.001*p1, spec.f_rd,
        1.2*spec.f_rd, .2,
    }))
    frequencies = mf / m_sec
    hp, hc, phase = state.eval_waveform(
        array(frequencies), distance=array(470.), inclination=array(.7),
        phi_c=array(.23), t_c=array(.003), return_phase=True)
    expected = [spec.evaluate(f, inclination=.7, phic=.23, tc=.003,
                              f_ref_hz=f_ref) for f in frequencies]
    expected_hp = np.array([row[0] for row in expected])
    expected_hc = np.array([row[1] for row in expected])
    expected_phase = np.array([row[2] for row in expected])
    np.testing.assert_allclose(as_numpy(hp, name), expected_hp, rtol=2e-8, atol=1e-31)
    np.testing.assert_allclose(as_numpy(hc, name), expected_hc, rtol=2e-8, atol=1e-31)
    np.testing.assert_allclose(as_numpy(phase, name), expected_phase,
                               rtol=2e-9, atol=3e-6)
    masked = state.eval_waveform(array([-10., 0.]), distance=array(470.))
    assert np.all(as_numpy(masked[0], name) == 0)
    assert np.all(as_numpy(masked[1], name) == 0)
    assert spec.evaluate(0.)[:2] == (0j, 0j)


def test_polarization_and_extrinsic_algebra(symbolic_reference):
    sp, ref = symbolic_reference
    a, psi, f, d, t = sp.symbols("a psi f d t", positive=True)
    hp, hc = ref.polarizations(a, psi, 0)
    assert sp.simplify(hc + sp.I*hp) == 0
    hp, hc = ref.polarizations(a, psi, sp.pi/2)
    assert sp.simplify(hc) == 0
    assert sp.simplify(hp - a*sp.exp(-sp.I*psi)/2) == 0
    _, dhc = ref.extrinsic_derivatives(hp, hc, f, d, "inclination",
                                       inclination=sp.pi/2)
    assert sp.simplify(dhc-sp.I*a*sp.exp(-sp.I*psi)) == 0
    for parameter, multiplier in (("distance_mpc", -1/d),
                                  ("tc", -2*sp.pi*sp.I*f),
                                  ("phic", 2*sp.I)):
        dhp, dhc = ref.extrinsic_derivatives(hp, hc, f, d, parameter)
        assert sp.simplify(dhp-multiplier*hp) == 0
        assert sp.simplify(dhc-multiplier*hc) == 0
    assert sp.simplify(ref.physical_scale(f, t, 2*d, sp.Rational(1, 4))
                       / ref.physical_scale(f, t, d, sp.Rational(1, 4))
                       - sp.Rational(1, 2)) == 0


@pytest.mark.parametrize("mf_branch", ("inspiral", "ringdown"))
@pytest.mark.parametrize("parameter", ("distance_mpc", "inclination", "tc", "phic"))
def test_native_extrinsic_gradients(backend, mf_branch, parameter):
    """Differentiate full complex strain, holding calibrated intrinsic data fixed."""
    name, carrier, array = backend
    case = CASES[1]
    state = carrier(*case[:2], chi1=case[2], chi2=case[3])
    spec = lean_compose(*case, 470.)
    mf = (.6*float(state.f_trans_amp) if mf_branch == "inspiral"
          else 1.2*float(state.f_peak))
    frequency = mf / float(state.m_sec)
    values = {"distance_mpc": 470., "inclination": .7, "tc": .003,
              "phic": .23}
    hp, hc, _ = spec.evaluate(
        frequency, inclination=.7, tc=.003, phic=.23)
    expected = np.asarray(spec.extrinsic(parameter, frequency, inclination=.7, tc=.003, phic=.23))
    reference = np.asarray((hp, hc))

    def output(x):
        args = {key: array(x if key == parameter else value)
                for key, value in values.items()}
        plus, cross = state.eval_waveform(
            array([frequency]), distance=args["distance_mpc"],
            inclination=args["inclination"], t_c=args["tc"],
            phi_c=args["phic"])
        return plus[0], cross[0]

    if name == "torch":
        import torch
        x = array(values[parameter]).detach().clone().requires_grad_(True)
        plus, cross = output(x)
        actual = np.array([
            complex(float(torch.autograd.grad(plus.real, x, retain_graph=True)[0]),
                    float(torch.autograd.grad(plus.imag, x, retain_graph=True)[0])),
            complex(float(torch.autograd.grad(cross.real, x, retain_graph=True)[0]),
                    float(torch.autograd.grad(cross.imag, x)[0])),
        ])
    else:
        import jax
        import jax.numpy as jnp
        def parts(x):
            plus, cross = output(x)
            return jnp.stack([plus.real, plus.imag, cross.real, cross.imag])
        vector = np.asarray(jax.jacfwd(parts)(array(values[parameter])))
        actual = np.array([complex(*vector[:2]), complex(*vector[2:])])
    np.testing.assert_allclose(actual/reference, expected/reference,
                               rtol=2e-8, atol=2e-9)


@pytest.mark.parametrize("mf_branch", ("inspiral", "intermediate", "ringdown"))
def test_native_complex_frequency_gradient(backend, mf_branch):
    name, carrier, array = backend
    case = CASES[1]
    probe = carrier(*case[:2], chi1=case[2], chi2=case[3])
    f_ref = 1.1*float(probe.f_trans_phase)/float(probe.m_sec)
    state = carrier(*case[:2], chi1=case[2], chi2=case[3], f_ref=f_ref)
    spec = lean_compose(*case, 470.)
    a0, a1 = map(float, spec.amp_joins)
    mf = {"inspiral": .6*a0, "intermediate": (a0+a1)/2,
          "ringdown": 1.2*a1}[mf_branch]
    frequency = mf/float(state.m_sec)
    expected = np.asarray(spec.frequency_derivatives(
        frequency, inclination=.7, tc=.003, phic=.23, f_ref_hz=f_ref))
    reference = np.asarray(spec.evaluate(frequency, inclination=.7, tc=.003,
                                         phic=.23, f_ref_hz=f_ref)[:2])

    def output(f):
        hp, hc = state.eval_waveform(
            f, distance=array(470.), inclination=array(.7),
            t_c=array(.003), phi_c=array(.23))
        return hp[0], hc[0]

    if name == "torch":
        import torch
        f = array([frequency]).detach().clone().requires_grad_(True)
        hp, hc = output(f)
        actual = np.array([
            complex(float(torch.autograd.grad(hp.real, f, retain_graph=True)[0][0]),
                    float(torch.autograd.grad(hp.imag, f, retain_graph=True)[0][0])),
            complex(float(torch.autograd.grad(hc.real, f, retain_graph=True)[0][0]),
                    float(torch.autograd.grad(hc.imag, f)[0][0])),
        ])
    else:
        import jax
        import jax.numpy as jnp
        def parts(f):
            hp, hc = output(jnp.asarray([f]))
            return jnp.stack([hp.real, hp.imag, hc.real, hc.imag])
        vector = np.asarray(jax.jacfwd(parts)(array(frequency)))
        actual = np.array([complex(*vector[:2]), complex(*vector[2:])])
    np.testing.assert_allclose(actual/reference, expected/reference,
                               rtol=2e-7, atol=2e-7)


def test_component_evidence_and_links(symbolic_reference):
    _, ref = symbolic_reference
    assert set(ref.COMPONENT_IDS.values()) == set(ref.COMPONENT_SOURCES)
    assert ref.COMPONENT_VERSIONS[:4] == (
        ref.amp.SPEC_VERSION, ref.middle.SPEC_VERSION,
        ref.inspiral.SPEC_VERSION, ref.phase.SPEC_VERSION)
    assert ref.MASS_SCALING_COMPONENT_VERSIONS == (ref.SPEC_VERSION,)
    assert "1" in ref.SOURCES["pratten2020v1"]
    doc = (Path(__file__).resolve().parents[1] / "docs" / "math"
           / "imrphenomxas.md").read_text()
    for component in ref.COMPONENT_IDS.values():
        assert component in doc


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("use_reference", (False, True))
def test_total_mass_similarity(backend, case, use_reference):
    """The full carrier obeys Fourier-strain mass homogeneity at fixed q/spins."""
    name, carrier, array = backend
    probe = carrier(*case[:2], chi1=case[2], chi2=case[3])
    m_sec = float(probe.m_sec)
    f_ref = ((float(probe.f_trans_phase) + float(probe.f_join_rd))
             / (2*m_sec)) if use_reference else None
    state = carrier(*case[:2], chi1=case[2], chi2=case[3], f_ref=f_ref)
    spec = lean_compose(*case, 470.)
    factor = 1.3
    scaled = carrier(factor*case[0], factor*case[1],
                     chi1=case[2], chi2=case[3],
                     f_ref=None if f_ref is None else f_ref/factor)
    mf = np.array((.6*min(float(state.f_trans_amp),
                          float(state.f_trans_phase)),
                   .5*(float(state.f_trans_amp)+float(state.f_peak)),
                   1.2*max(float(state.f_peak), float(state.f_join_rd))))
    frequencies = mf/m_sec
    options = dict(distance=array(470.), inclination=array(.7),
                   t_c=array(.003), phi_c=array(.23), return_phase=True)
    original = state.eval_waveform(array(frequencies), **options)
    options["t_c"] = array(factor*.003)
    transformed = scaled.eval_waveform(array(frequencies/factor), **options)
    for i in (0, 1):
        np.testing.assert_allclose(as_numpy(transformed[i], name),
                                   factor**2*as_numpy(original[i], name),
                                   rtol=3e-10, atol=1e-31)
    np.testing.assert_allclose(as_numpy(transformed[2], name),
                               as_numpy(original[2], name),
                               rtol=3e-10, atol=1e-8)
    scaled_spec = spec.scaled_total_mass(factor)
    for f in frequencies:
        h0 = spec.evaluate(f, inclination=.7, tc=.003, phic=.23,
                           f_ref_hz=f_ref)
        h1 = scaled_spec.evaluate(
            f/factor, inclination=.7, tc=factor*.003, phic=.23,
            f_ref_hz=None if f_ref is None else f_ref/factor)
        np.testing.assert_allclose(h1[:2], factor**2*np.array(h0[:2]),
                                   rtol=3e-10, atol=1e-31)
        np.testing.assert_allclose(h1[2], h0[2], rtol=3e-10, atol=1e-8)


@pytest.mark.parametrize("reference_region", (None, "inspiral", "intermediate", "ringdown"))
@pytest.mark.parametrize("frequency_region", ("inspiral", "intermediate", "ringdown"))
def test_native_log_total_mass_gradient(backend, reference_region,
                                        frequency_region):
    """Differentiate through all native fit/collocation construction at fixed Hz."""
    name, carrier, array = backend
    case = CASES[1]
    probe = carrier(*case[:2], chi1=case[2], chi2=case[3])
    m_sec = float(probe.m_sec)
    p0, p1 = float(probe.f_trans_phase), float(probe.f_join_rd)
    a0, a1 = float(probe.f_trans_amp), float(probe.f_peak)
    f_ref = {None: None, "inspiral": .6*p0/m_sec,
             "intermediate": .5*(p0+p1)/m_sec,
             "ringdown": 1.1*p1/m_sec}[reference_region]
    mf = {"inspiral": .6*min(a0, p0),
          "intermediate": .5*(a0+a1),
          "ringdown": 1.2*max(a1, p1)}[frequency_region]
    f = mf/m_sec
    spec = lean_compose(*case, 470.)
    expected = spec.log_total_mass_derivatives(
        f, inclination=.7, tc=.003, phic=.23, f_ref_hz=f_ref)
    expected_h = np.asarray(expected[:2])
    expected_phase = expected[2]
    base_h = np.array(spec.evaluate(f, inclination=.7, tc=.003,
                                    phic=.23, f_ref_hz=f_ref)[:2])

    def outputs(scale):
        state = carrier(scale*case[0], scale*case[1], chi1=case[2],
                        chi2=case[3], f_ref=f_ref)
        hp, hc, psi = state.eval_waveform(
            array([f]), distance=array(470.), inclination=array(.7),
            t_c=array(.003), phi_c=array(.23), return_phase=True)
        return hp[0], hc[0], psi[0]

    if name == "torch":
        import torch
        scale = array(1.).detach().clone().requires_grad_(True)
        hp, hc, psi = outputs(scale)
        values = (hp.real, hp.imag, hc.real, hc.imag, psi)
        gradient = np.array([
            float(torch.autograd.grad(value, scale,
                                      retain_graph=i < 4)[0])
            for i, value in enumerate(values)])
    else:
        import jax
        import jax.numpy as jnp
        def real_outputs(scale):
            hp, hc, psi = outputs(scale)
            return jnp.stack((hp.real, hp.imag, hc.real, hc.imag, psi))
        gradient = np.asarray(jax.jacfwd(real_outputs)(array(1.)))
    actual_h = np.array([complex(*gradient[:2]), complex(*gradient[2:4])])
    np.testing.assert_allclose(actual_h/base_h, expected_h/base_h,
                               rtol=2e-7, atol=2e-7)
    np.testing.assert_allclose(gradient[4], expected_phase,
                               rtol=2e-7, atol=2e-6)


@pytest.mark.parametrize("parameter", ("q", "chi1", "chi2"))
@pytest.mark.parametrize("frequency_region", ("inspiral", "intermediate", "ringdown"))
def test_intrinsic_composition_derivatives(backend, parameter, frequency_region):
    """Check native intrinsic AD against the Lean tangent at shifted fit inputs.

    Shifted fit inputs come from the SHA-pinned author deposit. Lean branch
    equations transport them through the calibrated physical waveform.
    """
    name, carrier, array = backend
    q0, chi10, chi20 = 5., .5, -.3
    total_mass = 60.

    values = {"q": q0, "chi1": chi10, "chi2": chi20}
    step = 2e-5
    models = []
    for sign in (-1, 0, 1):
        point = dict(values)
        point[parameter] += sign*step
        q = point["q"]
        models.append(lean_compose(total_mass*q/(1+q), total_mass/(1+q),
                                   point["chi1"], point["chi2"], 470.))
    middle = models[1]
    a0, a1 = middle.amp_joins
    p0, p1 = middle.phase_joins
    f_ref = .5*(p0+p1)/middle.m_sec
    mf = {"inspiral": .7*min(a0, p0),
          "intermediate": .5*(a0+a1),
          "ringdown": 1.2*max(a1, p1)}[frequency_region]
    frequency = mf/middle.m_sec
    expected_hp, expected_hc, expected_phase = sampled_intrinsic(
        models, step, frequency, f_ref, .7, .003, .23)

    def native_outputs(variable):
        point = dict(values)
        point[parameter] = variable
        q = point["q"]
        state = carrier(total_mass*q/(1+q), total_mass/(1+q),
                        chi1=point["chi1"], chi2=point["chi2"], f_ref=f_ref)
        hp, hc, phase = state.eval_waveform(
            array([frequency]), distance=array(470.),
            inclination=array(.7), t_c=array(.003), phi_c=array(.23),
            return_phase=True)
        return hp[0], hc[0], phase[0]

    if name == "torch":
        import torch
        variable = array(values[parameter]).detach().clone().requires_grad_(True)
        hp, hc, phase = native_outputs(variable)
        components = (hp.real, hp.imag, hc.real, hc.imag, phase)
        derivative = np.array([
            float(torch.autograd.grad(x, variable, retain_graph=i<4)[0])
            for i, x in enumerate(components)])
    else:
        import jax
        import jax.numpy as jnp
        def real_outputs(variable):
            hp, hc, phase = native_outputs(variable)
            return jnp.stack((hp.real, hp.imag, hc.real, hc.imag, phase))
        derivative = np.asarray(jax.jacfwd(real_outputs)(array(values[parameter])))

    baseline = middle.evaluate(frequency, inclination=.7, tc=.003, phic=.23, f_ref_hz=f_ref)
    amplitude = abs(baseline[0])
    actual_hp = complex(*derivative[:2])
    actual_hc = complex(*derivative[2:4])
    np.testing.assert_allclose(actual_hp/amplitude, expected_hp/amplitude,
                               rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(actual_hc/amplitude, expected_hc/amplitude,
                               rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(derivative[4], expected_phase,
                               rtol=3e-5, atol=3e-5)


def test_mass_phase_tangent_cancels_at_reference(symbolic_reference):
    """At f=f_ref the intrinsic/reference and time-shift tangents cancel."""
    sp, ref = symbolic_reference
    branch = {name: ref.U**2 + ref.U for name in
              ("inspiral", "intermediate", "merger_ringdown")}
    spec = ref.WaveformSpec(sp.Rational(1, 100), sp.Rational(1, 4),
                            sp.Integer(500), branch,
                            (sp.Rational(1, 50), sp.Rational(1, 20)),
                            branch, (sp.Rational(1, 50), sp.Rational(1, 20)),
                            sp.Rational(1, 1000))
    _, _, tangent = spec.log_total_mass_derivatives(3, f_ref_hz=3)
    assert tangent == 0
    assert spec.scaled_total_mass(2).m_sec == 2*spec.m_sec
    with pytest.raises(ValueError, match="positive"):
        spec.scaled_total_mass(0)


def test_native_mass_phase_tangent_cancels_at_reference(backend):
    name, carrier, array = backend
    case = CASES[1]
    probe = carrier(*case[:2], chi1=case[2], chi2=case[3])
    f = .5*(float(probe.f_trans_phase)+float(probe.f_join_rd))/float(probe.m_sec)
    spec = lean_compose(*case, 470.)
    assert spec.log_total_mass_derivatives(f, f_ref_hz=f)[2] == 0

    def phase(scale):
        state = carrier(scale*case[0], scale*case[1], chi1=case[2],
                        chi2=case[3], f_ref=f)
        return state.eval_waveform(array([f]), distance=array(470.),
                                   return_phase=True)[2][0]

    if name == "torch":
        import torch
        scale = array(1.).detach().clone().requires_grad_(True)
        actual = float(torch.autograd.grad(phase(scale), scale)[0])
    else:
        import jax
        actual = float(jax.grad(phase)(array(1.)))
    np.testing.assert_allclose(actual, 0., atol=2e-8)
