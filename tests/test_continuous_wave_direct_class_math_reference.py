"""CW phases, H1 strain and source derivatives against the Lean specification."""

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import torch

from diffgw_reference import continuous_wave_direct_class as ref
from tests import lean_cw
from tests.lean_values import value
from jaxwave.approximants.continuous_wave import ContinuousWave as JaxCW
from jaxwave.approximants.continuous_wave import continuous_wave_phase as jax_phase
from jaxwave.detectors.network import Detector as JaxDetector
from torchwave.approximants.continuous_wave import ContinuousWave as TorchCW
from torchwave.approximants.continuous_wave import continuous_wave_phase as torch_phase
from torchwave.detectors.network import Detector as TorchDetector
from torchwave.detectors.network import greenwich_mean_sidereal_time as torch_gmst
from jaxwave.detectors.network import greenwich_mean_sidereal_time as jax_gmst

jax.config.update("jax_enable_x64", True)
T0 = 1126259462.0
CASES = (
    # Separated sky positions, frequency, inclination, polarization, and sidereal times.
    (1.1, -0.3, 30.0, 0.4, 0.27, 0.13, (0.0, 0.125, 1234.0)),
    (2.7, 0.6, 71.0, -0.6, -0.4, 1.2, (43200.0, 86400.0)),
)


def _h1_site():
    det = TorchDetector("H1")
    # The survey digits are conditioning inputs, not claimed paper-verified data.
    return dict(vertex_ecef=det.vertex.tolist(), x_arm_ecef=det.x_arm.tolist(),
                y_arm_ecef=det.y_arm.tolist())


def _scalar(t, ra, dec, f0, ci, psi, phi0, *, ellipticity=None):
    kw = _h1_site()
    if ellipticity is None:
        kw["h0"] = 2e-25
    else:
        kw.update(ellipticity=ellipticity, distance=1e20, i_zz=1.2e38)
    with mp.workdps(70):
        return float(lean_cw.h1_sample(
            t, t0=T0, ra=ra, dec=dec, f0=f0, cos_iota=ci,
            psi=psi, phi0=phi0, **kw))


@pytest.mark.parametrize("dt", [0.0, 1234.0, 86400.0])
def test_monochromatic_orbit_phase_matches_paper_given_zero_orbit_phase_epoch(dt):
    """The carrier's declared circular orbit has a paper-literal f1=f2=0 limit."""
    t0, ra, dec, f0, phi0 = T0, 1.1, -0.3, 30.0, 0.37
    with mp.workdps(60):
        expected = float(lean_cw.phase(t0 + dt, t0, ra, dec, f0, phi0))
    tt = torch.tensor([t0 + dt], dtype=torch.float64)
    jt = jnp.asarray([t0 + dt], dtype=jnp.float64)
    actual_t = torch_phase(tt, ra, dec, f0, phi0=phi0, t0=t0)
    actual_j = jax_phase(jt, ra, dec, f0, phi0=phi0, t0=t0)
    assert torch.equal(actual_t, torch_phase(tt, ra, dec, f0, phi0=phi0, t0=t0, phase_model="jks"))
    assert jnp.array_equal(actual_j, jax_phase(jt, ra, dec, f0, phi0=phi0, t0=t0, phase_model="jks"))
    np.testing.assert_allclose([actual_t.item(), float(actual_j[0])], expected, rtol=0, atol=2e-9)


def test_monochromatic_frequency_gradient_against_paper_scalar():
    """Eq. (14) gives d phase / d GW frequency = 2 pi (dt + tau)."""
    t0, dt, ra, dec, f0 = T0, 1234.0, 1.1, -0.3, 30.0
    with mp.workdps(60):
        expected = float(lean_cw.phase(t0 + dt, t0, ra, dec, f0, 0, wrt="frequency"))
    ft = torch.tensor(f0, dtype=torch.float64, requires_grad=True)
    tv = torch_phase(torch.tensor(t0 + dt, dtype=torch.float64), ra, dec, ft, t0=t0)
    tg = torch.autograd.grad(tv, ft)[0]
    jg = jax.grad(lambda frequency: jax_phase(
        jnp.asarray(t0 + dt), ra, dec, frequency, t0=t0))(jnp.asarray(f0))
    np.testing.assert_allclose([tg.item(), float(jg)], expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize("phase_model", ["barycentric", "jks"])
@pytest.mark.parametrize("dt", [0.0, 1234.5, -3600.0])
def test_spindown_phase_and_partials_against_lean(phase_model, dt):
    """At the epoch only the first-order model has zero f1 and f2 partials."""
    gps, ra, dec, origin = T0 + dt, 1.1, -0.3, 0.37
    spin = (30.0, -2e-10, 1e-15)
    with mp.workdps(60):
        expected, *derivatives = [
            float(lean_cw.spin_phase(gps, T0, ra, dec, *spin, origin, phase_model=phase_model, wrt=axis))
            for axis in (None, "frequency", "f1", "f2")
        ]
    params = dict(phi0=origin, t0=T0, phase_model=phase_model)
    freq = torch.tensor(spin, dtype=torch.float64, requires_grad=True)
    phase = torch_phase(torch.tensor(gps, dtype=torch.float64), ra, dec, *freq, **params)
    (torch_grad,) = torch.autograd.grad(phase, freq)

    def traced(frequencies):
        return jax_phase(jnp.asarray(gps), ra, dec, *frequencies, **params)

    jphase, jgrad = jax.jit(jax.value_and_grad(traced))(jnp.asarray(spin))
    np.testing.assert_allclose([phase.item(), float(jphase)], expected, rtol=0, atol=2e-9)
    for actual in (torch_grad, jgrad):
        np.testing.assert_allclose(np.asarray(actual), derivatives, rtol=1e-14, atol=0)


@pytest.mark.parametrize("backend", ("torch", "jax"))
@pytest.mark.parametrize("ra,dec,f0,ci,psi,phi0,offsets", CASES)
@pytest.mark.parametrize("amplitude", ("h0", "ellipticity"))
def test_direct_class_whole_strain(backend, ra, dec, f0, ci, psi, phi0, offsets, amplitude):
    times = [T0 + x for x in offsets]
    kw = dict(cos_iota=ci, psi=psi, phi0=phi0, t0=T0, f1=0.0, f2=0.0)
    if amplitude == "h0":
        kw["h0"] = 2e-25
        inertia = 1e38
        ellipticity = None
    else:
        kw.update(ellipticity=1e-5, distance=1e20)
        inertia = 1.2e38
        ellipticity = 1e-5
    if backend == "torch":
        actual = TorchCW(detector="H1", i_zz=inertia)(
            torch.tensor(times, dtype=torch.float64), ra, dec, f0, **kw)
    else:
        actual = JaxCW(detector="H1", i_zz=inertia)(
            jnp.asarray(times, dtype=jnp.float64), ra, dec, f0, **kw)
    expected = np.array([_scalar(t, ra, dec, f0, ci, psi, phi0,
                                 ellipticity=ellipticity) for t in times])
    scale = max(np.max(np.abs(expected)), 1e-30)
    np.testing.assert_allclose(np.asarray(actual) / scale, expected / scale,
                               rtol=0, atol=2e-8)


def _spindown_strain_and_jacobian(model, times, source, phase_model):
    """Differentiate the class call, including the constructor's moment of inertia."""
    if model is TorchCW:
        samples = torch.tensor(times, dtype=torch.float64)
        point = torch.tensor(list(source.values()), dtype=torch.float64)
    else:
        samples = jnp.asarray(times, dtype=jnp.float64)
        point = jnp.asarray(list(source.values()), dtype=jnp.float64)

    def strain(parameters):
        args = dict(zip(source, parameters, strict=True))
        waveform = model(detector="H1", i_zz=args.pop("i_zz", 1e38))
        return waveform(samples, t0=T0, phase_model=phase_model, **args)

    if model is TorchCW:
        jacobian = torch.autograd.functional.jacobian(strain, point)
    else:
        jacobian = jax.jacrev(strain)(point)
    return np.column_stack((np.asarray(strain(point)), np.asarray(jacobian)))


@pytest.mark.parametrize("ra,dec,f0,ci,psi,phi0,offsets", CASES)
@pytest.mark.parametrize("amplitude", ["h0", "ellipticity"])
@pytest.mark.parametrize("phase_model", ["barycentric", "jks"])
def test_spindown_h1_strain_and_source_jacobian(ra, dec, f0, ci, psi, phi0, offsets, amplitude, phase_model):
    """Fix the GPS samples, frequency epoch and site while varying all source inputs."""
    times = [T0 + dt for dt in sorted({-3600.0, 0.0, *offsets, 86400.0})]
    source = dict(ra=ra, dec=dec, f0=f0, f1=-2e-10, f2=1e-15, cos_iota=ci, psi=psi, phi0=phi0)
    if amplitude == "h0":
        source["h0"] = 2e-25
    else:
        source.update(ellipticity=1e-5, distance=1e20, i_zz=1.2e38)
    site = _h1_site()
    columns = (None, *source)
    with mp.workdps(70):
        expected = np.asarray([
            [float(ref.spindown_h1_sample(t, t0=T0, phase_model=phase_model, wrt=name, **site, **source))
             for name in columns]
            for t in times
        ])

    epoch = times.index(T0)
    spin_columns = [columns.index("f1"), columns.index("f2")]
    # A day at 71 Hz accumulates ~4e7 radians. Phase rounding can dominate
    # near a cancellation, especially in d(strain)/d(psi). Apply the existing
    # 2e-8 strain gate to each column's own peak, even for d(strain)/d(i_zz)
    # of order 1e-66. Also cap every entry's relative error with no floor.
    scales = np.max(np.abs(expected), axis=0)
    assert np.all(scales > 0)
    np.testing.assert_array_equal(expected[epoch, spin_columns] == 0, phase_model == "jks")
    for model in (TorchCW, JaxCW):
        actual = _spindown_strain_and_jacobian(model, times, source, phase_model)
        message = f"{model.__module__} columns {('strain', *source)}"
        np.testing.assert_allclose(actual / scales, expected / scales, rtol=0, atol=2e-8, err_msg=message)
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=0, err_msg=message)
        np.testing.assert_array_equal(actual[epoch, spin_columns] == 0, phase_model == "jks")


@pytest.mark.parametrize("phase_model", ["barycentric", "jks"])
def test_spindown_reduces_to_monochromatic_h1_at_zero_frequency_derivatives(phase_model):
    with mp.workdps(60):
        params = dict(t0=T0, ra=1.1, dec=-.3, f0=30, cos_iota=.4, psi=.27, phi0=.13,
                      **ref.SURVEY_H1_SITE)
        for amplitude in (dict(h0=2e-25), dict(ellipticity=1e-5, distance=1e20, i_zz=1.2e38)):
            expected = ref.monochromatic_h1_sample(T0 + 1234, **params, **amplitude)
            actual = ref.spindown_h1_sample(T0 + 1234, f1=0, f2=0, phase_model=phase_model,
                                            **params, **amplitude)
            assert mp.almosteq(actual, expected, rel_eps=mp.mpf("1e-48"), abs_eps=0)


def test_scalar_clock_is_bounded_to_fixed_leap_epoch():
    for outside in (1119744016.0, 1167264018.0):
        with pytest.raises(ValueError, match="fixed 17-second"):
            ref.gmst_utc_2015(outside)


@pytest.mark.parametrize("backend", ("torch", "jax"))
def test_h1_site_against_ligo_survey_precision(backend):
    """LIGO T980044-10 Table 4 supports printed position and angular error."""
    det = TorchDetector("H1") if backend == "torch" else JaxDetector("H1")
    survey = ref.SURVEY_H1_SITE
    vertex = np.asarray(det.vertex)
    published_vertex = np.asarray(survey["vertex_ecef"], dtype=float)
    # Table 4 prints ECEF vertex coordinates to 0.1 m, not cm/mm precision.
    np.testing.assert_array_less(np.abs(vertex - published_vertex), 0.05)
    with mp.workdps(70):
        geodetic_vertex = np.asarray([float(x) for x in ref.survey_h1_ecef_from_geodetic()])
    # A second transcription of the published latitude/longitude/height plus
    # Section 2.1 WGS-84 constants reproduces the native digits numerically.
    # The source's rounded geodetic angles still limit physical precision.
    assert np.max(np.abs(vertex - geodetic_vertex)) < 1e-3
    for key, native in (("x_arm_ecef", det.x_arm), ("y_arm_ecef", det.y_arm)):
        published = np.asarray(survey[key], dtype=float)
        published /= np.linalg.norm(published)
        # Table 4 quotes 1.93e-6 rad estimated orientation error; its
        # truncated component digits are not an exact equality oracle.
        angular_chord = np.linalg.norm(np.asarray(native) - published)
        assert angular_chord < 1.93e-6


@pytest.mark.parametrize("backend", ("torch", "jax"))
def test_source_site_whole_strain_error_budget(backend):
    """Keep the exact-site gate; separately bound survey-precision inputs."""
    ra, dec, f0, ci, psi, phi0 = 1.1, -0.3, 71.0, 0.4, 0.27, 0.13
    times = [T0, T0 + 1234.0, T0 + 86400.0]
    h0 = 2e-25
    with mp.workdps(70):
        expected = np.asarray([float(lean_cw.h1_sample(
            t, t0=T0, ra=ra, dec=dec, f0=f0, h0=h0,
            cos_iota=ci, psi=psi, phi0=phi0, **ref.SURVEY_H1_SITE)) for t in times])
    kw = dict(h0=h0, cos_iota=ci, psi=psi, phi0=phi0, t0=T0)
    if backend == "torch":
        actual = TorchCW(detector="H1")(
            torch.tensor(times, dtype=torch.float64), ra, dec, f0, **kw)
    else:
        actual = JaxCW(detector="H1")(
            jnp.asarray(times, dtype=jnp.float64), ra, dec, f0, **kw)
    # The 5e-6 h0 gate allows for two quoted 1.93 µrad estimated arm errors,
    # printed-vector truncation, and <0.05 m per-coordinate vertex rounding.
    assert np.max(np.abs(np.asarray(actual) - expected)) / h0 < 5e-6


@pytest.mark.parametrize("backend", ("torch", "jax"))
def test_utc_clock_convention_and_measured_ut1_gap(backend):
    """IERS C49 + C04 MJD 57279 distinguish the project clock from UT1."""
    gps_midnight = 1126224017.0  # 2015-09-14 00:00:00 UTC, GPS-UTC = 17 s
    with mp.workdps(70):
        utc = float(value("sidereal_clock", gps=gps_midnight))
        ut1 = float(ref.gmst_ut1_epoch_diagnostic())
    gmst = torch_gmst if backend == "torch" else jax_gmst
    native = float(gmst(gps_midnight))
    assert abs(native - utc) < 2e-12
    # C04's +0.2553711 s UT1-UTC is a resolved, nonzero native clock bias.
    assert 1.86e-5 < ut1 - native < 1.87e-5


@pytest.mark.parametrize("backend", ("torch", "jax"))
@pytest.mark.parametrize("parameter", ("f0", "phi0"))
def test_direct_class_selected_gradients(backend, parameter):
    t, ra, dec, ci, psi = T0 + 1234.0, 1.1, -0.3, 0.4, 0.27
    f0, phi0, h0 = 30.0, 0.13, 2e-25
    site = _h1_site()
    with mp.workdps(70):
        axis = {"f0": "frequency", "phi0": "origin"}[parameter]
        expected = float(lean_cw.h1_sample(t, t0=T0, ra=ra, dec=dec, f0=f0, h0=h0,
                                            cos_iota=ci, psi=psi, phi0=phi0, wrt=axis, **site))
    if backend == "torch":
        x = torch.tensor(f0 if parameter == "f0" else phi0,
                         dtype=torch.float64, requires_grad=True)
        model = TorchCW(detector="H1")
        y = model(torch.tensor([t], dtype=torch.float64), ra, dec,
                  x if parameter == "f0" else f0, h0=h0, cos_iota=ci,
                  psi=psi, phi0=x if parameter == "phi0" else phi0, t0=T0)[0]
        actual = torch.autograd.grad(y, x)[0].item()
    else:
        model = JaxCW(detector="H1")
        def native(x):
            return model(jnp.asarray([t]), ra, dec,
                         x if parameter == "f0" else f0, h0=h0,
                         cos_iota=ci, psi=psi,
                         phi0=x if parameter == "phi0" else phi0, t0=T0)[0]
        actual = float(jax.grad(native)(jnp.asarray(f0 if parameter == "f0" else phi0)))
    assert abs(actual - expected) <= 2e-8 * max(abs(expected), h0)


def test_direct_class_definition_binding_is_scoped():
    from diffgw.waveforms import get_waveform

    definition = get_waveform("ContinuousWaveH1Direct")
    assert TorchCW.definition_id == JaxCW.definition_id == definition.id
    assert definition.claims[0].options == (
        ("call_route", "direct_class"), ("detector", "H1"),
        ("spindown", "f1=f2=0"),
    )
    spin_claim = next(claim for claim in definition.claims
                      if ref.COMPONENT_IDS["spindown"] in claim.component_ids)
    assert spin_claim.options == (
        ("call_route", "direct_class"), ("detector", "H1"),
        ("spindown", "nonzero"),
    )
