"""Paper-literal JKS limits against the two native CW carriers."""

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import torch

from diffgw_reference import continuous_wave_phase_response as ref
from diffgw_reference.continuous_wave_direct_class import SURVEY_H1_SITE, YEAR_DAYS
from tests import lean_cw
from jaxwave.approximants import continuous_wave as j_cw
from torchwave.approximants import continuous_wave as t_cw

jax.config.update("jax_enable_x64", True)


def test_jks_ideal_beam_and_2f_projection():
    """An analytic equatorial detector checks signs and polarization rotation."""
    with mp.workdps(60):
        for psi, fp_expected, fx_expected in ((0, 1, 0), (mp.pi / 4, 0, -1)):
            fp, fx = ref.jks_beam_patterns(0, 0, psi, 0, mp.pi / 4, mp.pi / 2, 0)
            assert mp.almosteq(fp, fp_expected, abs_eps=mp.mpf("1e-58"))
            assert mp.almosteq(fx, fx_expected, abs_eps=mp.mpf("1e-58"))
        # At theta=pi/2, the paper's f branch vanishes and the 2f term remains.
        assert mp.almosteq(ref.jks_2f_strain(2, 0, 0, 1, 0), 1)
        assert mp.almosteq(ref.jks_2f_strain(2, 1, mp.pi / 2, 0, -1), -2)


def _allen_hanford_arms():
    """Historical horizontal arms from Allen gr-qc/9607075 Table I, JKS ref. [25]."""
    lat = mp.radians(mp.mpf("46.45"))
    lon = mp.radians(mp.mpf("-119.41"))
    north = (-mp.sin(lat) * mp.cos(lon), -mp.sin(lat) * mp.sin(lon), mp.cos(lat))
    east = (-mp.sin(lon), mp.cos(lon), mp.mpf("0"))

    def arm(degrees):
        # Allen measures counter-clockwise from north, towards west.
        angle = mp.radians(mp.mpf(degrees))
        return tuple(mp.cos(angle) * n - mp.sin(angle) * e for n, e in zip(north, east))

    return arm("36.8"), arm("126.8")


def _jks_hanford_beam(ra, dec, psi, gmst):
    """JKS Table 1 uses west longitude and a bisector counter-clockwise from east."""
    lat = mp.radians(mp.mpf("46.45"))
    lst = mp.mpf(str(gmst)) - mp.radians(mp.mpf("119.41"))
    gamma = mp.radians(mp.mpf("171.8"))
    return ref.jks_beam_patterns(ra, dec, psi, lat, gamma, mp.pi / 2, lst)


@pytest.mark.parametrize("ra,dec,psi,gmst", [
    (0.0, 0.0, 0.0, 0.0),
    (1.1, -0.3, 0.27, 2.4565038851564722),
    (2.7, 0.6, -0.4, 4.2),
])
def test_jks_arm_tensor_reproduces_closed_beam_formula(ra, dec, psi, gmst):
    """PDF Eqs. (1)-(6) and (10)-(13) agree under Table 1 bisector angles."""
    with mp.workdps(60):
        from_arms = ref.jks_arm_tensor_beam_patterns(ra, dec, psi, gmst, *_allen_hanford_arms())
        closed = _jks_hanford_beam(ra, dec, psi, gmst)
        for actual, expected in zip(from_arms, closed):
            assert mp.almosteq(actual, expected, abs_eps=mp.mpf("1e-57"))


_BACKENDS = [
    (t_cw, lambda t: torch.tensor(t, dtype=torch.float64)),
    (j_cw, lambda t: jnp.asarray(t, dtype=jnp.float64)),
]


@pytest.mark.parametrize("module,tensor", _BACKENDS)
@pytest.mark.parametrize("dt,ra,detector,phi0", [
    (43200.0, 1.1, None, 0.0),
    (0.0, 1.1, "H1", 0.13),
    (-3600.0, 2.8, "H1", -0.7),
])
def test_spindown_residual_is_known_powers_of_roemer_delay(module, tensor, dt, ra, detector, phi0):
    """Check JKS Eq. (14) directly and the exact cubic remainder separately."""
    t0, dec = 1126259462.0, -0.3
    f0, f1, f2 = 30.0, 2e-10, -1e-15
    samples = tensor([t0 + dt])
    with mp.workdps(60):
        site = {}
        if detector is not None:
            # Convert the supplied ECEF vertex and clock to the angles in Eq. (18).
            x, y, z = map(float, module.Detector(detector).vertex)
            gmst = float(module.greenwich_mean_sidereal_time(samples)[0])
            site = dict(
                local_sidereal=gmst + mp.atan2(y, x),
                latitude=mp.atan2(z, mp.hypot(x, y)),
                earth_radius_m=mp.sqrt(x * x + y * y + z * z),
            )
        tau = ref.jks_circular_roemer_delay(
            ra, dec, orbit_phase=2 * mp.pi * dt / (mp.mpf(YEAR_DAYS) * 86400), **site,
        )
        paper = ref.jks_2f_phase(dt, tau, f0, f1, f2, phi0)
        residual = 2 * mp.pi * (f1 * tau**2 / 2 + f2 * dt * tau**2 / 2 + f2 * tau**3 / 6)
        expected_carrier = float(paper + residual)
        assert abs(float(residual)) > 1e-5
    delay = module.detector_roemer_delay(samples, ra, dec, detector=detector, t_epoch=t0)
    np.testing.assert_allclose(delay.item(), float(tau), rtol=0, atol=2e-13)
    params = dict(ra=ra, dec=dec, f0=f0, f1=f1, f2=f2, phi0=phi0, t0=t0, detector=detector)
    default = module.continuous_wave_phase(samples, **params).item()
    barycentric = module.continuous_wave_phase(samples, **params, phase_model="barycentric").item()
    jks = module.continuous_wave_phase(samples, **params, phase_model="jks").item()
    assert default == barycentric
    np.testing.assert_allclose(jks, float(paper), rtol=0, atol=2e-9)
    np.testing.assert_allclose(barycentric, expected_carrier, rtol=0, atol=2e-9)
    np.testing.assert_allclose(barycentric - jks, float(residual), rtol=0, atol=2e-9)


def test_spindown_integer_gps_times_preserve_seconds():
    t0 = 1126259462.0
    times = torch.tensor([int(t0), int(t0) + 43200], dtype=torch.int64)
    sky = dict(ra=1.1, dec=-0.3, detector="H1")
    torch.testing.assert_close(
        t_cw.detector_roemer_delay(times, **sky, t_epoch=t0),
        t_cw.detector_roemer_delay(times.double(), **sky, t_epoch=t0),
        rtol=0, atol=0,
    )
    for model in ("barycentric", "jks"):
        params = dict(**sky, f0=30, f1=2e-10, f2=-1e-15, t0=t0, phase_model=model)
        torch.testing.assert_close(
            t_cw.continuous_wave_phase(times, **params),
            t_cw.continuous_wave_phase(times.double(), **params),
            rtol=0, atol=0,
        )


@pytest.mark.parametrize("module,tensor", _BACKENDS)
def test_spindown_rejects_unknown_phase_model(module, tensor):
    with pytest.raises(ValueError, match="phase_model"):
        module.continuous_wave_phase(tensor([0.0]), 1.1, -0.3, 30, phase_model="unknown")


@pytest.mark.parametrize("module,tensor", _BACKENDS)
@pytest.mark.parametrize("spin", [
    {},
    dict(f1=2e-10, f2=-1e-15, phase_model="barycentric"),
    dict(f1=2e-10, f2=-1e-15, phase_model="jks"),
])
def test_2f_projection_conditional_on_native_detector_pattern(module, tensor, spin):
    """The class, strain and basis must pass the same model to the phase."""
    t0, t = 1126259462.0, [1126259462.0, 1126259462.125]
    ra, dec, f0, h0, ci, psi, phi0 = 1.1, -0.3, 30.0, 2e-25, 0.4, 0.27, 0.13
    samples = tensor(t)
    det = module.Detector("H1")
    fp, fx = det.antenna_patterns(ra, dec, psi, t_gps=samples)
    source = dict(ra=ra, dec=dec, f0=f0, phi0=phi0, t0=t0, **spin)
    phase = module.continuous_wave_phase(samples, detector=det, **source)
    expected = np.array([
        float(lean_cw.strain(h0, ci, ph, plus, cross))
        for ph, plus, cross in zip(np.asarray(phase), np.asarray(fp), np.asarray(fx))
    ])
    strain_args = dict(h0=h0, cos_iota=ci, psi=psi, **source)
    direct = module.continuous_wave_strain(samples, detector="H1", **strain_args)
    wrapped = module.ContinuousWave(detector=det)(samples, **strain_args)
    # The native basis evaluates the large phase before inserting phi0; a
    # few ulps of phase rounding correspond to ~1e-37 strain here.
    for actual in (direct, wrapped):
        np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-12, atol=5e-37)


_H1_CASES = (
    (1126259462.0, 1.1, -0.3, 0.27),
    (1126302662.0, 2.7, 0.6, -0.4),
    (1126345862.0, 0.2, -0.8, 1.2),
)


@pytest.mark.parametrize("module,tensor", _BACKENDS)
def test_h1_arms_and_tensor_response_against_published_geometry(module, tensor):
    """Anderson Appendix B Table I arms; JKS Eqs. (1)-(6) response algebra."""
    det = module.Detector("H1")
    # Anderson et al. gr-qc/0008066v1, Appendix B Table I prints four decimals.
    published_x = np.array([-0.2239, 0.7998, 0.5569])
    published_y = np.array([-0.9140, 0.0261, -0.4049])
    np.testing.assert_allclose(np.asarray(det.x_arm), published_x, rtol=0, atol=5e-5)
    np.testing.assert_allclose(np.asarray(det.y_arm), published_y, rtol=0, atol=5e-5)

    for t, ra, dec, psi in _H1_CASES:
        gmst = float(module.greenwich_mean_sidereal_time(tensor(t)))
        with mp.workdps(60):
            expected = ref.jks_arm_tensor_beam_patterns(
                ra, dec, psi, gmst, np.asarray(det.x_arm), np.asarray(det.y_arm)
            )
        actual = det.antenna_patterns(ra, dec, psi, t_gps=tensor(t))
        np.testing.assert_allclose(
            np.asarray([float(x) for x in actual]),
            np.asarray([float(x) for x in expected]), rtol=0, atol=2e-15,
        )


@pytest.mark.parametrize("module,tensor", _BACKENDS)
def test_h1_beams_for_historical_and_surveyed_arms(module, tensor):
    """Compare each response with its own geometry at the same sidereal angle."""
    h1 = module.Detector("H1")
    historical = module.Detector("H1")
    # Install Allen's ideal arms on a separate instance. The detector caches
    # its response at construction, so supply the matching JKS Eq. (1) tensor.
    with mp.workdps(60):
        x, y = tensor(np.asarray(_allen_hanford_arms(), dtype=float))
    historical.x_arm, historical.y_arm = x, y
    historical.response = (x[:, None] * x - y[:, None] * y) / 2

    # Anderson Appendix B Table I corrects the LIGO orientations. T980044-10
    # Table 4, footnote a, explains the ~0.8° grid/geodetic north difference.
    survey = np.array([SURVEY_H1_SITE[k] for k in ("x_arm_ecef", "y_arm_ecef")], dtype=float)
    survey /= np.linalg.norm(survey, axis=1, keepdims=True)
    for t, ra, dec, psi in _H1_CASES:
        gps = tensor(t)
        gmst = float(module.greenwich_mean_sidereal_time(gps))
        with mp.workdps(60):
            closed = _jks_hanford_beam(ra, dec, psi, gmst)
            surveyed = ref.jks_arm_tensor_beam_patterns(ra, dec, psi, gmst, *survey)
        legacy = np.asarray(historical.antenna_patterns(ra, dec, psi, t_gps=gps))
        current = np.asarray(h1.antenna_patterns(ra, dec, psi, t_gps=gps))
        np.testing.assert_allclose(legacy, np.asarray(closed, dtype=float), rtol=0, atol=2e-15)
        # Each unit-arm term uᵀ e u / 2 changes by at most the arm's chord
        # error since each polarization tensor e has operator norm one.
        np.testing.assert_allclose(current, np.asarray(surveyed, dtype=float),
                                   rtol=0, atol=2 * 1.93e-6)
        assert np.max(np.abs(legacy - current)) > 5e-4
