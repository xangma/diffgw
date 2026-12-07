"""Printed-paper and observed XAS quartic conventions against both frontends."""

import ast
from pathlib import Path

import numpy as np
import pytest

sp = pytest.importorskip("sympy")
mp = pytest.importorskip("mpmath")

from diffgw_reference import imrphenomxas_intermediate as ref
from diffgw_reference import imrphenomxas_fifth_order as fifth
from diffgw_reference.lean_expressions import formula, formula_partial
from scripts.lean_phenomxas_expressions import exact_value
from scripts.phenomxas_waveform_oracle import compose
from tests import lean_xas_collocation as lean

# Magnitudes from the pinned LALSuite 7.21 / LALSimulation 5.3.1 binary via
# SimInspiralChooseFDWaveform(IMRPhenomXAS), default options, CPU FP64:
# 30+30 M_sun, zero spins, 500 Mpc, face-on, f_ref=f_low=20 Hz,
# f_high=512 Hz, df=0.125 Hz.
# These are external outputs, separate from the paper-derived scalar reference.
LAL_XAS_AMPLITUDE_FIXTURE = (
    (812, 8.450867539309586e-24),
    (1426, 5.261142244888078e-24),
    (1760, 4.67947314813724e-24),
)


def _amplitude_jet(name, f, lo, hi, k, coefficients):
    inputs = dict(f=f, lo=lo, hi=hi, k=k, **{f"c{i}": c for i, c in enumerate(coefficients)})
    return formula(name, **inputs), formula_partial(name, "f", **inputs)


@pytest.fixture(params=("torch", "jax"))
def backend(request, reference_device):
    if reference_device == "mps":
        pytest.fail("The quartic reference requires FP64, unavailable on MPS")
    if request.param == "torch":
        torch = pytest.importorskip("torch")
        from torchwave.approximants.imrphenom_xas import solve_intermediate_amplitude_quartic

        if reference_device == "cuda" and not torch.cuda.is_available():
            pytest.fail("Torch CUDA unavailable")
        return "torch", solve_intermediate_amplitude_quartic, lambda x: torch.as_tensor(
            x, dtype=torch.float64, device=reference_device
        )

    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jaxwave.approximants.imrphenom_xas import solve_intermediate_amplitude_quartic

    platform = "gpu" if reference_device == "cuda" else "cpu"
    try:
        device = jax.devices(platform)[0]
    except RuntimeError as exc:
        pytest.fail(f"JAX {platform} unavailable: {exc}")
    return "jax", solve_intermediate_amplitude_quartic, lambda x: jax.device_put(
        jnp.asarray(x, dtype=jnp.float64), device
    )


def test_paper_quartic_and_physical_slope_constraints():
    """Recover a known quartic from physical A and A' at Table-2 nodes."""
    f1, f3, k = sp.Rational(1, 50), sp.Rational(1, 10), sp.Rational(3, 2)
    original = tuple(map(sp.Rational, (1, 2, -1, 3, 2)))
    amplitude, slope = _amplitude_jet("xas_quartic", ref.F, f1, f3, k, original)
    f2 = (f1 + f3) / 2
    fitted = ref.physical_collocation_coefficients(
        f1, f3, amplitude.subs(ref.F, f1), slope.subs(ref.F, f1),
        amplitude.subs(ref.F, f2), amplitude.subs(ref.F, f3),
        slope.subs(ref.F, f3), k,
    )
    assert all(sp.simplify(got - want) == 0 for got, want in zip(fitted, original))
    reconstructed = ref.paper_amplitude(f1=f1, f3=f3, k=k, coefficients=fitted)
    assert sp.simplify(reconstructed - amplitude) == 0
    assert sp.degree(ref.inverse_polynomial(f1=f1, f3=f3, coefficients=fitted), ref.F) == 4


def test_paper_fifth_order_and_physical_slope_constraints():
    """Recover Eq. (72) from its four amplitudes and two boundary slopes."""
    nodes = (sp.Rational(1, 50), sp.Rational(1, 25),
             sp.Rational(3, 50), sp.Rational(1, 10))
    f1, f2, f3, f4 = nodes
    k = sp.Rational(3, 2)
    original = tuple(map(sp.Rational, (1, 2, -1, 3, 2, -2)))
    amplitude, slope = _amplitude_jet("xas_quintic", fifth.F, f1, f4, k, original)
    values = tuple(amplitude.subs(fifth.F, node) for node in nodes)
    d1, d4 = slope.subs(fifth.F, f1), slope.subs(fifth.F, f4)
    fitted = fifth.physical_collocation_coefficients(
        *nodes, *values, d1, d4, k
    )
    assert all(sp.simplify(got - want) == 0 for got, want in zip(fitted, original))
    reconstructed = fifth.paper_amplitude(f1=f1, f4=f4, k=k, coefficients=fitted)
    assert sp.simplify(reconstructed - amplitude) == 0
    assert sp.degree(fifth.inverse_polynomial(f1=f1, f4=f4, coefficients=fitted),
                     fifth.F) == 5
    for node, value in zip(nodes, values):
        assert sp.simplify(reconstructed.subs(fifth.F, node) - value) == 0
    for node, derivative in ((f1, d1), (f4, d4)):
        assert sp.simplify(sp.diff(reconstructed, fifth.F).subs(fifth.F, node)
                           - derivative) == 0


def test_fifth_order_reference_only_evidence():
    assert set(fifth.COMPONENT_SOURCES) == set(fifth.COMPONENT_IDS.values())
    for source, *locations in fifth.COMPONENT_SOURCES.values():
        assert source in fifth.SOURCES
        assert set(locations) <= set(fifth.SOURCES[source]["equations"])
    assert fifth.SPEC_VERSION == "imrphenomxas-intermediate-amplitude-fifth-order/v1"
    documentation = (Path(__file__).resolve().parents[1] / "docs" / "math"
                     / "imrphenomxas.md").read_text()
    for component in fifth.COMPONENT_IDS.values():
        assert component in documentation


def test_observed_quartic_and_normalization_distinction():
    f1, f3, k = sp.Rational(1, 50), sp.Rational(1, 10), sp.Rational(3, 2)
    original = tuple(map(sp.Rational, (1, 2, -1, 3, 2)))
    observed, slope = _amplitude_jet("xas_carrier", ref.F, f1, f3, k, original)
    candidate = ref.observed_amplitude(f1=f1, f3=f3, k=k, coefficients=original)
    assert sp.simplify(candidate - observed) == 0
    paper = ref.paper_amplitude(f1=f1, f3=f3, k=k, coefficients=original)
    assert sp.simplify(paper / observed - ref.F ** -sp.Rational(7, 6)) == 0
    midpoint = (f1 + f3) / 2
    fitted = ref.observed_collocation_coefficients(
        f1, f3, observed.subs(ref.F, f1), slope.subs(ref.F, f1),
        observed.subs(ref.F, midpoint), observed.subs(ref.F, f3),
        slope.subs(ref.F, f3), k,
    )
    assert all(sp.simplify(got - want) == 0 for got, want in zip(fitted, original))


@pytest.mark.parametrize("m1,m2,chi1,chi2", [
    (30.0, 30.0, 0.0, 0.0),
    (50.0, 10.0, 0.5, -0.3),
    (45.0, 20.0, 0.35, 0.6),
    (90.0, 30.0, -0.4, -0.6),
])
def test_full_frontend_intermediate_amplitude_shape(backend, m1, m2, chi1, chi2):
    """The complete carrier must use K/P, including its frequency prefactor."""
    name, _, array = backend
    if name == "torch":
        from torchwave.approximants.imrphenom_xas import XASCarrierState

        state = XASCarrierState(m1, m2, chi1=chi1, chi2=chi2)
    else:
        from jaxwave.approximants.imrphenom_xas import XASCarrierState

        state = XASCarrierState(m1, m2, chi1=chi1, chi2=chi2)
    f1, f3 = float(state.f1_col), float(state.f4_col)
    mf = np.asarray([f1 + (f3 - f1) * fraction
                     for fraction in (1e-5, .2, .5, .8, 1 - 1e-5)])
    hp, _ = state.eval_waveform(array(mf / float(state.m_sec)), distance=500.0)
    if name == "torch":
        actual = np.abs(hp.detach().cpu().numpy())
    else:
        actual = np.abs(np.asarray(hp))
    lo, hi, *coefficients = compose(m1, m2, chi1, chi2, 500).amplitude[1].parameters
    with mp.workdps(50):
        expected = np.asarray([float(lean.amplitude(coefficients, f, lo, hi)) for f in mf])
        printed = np.asarray([float(lean.amplitude(coefficients, f, lo, hi, "xas_quartic")) for f in mf])
    np.testing.assert_allclose(actual / actual[2], expected / expected[2],
                               rtol=3e-12, atol=3e-12)
    assert np.max(np.abs(actual / actual[2] - printed / printed[2])) > 0.1


@pytest.mark.parametrize("m1,m2,chi1,chi2", [
    (30.0, 30.0, 0.0, 0.0),
    (50.0, 10.0, 0.5, -0.3),
    (45.0, 20.0, 0.35, 0.6),
    (90.0, 30.0, -0.4, -0.6),
])
def test_full_frontend_intermediate_boundary_construction(
    backend, m1, m2, chi1, chi2
):
    """Derive both endpoint values/slopes before the independent quartic solve."""
    name, _, _ = backend
    if name == "torch":
        from torchwave.approximants.imrphenom_xas import XASCarrierState, XASParameterFits
    else:
        from jaxwave.approximants.imrphenom_xas import XASCarrierState, XASParameterFits
    state = XASCarrierState(m1, m2, chi1=chi1, chi2=chi2)
    midpoint = XASParameterFits.fit_int_amp_va(
        state.eta, state.s1_eff, state.s2_eff
    )
    arguments = (
        state.f1_col, state.f4_col, state.eta, state.s1_eff, state.s2_eff,
        state.delta, (state.rho1, state.rho2, state.rho3), state.f_rd,
        state.f_damp, state.width_rd / state.f_damp, state.lam, state.a_r,
        midpoint,
    )
    def scalar(value):
        return sp.Float(str(float(value)), 40)
    scalars = tuple(
        tuple(scalar(x) for x in value) if isinstance(value, tuple)
        else scalar(value)
        for value in arguments
    )
    f1, f3, eta, spin1, spin2, delta, rho, rd, damp, sigma, lam, height, mid = scalars
    assert 0 < f1 < f3
    scalar_fit = ref.carrier_boundary_coefficients(*scalars)
    expected = compose(m1, m2, chi1, chi2, 500).amplitude[1].parameters[2:]
    actual = [float(getattr(state, f"c{i}_amp")) for i in range(5)]
    for fit in (actual, [float(x) for x in scalar_fit]):
        np.testing.assert_allclose(fit, expected, rtol=3e-10, atol=3e-9)
    # The same supplied decimal calibration feeds both sides of this local
    # construction. Lean supplies the inspiral/ringdown shapes and their Mf
    # derivatives, including the frequency-dependent physical normalization.
    left = (f1, eta, delta, spin1, spin2, *rho)
    right = (f3, rd, damp, sigma, lam, height)
    boundary = (exact_value("inspiralBoundary", *left), exact_value("inspiralBoundary", *left, derivative="f"),
                mid, exact_value("ringBoundary", *right), exact_value("ringBoundary", *right, derivative="f"))
    for i, (actual, target) in enumerate(zip(ref.carrier_boundary_conditions(*scalars), boundary, strict=True)):
        assert abs(float(actual - target)) < (1e-23 if i in (1, 4) else 1e-25)
    polynomial = ref.observed_amplitude(
        f1=f1, f3=f3, k=1, coefficients=scalar_fit
    )
    derivative = sp.diff(polynomial, ref.F)
    for frequency, value in ((f1, boundary[0]), ((f1 + f3) / 2, boundary[2]),
                             (f3, boundary[3])):
        assert abs(float(sp.N(polynomial.subs(ref.F, frequency) - value, 30))) < 1e-25
    for frequency, slope in ((f1, boundary[1]), (f3, boundary[4])):
        assert abs(float(sp.N(derivative.subs(ref.F, frequency) - slope, 30))) < 1e-23


def test_external_binary_intermediate_amplitude_fixture(backend):
    """Pinned binary amplitudes check the scale and calibrated shape."""
    name, _, array = backend
    if name == "torch":
        from torchwave.approximants.imrphenom_xas import XASCarrierState
    else:
        from jaxwave.approximants.imrphenom_xas import XASCarrierState
    state = XASCarrierState(30.0, 30.0, chi1=0.0, chi2=0.0, f_ref=20.0)
    frequencies = [index * 0.125 for index, _ in LAL_XAS_AMPLITUDE_FIXTURE]
    hp, _ = state.eval_waveform(array(frequencies), distance=500.0, inclination=0.0)
    actual = hp.detach().cpu().numpy() if name == "torch" else np.asarray(hp)
    expected = [amplitude for _, amplitude in LAL_XAS_AMPLITUDE_FIXTURE]
    np.testing.assert_allclose(np.abs(actual), expected, rtol=1e-10, atol=0)


@pytest.mark.parametrize("f1,f3,values,slopes", [
    (0.014, 0.08, (1.25, 1.4, 0.92), (1.2, -0.7)),
    (0.008, 0.14, (0.7, 1.02, 1.3), (-0.5, 2.0)),
    (0.025, 0.035, (1.8, 1.72, 1.64), (0.3, -0.4)),
])
def test_frontend_quartic_against_scalar_matrix_solve(
    backend, f1, f3, values, slopes
):
    """Check coefficients and the amplitude/slope at all five constraints."""
    _, solve, array = backend
    v1, v2, v3 = values
    d1, d3 = slopes
    with mp.workdps(50):
        expected = lean.coefficients(f1, f3, v1, d1, v2, v3, d3)
        for f, v in ((f1, v1), ((f1 + f3) / 2, v2), (f3, v3)):
            np.testing.assert_allclose(float(lean.amplitude(expected, f, f1, f3)), v, rtol=2e-13, atol=2e-13)
        for f, d in ((f1, d1), (f3, d3)):
            slope = lean.amplitude(expected, f, f1, f3, derivative="f")
            np.testing.assert_allclose(float(slope), d, rtol=2e-12, atol=2e-12)
    actual = solve(*map(array, (f1, f3, v1, d1, v2, v3, d3)))
    np.testing.assert_allclose([float(x) for x in actual], [float(x) for x in expected],
                               rtol=2e-13, atol=2e-13)


def test_midpoint_coefficient_derivative(backend):
    """Differentiate the independent matrix solve and each native helper."""
    name, solve, array = backend
    with mp.workdps(50):
        expected = np.array(lean.midpoint_sensitivity(.014, .08, "1.4"), dtype=float)
    # Independent Hermite control: the polynomial with midpoint value 1
    # and double zeros at both endpoints is 16 t²(1-t)².
    np.testing.assert_allclose(expected, np.array([0, 0, -16, 32, -16]) / 1.4**2,
                               rtol=2e-15, atol=0)
    arguments = tuple(map(array, (.014, .08, 1.25, 1.2, 1.4, .92, -.7)))
    if name == "torch":
        import torch

        actual = torch.autograd.functional.jacobian(
            lambda v: torch.stack(solve(*arguments[:4], v, *arguments[5:])), arguments[4]
        ).detach().cpu().numpy()
    else:
        import jax

        actual = np.asarray(jax.jacfwd(lambda v: solve(*arguments[:4], v, *arguments[5:]))(arguments[4]))
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)


def test_endpoint_and_midpoint_tangents_use_exported_derivatives(monkeypatch):
    def unexpected_diff(*args, **kwargs):
        pytest.fail("the derivative must come from the checked Lean export")

    monkeypatch.setattr(sp, "diff", unexpected_diff)
    monkeypatch.setattr(mp, "diff", unexpected_diff)
    _, slope = _amplitude_jet("xas_carrier", 2, 1, 3, 1, (1, 2, 0, 0, 0))
    assert slope == -sp.Rational(1, 4)
    # The physical normalization remains frequency dependent even when the
    # normalized ringdown shape is stationary at its center.
    assert exact_value("ringBoundary", 1, 1, 1, 1, 0, 1, derivative="f") == -sp.Rational(7, 6)
    with mp.workdps(50):
        assert lean.midpoint_sensitivity(1, 3, 2) == (0, 0, -4, 8, -4)


def test_batched_quartic_and_jax_jit(backend):
    name, solve, array = backend
    cases = (
        (.014, .08, 1.25, 1.2, 1.4, .92, -.7),
        (.008, .14, .7, -.5, 1.02, 1.3, 2.0),
    )
    columns = tuple(array([case[index] for case in cases]) for index in range(7))
    if name == "jax":
        import jax

        solve = jax.jit(solve)
    actual = np.asarray([np.asarray(value) for value in solve(*columns)]).T
    expected = np.asarray([
        [float(value) for value in lean.coefficients(*case)]
        for case in cases
    ])
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)


def test_component_evidence_and_implementation_links():
    assert set(ref.COMPONENT_SOURCES) == set(ref.COMPONENT_IDS.values())
    for source, *locations in ref.COMPONENT_SOURCES.values():
        assert source in ref.SOURCES
        assert set(locations) <= set(ref.SOURCES[source]["equations"])
    assert set(ref.OBSERVED_EVIDENCE) == {ref.OBSERVED_CONVENTION}
    observed = ref.OBSERVED_EVIDENCE[ref.OBSERVED_CONVENTION]
    assert observed["kind"] == "binary_oracle"
    assert observed["version"] == "7.21"
    assert observed["test"] == test_external_binary_intermediate_amplitude_fixture.__name__
    root = Path(__file__).resolve().parents[1]
    for frontend in ("torchwave", "jaxwave"):
        path = root / "src" / frontend / "approximants" / "imrphenom_xas.py"
        tree = ast.parse(path.read_text())
        assert any(isinstance(node, ast.FunctionDef)
                   and node.name == "solve_intermediate_amplitude_quartic"
                   for node in tree.body)
        assert any(isinstance(node, ast.ClassDef)
                   and node.name == observed["frontend_class"]
                   and any(isinstance(child, ast.FunctionDef)
                           and child.name == observed["frontend_method"]
                           for child in node.body)
                   for node in tree.body)
