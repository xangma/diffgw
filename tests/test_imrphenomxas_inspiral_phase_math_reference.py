"""Paper-derived XAS inspiral phase and both native carrier checks."""

from pathlib import Path

import numpy as np
import pytest

sp = pytest.importorskip("sympy")
pytest.importorskip("mpmath")

from diffgw_reference import imrphenomxas_inspiral_phase as ref
from scripts.lean_phenomxas_expressions import exact_value, value, vector
from scripts.phenomxas_author_samples import data, key
from scripts.phenomxas_waveform_oracle import compose


@pytest.fixture(params=("torch", "jax"))
def backend(request, reference_device):
    if reference_device == "mps":
        pytest.fail("XAS inspiral reference requires FP64, unavailable on MPS")
    if request.param == "torch":
        torch = pytest.importorskip("torch")
        from torchwave.approximants.imrphenom_xas import (
            XASCarrierState, XASParameterFits, pn_phase_canonical_torch,
            d_pn_phase_canonical_torch,
        )
        if reference_device == "cuda" and not torch.cuda.is_available():
            pytest.fail("Torch CUDA unavailable")
        return ("torch", XASCarrierState, XASParameterFits,
                pn_phase_canonical_torch, d_pn_phase_canonical_torch,
                lambda x: torch.as_tensor(x, dtype=torch.float64, device=reference_device))
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jaxwave.approximants.imrphenom_xas import (
        XASCarrierState, XASParameterFits, pn_phase_canonical_jax,
        d_pn_phase_canonical_jax,
    )
    platform = "gpu" if reference_device == "cuda" else "cpu"
    try:
        device = jax.devices(platform)[0]
    except RuntimeError as exc:
        pytest.fail(f"JAX {platform} unavailable: {exc}")
    return ("jax", XASCarrierState, XASParameterFits,
            pn_phase_canonical_jax, d_pn_phase_canonical_jax,
            lambda x: jax.device_put(jnp.asarray(x, dtype=jnp.float64), device))


def test_printed_pn_tail_and_pseudo_derivative():
    printed = ref.pn_phase(spin_tail=False)
    carrier = ref.pn_phase(spin_tail=True)
    coeff8 = ref.pn_coefficients()[8]
    v = (sp.pi * ref.F)**sp.Rational(1, 3)
    assert sp.simplify(carrier-printed-3*coeff8*v**3/(128*ref.ETA)) == 0
    assert sp.simplify(coeff8.subs({ref.CHI_S: 0, ref.CHI_A: 0})) == 0
    pseudo = ref.pseudo_pn_phase()
    expected = exact_value("phasePseudoPN", ref.F, ref.ETA, *ref.SIGMA, derivative="f")
    assert sp.simplify(sp.diff(pseudo, ref.F)-expected) == 0


def test_printed_and_carrier_node_distinction_and_exact_solve():
    printed = ref.printed_nodes(sp.Rational(1, 25))
    shifted = ref.carrier_nodes(sp.Rational(1, 25))
    assert shifted[0] == printed[0] == sp.Rational(13, 5000)
    assert shifted[-1] == printed[-1] == sp.Rational(51, 1250)
    assert all(sp.simplify(shifted[i]-printed[i]-shifted[0]) == 0 for i in (1, 2))
    nodes = (sp.Rational(1, 64), sp.Rational(1, 27),
             sp.Rational(1, 8), sp.Integer(1))
    coefficients = (sp.Integer(5), sp.Integer(-3), sp.Integer(2), sp.Integer(7))
    values = [sum(a*f**sp.Rational(j, 3) for j, a in enumerate(coefficients))
              for f in nodes]
    assert ref.collocation_coefficients(nodes, values) == coefficients


@pytest.mark.parametrize("eta,delta,chi1,chi2", [
    (0.25, 0.0, 0.0, 0.0),
    (0.25, 0.0, 0.6, 0.6),
    (0.16, 0.6, 0.5, -0.3),
    (0.1875, 0.5, -0.4, -0.6),
])
def test_native_pn_phase_and_analytic_slope(backend, eta, delta, chi1, chi2):
    _, _, _, phase_fn, derivative_fn, array = backend
    s, a = (chi1+chi2)/2, (chi1-chi2)/2
    def pn(f, derivative=None):
        return sum(value(name, f, eta, delta, s, a, derivative=derivative) for name in ("phasePN", "spinTail"))
    for f in (0.003, 0.01, 0.04):
        args = (array(f), array(eta), array(chi1), array(chi2), array(delta))
        np.testing.assert_allclose(float(phase_fn(*args)), pn(f),
                                   rtol=2e-12, atol=2e-8)
        np.testing.assert_allclose(float(derivative_fn(*args)), pn(f, "f"),
                                   rtol=5e-12, atol=2e-6)


@pytest.mark.parametrize("m1,m2,chi1,chi2", [
    (30.0, 30.0, 0.0, 0.0),
    (50.0, 10.0, 0.5, -0.3),
    (45.0, 20.0, 0.35, 0.6),
    (90.0, 30.0, -0.4, -0.6),
])
def test_native_collocation_and_inspiral_join(backend, m1, m2, chi1, chi2):
    name, carrier, _, _, _, array = backend
    state = carrier(m1, m2, chi1=chi1, chi2=chi2)
    model = compose(m1, m2, chi1, chi2, 500)
    pn, tail, pseudo = model.phase[0]
    middle, = model.phase[1]
    eta, s0, s1, *rest = pseudo.parameters
    for i, expected in enumerate(rest, start=2):
        np.testing.assert_allclose(float(getattr(state, f"sig{i}")), expected, rtol=5e-9, atol=1e-7)
    for actual, expected in ((state.sig0, s0), (state.sig1, s1)):
        np.testing.assert_allclose(float(actual), expected, rtol=2e-10, atol=2e-6)

    # The first fitted coefficient is replaced when enforcing the C¹ join.
    fit = data()[key(m1/m2, chi1, chi2)]
    v3 = fit["ins_phase_v3_104"]
    targets = [v3+fit["ins_phase_d13_104"], v3+fit["ins_phase_d23_104"], v3, v3+fit["ins_phase_d43_104"]]
    columns = [vector("inspiralConstraint", 4, fit["f_meco"], *col) for col in np.eye(4)]
    fitted = np.linalg.solve(np.transpose(columns), targets)
    np.testing.assert_allclose(float(state.sig1), value("sigmaFitScale", fitted[0]), rtol=5e-8, atol=5e-5)

    def phase(f, derivative=False):
        return sum(term(f, derivative) for term in (pn, tail, pseudo))

    join = model.phase_joins[0]
    assert abs(phase(join) - middle(join)) < 2e-6
    assert abs(phase(join, True) - middle(join, True)) < 2e-4
    frequencies = np.linspace(join*0.6, join*0.99, 4)
    hz = frequencies / model.m_sec
    native = state.eval_phase(array(hz))
    actual = native.detach().cpu().numpy() if name == "torch" else np.asarray(native)
    actual = actual - model.tshift_sec*hz - 3*np.pi/4
    expected = np.asarray([phase(f) for f in frequencies])
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-6)


def test_component_evidence_and_links():
    assert set(ref.COMPONENT_SOURCES) == set(ref.COMPONENT_IDS.values())
    for source, *locations in ref.COMPONENT_SOURCES.values():
        assert source in ref.SOURCES
        assert set(locations) <= set(ref.SOURCES[source]["equations"])
    doc = (Path(__file__).resolve().parents[1] / "docs" / "math"
           / "imrphenomxas.md").read_text()
    for component in ref.COMPONENT_IDS.values():
        assert component in doc
