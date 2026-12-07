"""Paper-derived XAS intermediate/ringdown phase checks for Torch and JAX."""

from pathlib import Path

import numpy as np
import pytest

sp = pytest.importorskip("sympy")
pytest.importorskip("mpmath")

from diffgw_reference import imrphenomxas_phase_branches as ref
from scripts.lean_phenomxas_expressions import exact_value, value, vector
from scripts.phenomxas_author_samples import data, key
from scripts.phenomxas_waveform_oracle import compose


@pytest.fixture(params=("torch", "jax"))
def backend(request, reference_device):
    if reference_device == "mps":
        pytest.fail("XAS phase reference requires FP64, unavailable on MPS")
    if request.param == "torch":
        torch = pytest.importorskip("torch")
        from torchwave.approximants.imrphenom_xas import XASCarrierState
        if reference_device == "cuda" and not torch.cuda.is_available():
            pytest.fail("Torch CUDA unavailable")
        return ("torch", XASCarrierState,
                lambda x: torch.as_tensor(x, dtype=torch.float64, device=reference_device))
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jaxwave.approximants.imrphenom_xas import XASCarrierState
    platform = "gpu" if reference_device == "cuda" else "cpu"
    try:
        device = jax.devices(platform)[0]
    except RuntimeError as exc:
        pytest.fail(f"JAX {platform} unavailable: {exc}")
    return ("jax", XASCarrierState,
            lambda x: jax.device_put(jnp.asarray(x, dtype=jnp.float64), device))


def test_printed_ansatze_primitives_and_sign_distinction():
    coordinates = (ref.F, ref.ETA, ref.FRD, ref.FDAMP)
    rd_args = (*coordinates, ref.APHI, ref.C_RD, ref.C1, ref.C2, ref.C4, ref.C0)
    rd = exact_value("ringPhase_1", *rd_args, derivative="f")
    assert sp.simplify(ref.ringdown_derivative() - rd) == 0
    assert sp.simplify(sp.diff(ref.ringdown_primitive(), ref.F) - rd) == 0
    coefficients = (ref.B0, ref.B1, ref.B2, ref.B3, ref.B4)
    args = (*coordinates, ref.C0 * ref.APHI, *coefficients)
    for carrier_sign, name in ((False, "printedIntermediate_1"), (True, "carrierIntermediate_1")):
        slope = exact_value(name, *args, derivative="f")
        candidate = ref.intermediate_primitive(carrier_sign=carrier_sign)
        assert sp.simplify(sp.diff(candidate, ref.F) - slope) == 0
        assert sp.simplify(ref.intermediate_derivative(carrier_sign=carrier_sign) - slope) == 0
    paper = ref.intermediate_derivative()
    carrier = ref.intermediate_derivative(carrier_sign=True)
    denominator = (ref.F - ref.FRD)**2 + (2 * ref.FDAMP)**2
    assert sp.simplify(carrier - paper
                       - 8 * ref.C0 * ref.APHI / (ref.ETA * denominator)) == 0


def test_collocation_nodes_and_exact_coefficient_recovery():
    rd_nodes = ref.ringdown_nodes(sp.Rational(1, 20), sp.Rational(1, 10),
                                  sp.Rational(1, 50))
    assert rd_nodes[0] == sp.Rational(1, 20)
    assert rd_nodes[3] == sp.Rational(1, 10)
    assert rd_nodes[4] == sp.Rational(1, 8)
    int_nodes = ref.intermediate_nodes(sp.Rational(1, 40), sp.Rational(3, 40))
    assert int_nodes[0] == sp.Rational(1, 40)
    assert int_nodes[2] == sp.Rational(1, 20)
    assert int_nodes[4] == sp.Rational(3, 40)

    nodes = tuple(sp.Rational(1, k**3) for k in (5, 4, 3, 2, 1))
    rd_coeffs = tuple(map(sp.Rational, (2, -3, 1, 4, 5)))
    rd_values = [exact_value("ringPhase_1", node, 1, sp.Rational(1, 10),
                             sp.Rational(1, 40), 1, *rd_coeffs, derivative="f")
                 for node in nodes]
    recovered = ref.ringdown_collocation_coefficients(
        nodes, rd_values, sp.Rational(1, 10), sp.Rational(1, 40))
    assert all(sp.simplify(got - want) == 0
               for got, want in zip(recovered, rd_coeffs))

    nodes = tuple(sp.Rational(k, 100) for k in (5, 6, 7, 8, 9))
    int_coeffs = tuple(map(sp.Rational, (3, -2, 1, 4, -5)))
    for carrier_sign in (False, True):
        branch = "carrierIntermediate_1" if carrier_sign else "printedIntermediate_1"
        values = [exact_value(branch, node, 1, sp.Rational(1, 10), sp.Rational(1, 40),
                              2, *int_coeffs, derivative="f") for node in nodes]
        recovered = ref.intermediate_collocation_coefficients(
            nodes, values, sp.Rational(1, 10), sp.Rational(1, 40), 2,
            carrier_sign=carrier_sign)
        assert all(sp.simplify(got - want) == 0
                   for got, want in zip(recovered, int_coeffs))


@pytest.mark.parametrize("m1,m2,chi1,chi2", [
    (30.0, 30.0, 0.0, 0.0),
    (50.0, 10.0, 0.5, -0.3),
    (45.0, 20.0, 0.35, 0.6),
    (90.0, 30.0, -0.4, -0.6),
])
def test_native_collocation_values(backend, m1, m2, chi1, chi2):
    _, carrier, _ = backend
    state = carrier(m1, m2, chi1=chi1, chi2=chi2)
    model = compose(m1, m2, chi1, chi2, 500)
    fit = data()[key(m1/m2, chi1, chi2)]
    low, high = model.phase_joins
    # Recover the ringdown collocation start from the independent transition and MECO.
    start = (high + 0.015*fit["f_meco"]) / 1.015
    rd, damp = model.phase[2][0].parameters[1:3]
    rd_nodes = vector("ringPhaseGrid", 5, start, rd, damp)
    int_nodes = vector("intermediateGrid", 5, low, high)

    # Substitute the frontend's solved coefficients into Lean's constraints.
    c = [float(getattr(state, k)) for k in ("c_rd_val", "c1_val", "c2_val", "c4_val", "c0_val")]
    b = [float(getattr(state, f"b{j}_val")) for j in range(5)]
    rd_actual = [value("ringPhase_0", f, 1, rd, damp, 1, *c) for f in rd_nodes]
    int_actual = [value("carrierIntermediate_0", f, 1, rd, damp, c[-1], *b) for f in int_nodes[1:]]
    v4 = -fit["rd_phase_v4"]
    rd_targets = vector("ringFitValues", 5, v4, *[-fit["rd_phase_"+k] for k in ("d12","d24","d34","d54")])
    mid_targets = vector("intermediateFitValues", 3, v4, *[-fit["int_phase_"+k]
                         for k in ("v2m_rdv4", "v2", "v3m_rdv4", "d43")])
    int_targets = (*mid_targets, model.eta * model.phase[2][0](start, True))
    np.testing.assert_allclose(rd_actual, rd_targets, rtol=2e-9, atol=2e-5)
    np.testing.assert_allclose(int_actual, int_targets, rtol=2e-9, atol=2e-5)


@pytest.mark.parametrize("m1,m2,chi1,chi2", [
    (30.0, 30.0, 0.0, 0.0),
    (50.0, 10.0, 0.5, -0.3),
    (45.0, 20.0, 0.35, 0.6),
    (90.0, 30.0, -0.4, -0.6),
])
def test_full_frontend_phase_branches_and_join(backend, m1, m2, chi1, chi2):
    name, carrier, array = backend
    state = carrier(m1, m2, chi1=chi1, chi2=chi2)
    model = compose(m1, m2, chi1, chi2, 500)
    slope, offset = model.rd_line
    np.testing.assert_allclose(float(state.dt_rd), slope, rtol=3e-11, atol=1e-7)
    np.testing.assert_allclose(float(state.dphi_rd), offset, rtol=3e-11, atol=1e-7)
    lower, upper = model.phase_joins
    middle, = model.phase[1]
    ringdown, = model.phase[2]
    assert abs(ringdown(upper) + slope*upper + offset - middle(upper)) < 1e-7
    assert abs(ringdown(upper, True) + slope - middle(upper, True)) < 1e-7

    rd_end = model.f_rd + ringdown.parameters[2]
    assert 0 < lower < upper < rd_end
    for grid in (np.linspace(lower, upper, 5)[1:-1], np.linspace(upper, rd_end, 5)[1:]):
        hz = grid / model.m_sec
        phase = state.eval_phase(array(hz))
        actual = phase.detach().cpu().numpy() if name == "torch" else np.asarray(phase)
        actual = actual - model.tshift_sec * hz - 3 * np.pi / 4
        expected = np.asarray([model._branch(f)[1] for f in grid])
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
