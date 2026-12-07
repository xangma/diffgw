"""Forward checks and discriminating faults against the independent Lean equations."""

import pytest

pytest.importorskip("sympy")
from scripts import lean_xas_hm_authority as authority


def test_forward_waveform_authority():
    authority.run()


def test_xas_pn_rejects_spin_cubic_amplitude_error(monkeypatch):
    correct = authority.amp.pn_coefficients

    def wrong(eta, chi1, chi2, delta):
        coefficients = list(correct(eta, chi1, chi2, delta))
        coefficients[5] += eta * (chi1**3 - chi2**3)
        return tuple(coefficients)

    monkeypatch.setattr(authority.amp, "pn_coefficients", wrong)
    candidate = next(row for row in authority.amp_phase_cases() if row.component == authority.amp.COMPONENT_IDS["pn"])
    with pytest.raises(AssertionError, match=r"amp\.inspiral\.pn"):
        authority.compare([candidate])


def test_xas_rejects_printed_lorentzian_sign_in_carrier(monkeypatch):
    correct = authority.branches.intermediate_derivative

    def wrong(*args, **kwargs):
        return correct(*args, **{**kwargs, "carrier_sign": False})

    monkeypatch.setattr(authority.branches, "intermediate_derivative", wrong)
    key = authority.branches.COMPONENT_IDS["intermediate_carrier"]
    candidate = next(row for row in authority.amp_phase_cases() if row.component == key)
    with pytest.raises(AssertionError, match=r"intermediate\.carrier_sign"):
        authority.compare([candidate])


def test_hm_rejects_conjugated_spa_phase_before_projection(monkeypatch):
    from diffgw_reference import imrphenomhm_waveform as hm

    correct = hm._spa_phase_function

    def wrong(order):
        return lambda: correct(order)().conjugate()

    monkeypatch.setattr(hm, "_spa_phase_function", wrong)
    from scripts import lean_phenomhm_carrier as physical
    x = list(physical.POINT)
    x[5] = 75
    got = physical._evaluate(x, 0, 2, False)[:2]
    want = physical._complexes(physical.expectations().values["pol.0.0.75.2"])
    with pytest.raises(AssertionError, match="SPA polarization"):
        physical.dominant._equal("SPA polarization", got, want, rtol=5e-9)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_native_collocation_fit_differences_and_weighted_value(backend):
    if backend == "torch":
        pytest.importorskip("torch")
        from torchwave.approximants.imrphenom_xas import XASCarrierState

        state = XASCarrierState(47.0, 16.0, chi1=0.42, chi2=-0.17)
        authority.compare(authority.native_xas_fit_cases(state))
    else:
        jax = pytest.importorskip("jax")
        from jaxwave.approximants.imrphenom_xas import XASCarrierState

        previous = jax.config.read("jax_enable_x64")
        try:
            jax.config.update("jax_enable_x64", True)
            with jax.default_device(jax.devices("cpu")[0]):
                state = XASCarrierState(47.0, 16.0, chi1=0.42, chi2=-0.17)
                authority.compare(authority.native_xas_fit_cases(state))
        finally:
            jax.config.update("jax_enable_x64", previous)


def test_changed_ringdown_calibration_cannot_reseal_its_collocation(monkeypatch):
    """The author's stored ordinates remain fixed if a producer's fit drifts."""
    pytest.importorskip("torch")
    from torchwave.approximants.imrphenom_xas import XASCarrierState, XASParameterFits

    original = XASParameterFits.fit_rd_phase_d24

    def shifted(*args, **kwargs):
        return original(*args, **kwargs) + 0.25

    monkeypatch.setattr(XASParameterFits, "fit_rd_phase_d24", staticmethod(shifted))
    candidate = XASCarrierState(47., 16., chi1=.42, chi2=-.17)
    with pytest.raises(AssertionError, match="ringdown"):
        authority.compare(authority.native_xas_fit_cases(candidate))


def test_xas_runtime_oracle_is_independent_of_waveform_libraries():
    """Start cold so cached imports cannot hide an accidental oracle dependency."""
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    script = """
import math
import sys
def guard(event, fields):
    if event == 'import' and fields[0].split('.')[0] in {
        'sympy', 'diffgw_reference', 'torch', 'torchwave', 'jax', 'jaxwave',
    }:
        raise AssertionError('XAS oracle imported ' + fields[0])
    if event == 'subprocess.Popen':
        raise AssertionError('XAS oracle started a subprocess')
sys.addaudithook(guard)
from scripts.phenomxas_waveform_oracle import compose
model = compose(50, 10, .5, -.3, 470)
args = dict(inclination=.7, tc=.003, phic=.23, f_ref_hz=75.)
for f in (25., 100., 400.):
    hp,hc,psi = model.evaluate(f, **args)
    assert abs(hp) > 0 and abs(hc) > 0 and math.isfinite(psi)
    assert all(math.isfinite(abs(h)) for h in model.frequency_derivatives(f, **args))
"""
    subprocess.run([sys.executable, "-c", script], cwd=root, check=True)
