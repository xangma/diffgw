"""A changed live radiation or propagation equation must invalidate its Lean theorem."""

from dataclasses import replace

import pytest

pytest.importorskip("sympy")
from scripts import lean_radiation as radiation
from scripts.lean_waveform_tools import check_group


pytestmark = pytest.mark.usefixtures("lean_toolchain")


@pytest.mark.parametrize("family,module,function,theorem", [
    (radiation._kerr, radiation.kerr, "_real_mode_response", "causalPoles"),
    (radiation._continuous_wave, radiation.cw, "_project_2f", "detectorHelicities"),
    (radiation._continuous_wave, radiation.cw, "_roemer_phase", "roemerTaylorRemainder"),
    (radiation._memory, radiation.memory, "_plus_from_flux", "evenMemoryModes"),
    (radiation._emri, radiation.peters, "semilatus_rectum_rate_expr", "petersRates"),
])
def test_wrong_normalization_fails(monkeypatch, family, module, function, theorem):
    original = getattr(module, function)
    monkeypatch.setattr(module, function, lambda *args: 2 * original(*args))
    proof = next(p for p in family() if p.theorem == "Radiation." + theorem)
    with pytest.raises(RuntimeError, match=r"grind.*failed"):
        check_group(radiation.PREAMBLE, [proof])


def test_wrong_dispersion_sign_fails(monkeypatch):
    equations = radiation.ppe.EQUATIONS
    key = "ppe.dispersion.massive_graviton/v1"
    monkeypatch.setitem(equations, key, replace(equations[key], expression=-equations[key].expression))
    proof = next(p for p in radiation._ppe() if p.theorem == "Radiation.massiveGravitonDistance")
    with pytest.raises(RuntimeError, match=r"grind.*failed"):
        check_group(radiation.PREAMBLE, [proof])


def test_common_distance_normalization_error_fails(monkeypatch):
    equations = radiation.ppe.EQUATIONS
    # Both scalar routes still agree after a shared factor-of-two error.
    for key in ("ppe.dispersion.d0_direct/v1", "ppe.dispersion.d0_from_dl/v1"):
        monkeypatch.setitem(equations, key, replace(equations[key], expression=2*equations[key].expression))
    proof = next(p for p in radiation._ppe() if p.theorem == "Radiation.massiveGravitonDistance")
    with pytest.raises(RuntimeError, match=r"grind.*failed"):
        check_group(radiation.PREAMBLE, [proof])


def test_compensating_ppe_amplitude_and_phase_errors_fail(monkeypatch):
    equations = radiation.ppe.EQUATIONS
    amplitude = equations["ppe.inspiral.amplitude/v1"]
    phase = equations["ppe.inspiral.phase/v1"]
    monkeypatch.setitem(equations, "ppe.inspiral.amplitude/v1", replace(amplitude, expression=1+2*(amplitude.expression-1)))
    monkeypatch.setitem(equations, "ppe.inspiral.phase/v1", replace(phase, expression=phase.expression/2))
    proofs = {proof.theorem: proof for proof in radiation._ppe()}
    check_group(radiation.PREAMBLE, [proofs["Radiation.ppeReciprocalPowers"]])
    with pytest.raises(RuntimeError, match=r"grind.*failed"):
        check_group(radiation.PREAMBLE, [proofs["Radiation.ppeInspiralModifiers"]])


def test_eccentric_harmonic_error_survives_circular_limit(monkeypatch):
    emri = radiation.emri
    monkeypatch.setattr(emri, "plus_n", emri.plus_n + emri.e * emri.amp)
    proofs = {proof.theorem: proof for proof in radiation._emri()}
    check_group(radiation.PREAMBLE, [proofs["Radiation.circularEMRI"]])
    with pytest.raises(RuntimeError, match=r"grind.*failed"):
        check_group(radiation.PREAMBLE, [proofs["Radiation.eccentricHarmonics"]])
