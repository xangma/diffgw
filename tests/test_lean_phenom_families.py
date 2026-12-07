"""The independent Phenom contracts reject faults in the live reference algebra."""

import pytest

pytest.importorskip("sympy")
from scripts import lean_phenom_families as families
from scripts.lean_waveform_tools import check_group


pytestmark = pytest.mark.usefixtures("lean_toolchain")


def _rejected(proof):
    with pytest.raises(RuntimeError, match="grind.*failed"):
        check_group(families.PREAMBLE, [proof])


def test_quartic_rejects_wrong_midpoint_with_correct_endpoint_jets(monkeypatch):
    ref = families.phenomd
    correct = ref.intermediate_expr

    def wrong(u=ref.U, f1=ref.F1, f3=ref.F3, *data):
        t = (u - f1) / (f3 - f1)
        return correct(u, f1, f3, *data) + t**2 * (1 - t)**2

    monkeypatch.setattr(ref, "intermediate_expr", wrong)
    _rejected(families._phenomd())


def test_phenomd_rejects_missing_eta_in_second_join_slope(monkeypatch):
    ref = families.dphase
    correct = ref._join_phase_pieces

    def wrong(ins, g_int, g_mr, eta, rd):
        pieces = correct(ins, g_int, g_mr, eta, rd)
        f2 = pieces["f2"]
        # Use the physical incoming slope in place of eta times that slope.
        # Re-anchor the intercept to preserve the phase value at the join.
        error = (1 - eta) * pieces["intermediate"].diff(ref.U).subs(ref.U, f2)
        pieces["alpha1"] += error
        pieces["alpha0"] -= error * f2
        pieces["merger_ringdown"] += error * (ref.U - f2) / eta
        return pieces

    monkeypatch.setattr(ref, "_join_phase_pieces", wrong)
    _rejected(families._phenomd_phase())


def test_hm_rejects_generic_ringdown_for_phenomd_phase(monkeypatch):
    ref = families.hm
    correct = ref._map_branch

    def wrong(branch, f, f0, fr, f22, m, phase_d_carrier):
        return correct(branch, f, f0, fr, f22, m, phase_d_carrier=False)

    monkeypatch.setattr(ref, "_map_branch", wrong)
    _rejected(families._hm())


def test_xas_rejects_unanchored_slope_correction(monkeypatch):
    ref = families.xas
    correct = ref.join_offsets

    def wrong(join, left, right):
        slope, intercept = correct(join, left, right)
        return slope, intercept + slope*join

    monkeypatch.setattr(ref, "join_offsets", wrong)
    _rejected(families._xas())


def test_xas_paper_quartic_rejects_constant_numerator_slope(monkeypatch):
    ref = families.quartic
    correct = ref.physical_collocation_coefficients

    def wrong(f1, f3, a1, da1, a2, a3, da3, k):
        # Omitting the derivative of f^(-7/6) preserves all three node values.
        return correct(f1, f3, a1, da1-7*a1/(6*f1), a2, a3, da3-7*a3/(6*f3), k)

    monkeypatch.setattr(ref, "physical_collocation_coefficients", wrong)
    _rejected(families._xas_quartic_data(paper=True))


def test_xas_normalization_rejects_substituting_the_carrier_for_the_paper(monkeypatch):
    ref = families.quartic
    monkeypatch.setattr(ref, "paper_amplitude", ref.observed_amplitude)
    _rejected(families._xas_normalization())


def test_xas_quintic_rejects_wrong_interior_with_correct_endpoint_jets(monkeypatch):
    ref = families.fifth
    correct = ref.physical_collocation_coefficients

    def wrong(*inputs):
        coefficients = list(correct(*inputs))
        # t²(1-t)² changes the interior values while preserving both endpoint jets.
        coefficients[2] += 1
        coefficients[3] -= 2
        coefficients[4] += 1
        return tuple(coefficients)

    monkeypatch.setattr(ref, "physical_collocation_coefficients", wrong)
    _rejected(families._xas_quintic_data())


def test_fit_formula_error_between_sample_points(monkeypatch):
    from diffgw_reference import imrphenomd_amplitude as amp
    from scripts import lean_phenomd_authority as check

    original = amp.fit_expr
    eta, chi = amp.ETA, amp.CHI_PN
    sampled = [amp.exact(a)*amp.exact(b)/(a+b)**2
               for a, b, *_ in check.SOURCES]
    # This defect vanishes identically at both sampled mass ratios.
    def wrong(name, eta=eta, chi_pn=chi, **kw):
        return original(name, eta, chi_pn, **kw) + (eta-sampled[0])*(eta-sampled[1])
    monkeypatch.setattr(amp, "fit_expr", wrong)
    with pytest.raises(RuntimeError, match="grind.*failed"):
        check_group(check.PREAMBLE, check.fit_proofs(("rho1",)))
