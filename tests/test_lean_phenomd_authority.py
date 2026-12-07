"""Positive checks and negative controls for the independent Paper I/II authority."""

import pytest

pytest.importorskip("sympy")
from scripts import lean_phenomd_authority as check

def test_published_reference():
    assert len(check.check_reference(check.expectations())) == 43


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_published_native(backend):
    pytest.importorskip(backend)
    check.check_native(check.expectations(), backend)


def test_shared_fit_row_error(monkeypatch):
    from diffgw_core.phenomd_published_fits import TABLE_V_COEFFS
    from diffgw_reference import imrphenomd_phase

    # A shared implementation error can pass ordinary native/reference parity.
    # Change the same sign in both fit copies before consulting the Lean row.
    row = list(TABLE_V_COEFFS["beta3"])
    row[4] *= -1
    monkeypatch.setitem(TABLE_V_COEFFS, "beta3", tuple(row))
    monkeypatch.setitem(imrphenomd_phase.PUBLISHED_ROWS, "beta3", tuple(map(str, row)))
    with pytest.raises(AssertionError, match="beta3.*printed Lean row"):
        check.check_rows(check.expectations())


def test_wrong_fourier_sign(monkeypatch):
    from diffgw_reference import imrphenomd_waveform

    original = imrphenomd_waveform.polarizations
    monkeypatch.setattr(imrphenomd_waveform, "polarizations", lambda a, p, i: original(a, -p, i))
    with pytest.raises(AssertionError, match="polarizations"):
        check.check_adapters(check.expectations())


def test_wrong_cutoff_branch(monkeypatch):
    from fractions import Fraction
    from diffgw_reference import imrphenomd_waveform

    monkeypatch.setattr(imrphenomd_waveform, "default_cutoff", lambda u: u < Fraction(1, 5))
    with pytest.raises(AssertionError, match="cutoff"):
        check.check_adapters(check.expectations())
