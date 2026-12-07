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


def test_conditioned_strain_and_spin_tangent_on_two_platforms():
    from scripts.lean_phenomd_waveform_vectors import compare_waveforms, records

    # q=2000, retrograde spins, Mf=0.028. This Linux/x86_64 regeneration
    # differs from the Darwin/arm64 export by one ULP in its unwrapped phase.
    key = "4.smooth.false.1"
    linux = {
        key: [-6.478886693011943e-23, -1.446535184574356e-23,
              -1.3960663750496665e-23, 6.252841933141216e-23, -115067.33378936832],
        key + ".chi1": [-1.740364482347012e-18, 7.794307249201434e-18,
                        7.522368196400166e-18, 1.6796441317466554e-18, 120303.63634412728],
    }
    stored = {k: records()[k] for k in linux}
    compare_waveforms(stored, linux, "phenomd_waveforms")
    for field in range(5):
        for label in linux:
            changed = {k: row.copy() for k, row in linux.items()}
            changed[label][field] *= 1 + 2e-11
            with pytest.raises(ValueError, match="stale"):
                compare_waveforms(stored, changed, "phenomd_waveforms")


def test_phase_roundoff_cannot_hide_a_common_rotation():
    import cmath
    import math
    from scripts.lean_phenomd_waveform_vectors import compare_waveforms, records

    key = "4.smooth.false.1"
    row = records()[key]
    shifted = row.copy()
    shifted[4] += 32 * math.ulp(row[4])
    rotation = cmath.rect(1., row[4] - shifted[4])
    for i in (0, 2):
        z = complex(*row[i:i+2]) * rotation
        shifted[i:i+2] = z.real, z.imag
    with pytest.raises(ValueError, match="carrier phase"):
        compare_waveforms({key: row}, {key: shifted}, "phenomd_waveforms")
