"""End-to-end physical tests of the London/Mishra HM carrier and projection."""

import pytest

pytest.importorskip("sympy")
from scripts import lean_phenomhm_carrier as carrier

def test_physical_hm_reference():
    carrier.check_reference(carrier.expectations())


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_physical_hm_native(backend):
    pytest.importorskip(backend)
    carrier.check_native(carrier.expectations(), backend)


def test_incorrect_unprojected_21(monkeypatch):
    from diffgw_reference import imrphenomhm_waveform

    original = imrphenomhm_waveform.public_intrinsic_mode

    def wrong(f, ell, m, *args, **kwargs):
        result = original(f, ell, m, *args, **kwargs)
        return 1.01*result if (ell, m) == (2, 1) else result
    monkeypatch.setattr(imrphenomhm_waveform, "public_intrinsic_mode", wrong)
    with pytest.raises(AssertionError, match="raw"):
        carrier.check_raw(carrier.expectations(), carrier.SOURCES[0], 0, False, 75, "raw.0.0.75")
