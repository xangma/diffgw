"""End-to-end physical tests of the London/Mishra HM carrier and projection."""

import pytest

from scripts import lean_phenomhm_carrier as carrier


def test_physical_hm_reference():
    pytest.importorskip("sympy")
    carrier.check_reference(carrier.expectations())


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_physical_hm_native(backend):
    pytest.importorskip(backend)
    carrier.check_native_values(carrier.expectations(), backend)


def test_21_phase_cutoff_has_amplitude_support():
    """The targeted London (5), (8) probes must distinguish the two masks."""
    from diffgw_core.constants import MSUN_SEC

    i = carrier.PHASE_CUTOFF_CASE
    _, _, point = carrier.JOIN_CASES[i]
    mass = (point[0] + point[1]) * MSUN_SEC
    rows = carrier.expectations().values
    rd = carrier.JOIN_NAMES.index("rd")
    m22, m21 = carrier.MODES.index((2, 2)), carrier.MODES.index((2, 1))
    for direction in carrier.JOIN_DIRECTIONS:
        prefix = f"join.{i}.{direction}"
        r22 = rows[f"{prefix}.{m22}.{rd}.0"][0]
        r21 = rows[f"{prefix}.{m21}.{rd}.0"][0]
        key = f"{prefix}.{m21}.{len(carrier.JOIN_NAMES)}"
        lo, hi = (rows[f"{key}.{side}"][1] for side in (0, 1))
        assert r21 < lo < hi
        assert mass * lo * r22 / r21 < .2 < mass * hi * r22 / r21
        assert mass * (r22 + hi - r21) < .2


def test_incorrect_unprojected_21(monkeypatch):
    pytest.importorskip("sympy")
    from diffgw_reference import imrphenomhm_waveform

    original = imrphenomhm_waveform.public_intrinsic_mode

    def wrong(f, ell, m, *args, **kwargs):
        result = original(f, ell, m, *args, **kwargs)
        return 1.01*result if (ell, m) == (2, 1) else result
    monkeypatch.setattr(imrphenomhm_waveform, "public_intrinsic_mode", wrong)
    with pytest.raises(AssertionError, match="raw"):
        carrier.check_raw(carrier.expectations(), carrier.SOURCES[0], 0, False, 75, "raw.0.0.75")
