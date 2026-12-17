"""End-to-end physical tests of the London/Mishra HM carrier and projection."""

import pytest

from scripts import lean_phenomhm_boundaries as bounds
from scripts import lean_phenomhm_carrier as carrier


def test_physical_hm_reference():
    pytest.importorskip("sympy")
    carrier.check_reference(carrier.expectations())


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_physical_hm_native(backend):
    pytest.importorskip(backend)
    carrier.check_native(carrier.expectations(), backend)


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


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_hm_boundaries_native(backend):
    pytest.importorskip(backend)
    bounds.check_native(backend)


def _equal_mass_modes(data, mapping, f):
    return {
        (s, t): bounds.channels(data[f"equal.{mapping}.{i}.{f}"], deriv=False)[0][2:]
        for i, (_, _, s, t) in enumerate(bounds.EQUAL)
    }


def test_hm_boundaries_exchange_and_zeros():
    """The odd sign follows spin exchange at equality."""
    data = bounds.read(bounds.FIXTURE)
    for mapping in range(len(carrier.TRANSITIONS)):
        for f in bounds.FREQUENCIES:
            modes = _equal_mass_modes(data, mapping, f)
            for (s, t), z in modes.items():
                for j, (ell, m) in enumerate(carrier.MODES):
                    for k in (2*j, 2*j+1):
                        assert z[k] == (-1)**m * modes[t, s][k]
                        zero = (ell, m) == (3, 3) or (m % 2 == 1 and s == t)
                        assert (z[k] == 0) == zero


def test_hm_boundaries_ordered_limit():
    """Compare both polarizations of each mode as the mass difference shrinks."""
    data = bounds.read(bounds.FIXTURE)
    for mapping in range(len(carrier.TRANSITIONS)):
        for f in bounds.FREQUENCIES:
            modes = _equal_mass_modes(data, mapping, f)
            errors = {}
            for i, (m1, m2, s, t) in enumerate(bounds.NEAR):
                values, _ = bounds.channels(data[f"near.{mapping}.{i}.{f}"], deriv=True)
                # Positive mass difference fixes the odd-mode sign. At equality
                # the same sign requires the larger spin first.
                limit = modes[max(s, t), min(s, t)]
                residual = [abs(x-y) for x, y in zip(values[2:], limit, strict=True)]
                delta = (m1-m2)/(m1+m2)
                errors.setdefault((s, t), []).append((delta, residual))
            for spins, pair in errors.items():
                (small, close), (large, far) = sorted(pair)
                # Allow a factor of two around linear decay at the sampled points.
                for k, (a, b) in enumerate(zip(close, far, strict=True)):
                    assert a <= 2 * (small / large) * b, (mapping, f, spins, carrier.MODES[k//2])


def test_hm_boundaries_mapped_amplitude_support():
    """Only the mode whose edge is crossed should switch off there."""
    from diffgw_core.constants import MSUN_SEC

    data = bounds.read(bounds.FIXTURE)
    for mapping in range(len(carrier.TRANSITIONS)):
        for i, (m1, m2, _, _) in enumerate(bounds.SUPPORT):
            prefix = f"support.{mapping}.{i}"
            exact = data[f"{prefix}.exact22"]
            assert exact[0] * ((m1+m2)*MSUN_SEC) == .2
            values, = bounds.channels(exact, deriv=False)
            assert all(values[2:4])  # (2,2) remains active at equality
            for j in range(len(carrier.MODES)):
                lo, hi = (data[f"{prefix}.{j}.{side}"] for side in (0, 1))
                assert lo[0] < hi[0]
                if j == 0:
                    assert lo[0] < exact[0] < hi[0]
                left, _ = bounds.channels(lo, deriv=True)
                right, tangent = bounds.channels(hi, deriv=True)
                off = 2*(j+1)
                assert all(left[off:off+2])
                assert right[off:off+2] == tangent[off:off+2] == (0j, 0j)
                assert [k for k in range(2, len(left)) if bool(left[k]) != bool(right[k])] == [off, off+1]
