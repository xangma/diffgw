"""Independent nonspinning energy-balance check of TaylorF2's intrinsic phase."""

import pytest

sp = pytest.importorskip("sympy")
from diffgw_reference import taylorf2


def energy_and_flux(v, eta):
    """Buonanno et al., arXiv:0907.0700v1, Eqs. (3.1) and (3.2). E is per unit total mass."""
    r = sp.Rational
    pi = sp.pi
    energy = -eta * v**2 / 2 * (
        1 - (r(3, 4) + eta / 12) * v**2
        - (r(27, 8) - r(19, 8) * eta + eta**2 / 24) * v**4
        - (r(675, 64) - (r(34445, 576) - r(205, 96) * pi**2) * eta
           + r(155, 96) * eta**2 + r(35, 5184) * eta**3) * v**6
    )
    flux = r(32, 5) * eta**2 * v**10 * (
        1 - (r(1247, 336) + r(35, 12) * eta) * v**2 + 4 * pi * v**3
        - (r(44711, 9072) - r(9271, 504) * eta - r(65, 18) * eta**2) * v**4
        - (r(8191, 672) + r(583, 24) * eta) * pi * v**5
        + (r(6643739519, 69854400) + r(16, 3) * pi**2 - r(1712, 105) * sp.EulerGamma
           + (r(41, 48) * pi**2 - r(134543, 7776)) * eta - r(94403, 3024) * eta**2
           - r(775, 324) * eta**3 - r(856, 105) * sp.log(16 * v**2)) * v**6
        - (r(16285, 504) - r(214745, 1728) * eta - r(193385, 3024) * eta**2) * pi * v**7
    )
    return energy, flux


def phase_balance_residual(phase, v, eta):
    energy, flux = energy_and_flux(v, eta)
    # Stationary phase gives t/M = (dPsi/dv)/(6v²). Balance gives (dt/dv)/M = -E'/flux.
    clock_derivative = sp.diff(sp.diff(phase, v) / (6 * v**2), v)
    residual = (flux * clock_derivative + sp.diff(energy, v)) / (eta * v)
    # For v>0, split the logarithms and count log(v) with its own PN coefficient.
    expanded = sp.expand_log(residual).expand().subs(sp.log(v), sp.Symbol("log_v"))
    return sp.Poly(expanded, v)


def test_nonspinning_phase_curvature_through_3p5pn():
    v, eta = sp.symbols("v eta", positive=True)
    phase = taylorf2.phase_expr(v, eta)
    residual = phase_balance_residual(phase, v, eta)
    assert [residual.nth(k) for k in range(8)] == [0] * 8


def test_balance_detects_changed_1pn_coefficient():
    v, eta = sp.symbols("v eta", positive=True)
    offset = sp.Rational(1, 756)
    phase = taylorf2.phase_expr(v, eta) + sp.Rational(3, 128) * offset / (eta * v**3)
    assert phase_balance_residual(phase, v, eta).nth(2) == sp.Rational(1, 1680)
