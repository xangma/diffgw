"""Solve the five constraints of the exported XAS inverse quartic."""

import mpmath as mp

from tests.lean_values import number, value


def amplitude(coefficients, f, lo, hi, equation="xas_carrier", *, derivative=None):
    terms = {f"c{i}": c for i, c in enumerate(coefficients)}
    return value(equation, f=f, lo=lo, hi=hi, k=1, wrt=derivative, **terms)


def _matrix(lo, hi):
    columns = []
    for i in range(5):
        unit = [int(i == j) for j in range(5)]
        columns.append([amplitude(unit, f, lo, hi, "xas_den4") for f in (lo, (lo+hi)/2, hi)] +
                       [amplitude(unit, f, lo, hi, "xas_den4", derivative="f") for f in (lo, hi)])
    return mp.matrix(columns).T


def coefficients(lo, hi, v1, d1, v2, v3, d3):
    lo, hi, v1, d1, v2, v3, d3 = map(number, (lo, hi, v1, d1, v2, v3, d3))
    # P(f) = 1/B(f). Interpolate its three values and two physical slopes.
    targets = mp.matrix([1/v1, 1/v2, 1/v3, -d1/v1**2, -d3/v3**2])
    return tuple(mp.lu_solve(_matrix(lo, hi), targets))


def midpoint_sensitivity(lo, hi, value):
    # The grid is fixed. Only the 1/B_mid datum changes in A dc = db.
    # Evaluating the constant-denominator carrier gives d(1/B_mid)/dB_mid.
    lo, hi = number(lo), number(hi)
    tangent = amplitude([value, 0, 0, 0, 0], lo, lo, hi, derivative="c0")
    return tuple(mp.lu_solve(_matrix(lo, hi), mp.matrix([0, tangent, 0, 0, 0])))
