"""Scalar 220 Kerr QNM reference from Cook--Zalutskiy (2014), Eqs. 23--43.

This intentionally uses mpmath and the n=0 Pincherle continued fraction with
a zero tail, rather than the production solver's inverted, asymptotic-tail
fraction. Angular matrix elements come from independent Wigner-d quadrature.
Only moderate prograde spins are in scope; depth and basis convergence must be
checked by callers.
"""

import mpmath as mp

from diffgw_reference.kerr_angular import angular_entry, angular_moments, spheroidal_coefficient_derivative
from diffgw_reference.lean_expressions import numeric, numeric_direction


def _radial_fraction(inputs, depth, directions):
    """Evaluate the zero-tail fraction and its requested Lean differentials."""
    coefficients = {f"d{k}": numeric(f"radial_d{k}", **inputs) for k in range(5)}
    coefficient_slopes = [
        {key: numeric_direction("radial_" + key, inputs, seed) for key in coefficients}
        for seed in directions
    ]
    ratio = mp.mpc(0)
    slopes = [mp.mpc(0)] * len(directions)
    for n in range(depth, 0, -1):
        step = dict(coefficients, n=n, ratio=ratio)
        slopes = [numeric_direction("radial_step", step, dict(seed, ratio=slope))
                  for seed, slope in zip(coefficient_slopes, slopes)]
        ratio = numeric("radial_step", **step)
    final = dict(coefficients, ratio=ratio)
    return numeric("radial_finish", **final), tuple(
        numeric_direction("radial_finish", final, dict(seed, ratio=slope))
        for seed, slope in zip(coefficient_slopes, slopes))


class ScalarQNM220:
    """Solve the fundamental positive-frequency spin -2, (ell,m)=(2,2) mode."""

    def __init__(self, *, ell_max=8, order=32, dps=35):
        if ell_max < 5 or order < 2 * ell_max + 2:
            raise ValueError("Angular basis or quadrature is too small")
        self.ell_max = ell_max
        self.order = order
        self.dps = dps
        with mp.workdps(dps):
            x1, x2 = angular_moments(2, ell_max, order, mp.mp.prec)
            self.x1, self.x2 = x1.copy(), x2.copy()

    def _angular(self, c, *, with_slope):
        if c == 0 and not with_slope:
            return mp.mpc(4), None
        size = self.ell_max - 1
        matrix = mp.matrix(size)
        for i in range(size):
            for j in range(size):
                matrix[i, j] = angular_entry(i + 2, i == j, c, self.x1[i, j], self.x2[i, j])
        if with_slope:
            values, vectors = mp.eig(matrix, left=False, right=True)
        else:
            values = mp.eig(matrix, left=False, right=False)
        index = min(range(size), key=lambda k: abs(values[k] - 4))
        if not with_slope:
            return values[index], None
        b = vectors[:, index]
        b = b * (mp.conj(b[0]) / (abs(b[0]) * mp.norm(b)))
        slope, _ = spheroidal_coefficient_derivative(2, 2, c, values[index], list(b), order=self.order)
        return values[index], slope

    def angular_eigenvalue(self, c):
        """Return A(c), selected by proximity to the isolated A(0)=4 branch."""
        with mp.workdps(self.dps):
            return self._angular(c, with_slope=False)[0]

    def _radial(self, spin, omega, depth, *, with_slopes):
        if not 0 <= spin < 1 or depth < 20:
            raise ValueError("Require 0 <= spin < 1 and depth >= 20")
        with mp.workdps(self.dps):
            point = dict(a=mp.mpf(spin), omega=mp.mpc(omega))
            c = numeric("kerr_oblateness", **point)
            angular, angular_c = self._angular(c, with_slope=with_slopes)
            directions = []
            if with_slopes:
                # The simple eigenvalue is locally holomorphic, even though b's
                # unit-norm, positive-anchor gauge is real. A_c therefore acts on complex dc.
                for axis in ("a", "omega"):
                    dc = numeric_direction("kerr_oblateness", point, {axis: 1})
                    d_angular = numeric("kerr_angular_change", angularC=angular_c, dc=dc)
                    directions.append({axis: 1, "angular": d_angular})
            return _radial_fraction(dict(point, angular=angular), depth, directions)

    def radial_residual(self, spin, omega, *, depth=400):
        """Evaluate Eq. 42 using Eq. 39 backward from the zero tail at depth."""
        return self._radial(spin, omega, depth, with_slopes=False)[0]

    def radial_partials(self, spin, omega, *, depth=400):
        """Return (R_a, R_omega), including the angular response through c=a omega."""
        return self._radial(spin, omega, depth, with_slopes=True)[1]

    def spin_derivative(self, spin, omega, *, depth=400):
        """Return dω/da at the supplied simple zero of the finite radial residual."""
        with mp.workdps(self.dps):
            radial_a, radial_w = self.radial_partials(spin, omega, depth=depth)
            return numeric("kerr_root_slope", residualSpin=radial_a, residualOmega=radial_w)

    def root(self, spin, *, depth=400, seed=0.4-0.09j):
        """Find the 220 root near a continued fundamental-mode seed."""
        with mp.workdps(self.dps):
            solution = mp.findroot(
                lambda w: self.radial_residual(spin, w, depth=depth),
                (mp.mpc(seed), mp.mpc(seed) + mp.mpc('0.002', '-0.001')),
                tol=mp.mpf('1e-25'), maxsteps=35)
            c = numeric("kerr_oblateness", a=mp.mpf(spin), omega=solution)
            return solution, self.angular_eigenvalue(c)
