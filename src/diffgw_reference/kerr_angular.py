"""Scalar angular projection oracle for spin weight -2.

Cook and Zalutskiy, arXiv:1410.7698v2, Eqs. (4), (48), (49)--(56),
specify the angular equation, spherical expansion and mirror symmetry.  The
spherical basis is the exported Lean Wigner sum for the qualified modes.
Spheroidal matrix elements are integrated with mpmath Gauss--Legendre quadrature.
"""

from functools import lru_cache

import mpmath as mp

from .lean_expressions import authority, numeric, numeric_partial


@lru_cache(None)
def _wigner_function(ell: int, m: int):
    if ell < 2 or abs(m) > ell:
        raise ValueError("Spin -2 harmonics require ell >= 2 and |m| <= ell")
    import sympy as sp
    from sympy.physics.wigner import wigner_d_small

    # SymPy's row is m'=2 and column is m for this convention.  In particular
    # d[2,1] is positive and d[3,3] is negative, fixing the mode phase.
    theta = sp.Symbol("theta", real=True)
    element = wigner_d_small(ell, theta)[ell - 2, ell - m]
    return sp.lambdify(theta, element, "mpmath")


def sympy_spherical_harmonic(ell: int, m: int, theta, phi=0):
    """Optional independent Wigner-d reference for cross-checks and extra modes."""
    return (mp.sqrt((2 * ell + 1) / (4 * mp.pi))
            * _wigner_function(ell, m)(theta) * mp.exp(1j * m * phi))


def spherical_harmonic(ell: int, m: int, theta, phi=0, *, derivative=None):
    """Unit-norm spin −2 harmonic or its exported theta/phi partial."""
    am = abs(m)
    key = f"basis_{ell}{am}"
    if ell >= max(2, am) and key in authority()["expressions"]:
        angles = dict(theta=mp.pi - theta if m < 0 else theta, phi=phi)
        if derivative is None:
            value = numeric(key, **angles)
        elif derivative in ("theta", "phi"):
            value = numeric_partial(key, derivative, **angles)
        else:
            raise ValueError(f"Unknown angular derivative {derivative!r}")
        if m >= 0:
            return value
        parity = (-1)**ell
        return (-parity if derivative == "theta" else parity) * mp.conj(value)
    if derivative is not None:
        raise ValueError(f"No Lean angular derivative for mode ({ell}, {m})")
    return sympy_spherical_harmonic(ell, m, theta, phi)


def _mirror_projection(positive, mirror):
    return (numeric("mirror_plus", positive=positive, mirror=mirror),
            numeric("mirror_cross", positive=positive, mirror=mirror))


def angular_entry(ell, diagonal, c, x1, x2):
    return numeric("angular_matrix", ell=ell, diagonal=int(diagonal), c=c, x1=x1, x2=x2)


def spherical_projection(ell: int, m: int, theta, phi, *, derivative=None):
    """Complex plus/cross coefficients of a positive-m and mirror pair."""
    return _project([(ell, 1)], m, theta, phi, derivative)


def _project(terms, m, theta, phi, derivative):
    # The reflected line of sight is (π−θ, φ).
    positive = mirror = 0
    for ell, coefficient in terms:
        positive += coefficient * spherical_harmonic(ell, m, theta, phi, derivative=derivative)
        mirror += coefficient * spherical_harmonic(ell, m, mp.pi - theta, phi, derivative=derivative)
    return _mirror_projection(positive, -mirror if derivative == "theta" else mirror)


@lru_cache(maxsize=16)
def angular_moments(m: int, ell_max: int, order: int, precision: int):
    """Quadrature matrices of x and x², indexed by the caller's binary precision."""
    with mp.workprec(precision):
        ell_min = max(2, abs(m))
        degrees = range(ell_min, ell_max + 1)
        size = len(degrees)
        nodes, weights = mp.gauss_quadrature(order, "legendre")
        basis = [[spherical_harmonic(j, m, mp.acos(x)) for j in degrees]
                 for x in nodes]
        x1, x2 = mp.matrix(size), mp.matrix(size)
        for a in range(size):
            for b in range(size):
                x1[a, b] = 2 * mp.pi * sum(
                    weights[k] * nodes[k] * mp.conj(basis[k][a]) * basis[k][b]
                    for k in range(order))
                x2[a, b] = 2 * mp.pi * sum(
                    weights[k] * nodes[k] ** 2 * mp.conj(basis[k][a]) * basis[k][b]
                    for k in range(order))

        return x1, x2


def spheroidal_coefficients(ell: int, m: int, c, *, ell_max=10, order=32):
    """Integrate the angular operator and follow its c=0 eigenvalue branch.

    Coefficients have unit Hermitian norm and a real-positive ell anchor.  The
    finite basis and quadrature order are explicit convergence controls.
    """
    ell_min = max(2, abs(m))
    if ell < ell_min or ell_max < ell + 3:
        raise ValueError("Require ell >= max(2, |m|) and ell_max >= ell+3")
    degrees = range(ell_min, ell_max + 1)
    size = len(degrees)
    x1, x2 = angular_moments(m, ell_max, order, mp.mp.prec)

    def operator(oblat):
        matrix = mp.matrix(size)
        for a, j in enumerate(degrees):
            for b in range(size):
                matrix[a, b] = angular_entry(j, a == b, oblat, x1[a, b], x2[a, b])
        return matrix

    previous = mp.mpc(ell * (ell + 1) - 2)
    for step in range(1, 9):
        values = mp.eig(operator(c * step / 8), left=False, right=False)
        previous = min(values, key=lambda value: abs(value - previous))
    values, vectors = mp.eig(operator(c), left=False, right=True)
    index = min(range(size), key=lambda k: abs(values[k] - previous))
    coefficients = [vectors[k, index] for k in range(size)]
    norm = mp.sqrt(sum(abs(value) ** 2 for value in coefficients))
    coefficients = [value / norm for value in coefficients]
    anchor = coefficients[ell - ell_min]
    coefficients = [value * mp.conj(anchor) / abs(anchor)
                    for value in coefficients]
    return values[index], coefficients


def spheroidal_coefficient_derivative(ell: int, m: int, c, eigenvalue, coefficients, *, order=32):
    """Differentiate a simple Galerkin eigenpair along Re(c) at fixed Im(c).

    Lean gives the partials of (A−λ I)b and bᴴb. The real system appends
    the unit-norm condition and fixes the imaginary part of the selected anchor.
    """
    ell_min = max(2, abs(m))
    size = len(coefficients)
    anchor = ell - ell_min
    if not 0 <= anchor < size or not coefficients[anchor]:
        raise ValueError("The selected ell must have a nonzero anchor in the supplied expansion")
    x1, x2 = angular_moments(m, ell_min + size - 1, order, mp.mp.prec)
    system, rhs = mp.matrix(2 * size + 2), mp.matrix(2 * size + 2, 1)
    for j in range(size):
        row = 2 * j
        dc = d_eigenvalue = 0
        columns = []
        for k, b in enumerate(coefficients):
            inputs = dict(ell=ell_min + j, diagonal=int(j == k), c=c, x1=x1[j, k], x2=x2[j, k],
                          eigenvalue=eigenvalue, coefficient=b)
            columns.append(numeric_partial("kerr_eigen_term", "coefficient", **inputs))
            d_eigenvalue += numeric_partial("kerr_eigen_term", "eigenvalue", **inputs)
            dc += numeric_partial("kerr_eigen_term", "c", **inputs)
        # Each complex Jacobian entry acts on the real and imaginary columns.
        for k, z in enumerate([*columns, d_eigenvalue]):
            col = 2 * k
            system[row, col], system[row, col + 1] = mp.re(z), -mp.im(z)
            system[row + 1, col], system[row + 1, col + 1] = mp.im(z), mp.re(z)
        rhs[row], rhs[row + 1] = -mp.re(dc), -mp.im(dc)
    norm_row = 2 * size
    for k, b in enumerate(coefficients):
        for i, part in enumerate(("re", "im")):
            system[norm_row, 2*k + i] = numeric_partial(
                "kerr_norm_term", part, re=mp.re(b), im=mp.im(b))
    system[norm_row + 1, 2*anchor + 1] = 1
    tangent = mp.lu_solve(system, rhs)
    values = [mp.mpc(tangent[2*k], tangent[2*k + 1]) for k in range(size + 1)]
    return values[-1], values[:-1]


def spheroidal_harmonic(ell: int, m: int, c, theta, phi=0, **kwargs):
    """Evaluate the quadrature Galerkin eigenfunction at one sky angle."""
    _, coefficients = spheroidal_coefficients(ell, m, c, **kwargs)
    return sum(coef * spherical_harmonic(j, m, theta, phi)
               for j, coef in zip(range(max(2, abs(m)),
                                        kwargs.get("ell_max", 10) + 1), coefficients))


def spheroidal_projection(ell: int, m: int, c, theta, phi, *, derivative=None, ell_max=10, order=32):
    """Mirror projection, with optional theta, phi or fixed-Im(c) real-c derivative."""
    if derivative not in (None, "theta", "phi", "c"):
        raise ValueError(f"Unknown spheroidal projection derivative {derivative!r}")
    eigenvalue, coefficients = spheroidal_coefficients(ell, m, c, ell_max=ell_max, order=order)
    if derivative == "c":
        _, tangent = spheroidal_coefficient_derivative(ell, m, c, eigenvalue, coefficients, order=order)
        return projection_from_coefficients(ell, m, tangent, theta, phi)
    return projection_from_coefficients(ell, m, coefficients, theta, phi, derivative=derivative)


def projection_from_coefficients(ell: int, m: int, coefficients, theta, phi, *, derivative=None):
    """Project a supplied spherical expansion or its theta/phi partial."""
    return _project(enumerate(coefficients, start=max(2, abs(m))), m, theta, phi, derivative)
