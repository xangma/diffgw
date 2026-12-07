"""Independent symbolic reference for the low-eccentricity TaylorF2 phase.

The Lean specification transcribes Moore et al. (2016), Eq. (6.26),
arXiv:1605.00304v2. This module evaluates the exported rational expressions.
"""

from functools import lru_cache

import sympy as sp

from .lean_expressions import formula, numeric


V, V0, ETA, E0 = sp.symbols("v v0 eta e0", positive=True)
R = sp.Rational

SPEC_VERSION = "taylorf2-eccentric-nonspinning-e2-3pn/v1"
COMPONENT_IDS = {
    "paper_phase": "tf2.ecc.paper_phase.v1",
    "reference_phase": "tf2.ecc.reference_phase.v1",
    "polarizations": "tf2.ecc.polarizations.v1",
}
F0 = sp.Symbol("f0_ecc", positive=True)


@lru_cache(maxsize=1)
def pn_terms() -> dict[int, sp.Expr]:
    """Return individual relative-PN terms (twice the PN order as key)."""
    return {order: formula(f"ecc_increment_{order}", eta=ETA, v=V, v0=V0)
            for order in (0, 2, 3, 4, 5, 6)}


def phase_expr(ecc_order: int = 6) -> sp.Expr:
    """Eccentric term in the SPA phase; ``ecc_order`` is twice PN order."""
    if ecc_order not in (0, 2, 3, 4, 5, 6):
        raise ValueError("ecc_order must be one of 0, 2, 3, 4, 5, 6")
    bracket = sp.Add(*(term for order, term in pn_terms().items() if order <= ecc_order))
    return formula("ecc_normalization", eta=ETA, e0=E0, v=V, v0=V0) * bracket


@lru_cache(maxsize=6)
def _numerical_phase(ecc_order: int):
    return sp.lambdify((V, V0, ETA, E0), phase_expr(ecc_order), modules="mpmath")


def evaluate(frequency: float, mass1: float, mass2: float, e0: float,
             f0: float, ecc_order: int = 6, *, dps: int = 80):
    """Evaluate the paper's eccentric SPA term at positive frequencies in Hz."""
    import mpmath as mp

    if frequency <= 0 or f0 <= 0 or mass1 <= 0 or mass2 <= 0:
        raise ValueError("frequencies and component masses must be positive")
    # Only the unit conversion is shared with the frontend; coefficients are
    # derived from the cited paper above.
    from diffgw_core.constants import MSUN_SEC

    with mp.workdps(dps):
        m1, m2 = mp.mpf(str(mass1)), mp.mpf(str(mass2))
        m = (m1 + m2)*mp.mpf(str(MSUN_SEC))
        eta = m1*m2/(m1 + m2)**2
        v = mp.root(mp.pi*m*mp.mpf(str(frequency)), 3)
        v0 = mp.root(mp.pi*m*mp.mpf(str(f0)), 3)
        return _numerical_phase(ecc_order)(v, v0, eta, mp.mpf(str(e0)))


def anchored_phase(frequency: float, mass1: float, mass2: float, e0: float,
                   f0: float, f_ref: float, ecc_order: int = 6):
    """Project phase gauge: subtract the paper term at the waveform's f_ref."""
    return numeric("anchored_intrinsic", intrinsic=evaluate(frequency, mass1, mass2, e0, f0, ecc_order),
                   atReference=evaluate(f_ref, mass1, mass2, e0, f0, ecc_order))


@lru_cache(maxsize=1)
def waveform_expr() -> dict[str, sp.Expr]:
    """Compose the unchanged nonspinning TaylorF2 carrier with Eq. (6.26).

    This is the 3PN, order-e0², amplitude-off, explicit-reference-frequency
    slice. It deliberately has no spin or optional amplitude expression.
    """
    from diffgw_reference import taylorf2 as base

    carrier = base.waveform_expr(reference_frequency=True)
    v = (sp.pi * base.M_SEC * base.F)**R(1, 3)
    v0 = (sp.pi * base.M_SEC * F0)**R(1, 3)
    paper = phase_expr(6).subs({V: v, V0: v0, ETA: base.ETA})
    args = dict(intrinsic=paper, atReference=paper.subs(base.F, base.F_REF),
                plus=carrier["h_plus"], cross=carrier["h_cross"])
    return {
        "amplitude": carrier["amplitude"],
        "phase": carrier["phase"] + formula("anchored_intrinsic", **args),
        "h_plus": formula("eccentric_plus", **args),
        "h_cross": formula("eccentric_cross", **args),
    }


def evaluate_waveform(*, frequency, mass_seconds, eta, distance_seconds,
                      e0, f0_ecc, f_ref, inclination="0", tc="0", phic="0",
                      dps: int = 80) -> dict:
    """High-precision scalar waveform for the documented narrow slice.

    Inputs use the base reference's geometric seconds. The comparable-mass,
    low-eccentricity bound is explicit rather than inferred from native API
    acceptance. Frequencies must be positive and the caller must keep the
    sampled band in the slow-inspiral regime.
    """
    import mpmath as mp
    from diffgw_reference import taylorf2 as base

    if not (mp.mpf(str(e0)) > 0 and mp.mpf(str(e0)) <= mp.mpf("0.1")):
        raise ValueError("this reference requires 0 < e0 <= 0.1")
    if not (mp.mpf(str(eta)) >= mp.mpf(2) / 9):
        raise ValueError("this reference requires comparable masses (q <= 2)")
    if not (mp.mpf(str(frequency)) > 0 and mp.mpf(str(f0_ecc)) > 0
            and mp.mpf(str(f_ref)) > 0):
        raise ValueError("frequency, f0_ecc, and f_ref must be positive")
    values = {
        base.F: frequency, base.M_SEC: mass_seconds, base.ETA: eta,
        base.D_SEC: distance_seconds, base.IOTA: inclination,
        base.TC: tc, base.PHIC: phic, base.F_REF: f_ref,
        F0: f0_ecc, E0: e0,
    }
    return {name: base.evaluate(expr, values, dps=dps)
            for name, expr in waveform_expr().items()}
