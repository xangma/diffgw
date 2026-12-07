"""Exact TaylorF2 phase, gauge and extension obligations for the Lean kernel."""

from math import factorial

import sympy as sp

from diffgw_reference import taylorf2 as base
from diffgw_reference import taylorf2_aligned_spin as spin
from diffgw_reference import taylorf2_eccentric as eccentric
from diffgw_reference import taylorf2_hm as hm
from diffgw_reference import taylorf2_spin_quadrupole as quadrupole
from diffgw_reference import taylorf2_tidal as tidal
from scripts.lean_waveform_tools import Proof, term


PREAMBLE = "TaylorF2Family.lean"
_FIELD = "{K : Type} [Lean.Grind.Field K] [Lean.Grind.IsCharP K 0]"
_BASE_IDS = base.COMPONENT_IDS
_LOG_V = sp.Symbol("log_v")
_BASE_ATOMS = {base.ETA: "eta", sp.pi: "pi", sp.EulerGamma: "gamma",
               sp.log(2): "ln2", sp.log(3): "ln3", sp.log(6): "(ln2 + ln3)", _LOG_V: "lv", base.V: "v"}


def _phase_table(phase):
    """Identify actual (log-free, log v) coefficients in the normalized 3.5PN phase.

    Removing the standard prefactor and expanding logs assumes eta,v>0. The
    exporter rejects additional orders and nonlinear logarithms. Energy and
    flux, convolution, and comparison all reside on the Lean side.
    """
    bracket = phase * (sp.Integer(128) * base.ETA * base.V**5 / 3)
    bracket = sp.expand_log(bracket).expand().subs(sp.log(base.V), _LOG_V)
    polynomial = sp.Poly(bracket, base.V)
    if polynomial.degree() > 7:
        raise ValueError("phase exceeds the declared 3.5PN truncation")
    rows = []
    for order in range(8):
        logs = sp.Poly(polynomial.nth(order), _LOG_V)
        if logs.degree() > 1:
            raise ValueError("phase has a nonlinear logarithm through 3.5PN")
        rows.append((logs.nth(0), logs.nth(1)))
    return rows


def _base_proofs():
    table = _phase_table(base.phase_expr())
    result = []
    for order in range(8):
        name = f"TaylorF2Family.nonspinningBalance{order}"
        rows = "\n".join(
            f"    | {i} => ({term(a, _BASE_ATOMS)}, {term(b, _BASE_ATOMS)})"
            for i, (a, b) in enumerate(table[:order + 1]) if a != 0 or b != 0
        )
        declaration = f"""theorem {name} {_FIELD} (eta pi gamma ln2 lv : K) :
  let coeff : Nat → K × K := fun
{rows}
    | _ => (0, 0)
  TaylorF2Family.balanceAt {order} eta pi gamma ln2 lv coeff := by
  dsimp [TaylorF2Family.balanceAt, TaylorF2Family.productAt, TaylorF2Family.curvature,
        TaylorF2Family.logDerivative, TaylorF2Family.energy, TaylorF2Family.flux]
  <;> grind"""
        parts = [_BASE_IDS["intrinsic_phase"]]
        if order in (0, 2, 3, 4, 6, 7):
            parts.append(_BASE_IDS[f"phi{order}"])
        if order in (5, 6):
            parts.append(_BASE_IDS[f"phi{order}_log"])
        result.append(Proof(
            "TaylorF2", tuple(parts), name,
            f"Energy-flux balance of the actual intrinsic phase at relative v^{order}, "
            "Buonanno et al. (0907.0700v1) Eqs. (3.1–3.3, 3.14–3.18).",
            "Positive v and 0<eta<=1/4. The SPA curvature acts on formal log-polynomial coefficients.",
            declaration,
        ))

    # The differential balance law leaves the log-free 2.5PN term arbitrary.
    # Eq. (3.18) fixes (1+3 log(v/v_lso)); v_lso = 1/sqrt(6).
    a, b = table[5]
    shift = (base.paper_phase_expr() - base.phase_expr()) * (128 * base.ETA / 3)
    shift = sp.expand_log(shift).expand().subs(sp.log(base.V), _LOG_V)
    name = "TaylorF2Family.nonspinningPhaseGauge"
    declaration = f"""theorem {name} {_FIELD} (eta pi ln2 ln3 : K) :
  TaylorF2Family.phaseGauge {term(a, _BASE_ATOMS)} {term(b, _BASE_ATOMS)}
    {term(shift, _BASE_ATOMS)} ln2 ln3 := by
  unfold TaylorF2Family.phaseGauge
  grind"""
    result.append(Proof("TaylorF2", tuple(_BASE_IDS[key] for key in ("phi5", "phi5_log", "paper_phase")),
                        name, "Logarithm coefficient and complete paper-to-carrier gauge shift, "
                        "Buonanno Eq. (3.18) at v_lso=1/sqrt(6).",
                        "Positive v and eta with log(v_lso)=-(ln 2+ln 3)/2.", declaration))
    return result


_DELTA_ATOMS = {
    spin.DELTA: "delta", spin.CHI1: "chiA", spin.CHI2: "chiB", spin.V: "v", sp.log(spin.V): "lv", sp.pi: "pi",
    quadrupole.CQ1: "cqA", quadrupole.CQ2: "cqB", tidal.LAMBDA1: "lamA", tidal.LAMBDA2: "lamB",
}
_BINARY = "Positive masses, |delta|<1, v>0 and eta=(1-delta²)/4. The Newtonian phase prefactor is removed."


def _bracket(phase):
    """Remove the nonspinning background and its common normalization on the binary domain."""
    eta = (1 - spin.DELTA**2) / 4
    norm = 128 * eta * spin.V**5 / 3
    return term(sp.factor_terms(norm * (phase - base.phase_expr(spin.V, eta))), _DELTA_ATOMS)


def _proof(model, ids, name, scope, domain, binders, relation, tactic="grind"):
    name = "TaylorF2Family." + name
    declaration = f"theorem {name} {_FIELD} {binders} :\n  {relation} := by\n  {tactic}"
    return Proof(model, tuple(ids), name, scope, domain, declaration)


def _low_spin_proof():
    selected = ("SO3", "SS4", "SO5")
    bracket = _bracket(spin.phase_expr(terms=selected))
    return _proof(
        spin.SPEC_VERSION, (spin.COMPONENT_IDS[k] for k in (*selected, "SO5_log")),
        "alignedSpinThrough25PN",
        "Individual-body spin-orbit and spin-spin phase through 2.5PN, including its log, "
        "equals the independent symmetric-spin phase (Pratten et al. 2001.11412v1, Eqs. A15–A17).",
        _BINARY + " Aligned Kerr spins, lv=ln(v).", "(v delta chiA chiB lv : K)",
        f"{bracket} = TaylorF2Family.spinThrough25PN v delta chiA chiB lv",
        "unfold TaylorF2Family.spinThrough25PN\n  grind",
    )


def _spin_proof():
    bracket = _bracket(spin.phase_expr(terms=("SS7",)))
    return _proof(
        spin.SPEC_VERSION, (spin.COMPONENT_IDS["SS7"],), "alignedSpinSquaredBalance",
        "3.5PN quadratic-spin phase from binding energy and flux including the hereditary tail "
        "(Bohé et al. 1501.01529v1, Eqs. 3.33 and 4.14, and Messina & Nagar 1703.08107v4, Eqs. 23, 26).",
        _BINARY + " Aligned Kerr spins, flux to infinity.", "(v delta chiA chiB pi : K)",
        f"{bracket} = TaylorF2Family.spinSquaredPhase7 v delta chiA chiB pi",
        "dsimp [TaylorF2Family.spinSquaredPhase7, TaylorF2Family.massSpins, TaylorF2Family.spinSquaredBalance]\n  grind",
    )


def _higher_spin_proofs():
    # These specifications use mass-weighted individual spins or S,Σ. The
    # candidate phase is assembled in the distinct chi_s,chi_a basis.
    specs = (
        ("SO6", "spinOrbit3PN", "nagar6Phase true v delta chiA chiB pi",
         "Spin-odd projection of Nagar et al. 1812.07923v1, Eq. 46, isolating the 3PN spin-orbit tail.",
         "nagar6Phase, massSpins, nagar6", "(v delta chiA chiB pi : K)"),
        ("SS6", "spinSquared3PN", "nagar6Phase false v delta chiA chiB pi",
         "Spin-even projection of Nagar et al. 1812.07923v1, Eq. 46, isolating the 3PN spin-spin phase.",
         "nagar6Phase, massSpins, nagar6", "(v delta chiA chiB pi : K)"),
        ("SO7", "spinOrbit35PN", "nagarSO7Phase v delta chiA chiB",
         "The linear-in-spin 3.5PN part of Nagar et al. 1812.07923v1, Eq. 47.",
         "nagarSO7Phase, massSpins, nagarSO7", "(v delta chiA chiB : K)"),
        ("SSS7", "spinCubic35PN", "marsatCubicPhase v delta chiA chiB",
         "The second-harmonic Fourier phase from the Kerr orbital TaylorT2 cubic term "
         "in Marsat 1411.4118v1, Eqs. 6.20–6.21.",
         "marsatCubicPhase, cubicConversion, marsatCubic", "(v delta chiA chiB : K)"),
    )
    result = []
    for key, name, rhs, scope, definitions, binders in specs:
        expand = ", ".join("TaylorF2Family." + item for item in definitions.split(", "))
        bracket = _bracket(spin.phase_expr(terms=(key,)))
        result.append(_proof(
            spin.SPEC_VERSION, (spin.COMPONENT_IDS[key],), name, scope, _BINARY + " Aligned Kerr spins.",
            binders, f"{bracket} = TaylorF2Family.{rhs}", f"simp only [{expand}]\n  grind",
        ))
    return result


def _tidal_proofs():
    # The candidate composes individual-body polarizabilities. The specification
    # takes Wade's independent effective-coordinate route, and Damour's relative tail.
    result = []
    for key in ("T10", "T12", "T13"):
        bracket = _bracket(tidal.phase_expr(spin_terms=(), tidal_terms=(key,)))
        result.append(_proof(
            tidal.SPEC_VERSION, (tidal.COMPONENT_IDS[key],), "tidal" + key,
            f"{key} individual-body phase equals its effective-deformability form. "
            "Wade et al. 1402.5156v1, Eqs. 4–6 and A26, and Damour et al. 1203.4352v1, Eqs. B8–B12.",
            _BINARY + " Adiabatic quadrupolar tides.", "(v delta lamA lamB pi : K)",
            f"{bracket} = TaylorF2Family.tidalBracket {key[1:]} v delta lamA lamB pi",
            "dsimp [TaylorF2Family.tidalBracket, TaylorF2Family.effectiveTides]\n  grind",
        ))
    params = tidal.tidal_parameters()
    lam = term(params["lambda_tilde"], _DELTA_ATOMS)
    dlam = term(params["delta_lambda_tilde"], _DELTA_ATOMS)
    result.append(_proof(
        tidal.SPEC_VERSION, (tidal.COMPONENT_IDS[k] for k in ("lambda_tilde", "delta_lambda_tilde")),
        "effectiveTidalParameters",
        "The two reported effective deformabilities follow Wade et al. 1402.5156v1, Eqs. 5–6. "
        "This directly checks a second transcription of the published parameter definitions.",
        "Positive masses and dimensionless individual deformabilities. Wade orders the masses. "
        "The signed-delta extension relabels both bodies together.", "(delta lamA lamB : K)",
        f"({lam}, {dlam}) = TaylorF2Family.effectiveTides delta lamA lamB",
        "apply Prod.ext <;> dsimp [TaylorF2Family.effectiveTides] <;> grind",
    ))
    return result


def _quadrupole_proofs():
    # Nagar's paper gives the full phase, including Kerr self-spin. Multiply
    # by eta, remove its Kerr value, and compare in the common 3/128 normalization.
    binders = "(v delta chiA chiB cqA cqB pi : K)"
    result = []
    for key, order, eq in (("Q4", 4, 50), ("Q6", 6, 51), ("Q7_tail", 7, 52)):
        bracket = _bracket(quadrupole.phase_expr(spin_terms=(), tidal_terms=(), quad_terms=(key,)))
        result.append(_proof(
            quadrupole.SPEC_VERSION, (quadrupole.COMPONENT_IDS[key],), "finite" + key,
            f"{key} phase from the full quadrupolar phase with its Kerr value subtracted, "
            f"Nagar et al. 1812.07923v1, Eq. {eq}.", _BINARY + " Aligned spins.", binders,
            f"TaylorF2Family.nagarFinitePhase {order} v delta chiA chiB cqA cqB pi {bracket}",
            "dsimp [TaylorF2Family.nagarFinitePhase, TaylorF2Family.massSpins, TaylorF2Family.nagarFinite]\n  grind",
        ))
    # The published 3.5PN term contains the quadratic tail and the cubic
    # correction together. Comparing the sum also tests their phase powers.
    terms = ("Q7_tail", "Q7_cubic")
    bracket = _bracket(quadrupole.phase_expr(spin_terms=(), tidal_terms=(), quad_terms=terms))
    result.append(_proof(
        quadrupole.SPEC_VERSION, (quadrupole.COMPONENT_IDS[k] for k in terms), "finiteQuadrupole35PN",
        "The assembled cubic and hereditary terms equal an independent transcription of the "
        "per-body 3.5PN phase in Dietrich et al. 1905.06011v2, Eqs. 26–27.",
        _BINARY + " Aligned spins and C_Oc,A=C_Oc,B=1 with independent C_Q,A and C_Q,B.", binders,
        f"{bracket} = TaylorF2Family.finiteQuadrupolePhase7 v delta chiA chiB cqA cqB pi",
        "dsimp [TaylorF2Family.finiteQuadrupolePhase7, TaylorF2Family.finiteQuadrupole7]\n  grind",
    ))
    return result


def _eccentric_proof():
    # s = cube root(v), u = cube root(v0). A monomial s^j in the
    # normalized phase stands for s^(j-34) before multiplication by s^34.
    # d/d ln(v) = (s/3) d/ds. The Newtonian circular derivative supplies -5.
    s, u = sp.symbols("s u", positive=True)
    atoms = {s: "s", u: "u", eccentric.E0: "e0", eccentric.ETA: "eta"}
    phase = eccentric.phase_expr(2).subs({eccentric.V: s**3, eccentric.V0: u**3})
    poly = sp.Poly(sp.cancel(128 * eccentric.ETA * s**34 * phase / 3), s)
    if poly.degree() > 6:
        raise ValueError("eccentric phase contains powers beyond relative 1PN")
    clock = " + ".join(
        f"TaylorF2Family.eccClockTerm {j} {term(coeff, atoms)} 0 s 0"
        for (j,), coeff in poly.terms()
    )
    return _proof(
        "TaylorF2_Eccentric", (eccentric.COMPONENT_IDS["paper_phase"],), "eccentricClock1PN",
        "The derivative of the O(e0²) Fourier phase through relative 1PN gives the "
        "independently integrated time to coalescence (Moore et al. 1605.00304v2, Eqs. 4.19a–b, 6.26).",
        "s=v^(1/3)>0, u=v0^(1/3)>0, 0<eta<=1/4, fixed reference eccentricity and frequency. "
        "The common Newtonian time and s^-19 factors are removed. The catalog scope has q<=2 and 0<e0<=0.1.",
        "(s u e0 eta : K)",
        f"{clock} = TaylorF2Family.eccTimeThrough1PN s u e0 eta",
        "dsimp [TaylorF2Family.eccTimeThrough1PN, TaylorF2Family.eccTime, TaylorF2Family.eccentricClockIncrement, "
        "TaylorF2Family.eccClockTerm, TaylorF2Family.logDerivative]\n  grind",
    )


def _eccentric_high_order_proofs():
    # Use an inclusive evaluator at both adjacent truncations, so any error in
    # the phase normalization, mixed powers or selection affects the exported
    # increment. The independent clock coefficients live only in Lean.
    s, u = sp.symbols("s u", positive=True)
    ls, lu = sp.symbols("ls lu")
    atoms = {s: "s", u: "u", ls: "ls", lu: "lu", eccentric.E0: "e0", eccentric.ETA: "eta",
             sp.pi: "pi", sp.EulerGamma: "gamma", sp.log(2): "ln2", sp.log(3): "ln3"}
    wrt_s = {eccentric.V: s**3, eccentric.V0: u**3}
    result = []
    for order in (3, 4, 5, 6):
        phase = (eccentric.phase_expr(order) - eccentric.phase_expr(order-1)).subs(wrt_s)
        normalized = sp.expand_log(128 * eccentric.ETA * s**34 * phase / 3).expand()
        poly = sp.Poly(normalized.subs({sp.log(s): ls, sp.log(u): lu}), s)
        if poly.degree() > 3*order:
            raise ValueError("eccentric phase contains powers beyond the declared PN truncation")
        clock = []
        for (j,), coeff in poly.terms():
            log_coeffs = sp.Poly(coeff, ls)
            if log_coeffs.degree() > 1:
                raise ValueError("eccentric clock exporter expects at most one power of ln(v)")
            a, b = (term(log_coeffs.nth(i), atoms) for i in (0, 1))
            clock.append(f"TaylorF2Family.eccClockTerm {j} {a} {b} s ls")
        rhs = f"TaylorF2Family.eccTime {order} s u e0 eta pi gamma ln2 ln3 ls lu"
        result.append(_proof(
            "TaylorF2_Eccentric", (eccentric.COMPONENT_IDS["paper_phase"],), f"eccentricClockOrder{order}",
            f"Complete relative {order}/2 PN increment of the O(e0²) second-harmonic phase from "
            "the independently integrated TaylorT2 clock (Moore et al. 1605.00304v2, Eqs. 6.5b, 6.7a–b, 6.26).",
            "Positive s=v^(1/3), u=v0^(1/3), 0<eta<=1/4 and fixed e0,v0. ls and lu denote "
            "their natural logarithms. The common Newtonian time and s^-19 factors are removed. "
            "The catalog scope has q<=2 and 0<e0<=0.1.",
            "(s u e0 eta pi gamma ln2 ln3 ls lu : K)", " + ".join(clock) + " = " + rhs,
            "dsimp [TaylorF2Family.eccTime, TaylorF2Family.eccentricClockIncrement, "
            "TaylorF2Family.eccClockTerm, TaylorF2Family.logDerivative]\n  grind",
        ))
    return result


def _harmonic_proofs():
    atoms = {hm.DELTA: "delta", spin.V: "v", sp.sqrt(35): "(r5*r7)"}
    for prime, denominator in ((2, 6), (3, 6), (5, 2), (7, 2)):
        for numerator in range(1, denominator):
            atoms[sp.Integer(prime)**sp.Rational(numerator, denominator)] = f"(r{prime}^{numerator})"
    anchor = term(hm.amplitude_ratio(2, 2, v=spin.V), atoms)
    result = []
    for l, m in ((2, 1), (3, 1), (3, 2), (3, 3), (4, 2), (4, 3), (4, 4)):
        ratio = term(hm.amplitude_ratio(l, m, v=spin.V), atoms)
        parts = [hm.COMPONENT_IDS[f"ratio_{l}{m}"]]
        normalization = ""
        if (l, m) == (2, 1):
            parts.append(hm.COMPONENT_IDS["ratio_22"])
            normalization = f"{anchor} = (1 : K) ∧ "
        result.append(_proof(
            "TaylorF2_HM", parts, f"leadingMode{l}{m}",
            f"Signed leading carrier ratio for ({l},{m}) at observed frequency from "
            "Mishra et al. 1601.05588v1, Eqs. 11, 12a–h, against the "
            "Mezzasoma–Yunes 2203.15934v1, Eqs. 20–21, 30 construction.",
            "v>0, signed mass difference delta. r2,r3 are positive sixth roots of 2,3 and "
            "r5,r7 are positive square roots of 5,7 in the real leading carrier convention.",
            "(v delta r2 r3 r5 r7 : K) (_h2 : r2^6=2) (_h3 : r3^6=3)",
            f"{normalization}TaylorF2Family.leadingModeLaw {l} {m} v delta r2 r3 r5 r7 {ratio}",
            "dsimp [TaylorF2Family.leadingModeLaw, TaylorF2Family.mishraMode, TaylorF2Family.harmonicVelocity, "
            "TaylorF2Family.harmonicPrefactor]\n  grind",
        ))
    return result


def _projection_proofs():
    # Both helicities carry exp(-i m φ) after conjugation of the positive m
    # harmonic. Divide only by this known unit, the positive factorial
    # prefactor, and the fixed i in cross. No candidate harmonic normalizes
    # the other one, and the right side uses an independent finite sum.
    c, s = sp.symbols("c s", real=True)
    half_angles = {sp.cos(hm.IOTA/2): c, sp.sin(hm.IOTA/2): s}
    atoms = {c: "c", s: "s"}
    result = []
    for l, m in ((2, 2), (2, 1), (3, 1), (3, 2), (3, 3), (4, 2), (4, 3), (4, 4)):
        weights = (2*l+1)*factorial(l+m)*factorial(l-m)*factorial(l+2)*factorial(l-2)
        normalizer = 2*sp.sqrt(4*sp.pi/weights)*sp.exp(sp.I*m*hm.PHI0)
        plus, cross = hm.projection(l, m)
        p, x = (term((val*normalizer).xreplace(half_angles).expand(), atoms)
                for val in (plus, cross/sp.I))
        result.append(_proof(
            "TaylorF2_HM", (hm.COMPONENT_IDS[f"projection_{l}{m}"],), f"projection{l}{m}",
            f"Both signed ({l},±{m}) projection factors from García-Quirós et al. 2001.10914v1 "
            "Eqs. 2, 4–9 and the independent finite sum of Arun et al. 0810.5336v1, Eqs. 4.2–4.3.",
            "c=cos(iota/2), s=sin(iota/2), real iota and azimuth. The common positive "
            "harmonic normalization and exp(-i m phi0) are removed, as is i in the cross factor.",
            "(c s : K)",
            f"TaylorF2Family.projectionLaw {l} {m} c s {p} {x}",
            "dsimp [TaylorF2Family.projectionLaw, TaylorF2Family.reducedHarmonic, TaylorF2Family.wignerSum, "
            "TaylorF2Family.wignerTerm, TaylorF2Family.factorial]\n  grind",
        ))
    return result


def proofs():
    return [
        *_base_proofs(), _low_spin_proof(), _spin_proof(), *_higher_spin_proofs(),
        *_tidal_proofs(), *_quadrupole_proofs(), _eccentric_proof(),
        *_eccentric_high_order_proofs(), *_harmonic_proofs(), *_projection_proofs(),
    ]
