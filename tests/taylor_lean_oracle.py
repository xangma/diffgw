"""Evaluate Lean-exported Taylor equations independently of the scalar implementation.

The versioned authority supplies the carrier expressions. TaylorTestOracle.lean
exports the elaborated individual-body coefficient functions and finite Wigner
sums for arbitrary physical inputs. Both exports are rebuilt by the Lean CI job.
SymPy binds scalar value expressions. Numerical gradients evaluate the packaged
Lean directional derivatives at physical inputs.
"""

from functools import cache

import mpmath as mp
import sympy as sp

from diffgw_core.constants import MSUN_SEC
from tests.taylor_lean_data import ARITHMETIC, interpret, trees


V, ETA, F, M, D, REF = sp.symbols("v eta f M_sec D_sec f_ref", positive=True)
IOTA, TC, PHIC, PHI0, DELTA, CHI1, CHI2, L1, L2, Q1, Q2 = sp.symbols(
    "iota tc phic phi0 delta chi1 chi2 lambda1 lambda2 C_Q1 C_Q2", real=True)
SPIN = ("SO3", "SS4", "SO5", "SO5_log", "SO6", "SS6", "SO7", "SS7", "SSS7")
TIDES = ("T10", "T12", "T13")
QUADS = ("Q4", "Q6", "Q7_tail", "Q7_cubic")
PN = ("phi0", "phi2", "phi3", "phi4", "phi5", "phi5_log", "phi6", "phi6_log", "phi7")
CONSTANTS = {"pi": sp.pi, "gamma": sp.EulerGamma, "i": sp.I}
OPERATIONS = ARITHMETIC | {"cos": sp.cos, "sin": sp.sin, "exp": sp.exp, "log": sp.log}


@cache
def _template(name):
    variables = {}

    def symbol(node):
        if node in CONSTANTS:
            return CONSTANTS[node]
        if node not in variables:
            variables[node] = sp.Dummy(node)
        return variables[node]

    expr = interpret(name, sp.Integer, symbol, lambda x, n, d: x**sp.Rational(n, d), OPERATIONS)
    return expr, variables


def formula(name, **bindings):
    expression, variables = _template(name)
    return expression.xreplace({symbol: sp.sympify(bindings[key]) for key, symbol in variables.items()})


@cache
def _evaluator(expr):
    variables = tuple(sorted(expr.free_symbols, key=str))
    return variables, sp.lambdify(variables, expr, "mpmath", cse=True, docstring_limit=0)


def evaluate(expr, bindings, *, dps=80):
    variables, fn = _evaluator(expr)
    with mp.workdps(dps):
        def number(x):
            if hasattr(x, "numerator") and hasattr(x, "denominator"):
                return mp.mpf(int(x.numerator))/int(x.denominator)
            if isinstance(x, sp.Basic):
                return mp.mpf(str(x.evalf(dps)))
            return mp.mpf(str(x))
        return fn(*(number(bindings[key]) for key in variables))


@cache
def corrections():
    inputs = dict(delta=DELTA, chi1=CHI1, chi2=CHI2, lambda1=L1, lambda2=L2, cq1=Q1, cq2=Q2)
    return {k: sp.factor(formula(k, **inputs)) for k in (*SPIN, *TIDES, *QUADS, "lambda_tilde", "delta_lambda_tilde")}


def _selected(spin, tides, quads):
    on = set((*spin, *tides, *quads))
    if "SO5" in on:
        on.add("SO5_log")
    return {k: (v if k in on else 0) for k, v in corrections().items()}


def eta(family):
    return ETA if family == "circular" else formula("eta_from_delta", delta=DELTA)


@cache
def coefficients(family="circular", spin=(), tides=(), quads=()):
    background = {name: formula(name, eta=eta(family)) for name in PN}
    if family == "circular":
        return background
    inputs = background | _selected(spin, tides, quads)
    result = dict(background)
    for slot in (key.removeprefix("slot_") for key in trees() if key.startswith("slot_")):
        result[slot] = result.get(slot, 0) + formula("slot_" + slot, **inputs)
    return result


@cache
def intrinsic(family="circular", spin=(), tides=(), quads=()):
    e = eta(family)
    background = formula("intrinsic_phase", eta=e, v=V, **{key: formula(key, eta=e) for key in PN})
    if family == "circular":
        return background
    terms = _selected(spin, tides, quads)
    for form in {"spin": ("aligned_intrinsic",), "tidal": ("aligned_intrinsic", "tidal_intrinsic"),
                 "quad": ("aligned_intrinsic", "tidal_intrinsic", "quadrupole_intrinsic")}[family]:
        background = formula(form, eta=e, v=V, background=background, **terms)
    return background


def velocity(f):
    return formula("velocity", mass=M, f=f)


@cache
def waveform(family="circular", anchored=False, spin=(), tides=(), quads=()):
    phase_v = intrinsic(family, spin, tides, quads)
    amplitude = formula("amplitude", eta=eta(family), mass=M, distance=D, f=F)
    phase = formula("reference_phase" if anchored else "coalescence_phase",
                    intrinsic=phase_v.subs(V, velocity(F)), atReference=phase_v.subs(V, velocity(REF)),
                    tc=TC, f=F, phic=PHIC)
    args = dict(amplitude=amplitude, phase=phase, inclination=IOTA)
    return {"amplitude": amplitude, "phase": phase,
            "h_plus": formula("plus", **args), "h_cross": formula("cross", **args)}


@cache
def projection(l, m):
    tag = f"{l}{m}"
    angles = dict(c=formula("half_cos", inclination=IOTA), s=formula("half_sin", inclination=IOTA))
    factor = formula("angular"+tag, phi0=PHI0)
    plus = formula("wigner_plus", factor=factor, weight=formula("plus"+tag, **angles))
    cross = formula("wigner_cross", factor=factor, weight=formula("cross"+tag, **angles))
    return plus, cross


@cache
def amplitude_ratio(l, m):
    roots = {f"r{n}": formula(f"root{n}") for n in (2, 3, 5, 7)}
    return formula(f"ratio{l}{m}", v=velocity(F), delta=DELTA, **roots)


@cache
def mode_expr(l, m, anchored, spin):
    base = waveform("spin", anchored, spin)
    phase22 = base["phase"].subs({F: formula("harmonic_frequency", f=F, m=m),
                                  REF: formula("harmonic_frequency", f=REF, m=m)}, simultaneous=True)
    phase = formula("mode_phase", m=m, phase22=phase22)
    ratio = amplitude_ratio(l, m)
    amplitude = formula("mode_amplitude", amplitude22=base["amplitude"], ratio=ratio)
    plus, cross = projection(l, m)
    args = dict(amplitude=amplitude, phase=phase, plusWeight=plus, crossWeight=cross)
    return {"amplitude": amplitude, "phase": phase,
            "h_plus": formula("mode_plus", **args), "h_cross": formula("mode_cross", **args)}


def eccentric_phase(f, m1, m2, e0, epoch, order=6):
    with mp.workdps(80):
        m1, m2 = map(lambda x: sp.Rational(str(x)), (m1,m2))
        inputs = {M: (m1+m2)*sp.Rational(str(MSUN_SEC)), ETA: m1*m2/(m1+m2)**2}
        term = formula(f"ecc_phase_{order}", eta=ETA, v=velocity(F), v0=velocity(REF), e0=sp.Rational(str(e0)))
        return evaluate(term, {**inputs, F:f, REF:epoch})


def eccentric_shift(f, m1, m2, e0, epoch, ref, order=6):
    with mp.workdps(80):
        value = eccentric_phase(f, m1, m2, e0, epoch, order)
        at_ref = eccentric_phase(ref, m1, m2, e0, epoch, order)
        return evaluate(formula("anchored_intrinsic", intrinsic=V, atReference=REF), {V:value, REF:at_ref})


def eccentric_waveform(*, frequency, mass_seconds, eta, distance_seconds, e0, f0_ecc, f_ref,
                       inclination=0, phic=0, tc=0):
    e, epoch = sp.symbols("e epoch", positive=True)
    term = formula("ecc_phase_6", v=velocity(F), v0=velocity(epoch), eta=ETA, e0=e)
    wave = waveform(anchored=True)
    args = dict(plus=wave["h_plus"], cross=wave["h_cross"], intrinsic=term, atReference=term.subs(F, REF))
    inputs = {M:mass_seconds, D:distance_seconds, ETA:eta, F:frequency, REF:f_ref, e:e0, epoch:f0_ecc,
              IOTA:inclination, PHIC:phic, TC:tc}
    return {key: evaluate(formula(name, **args), inputs)
            for key, name in (("h_plus","eccentric_plus"), ("h_cross","eccentric_cross"))}
