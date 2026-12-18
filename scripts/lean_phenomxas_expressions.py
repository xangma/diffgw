"""Reflect the paper-based Lean Float expressions needed on continuous IMRPhenomXAS grids.

Only check_vectors starts Lean. The ordinary path interprets the archived arithmetic
and its Lean-generated smooth partial derivatives using ordinary binary64 math.
"""

from functools import lru_cache
import json
import math
import operator
from pathlib import Path
import subprocess

from scripts.phenom_test_vectors import check, read, unique_rows

FORMAL = Path(__file__).resolve().parents[1] / "formal"


def _exports():
    """Each request is a specialization of a checked Lean declaration."""
    def vec(tag, n):
        return "#v[" + ",".join(f"{tag}{j}" for j in range(n)) + "]"
    for name, terms, lengths, output in [
        ("ampPNCoefficients", "e d x y", (), 7),
        ("ampPN", "f e d x y", (), 1),
        ("ampPseudoPN", "f e d x y", (3,), 1),
        ("ampResidual", "f", (3,), 1),
        ("ringAmp", "f rd damp width lam a", (), 1),
        ("peakStationary", "rd damp width lam", (), 1),
        ("peakPrinted", "rd damp width lam", (), 1),
        ("phasePNCoefficients", "f e d s a", (), 8),
        ("phasePN", "f e d s a", (), 1),
        ("spinTail", "f e d s a", (), 1),
        ("phasePseudoPN", "f e", (5,), 1),
        ("sigmaFitScale", "x", (), 1),
        ("inspJoin", "f e pn dp mid dm", (3,), 2),
        ("ringPhase", "f e rd damp a", (5,), 2),
        ("ringPhaseGrid", "low rd damp", (), 5),
        ("ringFitValues", "v4 d12 d24 d34 d54", (), 5),
        ("printedIntermediate", "f e rd damp ca", (5,), 2),
        ("carrierIntermediate", "f e rd damp ca", (5,), 2),
        ("intermediateGrid", "low high", (), 5),
        ("intermediateFitValues", "v4 d2 direct d3 d43", (), 3),
        ("spaScale", "f m dist e", (), 1),
    ]:
        params = terms + "".join(" " + " ".join(f"k{i}" for i in range(n)) for n in lengths)
        applied = f"{name} {terms}" + "".join(" " + vec("k", n) for n in lengths)
        for i in range(output):
            key, expr = (name, applied) if output == 1 else (f"{name}_{i}", f"({applied})[{i}]")
            yield key, params, expr
    for name, param, vector in [
        ("amplitudeGrid", "meco isco", "ampCollocation meco isco true #v[0,0,0]"),
        ("inspiralGrid", "meco", "inspCollocation meco true #v[0,0,0,0]"),
    ]:
        for i in range(3 if name == "amplitudeGrid" else 4):
            yield f"{name}_{i}", param, f"({vector}).1[{i}]"
    for i in range(4):
        yield f"inspiralConstraint_{i}", "meco k0 k1 k2 k3", f"(inspCollocation meco true #v[k0,k1,k2,k3]).2[{i}]"
    yield "inspiralBoundary", "f e d x y k0 k1 k2", "boundaryAmplitude f (ampPseudoPN f e d x y #v[k0,k1,k2])"
    yield "ringBoundary", "f rd damp width lam a", "boundaryAmplitude f (ringAmp f rd damp width lam a)"
    yield "isco", "a s", "PhenomTestXAS.isco a s"
    yield "quartic", "f lo hi k0 k1 k2 k3 k4", "PhenomTestXAS.intermediateAmp f lo hi k0 k1 k2 k3 k4"
    yield "timeOrigin", "e s dc d", "PhenomTestXAS.timeOrigin e s dc d"
    for ref in (True, False):
        option = "(some (ref,fr))" if ref else "none"
        yield (
            "phaseRef" if ref else "phaseZero",
            "raw ref fr f shift tc phic",
            f"phaseAdapter raw {option} f shift tc phic",
        )
    for i, field in enumerate((".1.1", ".1.2", ".2.1", ".2.2")):
        yield f"pol_{i}", "a psi inc", f"(polarizations a psi inc){field}"
        for label, mode in (
            ("distance_mpc", "distance"),
            ("inclination", "inclination"),
            ("tc", "time"),
            ("phic", "orbital"),
        ):
            yield f"{label}_{i}", "f dist a psi inc", f"(extrinsic .{mode} f dist a psi inc){field}"
        yield (
            f"frequency_{i}",
            "f m eta dist a da dp shift tc psi inc",
            f"(frequencyTangent f m eta dist a da dp shift tc psi inc){field}",
        )
        yield (
            f"mass_{i}",
            "f fr m e dist a da dp refp shift psi inc",
            f"(massTangent f fr m e dist a da dp refp shift psi inc).1{field}",
        )
    yield (
        "mass_4",
        "f fr m e dist a da dp refp shift psi inc",
        "(massTangent f fr m e dist a da dp refp shift psi inc).2",
    )
    scalars = "h f fr m dist inc tc phic"
    inputs = ("e", "amp", "raw", "ref", "shift")
    params = scalars + " " + " ".join(f"{s}{i}" for s in inputs for i in range(3))
    sampled = "sampleIntrinsic " + scalars + " " + " ".join(vec(s, 3) for s in inputs)
    for i in range(5):
        yield f"sampleIntrinsic_{i}", params, f"({sampled}).get ⟨{i}, by change {i} < 5; decide⟩"


def _intern(row):
    """Store common subexpressions once across the value and all partials."""
    nodes, indices = [], {}

    def intern(expr):
        if isinstance(expr, list):
            op, *values = expr
            if op == "decimal":
                node = (op, *values)
            else:
                node = (op, *(intern(child) for child in values))
        else:
            node = expr
        if node not in indices:
            indices[node] = len(nodes)
            nodes.append(list(node) if isinstance(node, tuple) else node)
        return indices[node]

    result = intern(row["value"])
    partials = {var: intern(row["partials"][var]) for var in row["parameters"]}
    return dict(params=row["parameters"], value=result, partials=partials, nodes=nodes)


def _produce():
    calculus = (FORMAL / "ExpressionDerivative.lean").read_text()
    src = (FORMAL / "PhenomTestExpressions.lean").read_text().removeprefix("import ExpressionDerivative\n")
    source = (FORMAL / "PhenomXASHMAuthority.lean").read_text().removeprefix("import Lean\n")
    code = [calculus, src, source, "open PhenomXASHMAuthority", "set_option linter.unusedVariables false"]
    for key, params, expr in _exports():
        code.append(f"#phenom_formula {key} := fun ({params} : Float) => {expr}")
    toolchain = (FORMAL / "lean-toolchain").read_text().strip()
    run = subprocess.run(
        ["elan", "run", toolchain, "lean", "-DwarningAsError=true", "--stdin"],
        cwd=FORMAL,
        input="\n".join(code),
        text=True,
        capture_output=True,
    )
    if run.returncode:
        raise RuntimeError(
            "\n".join(line for line in (run.stdout + run.stderr).splitlines() if not line.startswith("{"))
        )
    values = [json.loads(line) for line in run.stdout.splitlines()]
    data = unique_rows((v["key"], _intern(v)) for v in values)
    if set(data) != {key for key, _, _ in _exports()}:
        raise ValueError("incomplete Lean PhenomXAS expression export")
    return data


def check_vectors(*, write=False):
    check("phenomxas_expressions", _produce, write)


@lru_cache(maxsize=1)
def _data():
    return read("phenomxas_expressions")


_UNARY = {
    "neg": operator.neg,
    "sqrt": math.sqrt,
    "atan": math.atan,
    "sin": math.sin,
    "cos": math.cos,
    "exp": math.exp,
    "log": math.log,
    "abs": abs,
}
_BINARY = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv, "pow": math.pow}


@lru_cache(maxsize=None)
def _compile(name, derivative, symbolic=False):
    """Prepare only the operations reachable from the requested output."""
    unary, binary, number = _UNARY, _BINARY, float
    if symbolic:
        import sympy as sp

        unary = {**{k: getattr(sp, k) for k in ("sqrt", "atan", "sin", "cos", "exp", "log")},
                 "neg": operator.neg, "abs": sp.Abs}
        binary, number = {**_BINARY, "pow": operator.pow}, sp.Rational
    row = _data()[name]
    nodes = row["nodes"]
    params = row["params"]
    output = row["value"] if derivative is None else row["partials"][derivative]
    visited = set()
    plan = []

    def visit(idx):
        if idx in visited:
            return
        visited.add(idx)
        term = nodes[idx]
        if isinstance(term, str):
            arg = params.index(term)
            def op(slots, args, arg=arg):
                return args[arg]
        elif isinstance(term, int) or term[0] == "decimal":
            if isinstance(term, int):
                literal = number(term)
            else:
                literal = number(f"{term[1]}e{term[2]}")
            def op(slots, args, literal=literal):
                return literal
        else:
            symbol, *inputs = term
            for i in inputs:
                visit(i)
            if symbol in unary:
                (i,) = inputs
                fn = unary[symbol]
                def op(slots, args, i=i, fn=fn):
                    return fn(slots[i])
            else:
                i, j = inputs
                fn = binary[symbol]
                def op(slots, args, i=i, j=j, fn=fn):
                    return fn(slots[i], slots[j])
        plan.append((idx, op))

    visit(output)

    def execute(*args):
        if len(args) != len(params):
            raise TypeError(f"{name} expects {len(params)} arguments")
        slots = [0.0] * len(nodes)
        for idx, operation in plan:
            slots[idx] = operation(slots, args)
        return slots[output]

    return execute


def value(name, *args, derivative=None):
    return _compile(name, derivative)(*args)


def exact_value(name, *args, derivative=None):
    """Use SymPy to represent the exported Lean law or partial without differentiating it."""
    import sympy as sp

    return _compile(name, derivative, symbolic=True)(*map(sp.sympify, args))


def vector(name, size, *args):
    return tuple(value(f"{name}_{k}", *args) for k in range(size))
