"""Exact expression export and kernel/axiom checks for the waveform specifications."""

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess

import sympy as sp


FORMAL = Path(__file__).resolve().parents[1] / "formal"
_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


@dataclass(frozen=True)
class Proof:
    model: str
    components: tuple[str, ...]
    theorem: str
    scope: str
    domain: str
    declaration: str


def term(expr, atoms):
    """Translate exact scalar arithmetic. The caller names every nonrational atom."""
    expr = sp.sympify(expr)
    if expr in atoms:
        return atoms[expr]
    if isinstance(expr, sp.Integer):
        return f"({int(expr)})"
    if isinstance(expr, sp.Rational):
        return f"({expr.p} / {expr.q})"
    if expr.func in (sp.Add, sp.Mul):
        operator = " + " if expr.func == sp.Add else " * "
        return "(" + operator.join(term(arg, atoms) for arg in expr.args) + ")"
    if expr.is_Pow and isinstance(expr.exp, sp.Integer):
        power = f"({term(expr.base, atoms)} ^ {abs(int(expr.exp))})"
        return f"(1 / {power})" if expr.exp < 0 else power
    raise ValueError(f"unsupported exact expression: {sp.srepr(expr)}")


def with_axiom_audits(source, names):
    if not names or len(set(names)) != len(names):
        raise ValueError("expected distinct theorem names")
    return source + "\n" + "".join(f"#print axioms {name}\n" for name in names)


def check_theorems(source, theorems):
    names = tuple(theorems)
    toolchain = (FORMAL / "lean-toolchain").read_text().strip()
    result = subprocess.run(
        ["elan", "run", toolchain, "lean", "-DwarningAsError=true", "--stdin"],
        input=with_axiom_audits(source, names), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=FORMAL,
    )
    if result.returncode:
        raise RuntimeError(result.stdout)
    for name in names:
        prefix = rf"^'{re.escape(name)}' "
        if re.search(prefix + r"does not depend on any axioms$", result.stdout, re.MULTILINE):
            continue
        match = re.search(prefix + r"depends on axioms:\s*\[([^\]]*)\]", result.stdout, re.MULTILINE)
        if not match or set(match[1].split(", ")) - _AXIOMS:
            raise RuntimeError(f"unexpected proof dependencies for {name}: {result.stdout}")
    return result.stdout.strip()


def group_source(filename, proofs):
    return (FORMAL / filename).read_text() + "\n" + "\n".join(p.declaration for p in proofs)


def check_group(filename, proofs):
    proofs = tuple(proofs)
    return check_theorems(group_source(filename, proofs), (p.theorem for p in proofs))
