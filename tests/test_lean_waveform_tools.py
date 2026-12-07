"""Check the trust boundary of the reference-to-Lean translation."""

import pytest

sp = pytest.importorskip("sympy")
from scripts.lean_waveform_tools import check_theorems, term


def test_exact_export_rejects_unnamed_atoms_and_rounded_values():
    x = sp.Symbol("x")
    for expr in (sp.Float("1.25"), sp.pi, sp.log(x), x**sp.Rational(1, 2)):
        with pytest.raises(ValueError, match="unsupported exact expression"):
            term(expr, {x: "x"})


@pytest.mark.usefixtures("lean_toolchain")
def test_axiom_audit_accepts_closed_proof_and_rejects_added_assumption():
    closed = "theorem closedProof : True := True.intro"
    assert "does not depend on any axioms" in check_theorems(closed, ["closedProof"])
    source = "axiom extraAssumption : False\ntheorem incorrect : False := extraAssumption"
    with pytest.raises(RuntimeError, match="unexpected proof dependencies"):
        check_theorems(source, ["incorrect"])
