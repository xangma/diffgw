"""Check the live SymPy 1PN coefficient against the independent Lean balance equation."""

import sympy as sp

from diffgw_reference import taylorf2
from scripts.lean_waveform_tools import FORMAL, check_theorems, term


THEOREMS = ("TaylorF2.phi2_unique", "TaylorF2.reference_phi2", "TaylorF2.perturbed_phi2_fails")


def coefficient_source(coefficient):
    eta = {taylorf2.ETA: "eta"}
    return (FORMAL / "TaylorF2.lean").read_text() + f"""
namespace TaylorF2
theorem reference_phi2 {{K : Type}} [Lean.Grind.Field K] [Lean.Grind.IsCharP K 0] (eta : K) :
    Matches1PN eta {term(coefficient, eta)} := by
  unfold Matches1PN curvatureFactor
  grind
theorem perturbed_phi2_fails {{K : Type}} [Lean.Grind.Field K] [Lean.Grind.IsCharP K 0] (eta : K) :
    ¬ Matches1PN eta {term(coefficient + sp.Rational(1, 756), eta)} := by
  unfold Matches1PN curvatureFactor
  grind
end TaylorF2
"""


def check_coefficient(coefficient):
    return check_theorems(coefficient_source(coefficient), THEOREMS)


if __name__ == "__main__":
    print(check_coefficient(taylorf2.coefficients()["phi2"]))
