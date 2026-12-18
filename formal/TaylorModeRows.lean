import TaylorEncoding
import ExistingAuthority

/-! The eight leading TaylorF2 harmonics. The same trees feed the optional
derivative proofs and the exported numerical test expectations. -/
namespace TaylorModeRows
open WaveformExpression

inductive Mode where | m22 | m21 | m31 | m32 | m33 | m42 | m43 | m44

def Mode.indices : Mode → Nat × Nat
  | .m22 => (2,2)
  | .m21 => (2,1)
  | .m31 => (3,1)
  | .m32 => (3,2)
  | .m33 => (3,3)
  | .m42 => (4,2)
  | .m43 => (4,3)
  | .m44 => (4,4)

def Mode.tag (m : Mode) := toString m.indices.1 ++ toString m.indices.2

def modes : List Mode := [.m22, .m21, .m31, .m32, .m33, .m42, .m43, .m44]

/-- Arun (4.2–4.3), García-Quirós (2, 4–9). The sign from the mode-pair
    projection multiplies the positive-m harmonic. The common exponential
    and normalization are applied independently of the finite Wigner sum. -/
def angularWeights (l m : Nat) (c s : Rat) : Rat × Rat :=
  let negative := TaylorF2Family.reducedHarmonic l (l-m) c s
  let partner := (-1:Rat)^l * TaylorF2Family.reducedHarmonic l (l+m) c s
  (negative+partner, negative-partner)

def ratio22 : Scalar := taylor_tree% (fun (v delta r2 r3 r5 r7 : Rat) => ExistingAuthority.ratio22 v delta r2 r3 r5 r7)
def plus22 : Scalar := taylor_tree% (fun (c s : Rat) => (angularWeights 2 2 c s).1)
def cross22 : Scalar := taylor_tree% (fun (c s : Rat) => (angularWeights 2 2 c s).2)
def ratio21 : Scalar := taylor_tree% (fun (v delta r2 r3 r5 r7 : Rat) => ExistingAuthority.ratio21 v delta r2 r3 r5 r7)
def plus21 : Scalar := taylor_tree% (fun (c s : Rat) => (angularWeights 2 1 c s).1)
def cross21 : Scalar := taylor_tree% (fun (c s : Rat) => (angularWeights 2 1 c s).2)
def ratio31 : Scalar := taylor_tree% (fun (v delta r2 r3 r5 r7 : Rat) => ExistingAuthority.ratio31 v delta r2 r3 r5 r7)
def plus31 : Scalar := taylor_tree% (fun (c s : Rat) => (angularWeights 3 1 c s).1)
def cross31 : Scalar := taylor_tree% (fun (c s : Rat) => (angularWeights 3 1 c s).2)
def ratio32 : Scalar := taylor_tree% (fun (v delta r2 r3 r5 r7 : Rat) => ExistingAuthority.ratio32 v delta r2 r3 r5 r7)
def plus32 : Scalar := taylor_tree% (fun (c s : Rat) => (angularWeights 3 2 c s).1)
def cross32 : Scalar := taylor_tree% (fun (c s : Rat) => (angularWeights 3 2 c s).2)
def ratio33 : Scalar := taylor_tree% (fun (v delta r2 r3 r5 r7 : Rat) => ExistingAuthority.ratio33 v delta r2 r3 r5 r7)
def plus33 : Scalar := taylor_tree% (fun (c s : Rat) => (angularWeights 3 3 c s).1)
def cross33 : Scalar := taylor_tree% (fun (c s : Rat) => (angularWeights 3 3 c s).2)
def ratio42 : Scalar := taylor_tree% (fun (v delta r2 r3 r5 r7 : Rat) => ExistingAuthority.ratio42 v delta r2 r3 r5 r7)
def plus42 : Scalar := taylor_tree% (fun (c s : Rat) => (angularWeights 4 2 c s).1)
def cross42 : Scalar := taylor_tree% (fun (c s : Rat) => (angularWeights 4 2 c s).2)
def ratio43 : Scalar := taylor_tree% (fun (v delta r2 r3 r5 r7 : Rat) => ExistingAuthority.ratio43 v delta r2 r3 r5 r7)
def plus43 : Scalar := taylor_tree% (fun (c s : Rat) => (angularWeights 4 3 c s).1)
def cross43 : Scalar := taylor_tree% (fun (c s : Rat) => (angularWeights 4 3 c s).2)
def ratio44 : Scalar := taylor_tree% (fun (v delta r2 r3 r5 r7 : Rat) => ExistingAuthority.ratio44 v delta r2 r3 r5 r7)
def plus44 : Scalar := taylor_tree% (fun (c s : Rat) => (angularWeights 4 4 c s).1)
def cross44 : Scalar := taylor_tree% (fun (c s : Rat) => (angularWeights 4 4 c s).2)

def polynomialRows : List (String × Scalar) := [
  ("ratio22", ratio22),
  ("plus22", plus22),
  ("cross22", cross22),
  ("ratio21", ratio21),
  ("plus21", plus21),
  ("cross21", cross21),
  ("ratio31", ratio31),
  ("plus31", plus31),
  ("cross31", cross31),
  ("ratio32", ratio32),
  ("plus32", plus32),
  ("cross32", cross32),
  ("ratio33", ratio33),
  ("plus33", plus33),
  ("cross33", cross33),
  ("ratio42", ratio42),
  ("plus42", plus42),
  ("cross42", cross42),
  ("ratio43", ratio43),
  ("plus43", plus43),
  ("cross43", cross43),
  ("ratio44", ratio44),
  ("plus44", plus44),
  ("cross44", cross44)]

/-- Normalized Wigner row in the same Fourier convention as higherModes.
    Primary sources: Arun et al. (0810.5336v1), Eqs. (4.2–4.3) and
    García-Quirós et al. (2001.10914v1), Eqs. (2), (4–9). -/
def angularFactor (l m : Nat) : Scalar :=
  let f := TaylorF2Family.factorial
  let norm := (2*l+1)*f (l+m)*f (l-m)*f (l+2)*f (l-2)
  .power (.integer norm/(4* .input "pi")) 1 2 *
    .exp (-Scalar.input "i" * .integer m * .input "phi0")/2

def geometryRows : List (String × Scalar) :=
  [("half_cos",.cos (.input "inclination"/2)), ("half_sin",.sin (.input "inclination"/2)),
   ("wigner_plus",.input "factor"* .input "weight"),
   ("wigner_cross",.input "i"* .input "factor"* .input "weight")] ++
  ((modes.map Mode.indices).map fun (l,m) =>
      ("angular" ++ toString l ++ toString m,angularFactor l m)) ++
  ([(2,6),(3,6),(5,2),(7,2)].map fun (n,d) => ("root" ++ toString n, .power (.integer n) 1 d))

def expressions := Lean.Json.mkObj ((polynomialRows ++ geometryRows).map fun (k,v) => (k,v.json))

end TaylorModeRows
