import PhysicalTaylorAuthority
import SourceCompositions
import ExpressionDerivative

import TaylorCoefficientRows

open Lean Meta Elab Command Term

private def emit (name : String) (tree : WaveformExpression.Scalar) : MetaM Unit := do
  let result := tree.json
  logInfo m!"TF2 {name} {result.compress}"
  let jet ← ofExcept (ExpressionDerivative.packed result)
  logInfo m!"TF2G {name} {jet.compress}"

elab "#equation" key:str t:term : command => liftTermElabM do
  let e ← instantiateMVars (← elabTerm t none)
  lambdaTelescope e fun _ body => do emit key.getString (← TaylorEncoding.encode body)

run_cmd liftTermElabM do
  for (key, tree) in TaylorCoefficientRows.rows do
    emit key tree

#equation "Q4" fun (delta chi1 chi2 cq1 cq2 pi : Rat) => ExistingAuthority.Q4 delta chi1 chi2 cq1 cq2 pi
#equation "Q6" fun (delta chi1 chi2 cq1 cq2 pi : Rat) => ExistingAuthority.Q6 delta chi1 chi2 cq1 cq2 pi
#equation "Q7_tail" fun (delta chi1 chi2 cq1 cq2 pi : Rat) => ExistingAuthority.Q7_tail delta chi1 chi2 cq1 cq2 pi
#equation "Q7_cubic" fun (delta chi1 chi2 cq1 cq2 : Rat) => ExistingAuthority.Q7_cubic delta chi1 chi2 cq1 cq2


/-- Arun (4.2–4.3), García-Quirós (2, 4–9). The sign from the mode-pair
    projection multiplies the positive-m harmonic. The common exponential
    and normalization are applied independently of the finite Wigner sum. -/
def angularWeights (l m : Nat) (c s : Rat) : Rat × Rat :=
  let negative := TaylorF2Family.reducedHarmonic l (l-m) c s
  let partner := (-1:Rat)^l * TaylorF2Family.reducedHarmonic l (l+m) c s
  (negative+partner, negative-partner)

#equation "ratio22" fun (v delta r2 r3 r5 r7 : Rat) => ExistingAuthority.ratio22 v delta r2 r3 r5 r7
#equation "plus22" fun (c s : Rat) => (angularWeights 2 2 c s).1
#equation "cross22" fun (c s : Rat) => (angularWeights 2 2 c s).2
#equation "ratio21" fun (v delta r2 r3 r5 r7 : Rat) => ExistingAuthority.ratio21 v delta r2 r3 r5 r7
#equation "plus21" fun (c s : Rat) => (angularWeights 2 1 c s).1
#equation "cross21" fun (c s : Rat) => (angularWeights 2 1 c s).2
#equation "ratio31" fun (v delta r2 r3 r5 r7 : Rat) => ExistingAuthority.ratio31 v delta r2 r3 r5 r7
#equation "plus31" fun (c s : Rat) => (angularWeights 3 1 c s).1
#equation "cross31" fun (c s : Rat) => (angularWeights 3 1 c s).2
#equation "ratio32" fun (v delta r2 r3 r5 r7 : Rat) => ExistingAuthority.ratio32 v delta r2 r3 r5 r7
#equation "plus32" fun (c s : Rat) => (angularWeights 3 2 c s).1
#equation "cross32" fun (c s : Rat) => (angularWeights 3 2 c s).2
#equation "ratio33" fun (v delta r2 r3 r5 r7 : Rat) => ExistingAuthority.ratio33 v delta r2 r3 r5 r7
#equation "plus33" fun (c s : Rat) => (angularWeights 3 3 c s).1
#equation "cross33" fun (c s : Rat) => (angularWeights 3 3 c s).2
#equation "ratio42" fun (v delta r2 r3 r5 r7 : Rat) => ExistingAuthority.ratio42 v delta r2 r3 r5 r7
#equation "plus42" fun (c s : Rat) => (angularWeights 4 2 c s).1
#equation "cross42" fun (c s : Rat) => (angularWeights 4 2 c s).2
#equation "ratio43" fun (v delta r2 r3 r5 r7 : Rat) => ExistingAuthority.ratio43 v delta r2 r3 r5 r7
#equation "plus43" fun (c s : Rat) => (angularWeights 4 3 c s).1
#equation "cross43" fun (c s : Rat) => (angularWeights 4 3 c s).2
#equation "ratio44" fun (v delta r2 r3 r5 r7 : Rat) => ExistingAuthority.ratio44 v delta r2 r3 r5 r7
#equation "plus44" fun (c s : Rat) => (angularWeights 4 4 c s).1
#equation "cross44" fun (c s : Rat) => (angularWeights 4 4 c s).2

#equation "eta_from_delta" fun (delta : Rat) => (1-delta^2)/4

open WaveformExpression

/-- Collect PN powers in the three existing Lean correction brackets. The log
    degree distinguishes SO5 from its logarithm. All scalar coefficients remain
    exact expressions and the common SPA prefactor must match the circular one. -/
private def monomials : Scalar → List (Nat × Bool × Scalar)
  | .input "v" => [(1,false,1)]
  | .input name => [(0,false,.input name)]
  | .integer n => [(0,false,.integer n)]
  | .power (.input "v") (.ofNat n) 1 => [(n,false,1)]
  | .log (.input "v") => [(0,true,1)]
  | .add x y => monomials x ++ monomials y
  | .mul x y => (monomials x).flatMap fun (i,li,a) =>
      (monomials y).map fun (j,lj,b) =>
        if li && lj then panic! "unexpected squared PN logarithm" else (i+j,li || lj,a*b)
  | other => panic! s!"unhandled PN monomial {other.json.compress}"

private def bracket (x : Scalar) : List (Nat × Bool × Scalar) :=
  match TaylorCarrierAuthority.intrinsicPhase,x with
  | .mul circular _, .mul prefactor p =>
      if circular.json == prefactor.json then monomials p else panic! "changed PN prefactor"
  | _, _ => panic! "missing PN prefactor"

def coefficientSlots : List (String × Scalar) :=
  let terms := ([TaylorCarrierAuthority.spinCorrection, TaylorCarrierAuthority.tidalCorrection,
                 TaylorCarrierAuthority.quadrupoleCorrection].flatMap bracket).map fun (n,log,a) =>
    ("phi" ++ toString n ++ (if log then "_log" else ""),a)
  (terms.map Prod.fst).eraseDups.map fun name =>
    (name, (terms.filter (fun term => term.1 == name)).foldl (fun x term => x+term.2) 0)

/-- Normalized Wigner row in the same Fourier convention as higherModes.
    Primary sources: Arun et al. (0810.5336v1), Eqs. (4.2–4.3) and
    García-Quirós et al. (2001.10914v1), Eqs. (2), (4–9). -/
def angularFactor (l m : Nat) : Scalar :=
  let f := TaylorF2Family.factorial
  let norm := (2*l+1)*f (l+m)*f (l-m)*f (l+2)*f (l-2)
  .power (.integer norm/(4* .input "pi")) 1 2 *
    .exp (-Scalar.input "i" * .integer m * .input "phi0")/2

def testExpressions : List (String × Scalar) :=
  [("half_cos",.cos (.input "inclination"/2)), ("half_sin",.sin (.input "inclination"/2)),
   ("wigner_plus",.input "factor"* .input "weight"),
   ("wigner_cross",.input "i"* .input "factor"* .input "weight")] ++
  ([(2,2),(2,1),(3,1),(3,2),(3,3),(4,2),(4,3),(4,4)].map fun (l,m) =>
      ("angular" ++ toString l ++ toString m,angularFactor l m)) ++
  ([(2,6),(3,6),(5,2),(7,2)].map fun (n,d) => ("root" ++ toString n, .power (.integer n) 1 d)) ++
  (coefficientSlots.map fun (name,expr) => ("slot_" ++ name,expr)) ++
  (EccentricAuthority.orders.map fun k => ("ecc_phase_" ++ toString k,EccentricAuthority.phase k))

#eval do
  for (name,expr) in testExpressions do
    IO.println ("TF2 " ++ name ++ " " ++ expr.json.compress)

  let .obj carriers := TaylorCarrierAuthority.expressions | throw (IO.userError "missing Taylor carrier equations")
  let parts : List (String × Json) :=
    (testExpressions ++ SourceCompositions.taylorPhysicalRows).map fun (p : String × Scalar) => (p.1,p.2.json)
  for (name,expr) in parts ++ carriers.toList do
    let jet ← IO.ofExcept (ExpressionDerivative.packed expr)
    IO.println ("TF2G " ++ name ++ " " ++ jet.compress)
