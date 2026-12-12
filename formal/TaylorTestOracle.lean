import PhysicalTaylorAuthority
import SourceCompositions
import ExpressionDerivative

import TaylorCoefficientRows
import TaylorModeRows
import TaylorQuadRows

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
  for (key, tree) in TaylorCoefficientRows.rows ++ TaylorQuadRows.rows ++ TaylorModeRows.polynomialRows do
    emit key tree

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

def testExpressions : List (String × Scalar) :=
  TaylorModeRows.geometryRows ++
  (coefficientSlots.map fun (name,expr) => ("slot_" ++ name,expr)) ++
  EccentricAuthority.phaseRows

#eval do
  for (name,expr) in testExpressions do
    IO.println ("TF2 " ++ name ++ " " ++ expr.json.compress)

  let .obj carriers := TaylorCarrierAuthority.expressions | throw (IO.userError "missing Taylor carrier equations")
  let parts : List (String × Json) :=
    (testExpressions ++ SourceCompositions.taylorPhysicalRows).map fun (p : String × Scalar) => (p.1,p.2.json)
  for (name,expr) in parts ++ carriers.toList do
    let jet ← IO.ofExcept (ExpressionDerivative.packed expr)
    IO.println ("TF2G " ++ name ++ " " ++ jet.compress)
