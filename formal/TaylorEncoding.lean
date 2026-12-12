import WaveformExpression

/-! Export arithmetic from the elaborated paper-based Lean declarations for the
    ordinary numerical Taylor tests. Every operation below is interpreted from
    Lean's expression. Closed natural powers and factorials are kernel-reduced.
    Unknown terms are errors. Run through scripts.lean_taylor_carriers. -/
open Lean Meta Elab Command Term

open WaveformExpression
namespace TaylorEncoding

deriving instance Lean.ToExpr for WaveformExpression.Scalar

partial def encode (e : Expr) : MetaM Scalar := do
  let e := e.consumeMData.headBeta
  if e.isFVar then return .input (← e.fvarId!.getUserName).toString
  if let some n := e.rawNatLit? then return .integer n
  if !e.hasFVar && (← inferType e).isConstOf ``Nat then
    if let some n ← getNatValue? (← whnf e) then return .integer n
  let f := e.getAppFn
  let args := e.getAppArgs
  let name := f.constName?.getD .anonymous
  let op := [(``HAdd.hAdd, Scalar.add), (``HSub.hSub, Scalar.sub),
             (``HMul.hMul, Scalar.mul), (``HDiv.hDiv, Scalar.div)].lookup name
  if let some o := op then return o (← encode args[args.size-2]!) (← encode args.back!)
  if name == ``NatCast.natCast || name == ``Nat.cast then return ← encode args.back!
  if name == ``Neg.neg then return .neg (← encode args.back!)
  if name == ``HPow.hPow then
    let .integer n ← encode args.back! | throwError "Expected a natural power in {e}"
    return .power (← encode args[args.size-2]!) n 1
  if name == ``OfNat.ofNat then return ← encode args[1]!
  if let .letE _ _ v b _ := e then return ← encode (b.instantiate1 v)
  if !args.isEmpty && !f.isConst then
    let head ← whnf f
    if head.isLambda then return ← encode (head.beta args)
  if let some e' ← unfoldDefinition? e then return ← encode e'
  if let some e' ← reduceRecMatcher? e then return ← encode e'
  if let some e' ← reduceProj? e then return ← encode e'
  throwError "Cannot export Taylor oracle term {e} (head {name})"

/-- Keep the elaborated tree available to both the numerical test exporter
and the optional proof. Each free variable retains its input name. -/
elab "taylor_tree% " t:term : term => do
  let e ← instantiateMVars (← elabTerm t none)
  lambdaTelescope e fun _ body => do
    return toExpr (← encode body)

end TaylorEncoding
