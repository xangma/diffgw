import ExpressionDerivative
open Lean Meta Elab Command
/-! Reflect only this small pure Float algebra. Reject unknown constructs, including
    opaque executable constants. Fold closed indices, preserving every arithmetic
    operator and every free parameter in the checked-in Lean expression. -/
namespace PhenomReflect
partial def expr (e : Expr) : MetaM Json := do
  if e.isFVar then return toJson (← e.fvarId!.getUserName).toString
  match e with
  | .letE _ _ val body _ => return ← expr (body.instantiate1 val)
  | .mdata _ x => return ← expr x
  | _ => pure ()
  let a := e.getAppArgs
  let fn := e.getAppFn
  let n := fn.constName?.getD .anonymous
  let op := match n with
    | ``HAdd.hAdd | ``Float.add => "+"
    | ``HSub.hSub | ``Float.sub => "-"
    | ``HMul.hMul | ``Float.mul => "*"
    | ``HDiv.hDiv | ``Float.div => "/"
    | ``HPow.hPow | ``Float.pow => "pow"
    | _ => ""
  if op != "" then return .arr #[op, ← expr a[a.size-2]!, ← expr a.back!]
  let unary := match n with
    | ``Neg.neg | ``Float.neg => "neg"
    | ``Float.sqrt => "sqrt"
    | ``Float.atan => "atan"
    | ``Float.exp => "exp"
    | ``Float.log => "log"
    | ``Float.sin => "sin"
    | ``Float.cos => "cos"
    | ``Float.abs => "abs"
    | _ => ""
  if unary != "" then return .arr #[unary, ← expr a.back!]
  if n == ``OfNat.ofNat then return toJson a[1]!.rawNatLit?.get!
  if let some v := e.rawNatLit? then return toJson v
  if n == ``OfScientific.ofScientific then
    let num := a[a.size-3]!.rawNatLit?.get!
    let neg := a[a.size-2]!.isConstOf ``Bool.true
    let p := a.back!.rawNatLit?.get!
    return .arr #["decimal", toJson num, toJson (if neg then -(Int.ofNat p) else (Int.ofNat p))]
  if n == ``List.get then
    let idx ← withTransparency .all <| whnf (mkProj ``Fin 0 a.back!)
    let some k ← getNatValue? idx | throwError "bad index {idx}"
    let mut xs := a[a.size-2]!
    for i in [0:k+1] do
      let c ← withTransparency .all <| whnf xs
      let fields := c.getAppArgs
      if !c.getAppFn.isConstOf ``List.cons then throwError "bad list {c}"
      if i == k then return ← expr fields[fields.size-2]!
      xs := fields.back!
  let primitive := [`HAdd.hAdd,`HSub.hSub,`HMul.hMul,`HDiv.hDiv,`HPow.hPow,
                    `Neg.neg,`OfNat.ofNat,`OfScientific.ofScientific]
  let next ← withCanUnfoldPred (fun _ ci =>
    pure (!primitive.contains ci.name && !(`Float).isPrefixOf ci.name)) <| whnf e
  if !e.equal next then return ← expr next
  throwError "unhandled primitive {n}: {← ppExpr e}"

elab "#phenom_formula " name:ident " := " f:term : command => liftTermElabM do
  let x ← Term.elabTermAndSynthesize f none
  lambdaTelescope x fun args body => do
    let params ← args.mapM (fun v => do pure (← v.fvarId!.getUserName).toString)
    let value ← expr body
    let partials ← params.mapM fun s => do
      match ExpressionDerivative.derivative s value with
      | .ok y => pure (s, y)
      | .error msg => throwError "{msg}"
    IO.println ((Json.mkObj [("key",name.getId.toString),("parameters",toJson params),
        ("value",value),("partials",Json.mkObj partials.toList)]).compress)
end PhenomReflect

/- Pratten et al., arXiv:2001.11412v1 §§V–VII. These scalar adapters
   specialize the calibration and intermediate-amplitude conventions of the
   versioned diffGW carrier. The time alignment polynomial coefficients below
   are supplied calibration (diffGW 5542bb0c, imrphenom_xas.py:51–85).
   The empirical XAS fit values themselves come from the independent author
   deposit. No waveform or native collocation outputs are supplied. -/
namespace PhenomTestXAS
/-- Pass the clamped spin and its sign on the chosen smooth branch. -/
def isco (a sign : Float) : Float :=
  let z := 1 + (1-a*a).pow (1/3)*((1+a).pow (1/3)+(1-a).pow (1/3))
  let w := (3*a*a+z*z).sqrt
  let r := 3+w-sign*((3-z)*(3+z+2*w)).sqrt
  1/(4*Float.atan 1*(r.pow 1.5+a))

def series (x : Float) (cs : List Float) := cs.foldr (fun a b => a+x*b) 0

def timeOrigin (eta spin difference delta : Float) : Float :=
  let lb := series eta [3155.163554320194,1257.994974060739,-32243.28428870636,
    347213.65466879215,-1922385.164949654,5303591.134694342,-5789128.656880263] +
    spin * series spin [series eta [-24.181508118588567,115.49264174560069,-380.19778216022121],
      series eta [24.725856096415395,-328.37623607519276,725.60241199889992],
      series eta [23.404604124551920,-646.34101997997209,1941.8836639528988],
      series eta [-12.814828278938618,-325.92980012408822,1320.1026401905560]] -
    148.17317525117338*difference*delta*eta*eta
  let peak := series eta [13.393204827580607,-175.4248151298946,2097.4251161525253,
    -9862.841786379198,16026.897939722865] +
    spin * series spin [series eta [4.7895602776763164,-163.04871764530472,609.55758504769608],
      series eta [1.3934428041390292,-97.518126812284763,376.92009325318452],
      series eta [15.649521097877376,137.33317057388913,-755.95664569064036],
      series eta [13.097315867845779,149.30405703643268,-764.52421648722589]] +
    105.37711654943146*difference*delta*eta*eta
  8*Float.atan 1*(500+peak)-lb

/-- Interpolate the inverse of the physical amplitude B = shape/Mf^(7/6).
    P(0),P(1/2),P(1),P'(0),P'(1) determine the quartic. -/
def intermediateAmp (f lo hi k0 k1 k2 k3 k4 : Float) :=
  f.pow (7/6) / series ((f-lo)/(hi-lo)) [k0,k1,k2,k3,k4]
end PhenomTestXAS
