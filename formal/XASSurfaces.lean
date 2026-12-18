import XASCalibrationData

/-! Scalar evaluator for the pinned Pratten et al. supplemental fit deposit
(DOI 10.1103/PhysRevD.102.064001). The formula trees are external inputs.
Mass and spin labels follow m₁ ≥ m₂. The carrier midpoint uses sTotR. -/
namespace XASAuthority
open PhenomDAuthority

inductive SurfaceArg where
  | eta | delta | m1 | m2 | chi1 | chi2 | spin

inductive SpinKind where
  | sTotR | chiPNhat

inductive SurfaceExpr where
  | literal (r : Rat)
  | arg (i : SurfaceArg)
  | neg (a : SurfaceExpr)
  | add (a b : SurfaceExpr)
  | sub (a b : SurfaceExpr)
  | mul (a b : SurfaceExpr)
  | div (a b : SurfaceExpr)
  | pow (a : SurfaceExpr) (n : Nat)
  | sqrt (a : SurfaceExpr)

abbrev SurfaceTable := Sample → SpinKind × SurfaceExpr

variable {A : Type} [Scalar A]

def evalSurface (x : SurfaceArg → A) : SurfaceExpr → A
  | .literal r => q r
  | .arg i => x i
  | .neg a => -evalSurface x a
  | .add a b => evalSurface x a + evalSurface x b
  | .sub a b => evalSurface x a - evalSurface x b
  | .mul a b => evalSurface x a * evalSurface x b
  | .div a b => evalSurface x a / evalSurface x b
  | .pow a n => natPower (evalSurface x a) n
  | .sqrt a => Scalar.powQ (evalSurface x a) (1/2)

/-- The mass arguments of the author rows are fractions of the total. -/
def surfaceVars (s : Source A) (spin : A) : SurfaceArg → A
  | .eta => s.coords.eta
  | .delta => s.coords.delta
  | .m1 => (q 1 + s.coords.delta) / q 2
  | .m2 => (q 1 - s.coords.delta) / q 2
  | .chi1 => s.chi1
  | .chi2 => s.chi2
  | .spin => spin

def surfaceSpin (s : Source A) : SpinKind → A
  | .sTotR => s.coords.spinHat
  | .chiPNhat => s.coords.chiPN / (q 1 - q 76 * s.coords.eta / q 113)

def sourceSurface (s : Source A) (row : SpinKind × SurfaceExpr) :=
  evalSurface (surfaceVars s (surfaceSpin s row.1)) row.2

/-- QNM rows use the fitted final spin, including its directional derivative. -/
def rowSpin (rows : SurfaceTable) (s : Source A) : Samples A
  | .re | .im => sourceSurface s (rows .final_spin)
  | k => surfaceSpin s (rows k).1

def surfaces (rows : SurfaceTable) (s : Source A) : Samples A :=
  fun k => evalSurface (surfaceVars s (rowSpin rows s k)) (rows k).2

end XASAuthority
