import TaylorBinaryProof

/-! Physical paths for the TaylorF2 aligned black-hole-spin and tidal branches.
The coefficient functions here are the existing paper-based definitions in
ExistingAuthority. SO5 scales its logarithmic term with the same selection. -/
namespace TaylorSpinProof
open TaylorParameterProof PhysicalTaylorAuthority
noncomputable section

structure SpinPath extends BinaryPath where
  chi1 : Curve
  chi2 : Curve
  lambda1 : Curve
  lambda2 : Curve

def SpinPath.source (b : SpinPath) (t : ℝ) : Source ℝ :=
  let s := b.toBinaryPath.source t
  let binary := { s.binary with
    χ₁ := b.chi1 t, χ₂ := b.chi2 t, Λ₁ := b.lambda1 t, Λ₂ := b.lambda2 t }
  { s with binary }

structure SpinPath.Regular (b : SpinPath) (x : ℝ) : Prop where
  binary : b.toBinaryPath.Regular x
  chi1 : DifferentiableAt ℝ b.chi1 x
  chi2 : DifferentiableAt ℝ b.chi2 x
  lambda1 : DifferentiableAt ℝ b.lambda1 x
  lambda2 : DifferentiableAt ℝ b.lambda2 x

/-- Nine spin and three tidal phase rows plus the two effective tidal
coordinates exported for the independent tidal checks. -/
inductive Coefficient where
  | so3 | ss4 | so5 | so5Log | so6 | ss6 | so7 | ss7 | sss7
  | lambdaTilde | deltaLambdaTilde | t10 | t12 | t13

def Coefficient.name : Coefficient → String
  | .so3 => "SO3" | .ss4 => "SS4" | .so5 => "SO5" | .so5Log => "SO5_log"
  | .so6 => "SO6" | .ss6 => "SS6" | .so7 => "SO7" | .ss7 => "SS7" | .sss7 => "SSS7"
  | .lambdaTilde => "lambda_tilde" | .deltaLambdaTilde => "delta_lambda_tilde"
  | .t10 => "T10" | .t12 => "T12" | .t13 => "T13"

def Coefficient.selector : Coefficient → String | .so5Log => "SO5" | s => s.name

def Coefficient.value (s : Coefficient) (δ χ₁ χ₂ Λ₁ Λ₂ π : ℝ) : ℝ := match s with
  | .so3 => ExistingAuthority.SO3 δ χ₁ χ₂ | .ss4 => ExistingAuthority.SS4 δ χ₁ χ₂
  | .so5 => ExistingAuthority.SO5 δ χ₁ χ₂ | .so5Log => ExistingAuthority.SO5_log δ χ₁ χ₂
  | .so6 => ExistingAuthority.SO6 δ χ₁ χ₂ π | .ss6 => ExistingAuthority.SS6 δ χ₁ χ₂ π
  | .so7 => ExistingAuthority.SO7 δ χ₁ χ₂ | .ss7 => ExistingAuthority.SS7 δ χ₁ χ₂ π
  | .sss7 => ExistingAuthority.SSS7 δ χ₁ χ₂
  | .lambdaTilde => ExistingAuthority.lambda_tilde δ Λ₁ Λ₂
  | .deltaLambdaTilde => ExistingAuthority.delta_lambda_tilde δ Λ₁ Λ₂
  | .t10 => ExistingAuthority.T10 δ Λ₁ Λ₂ π | .t12 => ExistingAuthority.T12 δ Λ₁ Λ₂ π
  | .t13 => ExistingAuthority.T13 δ Λ₁ Λ₂ π

def raw (s : Coefficient) (a : Analytic ℝ) (b : SpinPath) : Curve := fun t =>
  s.value (TaylorUnitsProof.signedDelta (b.m1 t) (b.m2 t)) (b.chi1 t) (b.chi2 t)
    (b.lambda1 t) (b.lambda2 t) a.π

def RawDifferentiable (a : Analytic ℝ) (b : SpinPath) (x : ℝ) : Prop :=
  ∀ s, DifferentiableAt ℝ (raw s a b) x

end
end TaylorSpinProof
