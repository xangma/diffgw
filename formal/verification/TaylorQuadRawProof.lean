import TaylorRawProof
import TaylorQuadRows

/-! The individual spin-induced quadrupoles may change independently along the
    same path as the masses, aligned spins, tidal deformabilities and observer.
    Each encoded finite-size coefficient is compared to its real paper formula. -/
namespace TaylorQuadProof
open PhysicalTaylorAuthority TaylorParameterProof TaylorPhaseProof GeneratorProof
noncomputable section
set_option maxHeartbeats 4000000

structure QuadPath extends TaylorSpinProof.SpinPath where
  cq1 : Curve
  cq2 : Curve

def QuadPath.source (b : QuadPath) (t : ℝ) : Source ℝ :=
  let s := b.toSpinPath.source t
  { s with binary := { s.binary with C₁ := b.cq1 t, C₂ := b.cq2 t } }

structure QuadPath.Regular (b : QuadPath) (x : ℝ) : Prop where
  spin : b.toSpinPath.Regular x
  cq1 : DifferentiableAt ℝ b.cq1 x
  cq2 : DifferentiableAt ℝ b.cq2 x

inductive Coefficient where | q4 | q6 | tail | cubic

def Coefficient.name : Coefficient → String
  | .q4 => "Q4" | .q6 => "Q6" | .tail => "Q7_tail" | .cubic => "Q7_cubic"

def Coefficient.tree (s : Coefficient) : Term :=
  ((TaylorQuadRows.rows.lookup s.name).bind readTerm).get (by cases s <;> rfl)

def raw (s : Coefficient) (a : Analytic ℝ) (b : QuadPath) : Curve := fun t =>
  let δ := TaylorUnitsProof.signedDelta (b.m1 t) (b.m2 t)
  let χ₁ := b.chi1 t
  let χ₂ := b.chi2 t
  let C₁ := b.cq1 t
  let C₂ := b.cq2 t
  match s with
  | .q4 => ExistingAuthority.Q4 δ χ₁ χ₂ C₁ C₂ a.π
  | .q6 => ExistingAuthority.Q6 δ χ₁ χ₂ C₁ C₂ a.π
  | .tail => ExistingAuthority.Q7_tail δ χ₁ χ₂ C₁ C₂ a.π
  | .cubic => ExistingAuthority.Q7_cubic δ χ₁ χ₂ C₁ C₂

def rawInputs (a : Analytic ℝ) (b : QuadPath) : Bindings
  | "delta" => fun t => TaylorUnitsProof.signedDelta (b.m1 t) (b.m2 t)
  | "chi1" => b.chi1 | "chi2" => b.chi2 | "cq1" => b.cq1 | "cq2" => b.cq2
  | "pi" => fun _ => a.π | _ => fun _ => 0

private theorem raw_value (s : Coefficient) (a : Analytic ℝ) (b : QuadPath) (t : ℝ) :
    TaylorSpinProof.eval (rawInputs a b) t s.tree = raw s a b t := by cases s <;> rfl

private theorem checked (s : Coefficient) : TaylorSpinProof.admissible s.tree = true := by
  cases s <;> rfl

/-- Each exact rational-expression row has the value of the real physical
    coefficient. Its packed direction follows the simultaneous input variations. -/
theorem raw_stage (s : Coefficient) (a : Analytic ℝ) {b : QuadPath} {x : ℝ} (h : b.Regular x) :
    Stage s.name (rawInputs a b) (raw s a b) x TaylorQuadRows.expressions := by
  apply stage _ s.tree
  · cases s <;> rfl
  · have hd := (TaylorUnitsProof.delta_deriv h.spin.binary.m1.hasDerivAt h.spin.binary.m2.hasDerivAt
      h.spin.binary.positive1 h.spin.binary.positive2).differentiableAt
    intro k
    unfold rawInputs
    split <;> first
      | exact hd
      | exact h.spin.chi1
      | exact h.spin.chi2
      | exact h.cq1
      | exact h.cq2
      | exact differentiableAt_const _
  · simp [rawInputs]
  · intro k _
    unfold seed
    split
    · rename_i h
      unfold rawInputs
      split <;> simp_all
    · rfl
  · exact (TaylorSpinProof.correct _ _ _ _ (checked s)).1
  · exact Filter.Eventually.of_forall fun t =>
      (TaylorSpinProof.correct _ _ _ _ (checked s)).2.trans (congrArg Complex.ofReal (raw_value s a b t))

/-- At fixed masses and spins, the 2PN finite-size phase responds linearly to
    either body's quadrupole, including when its current value equals Kerr's. -/
theorem q4_quadrupole_deriv (δ χ₁ χ₂ π : ℝ) {C₁ C₂ : Curve} {x d₁ d₂ : ℝ}
    (h₁ : HasDerivAt C₁ d₁ x) (h₂ : HasDerivAt C₂ d₂ x) :
    HasDerivAt (fun t => ExistingAuthority.Q4 δ χ₁ χ₂ (C₁ t) (C₂ t) π)
      (-50 * (d₁ * (((1+δ)*χ₁/2)^2) + d₂ * (((1-δ)*χ₂/2)^2))) x := by
  let A := ((1+δ)*χ₁/2)^2
  let B := ((1-δ)*χ₂/2)^2
  have h := (((h₁.sub_const 1).mul_const A).add ((h₂.sub_const 1).mul_const B)).const_mul (-50)
  convert h using 1
  funext t
  change (128/3 : ℝ) * ((-75/64) * ((C₁ t-1)*A + (C₂ t-1)*B)) =
    -50 * ((C₁ t-1)*A + (C₂ t-1)*B)
  ring

end
end TaylorQuadProof
