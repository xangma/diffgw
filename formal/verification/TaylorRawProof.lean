import TaylorSpinPath
import TaylorCoefficientRows

/-! Certify the same spin and tidal expression trees used for the numerical
oracle. The syntax check excludes derivative slots, non-natural powers and
unverified denominators. The real evaluator is definitionally equal to the
paper formulas for each row, independently of the metaprogram. -/
namespace TaylorSpinProof
open TaylorParameterProof TaylorPhaseProof PhysicalTaylorAuthority GeneratorProof
noncomputable section
set_option maxHeartbeats 4000000

def Coefficient.tree (s : Coefficient) : Term :=
  ((TaylorCoefficientRows.rows.lookup s.name).bind readTerm).get (by cases s <;> rfl)

def inputs (a : Analytic ℝ) (b : SpinPath) : Bindings
  | "delta" => fun t => TaylorUnitsProof.signedDelta (b.m1 t) (b.m2 t)
  | "chi1" => b.chi1 | "chi2" => b.chi2
  | "lambda1" => b.lambda1 | "lambda2" => b.lambda2
  | "pi" => fun _ => a.π | _ => fun _ => 0

private def eval (b : Bindings) (t : ℝ) : Term → ℝ
  | .int (.ofNat n) => n
  | .input s => b s t
  | .add p q => eval b t p + eval b t q
  | .sub p q => eval b t p - eval b t q
  | .mul p q => eval b t p * eval b t q
  | .div p q => eval b t p / eval b t q
  | .neg p => -eval b t p
  | .pow p (.ofNat n) 1 => eval b t p ^ n
  | _ => 0

private theorem eval_raw (a : Analytic ℝ) (b : SpinPath) (t : ℝ) (s : Coefficient) :
    eval (inputs a b) t s.tree = raw s a b t := by
  cases s <;> rfl

private theorem row (s : Coefficient) :
    TaylorCoefficientRows.expressions.getObjVal? s.name = .ok s.tree.json := by
  cases s <;> rfl


private def nonzero : Term → Bool
  | .int n => n != 0
  | .mul (.int m) (.int n) => m != 0 && n != 0
  | .sub (.int m) (.int n) => m != n
  | _ => false

private theorem nonzero_value (ρ : String → ℂ) (e : Term) (h : nonzero e = true) :
    e.value ρ ≠ 0 := by
  unfold nonzero at h
  split at h <;> simp_all [Term.value, sub_ne_zero]

private def admissible : Term → Bool
  | .int (.ofNat _) => true
  | .input s => match s.toList with | 'd' :: ':' :: _ => false | _ => true
  | .add p q | .sub p q | .mul p q => admissible p && admissible q
  | .div p q => admissible p && admissible q && nonzero q
  | .neg p | .pow p (.ofNat _) 1 => admissible p
  | _ => false

private theorem checked (s : Coefficient) : admissible s.tree = true := by cases s <;> rfl

private theorem correct (b : Bindings) (x t : ℝ) (e : Term) (h : admissible e = true) :
    e.SmoothAt (environment b x t) ∧ e.value (environment b x t) = (eval b t e : ℂ) := by
  induction e with
  | int n => cases n <;> simp_all [admissible, Term.SmoothAt, Term.value, eval]
  | input s =>
    simp only [admissible] at h
    simp only [Term.SmoothAt, Term.value, eval, environment]
    split <;> simp_all
  | pow p n d ih =>
    cases n <;> rcases d with _ | _ | d <;> try contradiction
    rename_i n
    change admissible p = true at h
    refine ⟨⟨(ih h).1, one_ne_zero, Or.inr ⟨rfl, Or.inl (Int.natCast_nonneg _)⟩⟩, ?_⟩
    change p.value _ ^ (((Int.ofNat n : Int) : ℂ) / (1 : ℕ)) = ((eval b t p ^ n : ℝ) : ℂ)
    simp [Complex.cpow_natCast, (ih h).2]
  | div p q ih jh =>
    simp only [admissible, Bool.and_eq_true] at h
    exact ⟨⟨(ih h.1.1).1, (jh h.1.2).1, nonzero_value _ _ h.2⟩, by
      simp [Term.value, eval, (ih h.1.1).2, (jh h.1.2).2]⟩
  | _ => simp_all [admissible, Term.SmoothAt, Term.value, eval]

theorem raw_stage (a : Analytic ℝ) {b : SpinPath} {x : ℝ} (h : b.Regular x) (s : Coefficient) :
    Stage s.name (inputs a b) (raw s a b) x TaylorCoefficientRows.expressions := by
  apply stage _ s.tree _ _ _ (row s)
  · have hd := (TaylorUnitsProof.delta_deriv h.binary.m1.hasDerivAt h.binary.m2.hasDerivAt
      h.binary.positive1 h.binary.positive2).differentiableAt
    intro k
    unfold inputs
    split <;> first | exact hd | exact h.chi1 | exact h.chi2 | exact h.lambda1 |
      exact h.lambda2 | exact differentiableAt_const _
  · simp [inputs]
  · intro k _
    unfold seed
    split
    · rename_i h
      unfold inputs
      split <;> simp_all
    · rfl
  · exact (correct _ _ _ _ (checked s)).1
  · apply Filter.Eventually.of_forall
    intro y
    rw [(correct _ _ _ _ (checked s)).2, eval_raw]

theorem rawDifferentiable (a : Analytic ℝ) {b : SpinPath} {x : ℝ} (h : b.Regular x) :
    RawDifferentiable a b x := fun s => (raw_stage a h s).diff

end
end TaylorSpinProof
