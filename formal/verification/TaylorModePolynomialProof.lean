import TaylorSpinStrainProof
import TaylorModeRows

/-! Mishra et al. (11–12) and Arun et al. (4.2–3). Check all eight ratios
and both reduced Wigner weights against their exported arithmetic. The
ratio denominators can include the positive sixth root of two. -/
namespace TaylorModeProof
open TaylorParameterProof TaylorPhaseProof PhysicalTaylorAuthority TaylorModeRows
open TaylorSpinProof GeneratorProof TaylorF2Family
noncomputable section
set_option maxHeartbeats 2000000

inductive Row where | ratio | plus | cross

def Row.key (r : Row) (p : Mode) :=
  (match r with | .ratio => "ratio" | .plus => "plus" | .cross => "cross") ++ p.tag

def Row.tree (r : Row) (p : Mode) : Term :=
  ((polynomialRows.lookup (r.key p)).bind readTerm).get (by cases r <;> cases p <;> rfl)

def root (a : Analytic ℝ) (n d : Nat) := a.pow n 1 d

def ratio (a : Analytic ℝ) (p : Mode) (δ v : ℝ) :=
  let r := root a
  let scale := harmonicPrefactor p.indices.2 (r 2 6) (r 3 6)
  scale.1 * mishraMode p.indices.1 p.indices.2 δ
    (harmonicVelocity p.indices.2 (r 2 6) (r 3 6) v) (r 2 6) (r 3 6) (r 5 2) (r 7 2) / scale.2

def weight (plus : Bool) (p : Mode) (c s : ℝ) :=
  let l := p.indices.1
  let m := p.indices.2
  let n := reducedHarmonic l (l-m) c s
  let h := (-1 : ℝ)^l * reducedHarmonic l (l+m) c s
  if plus then n+h else n-h

def args (a : Analytic ℝ) (δ v c s : Curve) : Bindings
  | "delta" => δ | "v" => v | "c" => c | "s" => s
  | "r2" => fun _ => root a 2 6 | "r3" => fun _ => root a 3 6
  | "r5" => fun _ => root a 5 2 | "r7" => fun _ => root a 7 2
  | _ => fun _ => 0

def result (a : Analytic ℝ) (δ v c s : Curve) (p : Mode) : Row → Curve
  | .ratio => fun y => ratio a p (δ y) (v y)
  | .plus => fun y => weight true p (c y) (s y)
  | .cross => fun y => weight false p (c y) (s y)

private theorem primal (a : Analytic ℝ) (δ v c s : Curve) (p : Mode) (r : Row) (y : ℝ) :
    TaylorSpinProof.eval (args a δ v c s) y (r.tree p) = result a δ v c s p r y := by
  cases r <;> cases p <;> rfl

private theorem exported (r : Row) (p : Mode) :
    TaylorModeRows.expressions.getObjVal? (r.key p) = .ok (r.tree p).json := by
  cases r <;> cases p <;> rfl

private def safe : Term → Bool
  | .div num (.mul (.int 2) (.input "r2")) => admissible num
  | e => admissible e

private theorem checked (r : Row) (p : Mode) : safe (r.tree p) = true := by
  cases r <;> cases p <;> rfl

private theorem sound (b : Bindings) (x y : ℝ) (nz : b "r2" y ≠ 0)
    (e : Term) (h : safe e = true) :
    e.SmoothAt (environment b x y) ∧ e.value (environment b x y) = (TaylorSpinProof.eval b y e : ℂ) := by
  unfold safe at h
  split at h
  · have num := correct b x y _ h
    simp [Term.SmoothAt, Term.value, TaylorSpinProof.eval, num.1, num.2, environment, nz]
  · exact correct b x y e h

theorem polynomial_stage {a : Analytic ℝ} (op : RealPhase a) {δ v c s : Curve} {x : ℝ}
    (hd : DifferentiableAt ℝ δ x) (hv : DifferentiableAt ℝ v x)
    (hc : DifferentiableAt ℝ c x) (hs : DifferentiableAt ℝ s x) (p : Mode) (r : Row) :
    Stage (r.key p) (args a δ v c s) (result a δ v c s p r) x TaylorModeRows.expressions := by
  have nz (y : ℝ) : args a δ v c s "r2" y ≠ 0 := by
    change root a 2 6 ≠ 0
    rw [root, op.pow]
    positivity
  apply stage _ (r.tree p) _ _ _ (exported r p)
  · intro k
    unfold args
    split <;> first | exact hd | exact hv | exact hc | exact hs | exact differentiableAt_const _
  · simp [args]
  · intro k _
    unfold seed
    split
    · unfold args
      split <;> simp_all
    · rfl
  · exact (sound _ _ _ (nz x) _ (checked r p)).1
  · apply Filter.Eventually.of_forall
    intro y
    rw [(sound _ _ _ (nz y) _ (checked r p)).2, primal]

end
end TaylorModeProof
