import TaylorPhaseProof

/-! Varying physical parameters in the circular TaylorF2 phase of
Buonanno et al., arXiv:0907.0700v1, Eq. (3.18). Each input follows a
differentiable real curve. A coordinate partial varies just one input.
The packed row of each stage supplies the derivative used by the next. -/
namespace TaylorParameterProof
open TaylorPhaseProof TaylorCarrierAuthority PhysicalTaylorAuthority GeneratorProof
open scoped Topology
noncomputable section

abbrev Curve := ℝ → ℝ
abbrev Bindings := String → Curve

/-- Input values follow their curves. The seed slots record their velocities
at the point of differentiation and stay fixed while the curve is traversed. -/
def environment (b : Bindings) (x t : ℝ) (s : String) : ℂ :=
  match s.toList with
  | 'd' :: ':' :: name => (deriv (b (String.ofList name)) x : ℝ)
  | _ => b s t

def seed (b : Bindings) (x : ℝ) (s : String) : ℂ :=
  match s.toList with
  | 'd' :: ':' :: _ => 0
  | _ => (deriv (b s) x : ℝ)

structure Stage (k : String) (b : Bindings) (g : Curve) (x : ℝ)
    (table : Lean.Json := expressions) : Prop where
  diff : DifferentiableAt ℝ g x
  packed : Export k (environment b x x) (g x) (deriv g x) table

theorem stage (k : String) (e : Term) (b : Bindings) (g : Curve) (x : ℝ)
    {table : Lean.Json} (row : table.getObjVal? k = .ok e.json)
    (diff : ∀ s, DifferentiableAt ℝ (b s) x)
    (constants : ∀ s ∈ ["pi","gamma","i"], deriv (b s) x = 0)
    (slots : ∀ s ∈ ExpressionDerivative.variables e.json, seed b x s = ((deriv (b s) x : ℝ) : ℂ))
    (smooth : e.SmoothAt (environment b x x))
    (primal : ∀ᶠ t in 𝓝 x, e.value (environment b x t) = (g t : ℂ)) : Stage k b g x table := by
  have inputs : ∀ s, HasDerivAt (fun t => environment b x t s) (seed b x s) x := by
    intro s
    unfold environment seed
    generalize s.toList = l
    split
    · exact hasDerivAt_const x _
    · exact (diff s).hasDerivAt.ofReal_comp
  have hv := DirectionalProof.hasDerivAt_value e inputs smooth
  have hreal := Complex.reCLM.hasFDerivAt.comp_hasDerivAt x hv
  have hg : DifferentiableAt ℝ g x := by
    apply (hreal.congr_of_eventuallyEq _).differentiableAt
    filter_upwards [primal] with y hy
    simp [hy]
  refine ⟨hg, certify _ _ row _ _ inputs smooth ?_ ?_ primal hg.hasDerivAt⟩
  · intro s hs
    have h := constants s hs
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl <;> simp [seed, h]
  · intro s hs
    rw [slots s hs]
    simp [environment]

inductive Slot where
  | p0 | p2 | p3 | p4 | p5 | l5 | p6 | l6 | p7

def Slot.name : Slot → String
  | .p0 => "phi0" | .p2 => "phi2" | .p3 => "phi3" | .p4 => "phi4"
  | .p5 => "phi5" | .l5 => "phi5_log" | .p6 => "phi6" | .l6 => "phi6_log" | .p7 => "phi7"

def Slot.expr : Slot → WaveformExpression.Scalar
  | .p0 => phi0 | .p2 => phi2 | .p3 => phi3 | .p4 => phi4
  | .p5 => phi5 | .l5 => phi5Log | .p6 => phi6 | .l6 => phi6Log | .p7 => phi7

def Slot.get (c : Coefficients) : Slot → ℝ
  | .p0 => c.p0 | .p2 => c.p2 | .p3 => c.p3 | .p4 => c.p4
  | .p5 => c.p5 | .l5 => c.l5 | .p6 => c.p6 | .l6 => c.l6 | .p7 => c.p7

def Slot.tree (s : Slot) := (readTerm s.expr).get (by cases s <;> rfl)

def pnInputs (a : Analytic ℝ) (η : Curve) : Bindings
  | "eta" => η | "pi" => fun _ => a.π | "gamma" => fun _ => a.γ | _ => fun _ => 0

private theorem slots_ok (b : Bindings) (x : ℝ) (s : String)
    (h : s ∈ ["eta","pi","gamma"]) : seed b x s = ((deriv (b s) x : ℝ) : ℂ) := by
  simp at h
  rcases h with rfl | rfl | rfl <;> rfl

set_option maxHeartbeats 2200000 in
theorem pn_stage (a : Analytic ℝ) {η : Curve} {x : ℝ} (he : DifferentiableAt ℝ η x) (s : Slot) :
    Stage s.name (pnInputs a η) (fun t => s.get (coefficients a (η t))) x := by
  apply stage _ s.tree
  · cases s <;> cbv
  · intro k
    unfold pnInputs
    split <;> first | exact he | exact differentiableAt_const _
  · simp [pnInputs]
  · intro k hk
    apply slots_ok
    have h : (ExpressionDerivative.variables s.tree.json).all (fun z => ["eta","pi","gamma"].contains z) = true := by
      cases s <;> cbv
    simpa using List.all_eq_true.mp h k hk
  · cases s <;> (conv => arg 2; cbv) <;> simp [Term.SmoothAt, Term.value]
  · apply Filter.Eventually.of_forall
    intro y
    cases s <;> (conv => lhs; arg 2; cbv) <;> simp only [Slot.get, coefficients] <;>
      (conv => rhs; arg 1; arg 3; cbv) <;> simp [Term.value, environment, pnInputs, value]


end
end TaylorParameterProof
