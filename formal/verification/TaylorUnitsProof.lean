import TaylorStageProof

/-! Conversion from component masses in solar masses and luminosity distance in
    Mpc to the Taylor variables. The SI constants are the versioned project
    constants in SourceCompositions. The two bodies retain their input order. -/
namespace TaylorUnitsProof
noncomputable section
open TaylorParameterProof TaylorPhaseProof GeneratorProof
open SourceCompositions (taylorPhysicalExpressions taylorPhysicalRows)

def solarMassSeconds : ℝ := (66743/10^15) * (19884098706980507*10^14) / 299792458^3
def mpcSeconds : ℝ := (3085677581491367*10^7) / 299792458

def massSeconds (m₁ m₂ : ℝ) := (m₁ + m₂) * solarMassSeconds
def distanceSeconds (distance : ℝ) := distance * mpcSeconds
def signedDelta (m₁ m₂ : ℝ) := (m₁-m₂)/(m₁+m₂)
def symmetricEta (m₁ m₂ : ℝ) := m₁*m₂/(m₁+m₂)^2

theorem massSeconds_pos {m₁ m₂ : ℝ} (h₁ : 0 < m₁) (h₂ : 0 < m₂) : 0 < massSeconds m₁ m₂ := by
  unfold massSeconds solarMassSeconds
  positivity

theorem distanceSeconds_pos {d : ℝ} (h : 0 < d) : 0 < distanceSeconds d := by
  unfold distanceSeconds mpcSeconds
  positivity

theorem symmetricEta_pos {m₁ m₂ : ℝ} (h₁ : 0 < m₁) (h₂ : 0 < m₂) : 0 < symmetricEta m₁ m₂ := by
  unfold symmetricEta
  positivity

/-- The physical binary stores δ and reconstructs η from it. -/
theorem eta_from_delta {m₁ m₂ : ℝ} (h₁ : 0 < m₁) (h₂ : 0 < m₂) :
    symmetricEta m₁ m₂ = (1 - signedDelta m₁ m₂ ^ 2)/4 := by
  have h : m₁+m₂ ≠ 0 := (add_pos h₁ h₂).ne'
  unfold symmetricEta signedDelta
  field_simp
  ring

theorem mass_seconds_deriv {m₁ m₂ : Curve} {x d₁ d₂ : ℝ}
    (h₁ : HasDerivAt m₁ d₁ x) (h₂ : HasDerivAt m₂ d₂ x) :
    HasDerivAt (fun t => massSeconds (m₁ t) (m₂ t)) ((d₁+d₂)*solarMassSeconds) x :=
  (h₁.add h₂).mul_const _

theorem distance_seconds_deriv {d : Curve} {x dd : ℝ} (h : HasDerivAt d dd x) :
    HasDerivAt (fun t => distanceSeconds (d t)) (dd*mpcSeconds) x := h.mul_const _

theorem delta_deriv {m₁ m₂ : Curve} {x d₁ d₂ : ℝ}
    (h₁ : HasDerivAt m₁ d₁ x) (h₂ : HasDerivAt m₂ d₂ x)
    (p₁ : 0 < m₁ x) (p₂ : 0 < m₂ x) :
    HasDerivAt (fun t => signedDelta (m₁ t) (m₂ t))
      (2*(m₂ x*d₁ - m₁ x*d₂)/(m₁ x+m₂ x)^2) x := by
  convert (h₁.sub h₂).div (h₁.add h₂) (add_pos p₁ p₂).ne' using 1
  · rfl
  simp only [Pi.add_apply, Pi.sub_apply]
  ring

theorem eta_deriv {m₁ m₂ : Curve} {x d₁ d₂ : ℝ}
    (h₁ : HasDerivAt m₁ d₁ x) (h₂ : HasDerivAt m₂ d₂ x)
    (p₁ : 0 < m₁ x) (p₂ : 0 < m₂ x) :
    HasDerivAt (fun t => symmetricEta (m₁ t) (m₂ t))
      ((m₁ x-m₂ x)*(m₁ x*d₂-m₂ x*d₁)/(m₁ x+m₂ x)^3) x := by
  have h : m₁ x + m₂ x ≠ 0 := (add_pos p₁ p₂).ne'
  convert (h₁.mul h₂).div ((h₁.add h₂).pow 2) (pow_ne_zero 2 h) using 1
  · rfl
  simp only [Pi.add_apply, Pi.mul_apply, Pi.pow_apply]
  field_simp
  ring

inductive Quantity where | mass | distance | delta | eta

def Quantity.name : Quantity → String
  | .mass => "mass_seconds" | .distance => "distance_seconds"
  | .delta => "signed_delta" | .eta => "symmetric_eta"

def Quantity.value (q : Quantity) (m₁ m₂ d : ℝ) : ℝ := match q with
  | .mass => massSeconds m₁ m₂ | .distance => distanceSeconds d
  | .delta => signedDelta m₁ m₂ | .eta => symmetricEta m₁ m₂

private def treeOf (name : String) : Option Term := do
  readTerm (← taylorPhysicalRows.lookup name)

private def Quantity.tree (q : Quantity) := (treeOf q.name).get (by cases q <;> rfl)

def bindings (m₁ m₂ distance : Curve) : Bindings
  | "mass1" => m₁ | "mass2" => m₂ | "distance" => distance | _ => fun _ => 0

/-- All four rows come from the same list of expressions as TaylorTestOracle. -/
def PhysicalStages (m₁ m₂ distance : Curve) (x : ℝ) : Prop :=
  ∀ q : Quantity, Stage q.name (bindings m₁ m₂ distance)
    (fun t => q.value (m₁ t) (m₂ t) (distance t)) x taylorPhysicalExpressions

theorem conversions {m₁ m₂ distance : Curve} {x : ℝ}
    (h₁ : DifferentiableAt ℝ m₁ x) (h₂ : DifferentiableAt ℝ m₂ x)
    (hd : DifferentiableAt ℝ distance x) (p₁ : 0 < m₁ x) (p₂ : 0 < m₂ x) :
    PhysicalStages m₁ m₂ distance x := by
  intro q
  apply stage _ q.tree (table := taylorPhysicalExpressions)
  · cases q <;> cbv
  · intro s
    unfold bindings
    split <;> first | exact h₁ | exact h₂ | exact hd | exact differentiableAt_const _
  · simp [bindings]
  · intro s hs
    have allNames : (ExpressionDerivative.variables q.tree.json).all
        (fun n => ["mass1","mass2","distance"].contains n) = true := by cases q <;> cbv
    have h : s ∈ ["mass1","mass2","distance"] := by simpa using List.all_eq_true.mp allNames s hs
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with rfl | rfl | rfl <;> rfl
  · have h : m₁ x + m₂ x ≠ 0 := (add_pos p₁ p₂).ne'
    cases q <;> (conv => arg 2; cbv) <;>
      norm_num [Term.SmoothAt, Term.value, environment, bindings, ← Complex.ofReal_add, h]
  · apply Filter.Eventually.of_forall
    intro t
    cases q <;> (conv => lhs; arg 2; cbv) <;>
      simp [Term.value, environment, bindings, Quantity.value, massSeconds, solarMassSeconds,
        distanceSeconds, mpcSeconds, signedDelta, symmetricEta]
    ring

/-- The additional helper in the same exported table adds a correction to a
    phase. Both input phases may vary. -/
def sumBindings (base correction : Curve) : Bindings
  | "base" => base | "correction" => correction | _ => fun _ => 0

theorem phase_sum_stage {base correction : Curve} {x : ℝ}
    (hb : DifferentiableAt ℝ base x) (hc : DifferentiableAt ℝ correction x) :
    Stage "phase_sum" (sumBindings base correction) (fun t => base t + correction t) x
      taylorPhysicalExpressions := by
  let e := (treeOf "phase_sum").get (by rfl)
  apply stage _ e (table := taylorPhysicalExpressions) (row := by cbv)
  · intro s
    unfold sumBindings
    split <;> first | exact hb | exact hc | exact differentiableAt_const _
  · simp [sumBindings]
  · intro s hs
    have ns : ExpressionDerivative.variables e.json = ["base","correction"] := by cbv
    rw [ns] at hs
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl <;> rfl
  · trivial
  · exact Filter.Eventually.of_forall (fun _ => Complex.ofReal_add _ _ |>.symm)

end
end TaylorUnitsProof
