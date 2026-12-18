import CatalogExportProof

/-! The H1 frequency and phase-origin partials hold the sidereal clock
fixed. Isolate this single coefficient, then check that substituting the
actual GPS clock back into both fields gives the production JSON. -/
namespace ClockDerivativeProof
open Lean (Json)
open GeneratorProof WaveformAuthority ExpressionDerivative CatalogDerivativeProof
noncomputable section
set_option maxHeartbeats 3000000
set_option maxRecDepth 5000

inductive Row where | delay | fixed | triaxial

def Row.key : Row → String
  | .delay => "cw_delay_phase" | .fixed => "cw_h1_fixed_h0" | .triaxial => "cw_h1_triaxial"

def Row.group : Row → CatalogExportProof.Group
  | .delay => .detector | _ => .radiation

private def slot := "__fixed_sidereal_clock"

private def isolate : Nat → Json → Json
  | 0,j => j
  | n+1,j => match j with
    | .arr ⟨[.str "*",_,.arr ⟨[.str "-",_,.arr ⟨[.str "floor",_]⟩]⟩]⟩ => .str slot
    | .arr a => .arr ((a.toList.map (isolate n)).toArray)
    | _ => j

private def insertClock : Nat → Json → Json
  | 0,j => j
  | n+1,j => match j with
    | .str s => if s == slot then DetectorAuthority.siderealClock.json else j
    | .arr a => .arr ((a.toList.map (insertClock n)).toArray)
    | _ => j

def restore := insertClock 128

def Row.tree (r : Row) : Term :=
  let j := (r.group.table.getObjVal? r.key).toOption.getD .null
  CatalogDerivativeProof.tree (Lean.Json.mkObj [(r.key,isolate 128 j)]) r.key

theorem original (r : Row) : r.group.table.getObjVal? r.key = .ok (restore r.tree.json) := by
  cases r <;> rfl

def Row.axes : Row → List String
  | .delay => ["frequency"]
  | _ => ["frequency", "origin"]

theorem registered :
    detectorPartials ++ h1Partials =
      [Row.delay, .fixed, .triaxial].map (fun r => (r.key, r.axes)) := by rfl

/-- Differentiating the original clock-containing JSON gives the same
program as substituting the fixed clock after differentiation. -/
theorem substituted (r : Row) {p : String} (hp : p ∈ r.axes) :
    derivative p (restore r.tree.json) = (derivative p r.tree.json).map restore := by
  cases r <;> simp [Row.axes] at hp
  · subst p; cbv
  · rcases hp with rfl | rfl <;> cbv
  · rcases hp with rfl | rfl <;> cbv

def held (ρ : ℝ → String → ℂ) (clock : ℂ) (t : ℝ) (s : String) :=
  if s = slot then clock else ρ t s

/-- Interpret the slot at a supplied fixed clock reading. No derivative
of the detector clock with respect to GPS time is assumed. -/
theorem coordinate {out : Json} (ok : exportJson = .ok out) (r : Row) {p : String} (hp : p ∈ r.axes)
    (ρ : ℝ → String → ℂ) (clock : ℂ) (x : ℝ)
    (inputs : ∀ s, HasDerivAt (fun t => ρ t s) (basis p s) x)
    (smooth : r.tree.SmoothAt (held ρ clock x)) :
    ∃ d, r.group.table.getObjVal? r.key = .ok (restore r.tree.json) ∧
      CatalogExportProof.fetch out r.key p = .ok (restore d) ∧
      ∀ z, Eval (held ρ clock x) d z ↔
        HasDerivAt (fun t => r.tree.value (held ρ clock t)) z x := by
  have fixed : ∀ s, HasDerivAt (fun t => held ρ clock t s) (basis p s) x := by
    intro s
    by_cases h : s = slot
    · have ne : p ≠ slot := fun he => (by cases r <;> decide : slot ∉ r.axes) (he ▸ hp)
      subst s
      simpa [held, basis, ne, Ne.symm ne] using hasDerivAt_const x clock
    · simpa [held, h] using inputs s
  obtain ⟨d,hd,he⟩ := derivative_sound _ p _ smooth
  have deriv := DirectionalProof.hasDerivAt_value _ fixed smooth
  refine ⟨d, original r, ?_, fun z => ⟨fun hz => ?_, fun hz => ?_⟩⟩
  · have derived : derivative p (restore r.tree.json) = .ok (restore d) := by
      rw [substituted r hp, hd]; rfl
    have req : (r.key, r.axes) ∈ r.group.requests := by cases r <;> decide
    exact CatalogExportProof.partial_export ok r.group req hp (original r) derived
  · rw [DirectionalProof.eval_unique hz he]
    exact deriv
  · rw [hz.unique deriv]
    exact he

end
end ClockDerivativeProof
