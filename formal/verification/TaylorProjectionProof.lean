import DirectionalProof
import PhysicalTaylorAuthority

/-! The leading quadrupole projection, on the same Fourier-minus convention as
    the paper-derived Taylor carrier. The independent variable is real and the
    inclination is fixed; both amplitude and phase can vary. -/
namespace TaylorProjectionProof
open Lean (Json)
open GeneratorProof PhysicalTaylorAuthority

inductive Channel where | plus | cross

def Channel.name : Channel → String | .plus => "plus" | .cross => "cross"

def Channel.expression : Channel → WaveformExpression.Scalar
  | .plus => TaylorCarrierAuthority.polarizations.1
  | .cross => TaylorCarrierAuthority.polarizations.2

/-- Read one complex strain from the physical (real, imaginary) output pairs. -/
def component (c : Channel) (h : Polarizations ℝ) : ℂ := match c with
  | .plus => ⟨h.1.1, h.1.2⟩ | .cross => ⟨h.2.1, h.2.2⟩

noncomputable def gain (c : Channel) (inclination : ℝ) : ℂ := match c with
  | .plus => (((1 + Real.cos inclination ^ 2) / 2 : ℝ) : ℂ)
  | .cross => -Complex.I * (Real.cos inclination : ℂ)

/-- The physical channel tangent, with the amplitude and phase velocities
    supplied by the upstream frequency-dependent waveform. -/
noncomputable def tangent (c : Channel) (A P dA dP inclination : ℝ) : ℂ :=
  gain c inclination * (((dA : ℂ) - Complex.I * A * dP) * Complex.exp (-Complex.I * P))

private noncomputable def fixed (dA dP inclination : ℝ) : String → ℂ
  | "i" => Complex.I | "inclination" => inclination
  | "d:amplitude" => dA | "d:phase" => dP | _ => 0

/-- Bind the physical variables, imaginary unit, and incoming tangent slots. -/
noncomputable def inputs (A P dA dP inclination : ℝ) (s : String) : ℂ :=
  if s = "amplitude" then A else if s = "phase" then P else fixed dA dP inclination s

private noncomputable def seed (dA dP : ℝ) (s : String) : ℂ :=
  if s = "amplitude" then dA else if s = "phase" then dP else 0

/-- For each polarization the named export packs the actual primal and a
    tangent. They evaluate to the physical strain and its analytic derivative. -/
def Projected (a : Analytic ℝ) (A P : ℝ → ℝ) (x dA dP inclination : ℝ) : Prop :=
  ∀ c : Channel, ∃ d : Json,
    TaylorCarrierAuthority.expressions.getObjVal? c.name = .ok c.expression.json ∧
    ExpressionDerivative.packed c.expression.json = .ok (.arr #[c.expression.json, d]) ∧
    Eval (inputs (A x) (P x) dA dP inclination) c.expression.json
      (component c (project a (A x) (P x) inclination)) ∧
    Eval (inputs (A x) (P x) dA dP inclination) d (tangent c (A x) (P x) dA dP inclination) ∧
    HasDerivAt (fun t => component c (project a (A t) (P t) inclination))
      (tangent c (A x) (P x) dA dP inclination) x

private theorem minus_phase (P : ℝ) : Complex.exp (-Complex.I * P) =
    (Real.cos P : ℂ) - (Real.sin P : ℂ) * Complex.I := by
  rw [show -Complex.I * (P : ℂ) = ((-P : ℝ) : ℂ) * Complex.I by push_cast; ring,
    Complex.exp_ofReal_mul_I]
  simp [sub_eq_add_neg]

private theorem project_value (c : Channel) (a : Analytic ℝ) (hc : a.cos = Real.cos)
    (hs : a.sin = Real.sin) (A P inclination : ℝ) :
    component c (project a A P inclination) =
      gain c inclination * ((A : ℂ) * Complex.exp (-Complex.I * P)) := by
  rw [minus_phase]
  cases c <;> apply Complex.ext <;>
    simp only [component, project, gain, hc, hs, Complex.mul_re, Complex.mul_im,
      Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im, Complex.neg_re,
      Complex.neg_im, Complex.sub_re, Complex.sub_im] <;> ring

private theorem projected_deriv (c : Channel) (a : Analytic ℝ) (hc : a.cos = Real.cos)
    (hs : a.sin = Real.sin) {A P : ℝ → ℝ} {x dA dP : ℝ} (inclination : ℝ)
    (ha : HasDerivAt A dA x) (hp : HasDerivAt P dP x) :
    HasDerivAt (fun t => component c (project a (A t) (P t) inclination))
      (tangent c (A x) (P x) dA dP inclination) x := by
  simp only [project_value c a hc hs]
  have he := (hp.ofReal_comp.const_mul (-Complex.I)).cexp
  convert (ha.ofReal_comp.mul he).const_mul (gain c inclination) using 1
  unfold tangent
  ring

private def carrierTerm : Term :=
  .mul (.input "amplitude") (.exp (.mul (.neg (.input "i")) (.input "phase")))

private def term (c : Channel) : Term :=
  let k := Term.cos (.input "inclination")
  match c with
  | .plus => .div (.mul (.add (.int 1) (.mul k k)) carrierTerm) (.int 2)
  | .cross => .mul (.mul (.neg (.input "i")) k) carrierTerm

/-- The witnesses used by the general soundness theorem encode exactly the
    actual production trees and named table entries. -/
private theorem exported (c : Channel) :
    (term c).json = c.expression.json ∧
      TaylorCarrierAuthority.expressions.getObjVal? c.name = .ok c.expression.json := by
  cases c <;> exact ⟨rfl, by cbv⟩

private theorem value (c : Channel) (A P dA dP inclination : ℝ) :
    (term c).value (inputs A P dA dP inclination) =
      gain c inclination * ((A : ℂ) * Complex.exp (-Complex.I * P)) := by
  cases c <;> simp [term, carrierTerm, Term.value, inputs, fixed, gain, Complex.ofReal_cos]
  ring

private theorem smooth (c : Channel) (ρ : String → ℂ) : (term c).SmoothAt ρ := by
  cases c <;> norm_num [term, carrierTerm, Term.SmoothAt, Term.value]

private theorem seed_slots (c : Channel) (A P dA dP inclination : ℝ) (s : String)
    (h : s ∈ ExpressionDerivative.variables (term c).json) :
    inputs A P dA dP inclination ("d:" ++ s) = seed dA dP s := by
  have names : ExpressionDerivative.variables (term c).json = (match c with
    | .plus => ["inclination","inclination","amplitude","phase"]
    | .cross => ["inclination","amplitude","phase"]) := by cases c <;> cbv
  rw [names] at h
  cases c <;> simp only [List.mem_cons, List.not_mem_nil, or_false] at h
  · rcases h with rfl | rfl | rfl | rfl <;> rfl
  · rcases h with rfl | rfl | rfl <;> rfl

private theorem input_derivs {A P : ℝ → ℝ} {x dA dP : ℝ} (inclination : ℝ)
    (ha : HasDerivAt A dA x) (hp : HasDerivAt P dP x) (s : String) :
    HasDerivAt (fun t => inputs (A t) (P t) dA dP inclination s) (seed dA dP s) x := by
  by_cases h : s = "amplitude"
  · simpa [inputs, seed, h] using ha.ofReal_comp
  by_cases k : s = "phase"
  · simpa [inputs, seed, k] using hp.ofReal_comp
  simpa [inputs, seed, h, k] using hasDerivAt_const x (fixed dA dP inclination s)

theorem project_sound (a : Analytic ℝ) (hc : a.cos = Real.cos) (hs : a.sin = Real.sin)
    {A P : ℝ → ℝ} {x dA dP : ℝ} (inclination : ℝ)
    (ha : HasDerivAt A dA x) (hp : HasDerivAt P dP x) :
    Projected a A P x dA dP inclination := by
  intro c
  have physical := projected_deriv c a hc hs inclination ha hp
  have agrees (t : ℝ) : (term c).value (inputs (A t) (P t) dA dP inclination) =
      component c (project a (A t) (P t) inclination) := by
    rw [value, project_value c a hc hs]
  have constants : ∀ s ∈ ["pi", "gamma", "i"], seed dA dP s = 0 := by
    simp [seed]
  obtain ⟨d, hpacked, he⟩ := DirectionalProof.packed_sound (term c)
    (input_derivs inclination ha hp) (smooth c _) constants (seed_slots c _ _ _ _ _)
  have source := exported c
  refine ⟨d, source.2, ?_, ⟨term c, source.1, agrees x⟩, ?_, physical⟩
  · rwa [← source.1]
  · apply (he _).mpr
    simpa only [agrees] using physical

end TaylorProjectionProof
