import DirectionalProof
import PhysicalTaylorAuthority

/-! The leading quadrupole projection, on the same Fourier-minus convention as
    the paper-derived Taylor carrier. Amplitude, phase, and inclination can
    vary together along any differentiable real-parameter curve. -/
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

/-- Inclination derivative of the geometric weight of the selected polarization. -/
noncomputable def gainSlope (c : Channel) (i di : ℝ) : ℂ := match c with
  | .plus => ((-Real.cos i * Real.sin i * di : ℝ) : ℂ)
  | .cross => Complex.I * ((Real.sin i * di : ℝ) : ℂ)

noncomputable def varyingTangent (c : Channel) (A P i dA dP di : ℝ) : ℂ :=
  gainSlope c i di * ((A : ℂ) * Complex.exp (-Complex.I * P)) + tangent c A P dA dP i

private noncomputable def fixed (dA dP di : ℝ) : String → ℂ
  | "i" => Complex.I
  | "d:amplitude" => dA | "d:phase" => dP | "d:inclination" => di | _ => 0

/-- Bind all three physical inputs and their corresponding tangent slots. -/
noncomputable def varyingInputs (A P i dA dP di : ℝ) (s : String) : ℂ :=
  if s = "amplitude" then A else if s = "phase" then P else
    if s = "inclination" then i else fixed dA dP di s

/-- Environment of the fixed-inclination frequency specialization. -/
noncomputable def inputs (A P dA dP inclination : ℝ) : String → ℂ :=
  varyingInputs A P inclination dA dP 0

private noncomputable def seed (dA dP di : ℝ) (s : String) : ℂ :=
  if s = "amplitude" then dA else if s = "phase" then dP else
    if s = "inclination" then di else 0

/-- Both named exports pack the physical strains and the derivatives of those
    strains, evaluated with the supplied input values and velocities. -/
private def projectionCertificate (a : Analytic ℝ) (A P i : ℝ → ℝ) (x : ℝ)
    (ρ : String → ℂ) (velocity : Channel → ℂ) : Prop :=
  ∀ c : Channel, ∃ d : Json,
    TaylorCarrierAuthority.expressions.getObjVal? c.name = .ok c.expression.json ∧
    ExpressionDerivative.packed c.expression.json = .ok (.arr #[c.expression.json, d]) ∧
    Eval ρ c.expression.json (component c (project a (A x) (P x) (i x))) ∧
    Eval ρ d (velocity c) ∧
    HasDerivAt (fun t => component c (project a (A t) (P t) (i t))) (velocity c) x

/-- The two exported polarization rows at fixed inclination. -/
def Projected (a : Analytic ℝ) (A P : ℝ → ℝ) (x dA dP inclination : ℝ) : Prop :=
  projectionCertificate a A P (fun _ => inclination) x (inputs (A x) (P x) dA dP inclination)
    (fun c => tangent c (A x) (P x) dA dP inclination)

/-- The same exported rows for simultaneously varying amplitude, phase and inclination. -/
def VaryingProjected (a : Analytic ℝ) (A P i : ℝ → ℝ) (x dA dP di : ℝ) : Prop :=
  projectionCertificate a A P i x (varyingInputs (A x) (P x) (i x) dA dP di)
    (fun c => varyingTangent c (A x) (P x) (i x) dA dP di)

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

private theorem gain_deriv (c : Channel) {i : ℝ → ℝ} {x di : ℝ} (hi : HasDerivAt i di x) :
    HasDerivAt (fun t => gain c (i t)) (gainSlope c (i x) di) x := by
  cases c with
  | plus =>
    convert (((hi.cos.pow 2).const_add 1).div_const 2).ofReal_comp using 1
    · rfl
    simp [gainSlope]
    ring
  | cross =>
    convert (hi.cos.ofReal_comp.const_mul (-Complex.I)) using 1
    · rfl
    simp [gainSlope]

private theorem projected_deriv (c : Channel) (a : Analytic ℝ) (hc : a.cos = Real.cos)
    (hs : a.sin = Real.sin) {A P i : ℝ → ℝ} {x dA dP di : ℝ}
    (ha : HasDerivAt A dA x) (hp : HasDerivAt P dP x) (hi : HasDerivAt i di x) :
    HasDerivAt (fun t => component c (project a (A t) (P t) (i t)))
      (varyingTangent c (A x) (P x) (i x) dA dP di) x := by
  simp only [project_value c a hc hs]
  have he := (hp.ofReal_comp.const_mul (-Complex.I)).cexp
  convert (gain_deriv c hi).mul (ha.ofReal_comp.mul he) using 1
  simp only [varyingTangent, tangent, Pi.mul_apply]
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

private theorem value (c : Channel) (A P i dA dP di : ℝ) :
    (term c).value (varyingInputs A P i dA dP di) =
      gain c i * ((A : ℂ) * Complex.exp (-Complex.I * P)) := by
  cases c <;> simp [term, carrierTerm, Term.value, varyingInputs, fixed, gain, Complex.ofReal_cos]
  ring

private theorem smooth (c : Channel) (ρ : String → ℂ) : (term c).SmoothAt ρ := by
  cases c <;> norm_num [term, carrierTerm, Term.SmoothAt, Term.value]

private theorem seed_slots (c : Channel) (A P i dA dP di : ℝ) (s : String)
    (h : s ∈ ExpressionDerivative.variables (term c).json) :
    varyingInputs A P i dA dP di ("d:" ++ s) = seed dA dP di s := by
  have names : ExpressionDerivative.variables (term c).json = (match c with
    | .plus => ["inclination","inclination","amplitude","phase"]
    | .cross => ["inclination","amplitude","phase"]) := by cases c <;> cbv
  rw [names] at h
  cases c <;> simp only [List.mem_cons, List.not_mem_nil, or_false] at h
  · rcases h with rfl | rfl | rfl | rfl <;> rfl
  · rcases h with rfl | rfl | rfl <;> rfl

private theorem input_derivs {A P i : ℝ → ℝ} {x dA dP di : ℝ}
    (ha : HasDerivAt A dA x) (hp : HasDerivAt P dP x) (hi : HasDerivAt i di x) (s : String) :
    HasDerivAt (fun t => varyingInputs (A t) (P t) (i t) dA dP di s) (seed dA dP di s) x := by
  by_cases h : s = "amplitude"
  · simpa [varyingInputs, seed, h] using ha.ofReal_comp
  by_cases k : s = "phase"
  · simpa [varyingInputs, seed, k] using hp.ofReal_comp
  by_cases j : s = "inclination"
  · simpa [varyingInputs, seed, j] using hi.ofReal_comp
  simpa [varyingInputs, seed, h, k, j] using hasDerivAt_const x (fixed dA dP di s)

theorem project_varying (a : Analytic ℝ) (hc : a.cos = Real.cos) (hs : a.sin = Real.sin)
    {A P i : ℝ → ℝ} {x dA dP di : ℝ}
    (ha : HasDerivAt A dA x) (hp : HasDerivAt P dP x) (hi : HasDerivAt i di x) :
    VaryingProjected a A P i x dA dP di := by
  intro c
  have physical := projected_deriv c a hc hs ha hp hi
  have agrees (t : ℝ) : (term c).value (varyingInputs (A t) (P t) (i t) dA dP di) =
      component c (project a (A t) (P t) (i t)) := by
    rw [value, project_value c a hc hs]
  have constants : ∀ s ∈ ["pi", "gamma", "i"], seed dA dP di s = 0 := by simp [seed]
  obtain ⟨d, hpacked, he⟩ := DirectionalProof.packed_sound (term c)
    (input_derivs ha hp hi) (smooth c _) constants (seed_slots c _ _ _ _ _ _)
  have source := exported c
  refine ⟨d, source.2, ?_, ⟨term c, source.1, agrees x⟩, ?_, physical⟩
  · rwa [← source.1]
  · apply (he _).mpr
    simpa only [agrees] using physical

theorem project_sound (a : Analytic ℝ) (hc : a.cos = Real.cos) (hs : a.sin = Real.sin)
    {A P : ℝ → ℝ} {x dA dP : ℝ} (inclination : ℝ)
    (ha : HasDerivAt A dA x) (hp : HasDerivAt P dP x) :
    Projected a A P x dA dP inclination := by
  have gain_zero (c : Channel) : gainSlope c inclination 0 = 0 := by cases c <;> simp [gainSlope]
  simpa only [Projected, VaryingProjected, inputs, varyingTangent, gain_zero, zero_mul, zero_add]
    using project_varying a hc hs ha hp (hasDerivAt_const x inclination)

end TaylorProjectionProof
