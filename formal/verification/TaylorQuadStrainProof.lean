import TaylorQuadRawProof
import TaylorSpinStrainProof

/-! Physical finite-size TaylorF2 strain. The selected quadrupole correction is
    added to the tidal background at the signal and optional reference frequencies.
    Both bodies' finite-size parameters, and all inherited source curves, may vary. -/
namespace TaylorQuadProof
open PhysicalTaylorAuthority TaylorParameterProof TaylorPhaseProof TaylorProjectionProof GeneratorProof
noncomputable section

private def selected (s : Coefficient) (a : Analytic ℝ) (b : QuadPath) (on : Selection) : Curve :=
  fun t => if on s.name then raw s a b t else 0

private theorem selected_diff (s : Coefficient) (a : Analytic ℝ) {b : QuadPath} (on : Selection)
    {x : ℝ} (h : b.Regular x) : DifferentiableAt ℝ (selected s a b on) x := by
  unfold selected
  by_cases enabled : on s.name
  · simpa [enabled] using (raw_stage s a h).diff
  · simp [enabled]

def quadInputs (a : Analytic ℝ) (b : QuadPath) (on : Selection) (f : Curve) : Bindings
  | "eta" => b.toBinaryPath.ratio | "v" => vAt b.toBinaryPath.mass f
  | "background" => TaylorSpinProof.tidalAt a b.toSpinPath on f
  | "Q4" => selected .q4 a b on | "Q6" => selected .q6 a b on
  | "Q7_tail" => selected .tail a b on | "Q7_cubic" => selected .cubic a b on
  | _ => fun _ => 0

inductive Row where | correction | intrinsic

def Row.name : Row → String
  | .correction => "quadrupole_correction" | .intrinsic => "quadrupole_intrinsic"

def Row.expr : Row → WaveformExpression.Scalar
  | .correction => TaylorCarrierAuthority.quadrupoleCorrection | .intrinsic => TaylorCarrierAuthority.quadrupoleIntrinsic

private def Row.tree (r : Row) := (readTerm r.expr).get (by cases r <;> rfl)

def quadValue (r : Row) (a : Analytic ℝ) (b : QuadPath) (on : Selection) (f : Curve) : Curve := fun t =>
  value a (fun k => quadInputs a b on f k t) r.expr

theorem row_stage (r : Row) {a : Analytic ℝ} (op : RealPhase a) {b : QuadPath} (on : Selection)
    {f : Curve} {x : ℝ} (h : b.Regular x) (hf : DifferentiableAt ℝ f x) (pf : 0 < f x) :
    Stage r.name (quadInputs a b on f) (quadValue r a b on f) x := by
  have spin := TaylorSpinProof.corrections op on h.spin.binary (TaylorSpinProof.rawDifferentiable a h.spin) hf pf
  have dv := (speed_stage h.spin.binary.mass hf h.spin.binary.mass_pos pf).diff
  have pv : 0 < vAt b.toBinaryPath.mass f x := by unfold vAt speed; have := h.spin.binary.mass_pos; positivity
  apply stage _ r.tree
  · cases r <;> rfl
  · intro k
    unfold quadInputs
    split <;> first
      | exact h.spin.binary.ratio
      | exact dv
      | exact spin.tidal.diff
      | exact selected_diff _ a on h
      | exact differentiableAt_const _
  · simp [quadInputs]
  · cases r <;> (conv in ExpressionDerivative.variables _ => cbv) <;> simp [seed]
  · cases r <;> (conv => arg 2; cbv) <;>
      simp [Term.SmoothAt, Term.value, environment, quadInputs, h.spin.binary.ratio_pos.ne', pv.ne']
  · apply Filter.Eventually.of_forall
    intro t
    cases r <;> (conv => lhs; arg 2; cbv) <;> simp only [quadValue, Row.expr] <;>
      (conv => rhs; arg 1; arg 3; cbv) <;> simp [Term.value, environment, value, quadInputs]

/-- The source's two body quadrupoles and the four selection flags are those
    used by PhysicalTaylorAuthority.intrinsic on the finite-size branch. -/
theorem atFrequency_eq {a : Analytic ℝ} (op : RealPhase a) (b : QuadPath) (on : Selection) (f : Curve) (t : ℝ) :
    atFrequency .quadrupole a (b.source t) on (f t) = quadValue .intrinsic a b on f t := by
  change intrinsic .quadrupole a (b.source t).binary on (a.pow (a.π*b.toBinaryPath.mass t*f t) 1 3) = _
  have hv : a.pow (a.π*b.toBinaryPath.mass t*f t) 1 3 = vAt b.toBinaryPath.mass f t := by
    simp [op.pi, op.pow, vAt, speed]
  rw [hv]
  rfl

def phase (a : Analytic ℝ) (b : QuadPath) (on : Selection) : Curve := fun t =>
  observedPhase .quadrupole a (b.source t) on (b.f t) (b.ref.map (· t))

def reference (a : Analytic ℝ) (b : QuadPath) (on : Selection) :=
  b.ref.map (quadValue .intrinsic a b on)

def phaseTangent (a : Analytic ℝ) (b : QuadPath) (on : Selection) (x : ℝ) :=
  observerSlope (quadValue .intrinsic a b on b.f) b.f b.tc b.phic (reference a b on) x

private theorem phase_eq {a : Analytic ℝ} (op : RealPhase a) (b : QuadPath) (on : Selection) :
    phase a b on = gaugeAt (quadValue .intrinsic a b on b.f) b.f b.tc b.phic (reference a b on) := by
  funext t
  unfold phase
  rw [congrFun (observed_eq_for .quadrupole op (b.source t) on _) (b.f t)]
  unfold gaugeAt reference
  cases b.ref with
  | none =>
    change atFrequency .quadrupole a (b.source t) on (b.f t) + _ - _ - _ = _
    rw [atFrequency_eq op b on b.f t]
    rfl
  | some r =>
    change atFrequency .quadrupole a (b.source t) on (b.f t) - atFrequency .quadrupole a (b.source t) on (r t) +
      _ - _ + _ = _
    rw [atFrequency_eq op b on b.f t, atFrequency_eq op b on r t]
    rfl

structure StrainCertificate (a : Analytic ℝ) (b : QuadPath) (on : Selection) (x : ℝ) : Prop where
  spinRows : ∀ s : TaylorSpinProof.Coefficient, Stage s.name (TaylorSpinProof.inputs a b.toSpinPath) (TaylorSpinProof.raw s a b.toSpinPath)
    x TaylorCoefficientRows.expressions
  tidal : TaylorSpinProof.PhaseStages .tidal a b.toSpinPath on x
  finiteSize : ∀ s : Coefficient, Stage s.name (rawInputs a b) (raw s a b) x TaylorQuadRows.expressions
  correction : ∀ (r : Row) (f : Curve), DifferentiableAt ℝ f x → 0 < f x → Stage r.name (quadInputs a b on f) (quadValue r a b on f) x
  observer : Stage (gaugeKey ((reference a b on).map (· x)))
    (observerInputs (quadValue .intrinsic a b on b.f) b.f b.tc b.phic (reference a b on)) (phase a b on) x
  phaseDerivative : HasDerivAt (phase a b on) (phaseTangent a b on x) x
  amplitude : Export "amplitude" (b.toBinaryPath.ampEnv x) (b.toBinaryPath.amp a x) (b.toBinaryPath.ampTangent x)
  projected : VaryingProjected a (b.toBinaryPath.amp a) (phase a b on) b.inclination x
    (b.toBinaryPath.ampTangent x) (phaseTangent a b on x) (deriv b.inclination x)
  derivative : ∀ c, HasDerivAt (fun t => component c
      (quadStrain a (b.source t) on (b.f t) (b.ref.map (· t))))
    (varyingTangent c (b.toBinaryPath.amp a x) (phase a b on x) (b.inclination x)
      (b.toBinaryPath.ampTangent x) (phaseTangent a b on x) (deriv b.inclination x)) x

/-- A fixed selection of PN terms admits simultaneous parameter tangents. A
    present reference frequency follows its own positive differentiable curve. -/
theorem strain_parameters {a : Analytic ℝ} (op : RealPhase a) (hc : a.cos = Real.cos) (hs : a.sin = Real.sin)
    {b : QuadPath} (on : Selection) {x : ℝ} (h : b.Regular x) : StrainCertificate a b on x := by
  have stages := fun (r : Row) (f : Curve) (hf : DifferentiableAt ℝ f x) (pf : 0 < f x) =>
    row_stage r op on h hf pf
  have dr : DifferentiableAt ℝ ((reference a b on).getD (fun _ => 0)) x := by
    unfold reference
    cases eq : b.ref with
    | none => exact differentiableAt_const _
    | some r =>
      obtain ⟨dr, pr⟩ := h.spin.binary.reference r (by simp [eq])
      exact (stages .intrinsic r dr pr).diff
  obtain ⟨obs, vel⟩ := gauge_stage (reference a b on) (stages .intrinsic b.f h.spin.binary.f h.spin.binary.positiveF).diff
    h.spin.binary.f h.spin.binary.tc h.spin.binary.phic dr
  have ph := obs.diff.hasDerivAt
  rw [vel] at ph
  rw [← phase_eq op] at obs ph
  obtain ⟨amp, packed⟩ := BinaryPath.amplitude_parameters op h.spin.binary
  have proj := project_varying a hc hs amp ph h.spin.binary.inclination.hasDerivAt
  refine ⟨TaylorSpinProof.raw_stage a h.spin,
    TaylorSpinProof.phase_of_raw .tidal op on h.spin (TaylorSpinProof.rawDifferentiable a h.spin),
    fun s => raw_stage s a h, stages, obs, ph, packed, proj, fun c => ?_⟩
  obtain ⟨_, _, _, _, _, physical⟩ := proj c
  exact physical

end
end TaylorQuadProof
