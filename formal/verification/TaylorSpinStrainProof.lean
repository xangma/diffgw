import TaylorRawProof
import TaylorSpinCorrectionProof

/-! Parameter derivatives of the unwindowed aligned-spin and tidal TaylorF2
    polarizations. Coefficient stages supply the physical spin and deformability
    velocities. The same corrections run at a moving phase reference. -/
namespace TaylorSpinProof
open PhysicalTaylorAuthority TaylorParameterProof TaylorPhaseProof TaylorProjectionProof
noncomputable section

def phase (m : Model) (a : Analytic ℝ) (b : SpinPath) (on : Selection) : Curve := fun t =>
  observedPhase m.family a (b.source t) on (b.f t) (b.ref.map (· t))

def reference (m : Model) (a : Analytic ℝ) (b : SpinPath) (on : Selection) : Option Curve :=
  b.ref.map (m.intrinsic a b on)

def phaseTangent (m : Model) (a : Analytic ℝ) (b : SpinPath) (on : Selection) (x : ℝ) : ℝ :=
  observerSlope (m.intrinsic a b on b.f) b.f b.tc b.phic (reference m a b on) x

private theorem phase_eq (m : Model) {a : Analytic ℝ} (op : RealPhase a) (b : SpinPath) (on : Selection) :
    phase m a b on = gaugeAt (m.intrinsic a b on b.f) b.f b.tc b.phic (reference m a b on) := by
  funext t
  unfold phase
  rw [congrFun (observed_eq_for m.family op (b.source t) on _) (b.f t)]
  unfold gaugeAt reference
  cases b.ref with
  | none =>
    change atFrequency m.family a (b.source t) on (b.f t) + _ - _ - _ = _
    rw [atFrequency_eq m op b on b.f t]
    rfl
  | some r =>
    change atFrequency m.family a (b.source t) on (b.f t) - atFrequency m.family a (b.source t) on (r t) +
      _ - _ + _ = _
    rw [atFrequency_eq m op b on b.f t, atFrequency_eq m op b on r t]
    rfl

/-- The physical mass and nonspinning PN stages are shared with the circular
    carrier. Both spin/tidal stages are available for the signal and any
    positive differentiable reference frequency. -/
structure PhaseStages (m : Model) (a : Analytic ℝ) (b : SpinPath) (on : Selection) (x : ℝ) : Prop where
  base : BinaryPath.PhaseStages b.toBinaryPath a on x
  correction : ∀ f, DifferentiableAt ℝ f x → 0 < f x → CorrectionStages a b on f x
  observer : Stage (gaugeKey ((reference m a b on).map (· x)))
    (observerInputs (m.intrinsic a b on b.f) b.f b.tc b.phic (reference m a b on)) (phase m a b on) x
  derivative : HasDerivAt (phase m a b on) (phaseTangent m a b on x) x

theorem phase_of_raw (m : Model) {a : Analytic ℝ} (op : RealPhase a) {b : SpinPath}
    (on : Selection) {x : ℝ} (h : b.Regular x) (hr : RawDifferentiable a b x) :
    PhaseStages m a b on x := by
  have stages := fun (f : Curve) (hf : DifferentiableAt ℝ f x) (pf : 0 < f x) =>
    corrections op on h.binary hr hf pf
  have intrinsic_diff (f : Curve) (hf : DifferentiableAt ℝ f x) (pf : 0 < f x) :
      DifferentiableAt ℝ (m.intrinsic a b on f) x := by
    cases m with
    | alignedSpin => exact (stages f hf pf).aligned.diff
    | tidal => exact (stages f hf pf).tidal.diff
  have dr : DifferentiableAt ℝ ((reference m a b on).getD (fun _ => 0)) x := by
    unfold reference
    cases eq : b.ref with
    | none => exact differentiableAt_const _
    | some r =>
      obtain ⟨dr, pr⟩ := h.binary.reference r (by simp [eq])
      exact intrinsic_diff r dr pr
  obtain ⟨obs, tangent⟩ := gauge_stage (reference m a b on)
    (intrinsic_diff b.f h.binary.f h.binary.positiveF) h.binary.f h.binary.tc h.binary.phic dr
  refine ⟨BinaryPath.phase_parameters op on h.binary, stages, ?_, ?_⟩
  · rw [phase_eq m op]
    exact obs
  · rw [phase_eq m op]
    have d := obs.diff.hasDerivAt
    rw [tangent] at d
    exact d

structure StrainCertificate (m : Model) (a : Analytic ℝ) (b : SpinPath) (on : Selection) (x : ℝ) : Prop where
  phase : PhaseStages m a b on x
  amplitude : Export "amplitude" (b.toBinaryPath.ampEnv x) (b.toBinaryPath.amp a x) (b.toBinaryPath.ampTangent x)
  projected : VaryingProjected a (b.toBinaryPath.amp a) (TaylorSpinProof.phase m a b on) b.inclination x
    (b.toBinaryPath.ampTangent x) (phaseTangent m a b on x) (deriv b.inclination x)
  derivative : ∀ c, HasDerivAt (fun t => component c
      (strain m.family a (b.source t) on (b.f t) (b.ref.map (· t))))
    (varyingTangent c (b.toBinaryPath.amp a x) (TaylorSpinProof.phase m a b on x) (b.inclination x)
      (b.toBinaryPath.ampTangent x) (phaseTangent m a b on x) (deriv b.inclination x)) x

/-- Compose the packed corrections, gauge, restricted amplitude and both
    polarizations along arbitrary physical input curves on the stated domain. -/
theorem strain_parameters (m : Model) {a : Analytic ℝ} (op : RealPhase a)
    (hc : a.cos = Real.cos) (hs : a.sin = Real.sin) {b : SpinPath} (on : Selection)
    {x : ℝ} (h : b.Regular x) :
    (∀ s : Coefficient, Stage s.name (inputs a b) (raw s a b) x TaylorCoefficientRows.expressions) ∧
    StrainCertificate m a b on x := by
  refine ⟨raw_stage a h, ?_⟩
  have ph := phase_of_raw m op on h (rawDifferentiable a h)
  obtain ⟨amp, packed⟩ := BinaryPath.amplitude_parameters op h.binary
  have both := project_varying a hc hs amp ph.derivative h.binary.inclination.hasDerivAt
  refine ⟨ph, packed, both, fun c => ?_⟩
  obtain ⟨_, _, _, _, _, physical⟩ := both c
  exact physical

end
end TaylorSpinProof
