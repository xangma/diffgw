import TaylorParameterProof
import TaylorAmplitudeProof
import TaylorProjectionProof

/-! End-to-end parameter derivatives of the unwindowed circular TaylorF2
strain, including a moving frequency anchor. The phase convention (presence
of a reference) is fixed along each path. -/
namespace TaylorParameterProof.BinaryPath
open PhysicalTaylorAuthority TaylorPhaseProof TaylorAmplitudeProof TaylorProjectionProof
noncomputable section

def amp (b : BinaryPath) (a : Analytic ℝ) : Curve :=
  fun t => restrictedAmplitude a (b.source t) (b.f t)

def ampTangent (b : BinaryPath) (x : ℝ) :=
  slope (b.ratio x) (b.mass x) (b.f x) (b.dist x)
    (deriv b.ratio x) (deriv b.mass x) (deriv b.f x) (deriv b.dist x)

def ampEnv (b : BinaryPath) (x : ℝ) :=
  env (b.ratio x) (b.mass x) (b.f x) (b.dist x)
    (deriv b.ratio x) (deriv b.mass x) (deriv b.f x) (deriv b.dist x)

private theorem amplitude_eq {a : Analytic ℝ} (op : RealPhase a) (b : BinaryPath) :
    b.amp a = fun t => WaveformDerivativeProof.amplitude
      (b.ratio t) (b.mass t) (b.dist t) (b.f t) := by
  funext t
  rw [WaveformDerivativeProof.amplitude_eq_typed a op.pi op.pow]
  rfl

/-- The restricted amplitude is shared by the circular, spin and tidal branches. -/
theorem amplitude_parameters {a : Analytic ℝ} (op : RealPhase a)
    {b : BinaryPath} {x : ℝ} (h : b.Regular x) :
    HasDerivAt (b.amp a) (b.ampTangent x) x ∧
    Export "amplitude" (b.ampEnv x) (b.amp a x) (b.ampTangent x) := by
  rw [amplitude_eq op]
  exact ⟨amplitude_deriv h.ratio.hasDerivAt h.mass.hasDerivAt h.f.hasDerivAt
    h.dist.hasDerivAt h.ratio_pos h.mass_pos h.positiveF (TaylorUnitsProof.distanceSeconds_pos h.positiveD),
    amplitude_export h.ratio.hasDerivAt h.mass.hasDerivAt h.f.hasDerivAt
    h.dist.hasDerivAt h.ratio_pos h.mass_pos h.positiveF (TaylorUnitsProof.distanceSeconds_pos h.positiveD)⟩

/-- Arbitrary simultaneous mass, distance, inclination, time, phase,
    frequency and reference-frequency velocities. Each coordinate partial
    follows by fixing the other coordinates along the curve. -/
theorem strain_parameters {a : Analytic ℝ} (op : RealPhase a)
    (hc : a.cos = Real.cos) (hs : a.sin = Real.sin) (on : Selection)
    {b : BinaryPath} {x : ℝ} (h : b.Regular x) :
    PhaseStages b a on x ∧
    Export "amplitude" (b.ampEnv x) (b.amp a x) (b.ampTangent x) ∧
    VaryingProjected a (b.amp a) (b.phase a on) b.inclination x (b.ampTangent x)
      (b.phaseTangent a x) (deriv b.inclination x) ∧
    ∀ c, HasDerivAt (fun t => component c
        (strain .circular a (b.source t) on (b.f t) (b.ref.map (· t))))
      (varyingTangent c (b.amp a x) (b.phase a on x) (b.inclination x)
        (b.ampTangent x) (b.phaseTangent a x) (deriv b.inclination x)) x := by
  have phase := phase_parameters op on h
  obtain ⟨amp, packed⟩ := amplitude_parameters op h
  have both := project_varying a hc hs amp phase.derivative h.inclination.hasDerivAt
  refine ⟨phase, packed, both, fun c => ?_⟩
  obtain ⟨_, _, _, _, _, physical⟩ := both c
  exact physical

end
end TaylorParameterProof.BinaryPath
