import TaylorPhaseProof
import TaylorProjectionProof

/-! Unwindowed circular TaylorF2. The variable is gravitational-wave frequency
in Hz. The source, inclination and optional phase reference are fixed. -/
namespace TaylorStrainProof
open PhysicalTaylorAuthority TaylorPhaseProof TaylorProjectionProof
open WaveformDerivativeProof (amplitude amplitude_eq_typed taylorAmplitude_frequency
  exportedFrequencyTangent)

private theorem amplitude_eq {a : Analytic ℝ} (op : RealPhase a) (s : Source ℝ) :
    restrictedAmplitude a s = amplitude (eta s) s.binary.mass s.distance := by
  funext f
  rw [amplitude_eq_typed a op.pi op.pow]
  rfl

/-- Full frequency derivative of the physical waveform, with no incoming
    amplitude or phase derivatives assumed. The packed Taylor rows evaluate
    to the same strain and derivative as the typed physical definition. -/
theorem strain_frequency {a : Analytic ℝ} (op : RealPhase a)
    (hc : a.cos = Real.cos) (hs : a.sin = Real.sin)
    (s : Source ℝ) (on : Selection) (ref : Option ℝ) {f : ℝ}
    (hm : 0 < s.binary.mass) (he : 0 < eta s) (hd : 0 < s.distance) (hf : 0 < f) :
    let A := restrictedAmplitude a s
    let P := fun u => observedPhase .circular a s on u ref
    let dA := -7 * A f / (6*f)
    let dP := phaseSlope a s f
    PhaseCertificate a s on ref f ∧
    exportedFrequencyTangent (eta s) s.binary.mass s.distance f = dA ∧
    Projected a A P f dA dP s.inclination ∧
    ∀ c, HasDerivAt (fun u => component c (strain .circular a s on u ref))
      (tangent c (A f) (P f) dA dP s.inclination) f := by
  have phase := phase_frequency op s on ref hm he hf
  obtain ⟨ha, eq⟩ := taylorAmplitude_frequency _ _ _ _ he hm hd hf
  rw [eq, ← amplitude_eq op s] at ha
  rw [← amplitude_eq op s] at eq
  have both := project_sound a hc hs s.inclination ha phase.derivative
  refine ⟨phase, eq, both, fun c => ?_⟩
  obtain ⟨_, _, _, _, _, derivative⟩ := both c
  exact derivative

end TaylorStrainProof
