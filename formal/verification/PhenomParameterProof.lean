import PhenomCyclicProof
import PhenomAssemblyProof
import PhenomPhysicalProof

/-! Mass and aligned-spin derivatives of the IMRPhenomD strain. Vary both
masses and both spins together or seed a single coordinate for a partial.
The observer (including reference Hz, if present) stays fixed. -/
namespace PhenomParameterProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof PhenomPhysicalProof
open PhenomAssemblyProof PhenomCyclicProof
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

/-- Pointwise conditions on the signal, reference and two sets of joins.
No derivative of a fitted coefficient or boundary value is an input. -/
structure SmoothBranches (s : Source ℝ) (o : Observer ℝ) (rd damp : ℝ) : Prop where
  shape : Shape s.coords rd damp
  phase : PhasePoint rd (mf s o.frequency)
  amplitude : AmpPoint s.coords rd damp (mf s o.frequency)
  reference : ∀ f, o.referenceHz = some f → PhasePoint rd (mf s f)

variable {t : ℝ} {s : ℝ → Source ℝ} {js : Source (Jet ℝ)}

theorem branches (o : Observer ℝ) (hs : SourceTracks t s js)
    (hm : 0 < (s t).m1) (hn : 0 < (s t).m2)
    {rd damp : ℝ → ℝ} {jr jd : Jet ℝ} (hr : Tracks t rd jr) (hd : Tracks t damp jd)
    (h : SmoothBranches (s t) o (rd t) (damp t)) : BranchTracks t s js o rd damp jr jd := by
  have hc := coordinates_source hs hm hn
  have hu := mf_source hs o.frequency
  exact ⟨amplitude_source hc hr hd hu h.shape h.phase.positive h.amplitude,
    phase_source hc hr hd hu h.shape h.phase, gauge_source hc hr hd h.shape,
    fun f hf => phase_source hc hr hd (mf_source hs f) h.shape (h.reference f hf)⟩

/-- The project also exports a partial derivative with supplied,
fixed ringdown and damping frequencies. -/
theorem heldQNM (o : Observer ℝ) (rd damp : ℝ) (hs : SourceTracks t s js)
    (hm : 0 < (s t).m1) (hn : 0 < (s t).m2) (dom : Domain (s t) o)
    (h : SmoothBranches (s t) o rd damp) :
    StrainDerivatives t (fun v => waveform (s v) o rd damp)
      (polarizationDerivative js (fixedObserver o) rd damp) :=
  polarizationDerivative_source o rd damp hs hm hn dom
    (branches o hs hm hn (Tracks.constant t rd) (Tracks.constant t damp) h)


/-- Differentiate the actual optional waveform with its live remnant, Kerr
interpolation, fitted coefficients, moving joins and peak phase gauge.
The successful local branch supplies both polarizations and reported phase. -/
theorem strain_parameters (data : QNMData) (o : Observer ℝ) (hs : SourceTracks t s js)
    (sourceDom : SourceDomain (s t)) (dom : Domain (s t) o)
    (stable : StableLookup data t (fun v => sourceSpin (s v)))
    (smooth : ∀ r, remnantQNM data (s t) = some r → SmoothBranches (s t) o r.rd r.damp) :
    TracksSome t (fun v => intrinsicWaveform data (s v) o)
      (intrinsicDerivative data js (fixedObserver o)) (StrainDerivatives t) := by
  apply intrinsicDerivative_source data o hs sourceDom dom (fun hx => cyclicQNM_source hx stable)
  intro r j hr hj
  exact branches o hs sourceDom.mass1_pos sourceDom.mass2_pos hj.rd hj.damp (smooth (r t) hr)

end
end PhenomParameterProof
