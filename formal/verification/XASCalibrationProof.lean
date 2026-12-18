import XASMovingAmp
import XASMovingPhase
import XASCalibration
import XASPhaseCalibrationProof
import XASAmpCalibrationProof
import XASSurfacesProof
import XASStrainProof

/-! End-to-end XAS derivative starting from fixed empirical expressions.
No coefficient, collocation, matching or reference slopes are supplied. -/
namespace XASProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof PhenomPhysicalProof XASAuthority
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section
set_option maxHeartbeats 1500000

structure CalibrationDomain (s : Source ℝ) (p : Samples ℝ) : Prop where
  mass : 1-p .erad ≠ 0
  lower : p .final_spin ≠ -(q 0.999 : ℝ)
  upper : p .final_spin ≠ (q 0.999 : ℝ)
  isco : IscoDomain (capFinalSpin (p .final_spin))
  amp : AmpDomain s (ampInputs (landmarks p) p)
  phase : PhaseFitDomain (landmarks p)

variable {t : ℝ} {s : ℝ → Source ℝ} {js : Source (Jet ℝ)}
  {p : ℝ → Samples ℝ} {jp : Samples (Jet ℝ)}
  {o : ℝ → Observer ℝ} {jo : Observer (Jet ℝ)}

theorem landmarks_tracks (hp : SampleTracks t p jp) (h : CalibrationDomain (s t) (p t)) :
    LandmarkTracks t (fun v => landmarks (p v)) (landmarks jp) := by
  let spin := capFinalSpin_source (hp .final_spin) h.lower h.upper
  let mass := (Tracks.constant t 1).sub (hp .erad)
  exact ⟨hp .f_meco, isco_tracks spin h.isco, (hp .re).div mass h.mass, (hp .im).div mass h.mass⟩

private theorem inputs_tracks (hp : SampleTracks t p jp)
    (l : LandmarkTracks t (fun v => landmarks (p v)) (landmarks jp)) :
    AmpTracks t (fun v => ampInputs (landmarks (p v)) (p v)) (ampInputs (landmarks jp) jp) := by
  refine ⟨l.meco,l.isco,l.rd,l.damp,hp .rd_amp_gamma3,hp .rd_amp_gamma2,hp .rd_amp_v1,hp .int_amp_va,?_⟩
  rintro ⟨i,hi⟩
  interval_cases i
  · exact hp .ins_amp_r2
  · exact hp .ins_amp_r3
  · exact hp .ins_amp_r4

/-- Differentiate all 35 scalar entries, including the moving joins. -/
theorem calibration_tracks (hs : SourceTracks t s js)
    (hc : CoordinateTracks t (fun v => (s v).coords) js.coords)
    (hp : SampleTracks t p jp) (h : CalibrationDomain (s t) (p t))
    (eta : 0 < (s t).coords.eta) :
    FitTracks t (fun v => calibrate (s v) (p v)) (calibrate js jp) := by
  let l := landmarks_tracks (s := s) hp h
  let ha := inputs_tracks hp l
  let a := amp_tracks hs hc ha h.amp
  let b := phaseFit_tracks hc l hp eta h.phase
  intro k
  cases k <;> dsimp only [calibrate] <;> first | exact b _ | exact a _

/-- The calibration enforces equality of both incident jets, even if the
frequency crosses the join as a result of changing the mass or spins. -/
theorem calibrated_matches (hs : SourceTracks t s js)
    (coords : CoordinateTracks t (fun v => (s v).coords) js.coords)
    (hp : SampleTracks t p jp) (ho : ObserverTracks t o jo)
    (hc : CalibrationDomain (s t) (p t))
    (h : Regular (s t) (calibrate (s t) (p t)) (o t)) :
    Matched js (calibrate js jp) jo := by
  let hl := landmarks_tracks (s := s) hp hc
  let ha := inputs_tracks hp hl
  obtain ⟨pos,order,width,lo,hi,pivots,_,lin,rin⟩ := hc.amp
  let peak := ha.peak lo hi
  let ord := PhenomMovingJoin.ordered ha.left peak order
  let ins := (ha.insBoundary hs coords pos pivots).val
  let ring := (ha.ringBoundary peak width.ne' (pos.trans order)).val
  let x := mass js * jo.frequency
  have eta : 0 < js.coords.eta.val := coords.eta.value.symm ▸ h.etaPos
  have damp : (landmarks jp).damp.val ≠ 0 := fun e => hc.phase.damp (hl.damp.value.symm.trans e)
  let hm := massSec_source hs
  have freq : 0 < x.val := lt_of_lt_of_eq h.amp.pos (hm.mul ho.f).value.symm
  have ph (u : Jet ℝ) (hf : 0 < u.val) : PhaseMatch js (calibrate js jp) u :=
    ⟨moving_phase_left js jp u eta damp hf, moving_phase_right js jp u eta damp hf⟩
  have ln := fun e => lin (ins.value.symm.trans e)
  have rn := fun e => rin (ring.value.symm.trans e)
  refine ⟨⟨fun e => moving_den_left js jp x ord e ln,
    fun e => moving_den_right js jp x ord e rn,
    fun e => moving_amp_left js jp x freq ord e ln,
    fun e => moving_amp_right js jp x freq ord e rn damp⟩, ph x freq, ?_⟩
  intro f hf
  cases ho.ref with
  | absent _ none => simp [none] at hf
  | present r jr hr he hj =>
    rw [hj, Option.some.injEq] at hf
    subst f
    exact ph _ (lt_of_lt_of_eq (h.ref _ (he t)).pos (hm.mul hr).value.symm)

/-- The input direction consists only of the source and observer paths.
Empirical rows are held fixed, while their arguments and results move. -/
theorem calibrated_parameters (rows : SurfaceTable)
    (hs : SourceTracks t s js) (ho : ObserverTracks t o jo)
    (hd : SurfaceDomain rows (s t)) (hc : CalibrationDomain (s t) (surfaces rows (s t)))
    (h : Regular (s t) (calibrate (s t) (surfaces rows (s t))) (o t)) :
    StrainDerivatives t (fun v => calibratedWaveform rows (s v) (o v))
      (calibratedTangent rows js jo) := by
  let coords := coordinates_source hs h.m1 h.m2
  have hp : SampleTracks t (fun v => surfaces rows (s v)) (surfaces rows js) :=
    surfaces_tracks rows hs coords hd
  exact strain_parameters hs (calibration_tracks hs coords hp hc h.etaPos) ho h
    (calibrated_matches hs coords hp ho hc h)

end
end XASProof
