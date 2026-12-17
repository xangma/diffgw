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

/-- Differentiate all 35 scalar entries, including the moving joins. -/
theorem calibration_tracks (hs : SourceTracks t s js)
    (hc : CoordinateTracks t (fun v => (s v).coords) js.coords)
    (hp : SampleTracks t p jp) (h : CalibrationDomain (s t) (p t))
    (eta : 0 < (s t).coords.eta) :
    FitTracks t (fun v => calibrate (s v) (p v)) (calibrate js jp) := by
  let l := landmarks_tracks (s := s) hp h
  have ha : AmpTracks t (fun v => ampInputs (landmarks (p v)) (p v)) (ampInputs (landmarks jp) jp) := by
    refine ⟨l.meco,l.isco,l.rd,l.damp,hp .rd_amp_gamma3,hp .rd_amp_gamma2,hp .rd_amp_v1,hp .int_amp_va,?_⟩
    rintro ⟨i,hi⟩
    interval_cases i
    · exact hp .ins_amp_r2
    · exact hp .ins_amp_r3
    · exact hp .ins_amp_r4
  let a := amp_tracks hs hc ha h.amp
  let b := phaseFit_tracks hc l hp eta h.phase
  intro k
  cases k <;> dsimp only [calibrate] <;> first | exact b _ | exact a _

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

end
end XASProof
