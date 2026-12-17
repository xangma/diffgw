import PhenomMovingJoin
import PhenomMovingProof

/-! IMRPhenomD with moving masses and spins. The slope of each matching
correction follows the frequency jet along the changing source path. The
signal and its reference can occupy different phase intervals or lie on the moving joins. -/
namespace PhenomAssemblyProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof PhenomMovingProof
open PhenomJetShift PhenomMovingJoin PhenomMixedProof PhenomPeakProof PhenomJoinProof
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

structure Shape (c : Coordinates ℝ) (rd damp : ℝ) : Prop where
  eta : c.eta ≠ 0
  phaseOrder : phaseLeft < rd/2
  ampOrder : ampLeft < peak c rd damp
  width : fitted c .gamma3 * damp ≠ 0
  gamma : |fitted c .gamma2| ≠ 1

variable {t : ℝ} {c : ℝ → Coordinates ℝ} {jc : Coordinates (Jet ℝ)}
variable {u rd damp : ℝ → ℝ} {ju jr jd : Jet ℝ}

theorem phaseLeft_pos : 0 < phaseLeft := by
  change 0 < ((18/1000 : Rat) : ℝ)
  norm_num

theorem ampLeft_pos : 0 < ampLeft := by
  change 0 < ((14/1000 : Rat) : ℝ)
  norm_num

theorem Shape.damp_ne {p : Coordinates ℝ} {r d : ℝ} (h : Shape p r d) : d ≠ 0 :=
  (mul_ne_zero_iff.mp h.width).2

theorem peak_source (hc : CoordinateTracks t c jc) (hr : Tracks t rd jr) (hd : Tracks t damp jd)
    (h : Shape (c t) (rd t) (damp t)) :
    Tracks t (fun v => peak (c v) (rd v) (damp v))
      (amplitudePeak jr jd (fitted jc .gamma2) (fitted jc .gamma3)) :=
  peak_tracks hr hd (fitted_source hc _) (fitted_source hc _) h.gamma (ampLeft_pos.trans h.ampOrder)

theorem gauge_source (hc : CoordinateTracks t c jc) (hr : Tracks t rd jr) (hd : Tracks t damp jd)
    (h : Shape (c t) (rd t) (damp t)) :
    Tracks t (fun v => peakGauge (c v) (rd v) (damp v)) (peakGauge jc jr jd) := by
  have gauge := phaseMR_mixed hc hr hd (peak_source hc hr hd h)
    (ampLeft_pos.trans h.ampOrder) h.eta h.damp_ne
  exact ((fitted_source hc .alpha1).div hc.eta h.eta).add gauge.slope

set_option maxHeartbeats 5500000 in
theorem amplitude_source (hc : CoordinateTracks t c jc) (hr : Tracks t rd jr) (hd : Tracks t damp jd)
    (hu : Tracks t u ju) (h : Shape (c t) (rd t) (damp t)) (pos : 0 < u t) :
    Tracks t (fun v => amplitude (c v) (rd v) (damp v) (u v)) (amplitude jc jr jd ju) := by
  let l := Tracks.constant t ampLeft
  have r := peak_source hc hr hd h
  have left := amplitudeInspiral_mixed hc l ampLeft_pos
  have right := amplitudeMR_mixed r hr hd (fitted_source hc .gamma1)
    (fitted_source hc .gamma2) (fitted_source hc .gamma3) h.width
  have mid := collocation_tracks hu l r left.val (fitted_source hc .v2) right.val
    left.slope right.slope h.ampOrder
  have upper := amplitudeMR_fitted_source hc hu hr hd h.width
  let p := frozen ampLeft
  let z := amplitudePeak jr jd (fitted jc .gamma2) (fitted jc .gamma3)
  let a := amplitudeInspiral (liftCoordinates jc) (Mixed.unit p)
  let b := amplitudeMR (Mixed.unit z) (frozen jr) (frozen jd)
    (frozen (fitted jc .gamma1)) (frozen (fitted jc .gamma2)) (frozen (fitted jc .gamma3))
  have ord := ordered l r h.ampOrder
  have last := choose_eq r hu upper mid (fun e =>
    (amplitude_high e jr jd (fitted jc .gamma1) (fitted jc .gamma2) (fitted jc .gamma3)).symm.trans
      (collocation_right ju p z (fitted jc .v2) a b ord e).symm)
  refine chooseNot_eq l hu (amplitudeInspiral_source hc hu pos) last ?_
  intro e
  exact ((amplitude_low jc e).symm.trans
    (collocation_left ju p z (fitted jc .v2) a b ord e).symm).trans (low_eq ord e).symm

set_option maxHeartbeats 5500000 in
theorem phase_source (hc : CoordinateTracks t c jc) (hr : Tracks t rd jr) (hd : Tracks t damp jd)
    (hu : Tracks t u ju) (h : Shape (c t) (rd t) (damp t)) (pos : 0 < u t) :
    Tracks t (fun v => phase (c v) (rd v) (damp v) (u v)) (phase jc jr jd ju) := by
  let l := Tracks.constant t phaseLeft
  let r := hr.divConst 2
  have pr := phaseLeft_pos.trans h.phaseOrder
  have diff := (phaseInspiral_mixed hc l phaseLeft_pos h.eta).sub
    (phaseIntermediate_mixed hc l phaseLeft_pos h.eta)
  have mid := ((phaseIntermediate_source hc hu pos h.eta).add diff.val).add
    (diff.slope.mul (hu.sub l))
  have midR := phaseIntermediate_mixed hc r pr h.eta
  have ringR := phaseMR_mixed hc hr hd r pr h.eta h.damp_ne
  have onMid := phaseIntermediate_source hc r pr h.eta
  have onRing := phaseMR_source hc hr hd r pr h.eta h.damp_ne
  have offset := (((onMid.add diff.val).add (diff.slope.mul (r.sub l))).sub onRing)
  have tangent := (midR.slope.add diff.slope).sub ringR.slope
  have ring := phaseMR_source hc hr hd hu pos h.eta h.damp_ne
  have upper := (ring.add offset).add (tangent.mul (hu.sub r))
  let p := frozen phaseLeft
  let z := jr / frozen (2 : ℝ)
  let diffJ := phaseInspiral (liftCoordinates jc) (Mixed.unit p) -
    phaseIntermediate (liftCoordinates jc) (Mixed.unit p)
  have last := chooseNot_eq r hu mid upper (phase_last jc jr jd ju z p diffJ.val diffJ.slope)
  have ord := ordered l r h.phaseOrder
  exact chooseNot_eq l hu (phaseInspiral_source hc hu pos h.eta) last
    (fun e => (phase_first jc ju p e).trans (low_eq' ord e).symm)

end
end PhenomAssemblyProof
