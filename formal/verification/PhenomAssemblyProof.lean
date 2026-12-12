import PhenomJoinProof
import PhenomMovingProof
import PhenomPeakProof

/-! IMRPhenomD with moving masses and spins. The slope of each matching
correction follows the frequency jet along the changing source path. The
signal and its reference can occupy different open phase intervals. -/
namespace PhenomAssemblyProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof PhenomMovingProof
open PhenomMixedProof PhenomPeakProof PhenomJoinProof
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

structure Shape (c : Coordinates ℝ) (rd damp : ℝ) : Prop where
  eta : c.eta ≠ 0
  phaseOrder : phaseLeft < rd/2
  ampOrder : ampLeft < peak c rd damp
  width : fitted c .gamma3 * damp ≠ 0
  gamma : |fitted c .gamma2| ≠ 1

structure PhasePoint (rd u : ℝ) : Prop where
  positive : 0 < u
  left : phaseLeft ≠ u
  right : rd/2 ≠ u

structure AmpPoint (c : Coordinates ℝ) (rd damp u : ℝ) : Prop where
  left : ampLeft ≠ u
  right : peak c rd damp ≠ u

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

set_option maxHeartbeats 1500000 in
theorem amplitude_source (hc : CoordinateTracks t c jc) (hr : Tracks t rd jr) (hd : Tracks t damp jd)
    (hu : Tracks t u ju) (h : Shape (c t) (rd t) (damp t)) (pos : 0 < u t)
    (point : AmpPoint (c t) (rd t) (damp t) (u t)) :
    Tracks t (fun v => amplitude (c v) (rd v) (damp v) (u v)) (amplitude jc jr jd ju) := by
  let l := Tracks.constant t ampLeft
  have r := peak_source hc hr hd h
  have left := amplitudeInspiral_mixed hc l ampLeft_pos
  have right := amplitudeMR_mixed r hr hd (fitted_source hc .gamma1)
    (fitted_source hc .gamma2) (fitted_source hc .gamma3) h.width
  have mid := collocation_tracks hu l r left.val (fitted_source hc .v2) right.val
    left.slope right.slope h.ampOrder
  have upper := amplitudeMR_fitted_source hc hu hr hd h.width
  exact chooseNot l hu point.left (amplitudeInspiral_source hc hu pos)
    (choose r hu point.right upper mid)

set_option maxHeartbeats 2000000 in
theorem phase_source (hc : CoordinateTracks t c jc) (hr : Tracks t rd jr) (hd : Tracks t damp jd)
    (hu : Tracks t u ju) (h : Shape (c t) (rd t) (damp t)) (point : PhasePoint (rd t) (u t)) :
    Tracks t (fun v => phase (c v) (rd v) (damp v) (u v)) (phase jc jr jd ju) := by
  let l := Tracks.constant t phaseLeft
  let r := hr.divConst 2
  have pr := phaseLeft_pos.trans h.phaseOrder
  have diff := (phaseInspiral_mixed hc l phaseLeft_pos h.eta).sub
    (phaseIntermediate_mixed hc l phaseLeft_pos h.eta)
  have mid := ((phaseIntermediate_source hc hu point.positive h.eta).add diff.val).add
    (diff.slope.mul (hu.sub l))
  have midR := phaseIntermediate_mixed hc r pr h.eta
  have ringR := phaseMR_mixed hc hr hd r pr h.eta h.damp_ne
  have offset := (((midR.val.add diff.val).add (diff.slope.mul (r.sub l))).sub ringR.val)
  have tangent := (midR.slope.add diff.slope).sub ringR.slope
  have ring := phaseMR_source hc hr hd hu point.positive h.eta h.damp_ne
  have upper := (ring.add offset).add (tangent.mul (hu.sub r))
  exact chooseNot l hu point.left (phaseInspiral_source hc hu point.positive h.eta)
    (chooseNot r hu point.right mid upper)

end
end PhenomAssemblyProof
