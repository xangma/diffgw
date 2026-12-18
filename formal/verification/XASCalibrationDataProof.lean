import XASCalibrationData
import XASIntrinsicProof

/-! Smooth Kerr ISCO branches and the v1 time alignment. -/
namespace XASProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof XASAuthority
attribute [local instance] PhenomProjectionProof.realScalar
open scoped Topology
noncomputable section

def SampleTracks (t : ℝ) (p : ℝ → Samples ℝ) (jp : Samples (Jet ℝ)) :=
  ∀ k, Tracks t (fun v => p v k) (jp k)

structure IscoDomain (a : ℝ) : Prop where
  spin : a ≠ 0
  low : 0 < 1+a
  high : 0 < 1-a
  square : 0 < 1-a*a
  w : 0 < 3*a*a+iscoZ a*iscoZ a
  gap : 0 < iscoGap a
  radius : 0 < iscoRadius a
  denom : Scalar.powQ (iscoRadius a) (3/2)+a ≠ 0

variable {t : ℝ} {a : ℝ → ℝ} {ja : Jet ℝ}

private theorem sign_tracks (ha : Tracks t a ja) (h : a t ≠ 0) :
    Tracks t (fun v => if Scalar.lt (a v) (q 0) then q (-1) else q 1)
      (if Scalar.lt ja (q 0) then q (-1) else q 1) := by
  change Tracks t (fun v => if decide (a v < 0) then q (-1) else q 1)
    (if decide (ja.val < 0) then frozen (q (-1)) else frozen (q 1))
  simp only [decide_eq_true_eq, ha.value]
  rcases h.lt_or_gt with neg | pos
  · rw [ite_eq_left neg]
    refine ⟨(ite_eq_left neg).symm, (Tracks.constant t _).deriv.congr_of_eventuallyEq ?_⟩
    filter_upwards [ha.deriv.continuousAt.eventually_lt (g := fun _ => 0) continuousAt_const neg]
      with v hv using ite_eq_left hv
  · rw [ite_eq_right (not_lt.mpr pos.le)]
    refine ⟨(ite_eq_right (not_lt.mpr pos.le)).symm, (Tracks.constant t _).deriv.congr_of_eventuallyEq ?_⟩
    filter_upwards [(continuousAt_const (y := 0)).eventually_lt ha.deriv.continuousAt pos]
      with v hv using ite_eq_right (not_lt.mpr hv.le)

theorem isco_tracks (ha : Tracks t a ja) (h : IscoDomain (a t)) :
    Tracks t (fun v => iscoFrequency (a v)) (iscoFrequency ja) := by
  let k := Tracks.constant t
  let cube := ((k 1).sub (ha.mul ha)).powQ (1/3) h.square
  let z := (k 1).add (cube.mul ((((k 1).add ha).powQ (1/3) h.low).add
    (((k 1).sub ha).powQ (1/3) h.high)))
  let w := ((((k 3).mul ha).mul ha).add (z.mul z)).powQ (1/2) h.w
  let gap := ((k 3).sub z).mul (((k 3).add z).add ((k 2).mul w))
  let r := ((k 3).add w).sub ((sign_tracks ha h.spin).mul (gap.powQ (1/2) h.gap))
  exact (k 1).div ((k Real.pi).mul ((r.powQ (3/2) h.radius).add ha))
    (mul_ne_zero Real.pi_ne_zero h.denom)

theorem alignment_tracks {z : ℝ → Coordinates ℝ} {jz : Coordinates (Jet ℝ)}
    (hc : CoordinateTracks t z jz) :
    Tracks t (fun v => alignment (z v)) (alignment jz) := by
  unfold alignment
  repeat' first
    | exact hc.spinHat | exact hc.eta | exact hc.chiA | exact hc.delta
    | exact calibrationPolynomial_source _ hc.eta
    | exact Tracks.constant _ _
    | apply Tracks.add | apply Tracks.sub | apply Tracks.mul

end
end XASProof
