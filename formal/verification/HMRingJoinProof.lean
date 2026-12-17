import PhenomMovingJoin
import PhenomHMCarrier

/-! London et al. (arXiv:1708.00404), Eq. (9). The carrier removes the
value and slope of its extra arctangent at the moving D ringdown join. -/
namespace HMProof
open PhenomDAuthority PhenomProjectionProof PhenomJetShift PhenomMovingJoin
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

private theorem atan_increment (x k w : J) (hw : w.val ≠ 0) (eq : x.val = k.val) :
    (Scalar.atan (x/w)).slope - (Scalar.atan (k/w)).slope =
      (x.slope-k.slope)*(w.val/(w.val*w.val+k.val*k.val)) := by
  change (x.slope-x.val/w.val*w.slope)/w.val/(1+natPower (x.val/w.val) 2) -
    (k.slope-k.val/w.val*w.slope)/w.val/(1+natPower (k.val/w.val) 2) = _
  rw [eq, Tracks.natPower_real]
  have den : w.val*w.val+k.val*k.val ≠ 0 :=
    (add_pos_of_pos_of_nonneg (mul_self_pos.mpr hw) (mul_self_nonneg k.val)).ne'
  have nz : 1+(k.val/w.val)^2 ≠ 0 := by positivity
  field_simp
  ring

theorem ring_attachment (u k center r w d : J)
    (hw : w.val ≠ 0) (hd : d.val ≠ 0) (eq : u.val = k.val) :
    let delta (x : J) := r*Scalar.atan ((x-center)/w) - Scalar.atan ((x-center)/d)
    let z := k-center
    let tangent := r*w/(w*w+z*z)-d/(d*d+z*z)
    delta u - delta k - (u-k)*tangent = frozen 0 := by
  dsimp only
  have e : (u-center).val = (k-center).val := by rw [vs, vs, eq]
  have aw := atan_increment _ _ w hw e
  have ad := atan_increment _ _ d hd e
  have v (p : J) : (Scalar.atan ((u-center)/p)).val = (Scalar.atan ((k-center)/p)).val := by
    change Real.arctan ((u-center).val/p.val) = Real.arctan ((k-center).val/p.val)
    rw [e]
  simp only [vs, ss] at aw ad
  apply jet_eq
  · simp only [vs, vm, v, eq]
    change _ = (0:ℝ)
    ring
  · simp only [ss, sm, vs, vm, va, vq, v, eq, Tracks.frozen_slope]
    rw [sub_eq_iff_eq_add.mp aw, sub_eq_iff_eq_add.mp ad]
    ring

end
end HMProof
