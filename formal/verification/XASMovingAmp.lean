import PhenomMovingJoin
import XASAmpJoinProof

/-! Pratten et al., arXiv:2001.11412v1, Table II. The two velocities at
a moving join need not agree. Transport the mixed endpoint data by their
difference and restore the factor u^(7/6) in the intermediate shape. -/
namespace XASProof
open PhenomDAuthority PhenomProjectionProof PhenomMixedProof PhenomJetShift PhenomMovingJoin
open XASAuthority PhenomXASHMAuthority.XAS
attribute [local instance] PhenomProjectionProof.realScalar XASAuthority.ops
noncomputable section
set_option maxHeartbeats 2000000
set_option maxRecDepth 5000

private def interpolant (u l r m : J) (L R : JJ) :=
  let t := (u-l)/(r-l)
  let c := ampHermite L.val m R.val ((r-l)*L.slope) ((r-l)*R.slope)
  c 0+t*(c 1+t*(c 2+t*(c 3+t*(c 4+t*q 0))))

private theorem vconst (n : Rat) : (q n : J).val = (n : ℝ) := rfl
private theorem sconst (n : Rat) : (q n : J).slope = 0 := rfl

local macro "unpack_interpolant" : tactic =>
  `(tactic| (dsimp [interpolant, ampHermite]; simp only [along, va, vs, vm, vq, sa, ss, sm, sqt,
    vconst, sconst, zero_mul, mul_zero, add_zero, zero_add]))

private theorem interpolant_left (u l r m : J) (L R : JJ) (ord : l.val < r.val)
    (e : u.val = l.val) :
    interpolant u l r m L R = along (u.slope-l.slope) L := by
  have ne := sub_ne_zero.mpr ord.ne'
  apply jet_eq <;> unpack_interpolant <;> simp only [e, sub_self, zero_div, zero_mul, add_zero, sub_zero]
  field_simp

private theorem interpolant_right (u l r m : J) (L R : JJ) (ord : l.val < r.val)
    (e : u.val = r.val) :
    interpolant u l r m L R = along (u.slope-r.slope) R := by
  have ne := sub_ne_zero.mpr ord.ne'
  apply jet_eq <;> unpack_interpolant <;> simp only [e, div_self ne, one_mul] <;> norm_num
  · ring
  · field_simp
    ring

private theorem along_series {n : Nat} (d : ℝ) (x : JJ) (c : Vector J n) :
    along d (series x (c.map frozen)) = series (along d x) c := by
  simp only [series, Vector.toList_map]
  induction c.toList with
  | nil => exact along_frozen _ _
  | cons y ys ih => simp only [List.map_cons, List.foldr_cons, along_add, along_mul, along_frozen, ih]

private theorem along_ins (s : Source J) (a : AmpInputs J) (u : J) (e : u.val = a.left.val) :
    along (u.slope-a.left.slope) (a.insBoundary s) =
      Scalar.powQ u (-7/6) * ampPseudoPN u s.coords.eta s.coords.delta s.chi1 s.chi2
        #v[a.rho 0,a.rho 1,a.rho 2] := by
  let z := Scalar.powQ (Scalar.pi * Mixed.unit a.left) (1/3)
  let c := ampPNCoefficients s.coords.eta s.coords.delta s.chi1 s.chi2
  let r := frozen (a.rho 0) + z*(frozen (a.rho 1) + z*(frozen (a.rho 2) + z*q 0))
  change along _ (Scalar.powQ (Mixed.unit a.left) (-7/6) *
    (series z (c.map frozen) + natPower z 7 * r)) = _
  simp only [z, r, along_frozen, q, along_q, along_mul, along_add, along_series, along_nat, along_pow, along_pi, along_unit e]
  rfl

private theorem along_ring (a : AmpInputs J) (u : J) (e : u.val = a.peak.val) :
    along (u.slope-a.peak.slope) a.ringBoundary =
      Scalar.powQ u (-7/6) * ringAmp u a.rd a.damp a.gamma3 a.gamma2 a.height := by
  let w := frozen a.gamma3 * frozen a.damp
  let z := (Mixed.unit a.peak - frozen a.rd) / w
  change along _ (Scalar.powQ (Mixed.unit a.peak) (-7/6) *
    (frozen a.height * Scalar.exp (-frozen a.gamma2 * z) / (w*(q 1 + natPower z 2)))) = _
  simp only [z, w, along_mul, along_add, along_sub, along_div, along_neg, along_exp, along_nat,
    along_pow, along_frozen, along_unit e, q, along_q]
  rfl

private theorem restore_power (u : J) (pos : 0 < u.val) (r : Rat) :
    Scalar.powQ u r * Scalar.powQ u (-r) = q 1 := by
  apply jet_eq
  · change u.val ^ (r : ℝ) * u.val ^ ((-r : Rat) : ℝ) = ((1 : Rat) : ℝ)
    rw [← Real.rpow_add pos]
    simp
  · change (r : ℝ) * u.val ^ ((r-1 : Rat) : ℝ) * u.slope * u.val ^ ((-r : Rat) : ℝ) +
      u.val ^ (r : ℝ) * (((-r : Rat) : ℝ) * u.val ^ ((-r-1 : Rat) : ℝ) * u.slope) = 0
    simp only [Rat.cast_sub, Rat.cast_one, Rat.cast_neg, Real.rpow_sub_one pos.ne']
    ring

private theorem restore_shape (u y : J) (pos : 0 < u.val)
    (nz : (Scalar.powQ u (-7/6) * y).val ≠ 0) :
    Scalar.powQ u (7/6) / (q 1 / (Scalar.powQ u (-7/6) * y)) = y := by
  have recip (a b : J) (n : b.val ≠ 0) : a / (q 1 / b) = a*b := by
    apply jet_eq <;> simp only [vm, vq, sm, sqt, vconst, sconst, Rat.cast_one]
    · field_simp
    · field_simp
      ring
  have assoc (a b c : J) : a * (b*c) = a*b*c := by
    apply jet_eq <;> simp only [vm, sm] <;> ring
  rw [recip _ _ nz, assoc, show (-7/6 : Rat) = -(7/6) by ring, restore_power u pos]
  apply jet_eq <;> simp [vm, sm, vconst, sconst]

variable (s : Source J) (p : Samples J) (u : J)
local notation "a₀" => (ampInputs (landmarks p) p)
local notation "fit₀" => (calibrate s p)

private theorem den_left (ord : (a₀).left.val < (a₀).peak.val) (e : u.val = (a₀).left.val) :
    denominator fit₀ u = q 1 / along (u.slope-(a₀).left.slope) ((a₀).insBoundary s) := by
  have h := interpolant_left u (a₀).left (a₀).peak (q 1 / (a₀).va)
    (q 1 / (a₀).insBoundary s) (q 1 / (a₀).ringBoundary) ord e
  rw [along_div, q, along_q] at h
  exact h

private theorem den_right (ord : (a₀).left.val < (a₀).peak.val) (e : u.val = (a₀).peak.val) :
    denominator fit₀ u = q 1 / along (u.slope-(a₀).peak.slope) (a₀).ringBoundary := by
  have h := interpolant_right u (a₀).left (a₀).peak (q 1 / (a₀).va)
    (q 1 / (a₀).insBoundary s) (q 1 / (a₀).ringBoundary) ord e
  rw [along_div, q, along_q] at h
  exact h

theorem moving_den_left (ord : (a₀).left.val < (a₀).peak.val) (e : u.val = (a₀).left.val)
    (nz : ((a₀).insBoundary s).val.val ≠ 0) : (denominator fit₀ u).val ≠ 0 := by
  rw [den_left s p u ord e, vq, vconst, Rat.cast_one]
  exact one_div_ne_zero nz

theorem moving_den_right (ord : (a₀).left.val < (a₀).peak.val) (e : u.val = (a₀).peak.val)
    (nz : (a₀).ringBoundary.val.val ≠ 0) : (denominator fit₀ u).val ≠ 0 := by
  rw [den_right s p u ord e, vq, vconst, Rat.cast_one]
  exact one_div_ne_zero nz

/-- Match the inspiral and intermediate shape jets at the moving left join. -/
theorem moving_amp_left (pos : 0 < u.val) (ord : (a₀).left.val < (a₀).peak.val)
    (e : u.val = (a₀).left.val) (nz : ((a₀).insBoundary s).val.val ≠ 0) :
    ampPseudoPN u s.coords.eta s.coords.delta s.chi1 s.chi2
      #v[fit₀ (.rho 0),fit₀ (.rho 1),fit₀ (.rho 2)] =
      Scalar.powQ u (7/6) / denominator fit₀ u := by
  have h := along_ins s a₀ u e
  rw [den_left s p u ord e, h]
  symm
  apply restore_shape u _ pos
  rw [← h]
  exact nz

private theorem cancel_width (g d : J) (nz : d.val ≠ 0) : g*d/d = g := by
  apply jet_eq <;> simp only [vq, vm, sm, sqt, mul_div_cancel_right₀ _ nz, add_sub_cancel_right]

/-- Match the intermediate and ringdown shape jets at the moving peak. -/
theorem moving_amp_right (pos : 0 < u.val) (ord : (a₀).left.val < (a₀).peak.val)
    (e : u.val = (a₀).peak.val) (nz : (a₀).ringBoundary.val.val ≠ 0) (damp : (a₀).damp.val ≠ 0) :
    Scalar.powQ u (7/6) / denominator fit₀ u =
      ringAmp u (fit₀ .rd) (fit₀ .damp) (fit₀ .width / fit₀ .damp) (fit₀ .lam) (fit₀ .ringHeight) := by
  have h := along_ring a₀ u e
  have width : fit₀ .width / fit₀ .damp = (a₀).gamma3 := cancel_width _ _ damp
  rw [den_right s p u ord e, h, width]
  apply restore_shape u _ pos
  rw [← h]
  exact nz

end
end XASProof
