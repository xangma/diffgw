import HMSourceProof

namespace HMProof
open PhenomDAuthority PhenomHMCarrier PhenomProjectionProof PhenomSourceProof
open PhenomAssemblyProof PhenomPeakProof PhenomCyclicProof
open scoped Topology
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section
set_option maxHeartbeats 1600000
set_option maxRecDepth 3000

variable {t : ℝ} {u g v : Curve} {ju jg jv : D}
variable {c : ℝ → Coordinates ℝ} {jc : Coordinates D}

/-- Exclude amplitude nodes of the signed or complex PN factors. -/
def NonNode (l : Multipole) (c : Coordinates ℝ) (v : ℝ) : Prop :=
  let e := c.eta
  let d := c.delta
  let s := c.chiS
  let a := c.chiA
  let v2 := v*v
  let v3 := v2*v
  let v4 := v2*v2
  match l with
  | .m22 => True
  | .m21 =>
    let re := d*v-3*(a+d*s)*v2/2+d*(335/672+117*e/56)*v3 +
      (a*(4771/1344-11941*e/336)+d*s*(4771/1344-2549*e/336)-d*Real.pi)*v4
    let im := -d*(1/2+2*Real.log 2)*v4
    0 < re*re+im*im
  | .m33 => d*v ≠ 0
  | .m32 => (1-3*e)*v2+4*e*s*v3 ≠ 0
  | .m44 => (1-3*e)*v2 ≠ 0
  | .m43 => d*(1-2*e)*v3+5*e*(a-d*s)*v4/2 ≠ 0

theorem core_tracks (l : Multipole) (hc : CoordinateTracks t c jc) (hv : Tracks t v jv)
    (h : NonNode l (c t) (v t)) :
    Tracks t (fun x => envelopeCore l (c x) (v x)) (envelopeCore l jc jv) := by
  let k := Tracks.constant t
  let d := hc.delta
  let a := hc.chiA
  let e := hc.eta
  let s := hc.chiS
  let v2 := hv.mul hv
  let v3 := v2.mul hv
  let v4 := v2.mul v2
  let b := ((k 1).sub ((k 3).mul e)).mul v2
  let r := ((k 5).divConst 7).powQ (1/2) (by norm_num)
  cases l with
  | m22 => exact k 1
  | m21 =>
    let first := (d.mul hv).sub ((((k 3).mul (a.add (d.mul s))).mul v2).divConst 2)
    let third := (d.mul (((k 335).divConst 672).add (((k 117).mul e).divConst 56))).mul v3
    let anti := a.mul (((k 4771).divConst 1344).sub (((k 11941).mul e).divConst 336))
    let symm := (d.mul s).mul (((k 4771).divConst 1344).sub (((k 2549).mul e).divConst 336))
    let re := (first.add third).add (((anti.add symm).sub (d.mul (k Real.pi))).mul v4)
    let im := (d.neg.mul (((k 1).divConst 2).add ((k 2).mul ((k 2).log (by norm_num))))).mul v4
    exact (((k 2).powQ (1/2) (by norm_num)).mul
      (((re.mul re).add (im.mul im)).powQ (1/2) h)).divConst 3
  | m33 => exact (((k 3).mul r).mul (absolute_source (d.mul hv) h)).divConst 4
  | m32 => exact (r.mul (absolute_source (b.add ((((k 4).mul e).mul s).mul v3)) h)).divConst 3
  | m44 =>
    let w := ((k 10).divConst 7).powQ (1/2) (by norm_num)
    exact (((k 4).mul w).mul (absolute_source b h)).divConst 9
  | m43 =>
    let w := ((k 3).divConst 35).powQ (1/2) (by norm_num)
    let left := (d.mul ((k 1).sub ((k 2).mul e))).mul v3
    let right := ((((k 5).mul e).mul (a.sub (d.mul s))).mul v4).divConst 2
    exact (((k 3).mul w).mul (absolute_source (left.add right) h)).divConst 4

theorem order_pos (l : Multipole) : (0:ℝ) < q (l.order : Rat) := by
  change 0 < ((l.order : Rat) : ℝ)
  cases l <;> norm_num [Multipole.order]

theorem envelope_tracks (l : Multipole) (hc : CoordinateTracks t c jc) (hu : Tracks t u ju)
    (pos : 0 < u t) (ok : NonNode l (c t) (velocity l (u t))) :
    Tracks t (fun x => envelope l (c x) (u x)) (envelope l jc ju) := by
  let k := Tracks.constant t
  have base := ((((k 2).mul (k Real.pi)).mul hu).divConst (q (l.order : Rat)))
  have hp := div_pos (mul_pos (mul_pos (show (0:ℝ) < 2 by norm_num) Real.pi_pos) pos) (order_pos l)
  have hv := base.powQ (1/3) hp
  exact (core_tracks l hc hv ok).mul (hv.powQ (-7/2) (Real.rpow_pos_of_pos hp _))


theorem nonzero {x : ℝ} (h : x ≠ 0) : equal x 0 = false := by
  change (!decide (x < 0) && !decide (0 < x)) = false
  rcases lt_or_gt_of_ne h with h | h <;> simp [h]

theorem nonzero_jet (hu : Tracks t u ju) (h : u t ≠ 0) :
    equal ju (q 0) = false := by
  change equal ju.val (q 0) = false
  rw [hu.value]
  exact nonzero h

theorem eventually_ne (hu : Tracks t u ju) (h : u t ≠ 0) :
    ∀ᶠ x in 𝓝 t, equal (u x) 0 = false := by
  filter_upwards [hu.deriv.continuousAt.eventually_ne h] with x hx using nonzero hx

structure RatioDomain (l : Multipole) (c : Coordinates ℝ) (u g : ℝ) : Prop where
  observed : 0 < u
  mapped : 0 < g
  numerator : NonNode l c (velocity l g)
  base : envelope .m22 c g ≠ 0
  direct : l.order ≠ 2 → NonNode l c (velocity l u)
  rescaled : l.order ≠ 2 → NonNode l c (velocity l (2*u/q (l.order : Rat)))
  den : l.order ≠ 2 → envelope l c (2*u/q (l.order : Rat)) ≠ 0

theorem ratio_tracks (l : Multipole) (hc : CoordinateTracks t c jc) (hu : Tracks t u ju)
    (hg : Tracks t g jg) (ok : RatioDomain l (c t) (u t) (g t)) :
    TracksSome t (fun x => amplitudeRatio l (c x) (u x) (g x)) (amplitudeRatio l jc ju jg)
      (Tracks t) := by
  have base := (envelope_tracks l hc hg ok.mapped ok.numerator).div
    (envelope_tracks .m22 hc hg ok.mapped trivial) ok.base
  by_cases h : l = .m22
  · subst l
    exact ⟨_,_, Filter.Eventually.of_forall (fun _ => rfl), rfl, Tracks.constant t 1⟩
  have neq : (l == .m22) = false := by cases l <;> first | rfl | contradiction
  by_cases m : l.order = 2
  · refine ⟨_,_,?_,?_,base⟩ <;> simp [amplitudeRatio, neq, m]
  have shifted := ((Tracks.constant t 2).mul hu).divConst (q (l.order : Rat))
  have den := envelope_tracks l hc shifted (div_pos (mul_pos (by norm_num) ok.observed) (order_pos l))
    (ok.rescaled m)
  have result := (base.mul (envelope_tracks l hc hu ok.observed (ok.direct m))).div den (ok.den m)
  refine ⟨_,_,?_,?_,result⟩
  · filter_upwards [eventually_ne den (ok.den m)] with x hx
    simp [amplitudeRatio, neq, m]
    exact ⟨hx, rfl⟩
  · have hx := nonzero_jet den (ok.den m)
    simp [amplitudeRatio, neq, m]
    exact ⟨hx, rfl⟩

end
end HMProof
