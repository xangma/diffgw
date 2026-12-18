import HMPhaseSlope
import HMEnvelopeProof
import HMRingJoinProof

namespace HMProof
open PhenomDAuthority PhenomHMCarrier PhenomProjectionProof PhenomSourceProof
open PhenomAssemblyProof PhenomPeakProof PhenomCyclicProof
open scoped Topology
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section
set_option maxHeartbeats 1600000
set_option maxRecDepth 3000

variable {t : ℝ} {u f r w b : Curve} {ju jf jr jw jb : D}
variable {c : ℝ → Carrier ℝ} {jc : Carrier D}

/-- The London map is smooth on each open interval. Its anchors can move. -/
structure MapDomain (u f r b : ℝ) : Prop where
  first : f ≠ u
  last : r ≠ u
  width : r-f ≠ 0
  rd : r ≠ 0
  base : b ≠ 0

theorem cutoffs_tracks (opt : Transition) (hr : Tracks t r jr) (hb : Tracks t b jb)
    (nz : b t ≠ 0) :
    PairTracks t (fun x => cutoffs opt (r x) (b x)) (cutoffs opt jr jb) := by
  have ratio := hr.div hb nz
  have lo := (Tracks.constant t (q 0.014)).mul ratio
  have hi := (Tracks.constant t (q 0.018)).mul ratio
  cases opt
  · exact ⟨hi,lo⟩
  · exact ⟨lo,hi⟩

theorem mapped_tracks (ph : Bool) (l : Multipole) (hu : Tracks t u ju) (hf : Tracks t f jf)
    (hr : Tracks t r jr) (hb : Tracks t b jb) (ok : MapDomain (u t) (f t) (r t) (b t)) :
    Tracks t (fun x => mapped ph (q (l.order : Rat)) (u x) (f x) (r x) (b x))
      (mapped ph (q (l.order : Rat)) ju jf jr jb) := by
  let m : ℝ := q (l.order : Rat)
  let two := Tracks.constant t 2
  let lo := (two.mul hf).divConst m
  let left := (two.mul hu).divConst m
  let mid := lo.add (((hb.sub lo).mul (hu.sub hf)).div (hr.sub hf) ok.width)
  cases ph
  · exact chooseNot hf hu ok.first left
      (chooseNot hr hu ok.last mid (hb.add (hu.sub hr)))
  · exact chooseNot hf hu ok.first left
      (chooseNot hr hu ok.last mid ((hb.mul hu).div hr ok.rd))

def ShapeAt (c : Carrier ℝ) := Shape c.coords c.rem.rd c.rem.damp

structure PhaseDomain (c : Carrier ℝ) (u : ℝ) : Prop where
  positive : 0 < u
  support : (q (1/5) : ℝ) ≠ u

theorem carrier_phase (hc : CarrierTracks t c jc) (hu : Tracks t u ju)
    (shape : ShapeAt (c t)) (ok : PhaseDomain (c t) (u t)) :
    Tracks t (fun x => carrierPhase (c x) (u x)) (carrierPhase jc ju) := by
  have ph := phase_source hc.coords hc.rem.rd hc.rem.damp hu shape ok.positive
  let k := Tracks.constant t
  exact chooseNot (k (q (1/5))) hu ok.support
    (((ph.sub ((k Real.pi).divConst 4)).sub (hc.slope.mul hu)).add hc.offset) (k 0)

structure RingDomain (c : Carrier ℝ) (r w : ℝ) : Prop where
  rd : r ≠ 0
  damp22 : c.damp22 ≠ 0
  width : c.rem.damp*(c.rd22/r)*w/c.damp22 ≠ 0

private theorem sum_sq_ne {a : ℝ} (h : a ≠ 0) (d : ℝ) : a*a+d*d ≠ 0 :=
  (add_pos_of_pos_of_nonneg (mul_self_pos.mpr h) (mul_self_nonneg d)).ne'

theorem ring_tracks (hc : CarrierTracks t c jc) (hr : Tracks t r jr) (hw : Tracks t w jw)
    (hu : Tracks t u ju) (shape : ShapeAt (c t)) (ok : RingDomain (c t) (r t) (w t)) :
    Tracks t (fun x => ringCorrection (c x) (r x) (w x) (u x)) (ringCorrection jc jr jw ju) := by
  have h : Shape (c t).coords (c t).rem.rd (c t).rem.damp := shape
  let join := hc.rem.rd.divConst 2
  let ratio := hc.rd.div hr ok.rd
  let width := (((hc.rem.damp.mul ratio).mul hw).div hc.damp ok.damp22)
  let center := (fitted_source hc.coords .alpha5).mul hc.rem.rd
  let scale := (fitted_source hc.coords .alpha4).div hc.coords.eta h.eta
  let d := join.sub center
  let left := hu.sub center
  let δ := (ratio.mul (left.div width ok.width).atan).sub (left.div hc.rem.damp h.damp_ne).atan
  let atJoin := (ratio.mul (d.div width ok.width).atan).sub (d.div hc.rem.damp h.damp_ne).atan
  let slope := ((ratio.mul width).div ((width.mul width).add (d.mul d)) (sum_sq_ne ok.width _)).sub
    (hc.rem.damp.div ((hc.rem.damp.mul hc.rem.damp).add (d.mul d)) (sum_sq_ne h.damp_ne _))
  refine PhenomMovingJoin.chooseNot_eq join hu (Tracks.constant t 0)
    (scale.mul ((δ.sub atJoin).sub ((hu.sub join).mul slope))) ?_
  intro eq
  let ratioJ := jc.rd22 / jr
  let widthJ := jc.rem.damp * ratioJ * jw / jc.damp22
  have wn : widthJ.val ≠ 0 := width.value.symm ▸ ok.width
  have dn : jc.rem.damp.val ≠ 0 := hc.rem.damp.value.symm ▸ h.damp_ne
  have zero := ring_attachment ju (jc.rem.rd / frozen (2:ℝ))
    (fitted jc.coords .alpha5 * jc.rem.rd) ratioJ widthJ jc.rem.damp wn dn eq
  have scaled (x y : D) (hy : y = frozen 0) : frozen 0 = x * y := by
    subst y
    apply PhenomJetShift.jet_eq
    · change (0 : ℝ) = x.val * 0
      ring
    · change (0 : ℝ) = x.slope * 0 + x.val * 0
      ring
  exact scaled (fitted jc.coords .alpha4 / jc.coords.eta) _ zero

theorem raw_phase (hc : CarrierTracks t c jc) (hr : Tracks t r jr) (hw : Tracks t w jw)
    (hu : Tracks t u ju) (shape : ShapeAt (c t)) (ok : RingDomain (c t) (r t) (w t))
    (pt : PhaseDomain (c t) (u t)) :
    Tracks t (fun x => carrierPhase (c x) (u x) + ringCorrection (c x) (r x) (w x) (u x))
      (carrierPhase jc ju + ringCorrection jc jr jw ju) :=
  (carrier_phase hc hu shape pt).add (ring_tracks hc hr hw hu shape ok)


structure TransferDomain (l : Multipole) (c : Carrier ℝ) (u f r w : ℝ) : Prop where
  order : f < r
  anchor : c.rd22 ≠ 0
  ring : RingDomain c r w
  width : c.rd22-2*f/q (l.order : Rat) ≠ 0
  here : PhaseDomain c (mapped true (q (l.order : Rat)) u f r c.rd22)
  first : PhaseDomain c (2*f/q (l.order : Rat))
  last : PhaseDomain c c.rd22

def ModePhaseDomain (l : Multipole) (c : Carrier ℝ) (u f r w : ℝ) :=
  if l == .m22 then PhaseDomain c u else TransferDomain l c u f r w

private theorem transfer_eq {A : Type} [Scalar A] (l : Multipole) (u f r b : A) (raw : A → A) :
    transferPhase l u f r b raw =
      let m : A := q (l.order : Rat)
      let two : A := q 2
      let (k0,k1,k2) := phaseStretches two m f r b
      let y0 := two*f/m
      let base := Scalar.pi*(q ((3*l.ell+(l.ell+l.order)%2-2 : Nat) : Rat))/two
      let first := base+k0*raw y0
      if !Scalar.lt f u then base+k0*raw (two*u/m)
      else if !Scalar.lt r u then first+k1*(raw (y0+(b-y0)*(u-f)/(r-f))-raw y0)
      else first+k1*(raw b-raw y0)+k2*(raw (b*u/r)-raw b) := by
  simp only [transferPhase, phaseStretches, mapped]
  split_ifs <;> rfl

private theorem test_le_iff (x y : ℝ) : (!Scalar.lt x y) = true ↔ y ≤ x := by
  change (!decide (x < y)) = true ↔ _
  simp

open PhenomMovingJoin in
theorem mode_phase (l : Multipole) (hc : CarrierTracks t c jc) (hr : Tracks t r jr)
    (hw : Tracks t w jw) (hu : Tracks t u ju) (hf : Tracks t f jf) (shape : ShapeAt (c t))
    (ok : ModePhaseDomain l (c t) (u t) (f t) (r t) (w t)) :
    Tracks t (fun x => modePhase (c x) l (u x) (f x) (r x) (w x))
      (modePhase jc l ju jf jr jw) := by
  unfold ModePhaseDomain at ok
  unfold modePhase
  cases eq : l == .m22 <;> simp only [eq, Bool.false_eq_true, ↓reduceIte] at ok ⊢
  · let k := Tracks.constant t
    let m : ℝ := q (l.order : Rat)
    let first := ((k 2).mul hf).divConst m
    let lo := ((k 2).mul hu).divConst m
    let mid := first.add (((hc.rd.sub first).mul (hu.sub hf)).div (hr.sub hf)
      (sub_ne_zero.mpr ok.order.ne'))
    let hi := (hc.rd.mul hu).div hr ok.ring.rd
    let a := raw_phase hc hr hw first shape ok.ring ok.first
    let b := raw_phase hc hr hw hc.rd shape ok.ring ok.last
    let k0 := (k m).divConst 2
    let k1 := (hr.sub hf).div (hc.rd.sub first) ok.width
    let k2 := hr.div hc.rd ok.anchor
    let base := ((k Real.pi).mul (k (q ((3*l.ell+(l.ell+l.order)%2-2 : Nat) : Rat)))).divConst 2
    let start := base.add (k0.mul a)
    have ord := ordered hf hr ok.order
    have pole : jr.val ≠ 0 := hr.value.symm ▸ ok.ring.rd
    have anchor : jc.rd22.val ≠ 0 := hc.rd.value.symm ▸ ok.anchor
    have span : jc.rd22.val - 2*jf.val/m ≠ 0 := by
      rw [hc.rd.value, hf.value]
      exact ok.width
    let raw := fun v => carrierPhase jc v + ringCorrection jc jr jw v
    let offset := (frozen Real.pi * frozen (q ((3*l.ell+(l.ell+l.order)%2-2 : Nat) : Rat) : ℝ))
      / frozen (2:ℝ)
    have left := transfer_left m ju jf jr jc.rd22 offset raw (raw_affine jc jr jw)
      (order_pos l).ne' ord pole anchor span
    have right := transfer_right m ju jf jr jc.rd22 offset raw (raw_affine jc jr jw)
      (order_pos l).ne' ord pole anchor span
    have here := ok.here
    simp only [mapped, test_le_iff, ↓reduceIte] at here
    simp only [transfer_eq]
    refine chooseNot_on hf hu ?_ ?_ (fun e => (left e).trans (low_eq' ord e).symm)
    · intro le
      rw [ite_eq_left le] at here
      exact base.add (k0.mul (raw_phase hc hr hw lo shape ok.ring here))
    intro ge
    refine chooseNot_on hr hu ?_ ?_ right
    · intro le
      refine start.add (k1.mul ((raw_phase hc hr hw mid shape ok.ring ?_).sub a))
      rcases ge.eq_or_lt with e | lt
      · rw [← e, sub_self, mul_zero, zero_div, add_zero]
        exact ok.first
      rw [ite_eq_right lt.not_ge, ite_eq_left le] at here
      exact here
    · intro le
      refine (start.add (k1.mul (b.sub a))).add (k2.mul ((raw_phase hc hr hw hi shape ok.ring ?_).sub b))
      rcases le.eq_or_lt with e | lt
      · rw [← e, mul_div_cancel_right₀ _ ok.ring.rd]
        exact ok.last
      rw [ite_eq_right (ok.order.trans lt).not_ge, ite_eq_right lt.not_ge] at here
      exact here
  · exact carrier_phase hc hu shape ok

end
end HMProof
