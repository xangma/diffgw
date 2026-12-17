import HMEnvelopeProof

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
  point : PhasePoint c.rem.rd u
  support : (q (1/5) : ℝ) ≠ u

theorem carrier_phase (hc : CarrierTracks t c jc) (hu : Tracks t u ju)
    (shape : ShapeAt (c t)) (ok : PhaseDomain (c t) (u t)) :
    Tracks t (fun x => carrierPhase (c x) (u x)) (carrierPhase jc ju) := by
  have ph := phase_source hc.coords hc.rem.rd hc.rem.damp hu shape ok.point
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
    (hu : Tracks t u ju) (shape : ShapeAt (c t)) (ok : RingDomain (c t) (r t) (w t))
    (point : PhasePoint (c t).rem.rd (u t)) :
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
  exact chooseNot join hu point.right (Tracks.constant t 0)
    (scale.mul ((δ.sub atJoin).sub ((hu.sub join).mul slope)))

theorem raw_phase (hc : CarrierTracks t c jc) (hr : Tracks t r jr) (hw : Tracks t w jw)
    (hu : Tracks t u ju) (shape : ShapeAt (c t)) (ok : RingDomain (c t) (r t) (w t))
    (pt : PhaseDomain (c t) (u t)) :
    Tracks t (fun x => carrierPhase (c x) (u x) + ringCorrection (c x) (r x) (w x) (u x))
      (carrierPhase jc ju + ringCorrection jc jr jw ju) :=
  (carrier_phase hc hu shape pt).add (ring_tracks hc hr hw hu shape ok pt.point)


structure TransferDomain (l : Multipole) (c : Carrier ℝ) (u f r w : ℝ) : Prop where
  map : MapDomain u f r c.rd22
  ring : RingDomain c r w
  width : c.rd22-2*f/q (l.order : Rat) ≠ 0
  here : PhaseDomain c (mapped true (q (l.order : Rat)) u f r c.rd22)
  first : PhaseDomain c (2*f/q (l.order : Rat))
  last : PhaseDomain c c.rd22

def ModePhaseDomain (l : Multipole) (c : Carrier ℝ) (u f r w : ℝ) :=
  if l == .m22 then PhaseDomain c u else TransferDomain l c u f r w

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
    let here := mapped_tracks true l hu hf hr hc.rd ok.map
    let a := raw_phase hc hr hw first shape ok.ring ok.first
    let b := raw_phase hc hr hw hc.rd shape ok.ring ok.last
    let y := raw_phase hc hr hw here shape ok.ring ok.here
    let k0 := (k m).divConst 2
    let k1 := (hr.sub hf).div (hc.rd.sub first) ok.width
    let k2 := hr.div hc.rd ok.map.base
    let base := ((k Real.pi).mul (k (q ((3*l.ell+(l.ell+l.order)%2-2 : Nat) : Rat)))).divConst 2
    let start := base.add (k0.mul a)
    let mid := start.add (k1.mul (y.sub a))
    let last := (start.add (k1.mul (b.sub a))).add (k2.mul (y.sub b))
    exact chooseNot hf hu ok.map.first (base.add (k0.mul y)) (chooseNot hr hu ok.map.last mid last)
  · exact carrier_phase hc hu shape ok

end
end HMProof
