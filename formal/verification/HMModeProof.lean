import HMPhaseProof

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

variable {g : Curve} {jg : D}

structure Active (l : Multipole) (c : Carrier ℝ) (u g f r w : ℝ) : Prop where
  shape : ShapeAt c
  mass : 0 < c.mSec
  distance : 0 < c.dSec
  eta : 0 < c.coords.eta
  amp : AmpPoint c.coords c.rem.rd c.rem.damp g
  node : physicalScale (g/c.mSec) c.mSec c.dSec c.coords.eta *
    amplitude c.coords c.rem.rd c.rem.damp g ≠ 0
  ratio : RatioDomain l c.coords u g
  phase : ModePhaseDomain l c u f r w

theorem amplitude_tracks {l : Multipole} {y z a b : ℝ} (hc : CarrierTracks t c jc)
    (hg : Tracks t g jg) (ok : Active l (c t) y (g t) z a b)
    (inside : g t < q (1/5)) :
    Tracks t (fun x => carrierAmplitude (c x) (g x)) (carrierAmplitude jc jg) ∧
    carrierAmplitude (c t) (g t) ≠ 0 := by
  let k := Tracks.constant t
  have amp := amplitude_source hc.coords hc.rem.rd hc.rem.damp hg ok.shape ok.ratio.mapped ok.amp
  have factor := PhenomPhysicalProof.physicalScale_source (hg.div hc.mass ok.mass.ne')
    hc.mass hc.distance hc.coords.eta (div_pos ok.ratio.mapped ok.mass) ok.mass ok.distance ok.eta
  have pos := div_pos (show (0:ℝ) < 5 by norm_num) (mul_pos (show (0:ℝ) < 16 by norm_num) Real.pi_pos)
  let root := ((k 5).div ((k 16).mul (k Real.pi)) (mul_ne_zero (by norm_num) Real.pi_pos.ne')).powQ (1/2) pos
  have supported := (absolute_source (factor.mul amp) ok.node).div root (Real.rpow_pos_of_pos pos _).ne'
  constructor
  · simp only [carrierAmplitude, withinCutoff, Bool.not_not]
    exact choose (k (q (1/5))) hg inside.ne' (k 0) supported
  · have hn : Scalar.lt (q (1/5)) (g t) = false := decide_eq_false inside.not_gt
    simp only [carrierAmplitude, withinCutoff, hn, Bool.not_false, Bool.not_true, Bool.false_eq_true,
      ↓reduceIte, supportedAmplitude, real_abs]
    exact div_ne_zero (abs_ne_zero.mpr ok.node) (Real.rpow_pos_of_pos pos _).ne'

private theorem signed_active {B : Type} [Scalar B] {p : Carrier B}
    {x y z d h beta : B} {l : Multipole}
    (ne : equal (carrierAmplitude p y) (q 0) = false)
    (ratio : amplitudeRatio l p.coords x y = some beta) :
    signedMode l p x y z d h (q 1) =
      some (q 1*carrierAmplitude p y*beta*Scalar.cos (modePhase p l x z d h),
        -q 1*carrierAmplitude p y*beta*Scalar.sin (modePhase p l x z d h)) := by
  simp [signedMode, ratio]
  intro h
  exact False.elim (Bool.noConfusion (ne.symm.trans h))

private theorem signed_zero {B : Type} [Scalar B] {p : Carrier B}
    {x y z d h : B} {l : Multipole} (off : Scalar.lt (q (1/5)) y = true)
    (zero : equal (q 0 : B) (q 0) = true) :
    signedMode l p x y z d h (q 1) = some (q 0,q 0) := by
  simp only [signedMode, carrierAmplitude, withinCutoff, off, Bool.not_true, Bool.not_false, ↓reduceIte]
  change (if equal (q 0 : B) (q 0) then some (q 0,q 0) else _) = _
  rw [ite_eq_left zero]

def Supported (l : Multipole) (c : Carrier ℝ) (u g f r w : ℝ) :=
  (q (1/5) : ℝ) ≠ g ∧ (g < q (1/5) → Active l c u g f r w)

theorem signed_tracks (l : Multipole) (hc : CarrierTracks t c jc)
    (hu : Tracks t u ju) (hg : Tracks t g jg) (hf : Tracks t f jf)
    (hr : Tracks t r jr) (hw : Tracks t w jw)
    (ok : Supported l (c t) (u t) (g t) (f t) (r t) (w t)) :
    TracksSome t (fun x => signedMode l (c x) (u x) (g x) (f x) (r x) (w x) 1)
      (signedMode l jc ju jg jf jr jw (q 1)) (PairTracks t) := by
  rcases lt_or_gt_of_ne ok.1 with off | inside
  · have zero : equal (0 : ℝ) 0 = true := by
      change (!decide ((0:ℝ) < 0) && !decide ((0:ℝ) < 0)) = true
      simp
    have joff : Scalar.lt (q (1/5)) jg = true := by
      change decide ((q (1/5) : ℝ) < jg.val) = true
      rw [hg.value]
      exact decide_eq_true off
    refine ⟨fun _ => (0,0),(frozen 0,frozen 0),?_,signed_zero joff zero,
      Tracks.constant t 0,Tracks.constant t 0⟩
    filter_upwards [continuousAt_const.eventually_lt hg.deriv.continuousAt off] with x hx
    exact signed_zero (decide_eq_true hx) zero
  · have act := ok.2 inside
    obtain ⟨amp,nz⟩ := amplitude_tracks hc hg act inside
    obtain ⟨β,jβ,real,jet,hβ⟩ := ratio_tracks l hc.coords hu hg act.ratio
    have ph := mode_phase l hc hr hw hu hf act.shape act.phase
    let k := Tracks.constant t 1
    refine ⟨fun x => (1*carrierAmplitude (c x) (g x)*β x*Scalar.cos (modePhase (c x) l (u x) (f x) (r x) (w x)),
      -1*carrierAmplitude (c x) (g x)*β x*Scalar.sin (modePhase (c x) l (u x) (f x) (r x) (w x))),
      _,?_, signed_active (nonzero_jet amp nz) jet,
      ((k.mul amp).mul hβ).mul ph.cos, ((k.neg.mul amp).mul hβ).mul ph.sin⟩
    filter_upwards [real, eventually_ne amp nz] with x hx nx using signed_active nx hx


variable {a : Assets} {opt : Transition} {l : Multipole}
variable {s : ℝ → Source ℝ} {js : Source D}

def ModeDomain (a : Assets) (opt : Transition) (l : Multipole) (s : Source ℝ) (c : Carrier ℝ) (u : ℝ) :=
  let pole := poleValue a l c.rem.spin (s.m1+s.m2) c.rem.mass
  let cut := cutoffs opt pole.1 c.rd22
  let g := mapped false (q (l.order : Rat)) u cut.1 pole.1 c.rd22
  PoleDomain a l c.rem.spin c.rem.mass ∧
    MapDomain u cut.1 pole.1 c.rd22 ∧ Supported l c u g cut.2 pole.1 pole.2

private theorem ordered_mode {B : Type} [Scalar B] (a : Assets) (opt : Transition)
    (s : Source B) (c : Carrier B) (l : Multipole) (u : B)
    (lo : Scalar.lt s.m2 s.m1 = true) (hi : Scalar.lt s.m1 s.m2 = false)
    (available : (a.n61 l).isEmpty = false) :
    let pole := poleValue a l c.rem.spin (s.m1+s.m2) c.rem.mass
    let cut := cutoffs opt pole.1 c.rd22
    let g := mapped false (q (l.order : Rat)) u cut.1 pole.1 c.rd22
    unprojected a opt s c l u = signedMode l c u g cut.2 pole.1 pole.2 (q 1) := by
  simp [unprojected, equal, lo, hi, available, modeValue]
  rfl

/-- Ordered, unequal masses fix the sign of the odd harmonics. A mapped
amplitude outside the D support is identically zero in a neighbourhood. -/
theorem unprojected_tracks (hs : SourceTracks t s js) (hc : CarrierTracks t c jc)
    (hu : Tracks t u ju) (order : (s t).m2 < (s t).m1)
    (ok : ModeDomain a opt l (s t) (c t) (u t)) :
    TracksSome t (fun x => unprojected a opt (s x) (c x) l (u x)) (unprojected a opt js jc l ju)
      (PairTracks t) := by
  obtain ⟨pole,domain,support⟩ := ok
  have z := pole_tracks hc.rem.spin (hs.m1.add hs.m2) hc.rem.mass pole
  have cut := cutoffs_tracks opt z.1 hc.rd domain.base
  have map := mapped_tracks false l hu cut.1 z.1 hc.rd domain
  obtain ⟨v,j,real,jet,tr⟩ := signed_tracks l hc hu map cut.2 z.1 z.2 support
  refine ⟨v,j,?_,?_,tr⟩
  · filter_upwards [real, hs.m2.deriv.continuousAt.eventually_lt hs.m1.deriv.continuousAt order] with x hx h
    exact (ordered_mode a opt (s x) (c x) l (u x) (decide_eq_true h) (decide_eq_false h.not_gt)
      pole.available).trans hx
  · have h : js.m2.val < js.m1.val := by rw [hs.m1.value,hs.m2.value]; exact order
    exact (ordered_mode a opt js jc l ju (decide_eq_true h) (decide_eq_false h.not_gt)
      pole.available).trans jet

end
end HMProof
