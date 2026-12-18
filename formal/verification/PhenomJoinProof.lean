import PhenomIntrinsicProof

/-! IMRPhenomD matching in Khan et al., arXiv:1508.07253v2, Eqs. (21–26)
and (35). The interpolation variable and all seven calibration inputs may
move simultaneously. Equality of values and slopes handles the branch point. -/
namespace PhenomJoinProof
open PhenomDAuthority PhenomProjectionProof PhenomIntrinsicProof
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

theorem collocation_tracks {x : ℝ} {u l r a m b da db : ℝ → ℝ}
    {ju jl jr ja jm jb jda jdb : Jet ℝ}
    (hu : Tracks x u ju) (hl : Tracks x l jl) (hr : Tracks x r jr)
    (ha : Tracks x a ja) (hm : Tracks x m jm) (hb : Tracks x b jb)
    (hda : Tracks x da jda) (hdb : Tracks x db jdb) (ordered : l x < r x) :
    Tracks x (fun t => collocation (u t) (l t) (r t) (a t) (m t) (b t) (da t) (db t))
      (collocation ju jl jr ja jm jb jda jdb) := by
  let c := Tracks.constant x
  let h := hr.sub hl
  let t := (hu.sub hl).div h (sub_ne_zero.mpr ordered.ne')
  let s := h.mul hda
  let y := (hb.sub ha).sub s
  let d := (h.mul hdb).sub s
  let w := (c 16).mul ((hm.sub ha).sub (s.divConst 2))
  let q2 := ((((c 5).neg.mul y).add d).add w)
  let q3 := (((c 14).mul y).sub ((c 3).mul d)).sub ((c 2).mul w)
  let q4 := (((c 2).mul d).sub ((c 8).mul y)).add w
  exact ha.add (t.mul (s.add (t.mul (q2.add (t.mul (q3.add (t.mul q4)))))))

theorem collocation_deriv {x : ℝ} (u l r a m b da db : InputAt x)
    (ordered : l.curve x < r.curve x) :
    Tracks x (fun t => collocation (u.curve t) (l.curve t) (r.curve t)
        (a.curve t) (m.curve t) (b.curve t) (da.curve t) (db.curve t))
      (collocation u.jet l.jet r.jet a.jet m.jet b.jet da.jet db.jet) :=
  collocation_tracks (Tracks.input u) (Tracks.input l) (Tracks.input r) (Tracks.input a)
    (Tracks.input m) (Tracks.input b) (Tracks.input da) (Tracks.input db) ordered

/-- The real polynomial implements all five constraints, including the
    frequency slopes rather than derivatives in the normalized coordinate. -/
theorem collocation_endpoints (l r a m b da db : ℝ) (ordered : l < r) :
    let p := fun u => collocation u l r a m b da db
    p l = a ∧ p ((l+r)/2) = m ∧ p r = b ∧ HasDerivAt p da l ∧ HasDerivAt p db r := by
  let h := r-l
  have hn : h ≠ 0 := sub_ne_zero.mpr ordered.ne'
  let s := h*da
  let y := b-a-s
  let d := h*db-s
  let w := 16*(m-a-s/2)
  let q := fun t => a+t*(s+t*((-5*y+d+w)+t*((14*y-3*d-2*w)+t*(2*d-8*y+w))))
  have eq (u : ℝ) : collocation u l r a m b da db = q ((u-l)/h) := by
    rfl
  have dq (t : ℝ) : HasDerivAt q
      (s+2*t*(-5*y+d+w)+3*t^2*(14*y-3*d-2*w)+4*t^3*(2*d-8*y+w)) t := by
    have dt := hasDerivAt_id' t
    have h4 := (dt.mul_const (2*d-8*y+w)).const_add (14*y-3*d-2*w)
    have h3 := (dt.mul h4).const_add (-5*y+d+w)
    convert (dt.mul ((dt.mul h3).const_add s)).const_add a using 1
    simp only [Pi.mul_apply]
    ring
  have dh (u : ℝ) := (dq ((u-l)/h)).comp u (((hasDerivAt_id' u).sub_const l).div_const h)
  simp only [eq]
  rw [show ((l+r)/2-l)/h = 1/2 by field_simp; unfold h; ring]
  refine ⟨by simp [q], ?_, ?_, ?_, ?_⟩
  · simp only [q, w, d, y]; ring
  · rw [show (r-l)/h = 1 by exact div_self hn]
    simp only [q, w, d, y]; ring
  · apply (dh l).congr_deriv
    simp [s]
    field_simp
  · apply (dh r).congr_deriv
    rw [show (r-l)/h = 1 by exact div_self hn]
    simp only [w, d, y, s]
    field_simp
    ring


/-- Glue two real branches when the value and derivative match. The
    implementation selects the low-frequency branch at equality. -/
def joined (k : ℝ) (l r : ℝ → ℝ) (u : ℝ) := if u ≤ k then l u else r u

theorem join_deriv {k d : ℝ} {l r : ℝ → ℝ} (hl : HasDerivAt l d k)
    (hr : HasDerivAt r d k) (value : l k = r k) :
    HasDerivAt (joined k l r) d k := by
  have left : HasDerivWithinAt (joined k l r) d (Set.Iic k) k :=
    hl.hasDerivWithinAt.congr (fun u hu => ite_eq_left (show u ≤ k from hu)) (by simp [joined])
  have right : HasDerivWithinAt (joined k l r) d (Set.Ioi k) k :=
    hr.hasDerivWithinAt.congr (fun u hu => ite_eq_right (not_le.mpr hu)) (by simp [joined, value])
  simpa only [Set.Iic_union_Ioi, hasDerivWithinAt_univ] using left.union right

/-- An affine shift sets both boundary data while retaining the nonlinear
    shape of the upper branch. -/
def shift (k offset slope : ℝ) (r : ℝ → ℝ) (u : ℝ) := r u + offset + slope*(u-k)

theorem shift_deriv {k u d : ℝ} (offset slope : ℝ) {r : ℝ → ℝ}
    (hr : HasDerivAt r d u) : HasDerivAt (shift k offset slope r) (d+slope) u := by
  have h := ((hasDerivAt_id' u).sub_const k).const_mul slope
  rw [mul_one] at h
  exact (hr.add_const offset).add h

theorem matched {k dl dr : ℝ} {l r : ℝ → ℝ}
    (hl : HasDerivAt l dl k) (hr : HasDerivAt r dr k) :
    HasDerivAt (joined k l (shift k (l k-r k) (dl-dr) r)) dl k := by
  apply join_deriv hl
  · exact (shift_deriv _ _ hr).congr_deriv (by ring)
  · simp [shift]


theorem both_joins {p q dp dq : ℝ} {i m r : ℝ → ℝ} (order : p < q)
    (first : HasDerivAt (joined p i m) dp p) (second : HasDerivAt (joined q m r) dq q) :
    HasDerivAt (joined p i (joined q m r)) dp p ∧ HasDerivAt (joined p i (joined q m r)) dq q := by
  constructor
  · apply first.congr_of_eventuallyEq
    filter_upwards [gt_mem_nhds order] with t ht
    simp [joined, ht.le]
  · apply second.congr_of_eventuallyEq
    filter_upwards [lt_mem_nhds order] with t ht
    exact ite_eq_right (not_le.mpr ht)

def unit (u : ℝ) : Jet ℝ := ⟨u, 1⟩
theorem unit_tracks (u : ℝ) : Tracks u (fun x => x) (unit u) := ⟨rfl, hasDerivAt_id' _⟩

def phaseLeft : ℝ := q (18/1000)
def phaseDiff (c : Coordinates ℝ) : Jet ℝ :=
  phaseInspiral (liftCoordinates c) (unit phaseLeft) -
    phaseIntermediate (liftCoordinates c) (unit phaseLeft)
def middle (c : Coordinates ℝ) :=
  shift phaseLeft (phaseDiff c).val (phaseDiff c).slope (phaseIntermediate c)
def pmSlope (c : Coordinates ℝ) (u : ℝ) :=
  (phaseIntermediate (liftCoordinates c) (unit u)).slope + (phaseDiff c).slope
def upper (c : Coordinates ℝ) (rd damp : ℝ) :=
  let r := rd/2
  shift r (middle c r - phaseMR c rd damp r)
    (pmSlope c r - (phaseMR (liftCoordinates c) (frozen rd) (frozen damp) (unit r)).slope)
    (phaseMR c rd damp)

theorem phase_eq (c : Coordinates ℝ) (rd damp : ℝ) :
    phase c rd damp = joined phaseLeft (phaseInspiral c)
      (joined (rd/2) (middle c) (upper c rd damp)) := by
  funext u
  have test (l : ℝ) : (!Scalar.lt l u) = true ↔ u ≤ l := by
    change (!decide (l < u)) = true ↔ _
    simp
  unfold phase
  simp only [joined, test]
  rfl

/-- At the two matching frequencies the active low-side derivative also
    differentiates the complete branch selector. -/
theorem phase_joins (c : Coordinates ℝ) (rd damp : ℝ)
    (he : c.eta ≠ 0) (hd : damp ≠ 0) (order : phaseLeft < rd/2) :
    HasDerivAt (phase c rd damp) (phaseInspiral (liftCoordinates c) (unit phaseLeft)).slope phaseLeft ∧
    HasDerivAt (phase c rd damp) (pmSlope c (rd/2)) (rd/2) := by
  have hp : 0 < phaseLeft := by
    change (0 : ℝ) < ((18/1000 : Rat) : ℝ)
    norm_num
  have insp := phaseInspiral_frequency c (unit_tracks phaseLeft) hp he
  have hq := hp.trans order
  have ml := phaseIntermediate_frequency c (unit_tracks phaseLeft) hp he
  have mr := phaseIntermediate_frequency c (unit_tracks (rd/2)) hq he
  have rr := phaseMR_frequency c rd damp (unit_tracks (rd/2)) hq he hd
  rw [phase_eq]
  apply both_joins order
  · have sub := insp.sub ml
    apply join_deriv insp.deriv
    · exact (shift_deriv _ _ ml.deriv).congr_deriv (by
        change _ + ((phaseInspiral (liftCoordinates c) (unit phaseLeft)).slope -
          (phaseIntermediate (liftCoordinates c) (unit phaseLeft)).slope) = _
        ring)
    · have eq : (phaseDiff c).val = phaseInspiral c phaseLeft - phaseIntermediate c phaseLeft :=
        sub.value
      simp [middle, shift, eq]
  · have h : HasDerivAt (middle c) (pmSlope c (rd/2)) (rd/2) := shift_deriv _ _ mr.deriv
    exact matched h rr.deriv


def ampLeft : ℝ := q (14/1000)
def peak (c : Coordinates ℝ) (rd damp : ℝ) :=
  amplitudePeak rd damp (fitted c .gamma2) (fitted c .gamma3)
def ringAmp (c : Coordinates ℝ) (rd damp u : ℝ) :=
  amplitudeMR u rd damp (fitted c .gamma1) (fitted c .gamma2) (fitted c .gamma3)
def leftJet (c : Coordinates ℝ) :=
  amplitudeInspiral (liftCoordinates c) (unit ampLeft)
def rightJet (c : Coordinates ℝ) (rd damp : ℝ) :=
  amplitudeMR (unit (peak c rd damp)) (frozen rd) (frozen damp)
    (frozen (fitted c .gamma1)) (frozen (fitted c .gamma2)) (frozen (fitted c .gamma3))
def interpolated (c : Coordinates ℝ) (rd damp u : ℝ) :=
  let i := leftJet c
  let m := rightJet c rd damp
  collocation u ampLeft (peak c rd damp) i.val (fitted c .v2) m.val i.slope m.slope

theorem amplitude_eq (c : Coordinates ℝ) (rd damp : ℝ) :
    amplitude c rd damp = joined ampLeft (amplitudeInspiral c)
      (joined (peak c rd damp) (interpolated c rd damp) (ringAmp c rd damp)) := by
  funext u
  have test (l : ℝ) : (!Scalar.lt l u) = true ↔ u ≤ l := by
    change (!decide (l < u)) = true ↔ _
    simp
  have test' (l : ℝ) : Scalar.lt l u = true ↔ ¬ u ≤ l := by
    change decide (l < u) = true ↔ _
    simp
  unfold amplitude
  simp only [joined, test, test', ite_not]
  rfl

theorem amplitude_joins (c : Coordinates ℝ) (rd damp : ℝ)
    (width : fitted c .gamma3*damp ≠ 0) (order : ampLeft < peak c rd damp) :
    HasDerivAt (amplitude c rd damp) (leftJet c).slope ampLeft ∧
    HasDerivAt (amplitude c rd damp) (rightJet c rd damp).slope (peak c rd damp) := by
  have hp : 0 < ampLeft := by
    change (0 : ℝ) < ((14/1000 : Rat) : ℝ)
    norm_num
  have insp := amplitudeInspiral_frequency c (unit_tracks ampLeft) hp
  have ring : Tracks (peak c rd damp) (ringAmp c rd damp) (rightJet c rd damp) :=
    amplitudeMR_frequency _ _ _ _ _ (unit_tracks _) width
  obtain ⟨lo, _, hi, dlo, dhi⟩ := collocation_endpoints ampLeft (peak c rd damp)
    (leftJet c).val (fitted c .v2) (rightJet c rd damp).val
    (leftJet c).slope (rightJet c rd damp).slope order
  rw [amplitude_eq]
  exact both_joins order (join_deriv insp.deriv dlo (lo.trans insp.value).symm)
    (join_deriv dhi ring.deriv (hi.trans ring.value))

end
end PhenomJoinProof
