import PhenomJetShift
import PhenomPeakProof
import PhenomJoinProof

/-! Glue along arbitrary source paths, even if the observation crosses a
moving join repeatedly. Equality means equality of both jet fields. -/
namespace PhenomMovingJoin
open PhenomDAuthority PhenomProjectionProof PhenomMixedProof PhenomPeakProof PhenomJetShift
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000

variable {t : ℝ} {u k l r : ℝ → ℝ} {ju jk a b : J}

/-- If both paths have the same first jet, any selection has that jet. -/
theorem glue (test : ℝ → Bool) (hl : Tracks t l a) (hr : Tracks t r a) :
    Tracks t (fun x => if test x then l x else r x) a := by
  let s := {x | test x = true}
  let g := fun x => if test x then l x else r x
  have h : a.val = g t := by unfold g; split; exact hl.value; exact hr.value
  have le : HasDerivWithinAt g a.slope s t :=
    hl.deriv.hasDerivWithinAt.congr (fun _ hx => ite_eq_left hx) (h.symm.trans hl.value)
  have ri : HasDerivWithinAt g a.slope sᶜ t :=
    hr.deriv.hasDerivWithinAt.congr (fun _ hx => ite_eq_right hx) (h.symm.trans hr.value)
  exact ⟨h, by simpa only [Set.union_compl_self, hasDerivWithinAt_univ] using le.union ri⟩

theorem choose_eq (hk : Tracks t k jk) (hu : Tracks t u ju)
    (hl : Tracks t l a) (hr : Tracks t r b) (eq : ju.val = jk.val → a = b) :
    Tracks t (fun x => if Scalar.lt (k x) (u x) then l x else r x)
      (if Scalar.lt jk ju then a else b) := by
  by_cases ne : k t ≠ u t
  · exact choose hk hu ne hl hr
  have e := eq (by rw [hu.value, hk.value, not_ne_iff.mp ne])
  subst b
  simp only [ite_self]
  exact glue (fun x => Scalar.lt (k x) (u x)) hl hr

theorem chooseNot_eq (hk : Tracks t k jk) (hu : Tracks t u ju)
    (hl : Tracks t l a) (hr : Tracks t r b) (eq : ju.val = jk.val → a = b) :
    Tracks t (fun x => if !Scalar.lt (k x) (u x) then l x else r x)
      (if !Scalar.lt jk ju then a else b) := by
  have swap {A : Type} (x : Bool) (p q : A) :
      (if !x then p else q) = (if x then q else p) := by cases x <;> rfl
  simp only [swap]
  exact choose_eq hk hu hr hl (fun e => (eq e).symm)

/-- Require a branch derivative only where it can affect the result, including
both incident branches at equality. -/
theorem chooseNot_on (hk : Tracks t k jk) (hu : Tracks t u ju)
    (hl : u t ≤ k t → Tracks t l a) (hr : k t ≤ u t → Tracks t r b)
    (eq : ju.val = jk.val → a = b) :
    Tracks t (fun x => if !Scalar.lt (k x) (u x) then l x else r x)
      (if !Scalar.lt jk ju then a else b) := by
  by_cases e : k t = u t
  · exact chooseNot_eq hk hu (hl e.ge) (hr e.le) eq
  have swap {A : Type} (x : Bool) (p q : A) :
      (if !x then p else q) = (if x then q else p) := by cases x <;> rfl
  simp only [swap]
  exact PhenomPeakProof.select hk.deriv.continuousAt hu.deriv.continuousAt hk.value hu.value e
    (fun lt => hr lt.le) (fun lt => hl lt.le)

/-- At the lower join the pole is strictly to its right. -/
theorem low_eq {u p z m h : J} (order : p.val < z.val)
    (e : u.val = p.val) : (if Scalar.lt z u then h else m) = m :=
  ite_eq_right (by
    change ¬decide (z.val < u.val) = true
    simp only [decide_eq_true_eq, e, not_lt.mpr order.le, not_false_eq_true])

theorem low_eq' {u p z m h : J} (order : p.val < z.val)
    (e : u.val = p.val) : (if !Scalar.lt z u then m else h) = m := by
  have f : Scalar.lt z u = false := decide_eq_false (not_lt.mpr (e.le.trans order.le))
  rw [f]; rfl

theorem ordered {u p : ℝ → ℝ} {a b : J} (ha : Tracks t u a) (hb : Tracks t p b)
    (h : u t < p t) : a.val < b.val := by rw [ha.value, hb.value]; exact h

theorem va (x y : J) : (x+y).val = x.val+y.val := rfl
theorem vs (x y : J) : (x-y).val = x.val-y.val := rfl
theorem vm (x y : J) : (x*y).val = x.val*y.val := rfl
theorem vq (x y : J) : (x/y).val = x.val/y.val := rfl
theorem vn (x : J) : (-x).val = -x.val := rfl
theorem sa (x y : J) : (x+y).slope = x.slope+y.slope := rfl
theorem ss (x y : J) : (x-y).slope = x.slope-y.slope := rfl
theorem sm (x y : J) : (x*y).slope = x.slope*y.val+x.val*y.slope := rfl
theorem sqt (x y : J) : (x/y).slope = (x.slope-x.val/y.val*y.slope)/y.val := rfl
theorem sn (x : J) : (-x).slope = -x.slope := rfl
theorem vc (n : Nat) : (Scalar.rational (↑n) : J).val = n := by change ((n : Rat) : ℝ) = _; simp
theorem sc (n : Nat) : (Scalar.rational (↑n) : J).slope = 0 := rfl

local macro "unpack_jet" : tactic =>
  `(tactic| simp only [collocation, along, va, vs, vm, vq, vn, sa, ss, sm, sqt, sn,
    OfNat.ofNat, vc, sc, zero_mul, mul_zero, add_zero, zero_add])

/-- The Hermite polynomial at a moving endpoint has the endpoint's velocity
plus the prescribed frequency slope times the relative velocity. -/
theorem collocation_left (x p q m : J) (a b : JJ)
    (ord : p.val < q.val) (e : x.val = p.val) :
    collocation x p q a.val m b.val a.slope b.slope = along (x.slope-p.slope) a := by
  have ne := sub_ne_zero.mpr ord.ne'
  apply jet_eq <;> unpack_jet <;> simp only [e, sub_self, zero_div, zero_mul, add_zero, sub_zero]
  field_simp

theorem collocation_right (x p q m : J) (a b : JJ)
    (ord : p.val < q.val) (e : x.val = q.val) :
    collocation x p q a.val m b.val a.slope b.slope = along (x.slope-q.slope) b := by
  have ne := sub_ne_zero.mpr ord.ne'
  apply jet_eq <;> unpack_jet <;> simp only [e, div_self ne, one_mul]
  · ring
  · field_simp
    ring

/-- A value and slope correction follows the moving anchor of the two
branches, with the shifts recomputed on the source path. -/
theorem match_first (x p : J) (a b : JJ) (e : x.val = p.val) :
    along (x.slope-p.slope) a = along (x.slope-p.slope) b +
      (a.val-b.val) + (a.slope-b.slope)*(x-p) := by
  apply jet_eq <;> simp only [along, va, vs, vm, sa, ss, sm, e] <;> ring

theorem match_last (x p left dv ds : J) (b c : JJ) (e : x.val = p.val) :
    along (x.slope-p.slope) b + dv + ds*(x-left) =
      along (x.slope-p.slope) c + (b.val+dv+ds*(p-left)-c.val) +
        (b.slope+ds-c.slope)*(x-p) := by
  apply jet_eq <;> simp only [along, va, vs, vm, sa, ss, sm, e] <;> ring

theorem phase_first (c : Coordinates J) (u p : J) (e : u.val = p.val) :
    let diff := phaseInspiral (liftCoordinates c) (Mixed.unit p) -
      phaseIntermediate (liftCoordinates c) (Mixed.unit p)
    phaseInspiral c u = phaseIntermediate c u + diff.val + diff.slope*(u-p) := by
  dsimp only
  rw [← phase_low c e, ← phase_mid c e]
  exact match_first u p _ _ e

theorem phase_last (c : Coordinates J) (rd damp u p left dv ds : J) (e : u.val = p.val) :
    phaseIntermediate c u + dv + ds*(u-left) =
      phaseMR c rd damp u + (phaseIntermediate c p + dv + ds*(p-left) - phaseMR c rd damp p) +
      ((phaseIntermediate (liftCoordinates c) (Mixed.unit p)).slope + ds -
        (phaseMR (liftCoordinates c) (frozen rd) (frozen damp) (Mixed.unit p)).slope)*(u-p) := by
  rw [← phase_mid c e, ← phase_high c e rd damp]
  exact match_last u p left dv ds (phaseIntermediate (liftCoordinates c) (Mixed.unit p))
    (phaseMR (liftCoordinates c) (frozen rd) (frozen damp) (Mixed.unit p)) e

end
end PhenomMovingJoin
