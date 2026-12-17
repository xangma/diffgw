import PhenomJoinProof
import PhenomHMCarrier

/-! London et al., arXiv:1708.00404v4, Eqs. (5)–(8). Both frequency
maps are continuous across their moving boundaries. Their slopes can
jump. In the phase transfer the reciprocal stretches cancel those jumps. -/
namespace HMProof
open PhenomDAuthority PhenomHMCarrier PhenomProjectionProof PhenomJoinProof
open scoped Topology
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

private theorem test_le (a b : ℝ) : (!Scalar.lt a b) = true ↔ b ≤ a := by
  change (!decide (a < b)) = true ↔ _
  simp

private theorem moving_continuous {X : Type} [TopologicalSpace X] {t : X}
    {u k g h : X → ℝ} (hu : ContinuousAt u t) (hk : ContinuousAt k t)
    (hg : ContinuousAt g t) (hh : ContinuousAt h t) (eq : u t = k t → g t = h t) :
    ContinuousAt (fun x => if u x ≤ k x then g x else h x) t := by
  rcases lt_trichotomy (u t) (k t) with lt | same | gt
  · apply hg.congr
    filter_upwards [hu.eventually_lt hk lt] with x hx using (ite_eq_left hx.le).symm
  · simp only [ContinuousAt]
    rw [ite_eq_left same.le]
    apply Filter.Tendsto.if
    · exact hg.mono_left inf_le_left
    · rw [eq same]
      exact hh.mono_left inf_le_left
  · apply hh.congr
    filter_upwards [hk.eventually_lt hu gt] with x hx using (ite_eq_right (not_le.mpr hx)).symm

private def low (m u : ℝ) := 2*u/m
private def middle (m a r b u : ℝ) := low m a+(b-low m a)*(u-a)/(r-a)
private def high (ph : Bool) (r b u : ℝ) := if ph then b*u/r else b+(u-r)

private theorem mapped_eq (ph : Bool) (m u a r b : ℝ) :
    mapped ph m u a r b = joined a (low m) (joined r (middle m a r b) (high ph r b)) u := by
  unfold mapped
  simp only [test_le, joined]
  rfl

private theorem atFirst (m a r b : ℝ) : middle m a r b a = low m a := by
  simp [middle]

private theorem atLast {a r : ℝ} (m b : ℝ) (order : a < r) : middle m a r b r = b := by
  unfold middle
  rw [mul_div_cancel_right₀ _ (sub_ne_zero.mpr order.ne')]
  ring

private theorem high_start (ph : Bool) {r : ℝ} (b : ℝ) (hr : r ≠ 0) : high ph r b r = b := by
  cases ph <;> simp [high, mul_div_cancel_right₀ _ hr]

/-- The evaluator selects the lower branch on equality in each test. -/
theorem mapped_anchors (ph : Bool) (m a r b : ℝ) (order : a < r) :
    mapped ph m a a r b = 2*a/m ∧ mapped ph m r a r b = b := by
  simp [mapped_eq, joined, not_le.mpr order, atLast m b order, low]

/-- Both maps, allowing arbitrary simultaneous motion of the argument,
    first transition, ringdown and dominant ringdown. Includes equality
    with either transition and applies to both cutoff conventions. -/
theorem mapped_continuous {X : Type} [TopologicalSpace X] {t : X}
    {u a r b : X → ℝ} (ph : Bool) (m : ℝ)
    (hu : ContinuousAt u t) (ha : ContinuousAt a t) (hr : ContinuousAt r t)
    (hb : ContinuousAt b t) (order : a t < r t) (pole : r t ≠ 0) :
    ContinuousAt (fun x => mapped ph m (u x) (a x) (r x) (b x)) t := by
  have lo : ContinuousAt (fun x => low m (a x)) t := (ha.const_mul 2).div_const m
  have mid : ContinuousAt (fun x => middle m (a x) (r x) (b x) (u x)) t :=
    lo.add (((hb.sub lo).mul (hu.sub ha)).div (hr.sub ha) (sub_ne_zero.mpr order.ne'))
  have hi : ContinuousAt (fun x => high ph (r x) (b x) (u x)) t := by
    cases ph
    · exact hb.add (hu.sub hr)
    · exact (hb.mul hu).div hr pole
  simp only [mapped_eq, joined]
  apply moving_continuous hu ha ((hu.const_mul 2).div_const m)
  · apply moving_continuous hu hr mid hi
    intro eq
    rw [eq, atLast _ _ order, high_start _ _ pole]
  · intro eq
    rw [eq, ite_eq_left order.le, atFirst]
    rfl

private theorem low_deriv (m u : ℝ) : HasDerivAt (low m) (2/m) u := by
  apply (((hasDerivAt_id' u).const_mul 2).div_const m).congr_deriv
  rw [mul_one]

private theorem mid_deriv (m a r b u : ℝ) :
    HasDerivAt (middle m a r b) ((b-low m a)/(r-a)) u := by
  have h := ((hasDerivAt_id' u).sub_const a).const_mul (b-low m a)
  rw [mul_one] at h
  exact (h.div_const (r-a)).const_add _

private theorem high_deriv (ph : Bool) (r b u : ℝ) :
    HasDerivAt (high ph r b) (if ph then b/r else 1) u := by
  cases ph
  · exact ((hasDerivAt_id' u).sub_const r).const_add b
  · apply (((hasDerivAt_id' u).const_mul b).div_const r).congr_deriv
    simp

private theorem join_iff {k dl dr : ℝ} {l r : ℝ → ℝ}
    (hl : HasDerivAt l dl k) (hr : HasDerivAt r dr k) (val : l k = r k) :
    DifferentiableAt ℝ (joined k l r) k ↔ dl = dr := by
  constructor
  · intro h
    have left : HasDerivWithinAt (joined k l r) dl (Set.Iic k) k :=
      hl.hasDerivWithinAt.congr (fun u hu => ite_eq_left (show u ≤ k from hu)) (by simp [joined])
    have right : HasDerivWithinAt (joined k l r) dr (Set.Ici k) k := by
      apply hr.hasDerivWithinAt.congr _ (by simp [joined, val])
      intro u hu
      rcases (show k ≤ u from hu).eq_or_lt with eq | gt
      · simp [joined, ← eq, val]
      · exact ite_eq_right (not_le.mpr gt)
    rw [← left.derivWithin (uniqueDiffWithinAt_Iic k),
      ← right.derivWithin (uniqueDiffWithinAt_Ici k),
      h.hasDerivAt.hasDerivWithinAt.derivWithin (uniqueDiffWithinAt_Iic k),
      h.hasDerivAt.hasDerivWithinAt.derivWithin (uniqueDiffWithinAt_Ici k)]
  · rintro rfl
    exact (join_deriv hl hr val).differentiableAt

/-- Fixed-anchor frequency derivatives exist exactly when the adjacent
    affine slopes coincide. In particular continuity of the amplitude
    map alone gives no general differentiability guarantee. -/
theorem mapped_differentiable_iff (ph : Bool) (m a r b : ℝ) (order : a < r) (pole : r ≠ 0) :
    let g := fun u => mapped ph m u a r b
    let slope := (b-2*a/m)/(r-a)
    (DifferentiableAt ℝ g a ↔ 2/m = slope) ∧
    (DifferentiableAt ℝ g r ↔ slope = if ph then b/r else 1) := by
  let i := low m
  let j := middle m a r b
  let k := high ph r b
  have left : (fun u => mapped ph m u a r b) =ᶠ[𝓝 a] joined a i j := by
    filter_upwards [gt_mem_nhds order] with u hu
    simp [mapped_eq, joined, hu.le, i, j]
  have right : (fun u => mapped ph m u a r b) =ᶠ[𝓝 r] joined r j k := by
    filter_upwards [lt_mem_nhds order] with u hu
    simp [mapped_eq, joined, not_le.mpr hu, j, k]
  dsimp only
  rw [left.differentiableAt_iff, right.differentiableAt_iff]
  exact ⟨join_iff (low_deriv _ _) (mid_deriv _ _ _ _ _) (atFirst _ _ _ _).symm,
    join_iff (mid_deriv _ _ _ _ _) (high_deriv _ _ _ _)
      ((atLast m b order).trans (high_start ph b pole).symm)⟩

/-- For any carrier with derivatives at the two mapped anchors, London
    phase transfer recovers those derivatives at the physical joins.
    This does not require differentiability of the unscaled map there. -/
theorem transferPhase_joins (mode : Multipole) (a r b : ℝ) (raw : ℝ → ℝ)
    {da dr : ℝ} (order : a < r) (pole : r ≠ 0) (anchor : b ≠ 0)
    (span : b-2*a/q (mode.order : Rat) ≠ 0)
    (ha : HasDerivAt raw da (2*a/q (mode.order : Rat))) (hr : HasDerivAt raw dr b) :
    let f := fun u => transferPhase mode u a r b raw
    HasDerivAt f da a ∧ HasDerivAt f dr r := by
  let m : ℝ := q (mode.order : Rat)
  have hm : m ≠ 0 := by
    change ((mode.order : Rat) : ℝ) ≠ 0
    cases mode <;> norm_num [Multipole.order]
  let base := Real.pi * q ((3*mode.ell+(mode.ell+mode.order)%2-2 : Nat) : Rat)/2
  let start := base + m/2 * raw (low m a)
  let k := (r-a)/(b-low m a)
  let stop := start + k * (raw b - raw (low m a))
  let i := fun u => base + m/2 * raw (low m u)
  let j := fun u => start + k * (raw (middle m a r b u) - raw (low m a))
  let h := fun u => stop + r/b * (raw (high true r b u) - raw b)
  have eq : (fun u => transferPhase mode u a r b raw) = joined a i (joined r j h) := by
    funext u
    simp only [transferPhase, phaseStretches, test_le, mapped_eq, joined]
    split_ifs <;> rfl
  obtain ⟨d0, d1, d2, d3⟩ := transferJoinSlopes m a r b da dr hm
    (sub_ne_zero.mpr order.ne') span pole anchor
  have di : HasDerivAt i da a :=
    (((ha.comp a (low_deriv m a)).const_mul (m/2)).const_add base).congr_deriv d0
  have dja : HasDerivAt j da a := by
    have g := ha.comp_of_eq a (mid_deriv m a r b a) (atFirst _ _ _ _).symm
    exact (((g.sub_const (raw (low m a))).const_mul k).const_add start).congr_deriv d1
  have djr : HasDerivAt j dr r := by
    have g := hr.comp_of_eq r (mid_deriv m a r b r) (atLast m b order).symm
    exact (((g.sub_const (raw (low m a))).const_mul k).const_add start).congr_deriv d2
  have dh : HasDerivAt h dr r := by
    have g := hr.comp_of_eq r (high_deriv true r b r) (high_start true b pole).symm
    exact (((g.sub_const (raw b)).const_mul (r/b)).const_add stop).congr_deriv d3
  have first : i a = j a := by simp [i, j, start, atFirst]
  have last : j r = h r := by simp [j, h, stop, atLast m b order, high_start true b pole]
  rw [eq]
  exact both_joins order (join_deriv di dja first) (join_deriv djr dh last)

end
end HMProof
