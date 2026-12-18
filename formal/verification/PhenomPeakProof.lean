import PhenomSourceProof

/-! Moving amplitude peak in Khan et al., Eq. (20), including the project's
rationalized offset, extended square-root branch and final absolute value. -/
namespace PhenomPeakProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof
open scoped Topology
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section
variable {t : ℝ} {f g l r : ℝ → ℝ} {a b i j : Jet ℝ}

theorem select (hf : ContinuousAt f t) (hg : ContinuousAt g t)
    (va : a.val = f t) (vb : b.val = g t) (ne : f t ≠ g t)
    (hl : f t < g t → Tracks t l i) (hr : g t < f t → Tracks t r j) :
    Tracks t (fun v => if Scalar.lt (f v) (g v) then l v else r v)
      (if Scalar.lt a b then i else j) := by
  change Tracks t (fun v => if decide (f v < g v) = true then l v else r v)
    (if decide (a.val < b.val) = true then i else j)
  simp only [va, vb, decide_eq_true_eq]
  rcases lt_or_gt_of_ne ne with h | h
  · rw [ite_eq_left h]
    refine ⟨(hl h).value.trans (ite_eq_left h).symm, (hl h).deriv.congr_of_eventuallyEq ?_⟩
    filter_upwards [hf.eventually_lt hg h] with v hv using ite_eq_left hv
  · rw [ite_eq_right h.not_gt]
    refine ⟨(hr h).value.trans (ite_eq_right h.not_gt).symm, (hr h).deriv.congr_of_eventuallyEq ?_⟩
    filter_upwards [hg.eventually_lt hf h] with v hv using ite_eq_right hv.not_gt

theorem choose (hf : Tracks t f a) (hg : Tracks t g b) (ne : f t ≠ g t)
    (hl : Tracks t l i) (hr : Tracks t r j) :
    Tracks t (fun v => if Scalar.lt (f v) (g v) then l v else r v)
      (if Scalar.lt a b then i else j) :=
  select hf.deriv.continuousAt hg.deriv.continuousAt hf.value hg.value ne (fun _ => hl) (fun _ => hr)

theorem chooseNot (hf : Tracks t f a) (hg : Tracks t g b) (ne : f t ≠ g t)
    (hl : Tracks t l i) (hr : Tracks t r j) :
    Tracks t (fun v => if !Scalar.lt (f v) (g v) then l v else r v)
      (if !Scalar.lt a b then i else j) := by
  have swap {A : Type} (x : Bool) (p q : A) :
      (if !x then p else q) = (if x then q else p) := by cases x <;> rfl
  simp only [swap]
  exact choose hf hg ne hr hl

theorem real_abs (x : ℝ) : absolute x = |x| := by
  change (if decide (x < (q 0 : ℝ)) = true then -x else x) = _
  have z : (q 0 : ℝ) = 0 := Rat.cast_zero
  simp only [z, decide_eq_true_eq]
  split
  · exact (abs_of_neg ‹_›).symm
  · exact (abs_of_nonneg (not_lt.mp ‹_›)).symm

theorem abs_val (a : Jet ℝ) : (absolute a).val = |a.val| := by
  rw [← real_abs]
  unfold absolute
  split <;> rename_i h <;> split <;> first | rfl | contradiction

theorem absolute_source (h : Tracks t f a) (nz : f t ≠ 0) :
    Tracks t (fun v => absolute (f v)) (absolute a) :=
  choose h (Tracks.constant t 0) nz h.neg h

private def offset {A : Type} [Scalar A] (z : A) : A :=
  if Scalar.lt (absolute z) (q 1) then
    -z/(q 1+Scalar.powQ (q 1-natPower z 2) (1/2)) else -q 1/z

theorem offset_tracks (h : Tracks t f a) (away : |f t| ≠ 1) :
    Tracks t (fun v => offset (f v)) (offset a) := by
  have ca : ContinuousAt (fun v => absolute (f v)) t := by
    simpa only [real_abs] using h.deriv.continuousAt.abs
  have va : (absolute a).val = absolute (f t) := by rw [abs_val, h.value, real_abs]
  rw [← real_abs] at away
  let one := Tracks.constant t 1
  apply select ca (continuousAt_const (y := (1:ℝ))) va one.value away
  · intro lt
    rw [real_abs] at lt
    have pos : 0 < 1 - natPower (f t) 2 := by
      rw [Tracks.natPower_real]
      nlinarith [sq_abs (f t), abs_nonneg (f t)]
    have root := (one.sub (h.natPower 2)).powQ (1/2) pos
    exact h.neg.div (one.add root) (add_pos one_pos (Real.rpow_pos_of_pos pos _)).ne'
  · intro gt
    rw [real_abs] at gt
    exact one.neg.div h (abs_pos.mp (lt_trans zero_lt_one gt))

theorem peak_tracks {rd damp : ℝ → ℝ} {jr jd : Jet ℝ} (hr : Tracks t rd jr)
    (hd : Tracks t damp jd) (hf : Tracks t f a) (hg : Tracks t g b)
    (away : |f t| ≠ 1) (pos : 0 < amplitudePeak (rd t) (damp t) (f t) (g t)) :
    Tracks t (fun v => amplitudePeak (rd v) (damp v) (f v) (g v)) (amplitudePeak jr jd a b) := by
  have raw := hr.add ((hd.mul hg).mul (offset_tracks hf away))
  have nz : rd t + damp t * g t * offset (f t) ≠ 0 := by
    change 0 < absolute (rd t + damp t * g t * offset (f t)) at pos
    rw [real_abs] at pos
    exact abs_pos.mp pos
  exact absolute_source raw nz

end
end PhenomPeakProof
