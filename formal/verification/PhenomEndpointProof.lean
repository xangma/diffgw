import PhenomSourceProof

/-! The high-spin Kerr continuation uses a de Boor B-spline in the supplied
    angular coordinate. On a fixed successful span its jet differentiates
    the scalar curve, for arbitrary degree, knots and coefficients. -/
namespace PhenomEndpointProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof
open scoped Topology
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

/-- Only the selected knot interval and the nonzero widths used on it are
    constrained. Knot vectors, coefficients and their degree are static. -/
def StableSpan (knots coeffs : Array Rat) (degree : Nat) (t : ℝ) (x : ℝ → ℝ) : Prop :=
  ∃ span, (∀ᶠ v in 𝓝 t, bSplineSpan knots coeffs.size degree (x v) = some span) ∧
    (bSplineSteps knots degree span).isSome = true

private theorem span_congr (knots : Array Rat) (count degree : Nat) {u v : ℝ}
    (below : ∀ k ∈ knots, u < (k : ℝ) ↔ v < k)
    (above : ∀ k ∈ knots, (k : ℝ) < u ↔ (k : ℝ) < v) :
    bSplineSpan knots count degree u = bSplineSpan knots count degree v := by
  unfold bSplineSpan
  congr 1 <;> funext i <;> cases h : knots[i]? with
  | none => rfl
  | some k =>
    first
    | change decide (u < (k : ℝ)) = decide (v < (k : ℝ))
      exact decide_eq_decide.mpr (below k (Array.mem_of_getElem? h))
    | change decide ((k : ℝ) < u) = decide ((k : ℝ) < v)
      exact decide_eq_decide.mpr (above k (Array.mem_of_getElem? h))

/-- An interior query needs only a successful lookup at the point. Continuity
keeps every comparison with the finite knot data fixed in a neighbourhood. -/
theorem StableSpan.of_interior {knots coeffs : Array Rat} {degree : Nat} {t : ℝ} {x : ℝ → ℝ}
    (hx : ContinuousAt x t) (away : ∀ k ∈ knots, x t ≠ (k : ℝ))
    (ok : (bSpline knots coeffs degree (x t)).isSome = true) : StableSpan knots coeffs degree t x := by
  cases hs : bSplineSpan knots coeffs.size degree (x t) with
  | none => simp [bSpline, hs] at ok
  | some span =>
    refine ⟨span, ?_, ?_⟩
    · have localCmp (k : Rat) (hk : k ∈ knots) : ∀ᶠ v in 𝓝 t,
          (x v < (k : ℝ) ↔ x t < k) ∧ ((k : ℝ) < x v ↔ (k : ℝ) < x t) := by
        rcases lt_or_gt_of_ne (away k hk) with h | h
        · filter_upwards [hx.eventually (gt_mem_nhds h)] with v hv
          simp [h, hv, h.not_gt, hv.not_gt]
        · filter_upwards [hx.eventually (lt_mem_nhds h)] with v hv
          simp [h, hv, h.not_gt, hv.not_gt]
      have allCmp := (Filter.eventually_all_finset knots.toList.toFinset).mpr
        (fun k hk => localCmp k (by simpa using hk))
      filter_upwards [allCmp] with v hv
      rw [← hs]
      exact span_congr _ _ _ (fun k hk => (hv k (by simpa using hk)).1)
        (fun k hk => (hv k (by simpa using hk)).2)
    · cases hsteps : bSplineSteps knots degree span <;> simp_all [bSpline]

private def Entries {n : Nat} (t : ℝ) (d : ℝ → Vector ℝ n) (j : Vector (Jet ℝ) n) : Prop :=
  ∀ i : Fin n, Tracks t (fun v => (d v)[i.val]) j[i.val]

private theorem step_tracks {degree : Nat} (s : SplineStep degree) {t : ℝ}
    {x : ℝ → ℝ} {jx : Jet ℝ} (hx : Tracks t x jx)
    {d : ℝ → Vector ℝ (degree+1)} {j : Vector (Jet ℝ) (degree+1)} (hd : Entries t d j) :
    Entries t (fun v => s.apply (x v) (d v)) (s.apply jx j) := by
  intro i
  by_cases h : s.index.val = i.val
  · have eq : i = s.index := Fin.ext h.symm
    subst i
    simp only [SplineStep.apply, Vector.getElem_set_self]
    have α := (hx.sub (Tracks.constant t (s.left : ℝ))).divConst (s.width : ℝ)
    exact (((Tracks.constant t 1).sub α).mul (hd s.previous)).add (α.mul (hd s.index))
  · simpa only [SplineStep.apply, Vector.getElem_set_ne _ _ h] using hd i

private theorem fold_tracks {degree : Nat} (steps : List (SplineStep degree)) {t : ℝ}
    {x : ℝ → ℝ} {jx : Jet ℝ} (hx : Tracks t x jx)
    (d : ℝ → Vector ℝ (degree+1)) (j : Vector (Jet ℝ) (degree+1)) (hd : Entries t d j) :
    Entries t (fun v => steps.foldl (fun z s => s.apply (x v) z) (d v))
      (steps.foldl (fun z s => s.apply jx z) j) := by
  induction steps generalizing d j with
  | nil => exact hd
  | cons s rest ih => exact ih _ _ (step_tracks s hx hd)

/-- With the positions of the de Boor updates fixed, only the query and
    intermediate control ordinates vary. Their arithmetic is the production fold. -/
theorem bSplineEval_source (coeffs : Array Rat) (degree span : Nat) (steps : List (SplineStep degree))
    {t : ℝ} {x : ℝ → ℝ} {j : Jet ℝ} (hx : Tracks t x j) :
    Tracks t (fun v => bSplineEval coeffs degree span steps (x v))
      (bSplineEval coeffs degree span steps j) := by
  let coefficients (i : Fin (degree+1)) := coeffs[span-degree+i.val]!
  have h : Entries t (fun _ => Vector.ofFn (fun i => (q (coefficients i) : ℝ)))
      (Vector.ofFn (fun i => (q (coefficients i) : Jet ℝ))) := by
    intro i
    simp only [Vector.getElem_ofFn]
    exact Tracks.constant t (q (coefficients i) : ℝ)
  exact fold_tracks steps hx _ _ h ⟨degree, Nat.lt_succ_self degree⟩

theorem bSpline_source {knots coeffs : Array Rat} {degree : Nat}
    {t : ℝ} {x : ℝ → ℝ} {j : Jet ℝ} (hx : Tracks t x j)
    (hs : StableSpan knots coeffs degree t x) :
    TracksSome t (fun v => bSpline knots coeffs degree (x v))
      (bSpline knots coeffs degree j) (Tracks t) := by
  obtain ⟨span, cell, success⟩ := hs
  obtain ⟨steps, hsteps⟩ := Option.isSome_iff_exists.mp success
  have spanJet : bSplineSpan knots coeffs.size degree j = some span := by
    change bSplineSpan knots coeffs.size degree j.val = _
    rw [hx.value]
    exact cell.self_of_nhds
  refine ⟨_, _, ?_, ?_, bSplineEval_source coeffs degree span steps hx⟩
  · filter_upwards [cell] with v hv
    simp [bSpline, hv, hsteps]
  · simp [bSpline, spanJet, hsteps]

end
end PhenomEndpointProof
