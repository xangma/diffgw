import PhenomSourceProof
import PhenomIntrinsicProof

/-! Natural-cubic Kerr interpolation with moving remnant spin. The tridiagonal
solve depends only on the supplied data. Its lift has zero slopes, leaving the
cell polynomial as the only differentiable dependence on the query. -/
namespace PhenomNaturalProof
open PhenomDAuthority PhenomProjectionProof PhenomIntrinsicProof PhenomSourceProof
open scoped Topology
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

private def pair (p : ℝ × ℝ) := (frozen p.1, frozen p.2)

private theorem forward (k y : Array Rat) (indices : List Nat) (rows : List (ℝ × ℝ)) :
    indices.foldl (eliminate k y) (rows.map pair) =
      (indices.foldl (eliminate k y) rows).map pair := by
  induction indices generalizing rows with
  | nil => rfl
  | cons i rest ih =>
    simp only [List.foldl_cons]
    rw [← ih]
    congr 1
    have h : (rows.map pair).headD (frozen 0, frozen 0) = pair (rows.headD (0,0)) := by
      cases rows <;> rfl
    unfold eliminate
    erw [h]
    simp only [List.map_cons, pair, ← frozen_add, ← frozen_mul, ← frozen_sub, ← frozen_div]
    rfl

private theorem backward (rows : List (ℝ × ℝ)) (ds : List ℝ) :
    (rows.map pair).foldl backSubstitute (ds.map frozen) =
      (rows.foldl backSubstitute ds).map frozen := by
  induction rows generalizing ds with
  | nil => rfl
  | cons p rest ih =>
    simp only [List.map_cons, List.foldl_cons]
    rw [← ih]
    congr 1
    have h : (ds.map frozen).headD (frozen 0) = frozen (ds.headD 0) := by cases ds <;> rfl
    unfold backSubstitute
    erw [h]
    simp only [List.map_cons, pair, ← frozen_mul, ← frozen_sub]
    rfl

theorem seconds_frozen (k y : Array Rat) :
    (naturalSeconds k y : List (Jet ℝ)) = (naturalSeconds k y : List ℝ).map frozen := by
  unfold naturalSeconds
  rw [List.map_cons, ← backward, ← forward]
  rfl

private theorem get_frozen (ds : List ℝ) (i : Nat) :
    (ds.map frozen).getD i (frozen 0) = frozen (ds.getD i 0) := by
  simp [List.getD, Option.getD_map]

def StableCell (k y : Array Rat) (t : ℝ) (x : ℝ → ℝ) : Prop :=
  ∃ i, ∀ᶠ v in 𝓝 t, naturalCell k y (x v) = some i

variable {t : ℝ} {x : ℝ → ℝ} {j : Jet ℝ} {k y : Array Rat}

theorem cubicValue_source (hx : Tracks t x j) (k y : Array Rat) (i : Nat) :
    Tracks t (fun v => cubicValue k y i (x v)) (cubicValue k y i j) := by
  let c := Tracks.constant t
  let h : ℝ := q (k[i+1]!-k[i]!)
  let ds : List ℝ := naturalSeconds k y
  have u := (hx.sub (c (q k[i]!))).divConst h
  have r := (c 1).sub u
  have linear := (r.mul (c (q y[i]!))).add (u.mul (c (q y[i+1]!)))
  have left := ((r.natPower 3).sub r).mul (c (ds.getD i 0))
  have right := ((u.natPower 3).sub u).mul (c (ds.getD (i+1) 0))
  unfold cubicValue
  simp only [seconds_frozen]
  erw [get_frozen, get_frozen]
  exact linear.add ((((c h).natPower 2).mul (left.add right)).divConst 6)

theorem naturalCubic_source (hx : Tracks t x j) (stable : StableCell k y t x) :
    TracksSome t (fun v => naturalCubic k y (x v)) (naturalCubic k y j) (Tracks t) := by
  obtain ⟨i,hi⟩ := stable
  refine ⟨_, _, ?_, ?_, cubicValue_source hx k y i⟩
  · filter_upwards [hi] with v hv
    simp [naturalCubic, hv]
  · have hj : naturalCell k y j = naturalCell k y j.val := by rfl
    simp [naturalCubic, hj, hx.value, hi.self_of_nhds]

end
end PhenomNaturalProof
