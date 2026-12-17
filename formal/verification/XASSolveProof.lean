import XASSolve
import XASIntrinsicProof

/-! Correctness and directional derivatives of the XAS collocation solve. -/
namespace XASProof
open PhenomDAuthority PhenomProjectionProof XASAuthority
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

/-- Nonzero pivots in the actual elimination order, checked at one point. -/
def Pivots : {n : Nat} → (Fin n → Fin n → ℝ) → Prop
  | 0, _ => True
  | _+1, m => m 0 0 ≠ 0 ∧ Pivots (schur m)

private theorem get_ofFn {n : Nat} {B : Type} (f : Fin n → B) : (Vector.ofFn f).get = f := by
  funext i
  exact Vector.getElem_ofFn i.isLt

private theorem solve_succ {n : Nat} {A : Type} [Scalar A]
    (m : Fin (n+1) → Fin (n+1) → A) (b : Fin (n+1) → A) :
    solve m b =
      let x := solve (schur m) (reduceRhs m b)
      Fin.cases (motive := fun _ => A)
        ((b 0 - rowProduct (fun j => m 0 j.succ) x) / m 0 0) x := by
  simp only [solve, solveVector.eq_2, get_ofFn]

private theorem rowProduct_tracks {n : Nat} {t : ℝ} {a x : ℝ → Fin n → ℝ}
    {ja jx : Fin n → Jet ℝ}
    (ha : ∀ i, Tracks t (fun v => a v i) (ja i))
    (hx : ∀ i, Tracks t (fun v => x v i) (jx i)) :
    Tracks t (fun v => rowProduct (a v) (x v)) (rowProduct ja jx) := by
  induction n with
  | zero => exact Tracks.constant t (q 0)
  | succ n ih =>
    simp only [rowProduct.eq_2]
    exact ((ha 0).mul (hx 0)).add (ih (fun i => ha i.succ) (fun i => hx i.succ))

/-- Differentiate both the basis and the targets of a collocation system. -/
theorem solve_tracks {n : Nat} {t : ℝ} {m : ℝ → Fin n → Fin n → ℝ}
    {jm : Fin n → Fin n → Jet ℝ} {b : ℝ → Fin n → ℝ} {jb : Fin n → Jet ℝ}
    (hm : ∀ i j, Tracks t (fun v => m v i j) (jm i j))
    (hb : ∀ i, Tracks t (fun v => b v i) (jb i))
    (hp : Pivots (m t)) (i : Fin n) :
    Tracks t (fun v => solve (m v) (b v) i) (solve jm jb i) := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    rw [Pivots] at hp
    have factor (k : Fin n) := (hm k.succ 0).div (hm 0 0) hp.1
    have hx := ih (m := fun v => schur (m v)) (jm := schur jm)
      (b := fun v => reduceRhs (m v) (b v)) (jb := reduceRhs jm jb)
      (fun k j => (hm k.succ j.succ).sub ((factor k).mul (hm 0 j.succ)))
      (fun k => (hb k.succ).sub ((factor k).mul (hb 0))) hp.2
    simp only [solve_succ]
    cases i using Fin.cases with
    | zero =>
      simp only [Fin.cases_zero]
      exact ((hb 0).sub (rowProduct_tracks (fun j => hm 0 j.succ) hx)).div (hm 0 0) hp.1
    | succ k => exact hx k

private theorem rowProduct_sum {n : Nat} (a x : Fin n → ℝ) :
    rowProduct a x = ∑ j, a j * x j := by
  induction n with
  | zero =>
    rw [rowProduct, Finset.univ_eq_empty, Finset.sum_empty]
    exact Rat.cast_zero
  | succ n ih => rw [rowProduct, Fin.sum_univ_succ, ih]

/-- Each returned scalar solution satisfies the original collocation equations. -/
theorem solve_residual {n : Nat} (m : Fin n → Fin n → ℝ) (b : Fin n → ℝ)
    (hp : Pivots m) (i : Fin n) : ∑ j, m i j * solve m b j = b i := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    rw [Pivots] at hp
    rw [Fin.sum_univ_succ]
    simp only [solve_succ, Fin.cases_zero, Fin.cases_succ, rowProduct_sum]
    cases i using Fin.cases with
    | zero => rw [mul_div_cancel₀ _ hp.1, sub_add_cancel]
    | succ k =>
      have hk := ih (schur m) (reduceRhs m b) hp.2 k
      simp only [schur, reduceRhs, sub_mul, mul_assoc, Finset.sum_sub_distrib,
        ← Finset.mul_sum] at hk
      rw [← mul_div_assoc, mul_comm (m k.succ 0), mul_div_assoc, mul_comm (_ - _), mul_sub]
      linarith

end
end XASProof
