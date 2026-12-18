import KerrSpectrumProof

/-! The projected Wigner sum of Arun et al. (0810.5336v1, Eqs. 4.2–4.3)
has positive factorial denominators and normalization. Its integer powers
permit vanishing half-angle functions, including at the poles. -/
namespace KerrProof
open WaveformExpression GeneratorProof TaylorF2Family
noncomputable section
local instance : NatCast Scalar := ⟨Scalar.integer⟩

namespace RegularRow
variable {s t : Scalar} {ρ : String → ℂ}

private theorem make {e : Term} (hr : readScalar s = some e) (h : e.SmoothAt ρ) :
    RegularRow s ρ := by simp [RegularRow,decode,hr,h]

theorem input (k : String) : RegularRow (.input k) ρ := ⟨rfl,trivial⟩
theorem nat (n : ℕ) : RegularRow (.integer n) ρ := ⟨rfl,trivial⟩

theorem add (a : RegularRow s ρ) (b : RegularRow t ρ) : RegularRow (s+t) ρ :=
  make (e := .add (decode s) (decode t))
    (by change readScalar (.add s t) = _; simp [readScalar,a.1,b.1]) ⟨a.2,b.2⟩

theorem sub (a : RegularRow s ρ) (b : RegularRow t ρ) : RegularRow (s-t) ρ :=
  make (e := .sub (decode s) (decode t))
    (by change readScalar (.sub s t) = _; simp [readScalar,a.1,b.1]) ⟨a.2,b.2⟩

theorem mul (a : RegularRow s ρ) (b : RegularRow t ρ) : RegularRow (s*t) ρ :=
  make (e := .mul (decode s) (decode t))
    (by change readScalar (.mul s t) = _; simp [readScalar,a.1,b.1]) ⟨a.2,b.2⟩

theorem div (a : RegularRow s ρ) (b : RegularRow t ρ) (h : (decode t).value ρ ≠ 0) :
    RegularRow (s/t) ρ :=
  make (e := .div (decode s) (decode t))
    (by change readScalar (.div s t) = _; simp [readScalar,a.1,b.1]) ⟨a.2,b.2,h⟩

theorem divNat (a : RegularRow s ρ) {n : ℕ} (h : 0 < n) : RegularRow (s/.integer n) ρ :=
  a.div (nat n) (by change ((n : ℤ) : ℂ) ≠ 0; exact_mod_cast h.ne')

theorem neg (a : RegularRow s ρ) : RegularRow (-s) ρ :=
  make (e := .neg (decode s)) (by change readScalar (.neg s) = _; simp [readScalar,a.1]) a.2

theorem exp (a : RegularRow s ρ) : RegularRow (.exp s) ρ :=
  make (e := .exp (decode s)) (by simp [readScalar,a.1]) a.2

theorem cos (a : RegularRow s ρ) : RegularRow (.cos s) ρ :=
  make (e := .cos (decode s)) (by simp [readScalar,a.1]) a.2

theorem sin (a : RegularRow s ρ) : RegularRow (.sin s) ρ :=
  make (e := .sin (decode s)) (by simp [readScalar,a.1]) a.2

theorem pow (a : RegularRow s ρ) (n : ℕ) : RegularRow (s^n) ρ :=
  make (e := .pow (decode s) n 1)
    (by change readScalar (.power s n 1) = _; simp [readScalar,a.1])
    ⟨a.2,by decide,Or.inr ⟨rfl,Or.inl (Int.natCast_nonneg n)⟩⟩

theorem root (a : RegularRow s ρ) (h : (decode s).value ρ ∈ Complex.slitPlane) :
    RegularRow (.power s 1 2) ρ :=
  make (e := .pow (decode s) 1 2) (by simp [readScalar,a.1]) ⟨a.2,by decide,Or.inl h⟩

theorem sum (l : List Scalar) (h : ∀ a ∈ l, RegularRow a ρ) (b : RegularRow s ρ) :
    RegularRow (l.foldl (·+·) s) ρ := by
  induction l generalizing s with
  | nil => exact b
  | cons a l ih =>
    exact ih (fun v hv => h v (List.mem_cons_of_mem _ hv)) (b.add (h a List.mem_cons_self))

end RegularRow

private theorem fact_pos (k : ℕ) : 0 < factorial k := by
  induction k with
  | zero => decide
  | succ k h => exact Nat.mul_pos (Nat.succ_pos _) h

private theorem wigner_regular {ρ : String → ℂ} {u v : Scalar}
    (hu : RegularRow u ρ) (hv : RegularRow v ρ) (l q count k : ℕ) :
    RegularRow (wignerSum l q u v count k) ρ := by
  induction count generalizing k with
  | zero => exact RegularRow.nat 0
  | succ count ih =>
    let hd := Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (fact_pos k) (fact_pos (k+l+2-q)))
      (fact_pos (q-k))) (fact_pos (l-k-2))
    exact ((((RegularRow.nat 1).neg.pow k).mul (hu.pow (l+q-2*k-2))).mul
      (hv.pow (2*k+l+2-q)) |>.divNat hd).add (ih (k+1))

private theorem normalization {ρ : String → ℂ} (hpi : ρ "pi" = Real.pi) {k : ℕ} (hk : 0 < k) :
    RegularRow (.power (.integer k/(4* .input "pi")) 1 2) ρ := by
  apply RegularRow.root
  · exact (RegularRow.nat k).div ((RegularRow.nat 4).mul (RegularRow.input "pi"))
      (by change ((4:ℤ):ℂ)*ρ "pi" ≠ 0; simp [hpi,Real.pi_ne_zero])
  · change ((k:ℤ):ℂ) / (((4:ℤ):ℂ)*ρ "pi") ∈ Complex.slitPlane
    have hp : 0 < (k : ℝ)/(4*Real.pi) := by positivity
    simpa [hpi] using Complex.ofReal_mem_slitPlane.mpr hp

theorem basis_regular {ρ : String → ℂ} (hpi : ρ "pi" = Real.pi) {θ φ : Scalar}
    (ht : RegularRow θ ρ) (hp : RegularRow φ ρ) (l m : ℕ) :
    RegularRow (DetectorAuthority.sphericalBasis l m θ φ) ρ := by
  unfold DetectorAuthority.sphericalBasis
  split
  · exact RegularRow.nat 0
  · have h := ht.divNat (show 0 < 2 by decide)
    apply RegularRow.mul
    · apply RegularRow.mul
      · apply normalization hpi
        exact Nat.mul_pos (Nat.succ_pos _) (Nat.mul_pos (Nat.mul_pos (Nat.mul_pos
          (fact_pos _) (fact_pos _)) (fact_pos _)) (fact_pos _))
      · unfold reducedHarmonic
        exact wigner_regular h.cos h.sin _ _ _ _
    · exact (((RegularRow.nat m).mul (RegularRow.input "i")).mul hp).exp

end
end KerrProof
