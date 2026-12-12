import GeneratorSemantics
import Mathlib.Tactic.FieldSimp

/-! Soundness of the arithmetic built by the executable JSON differentiator.
    The local lemmas first justify its zero/one folds for *arbitrary* operands. -/
namespace GeneratorProof
open Lean ExpressionDerivative

@[simp] theorem jsonString (s : String) : toJson s = Json.str s := rfl
@[simp] theorem jsonInt (n : Int) : toJson n = Json.num ⟨n, 0⟩ := rfl
@[simp] theorem jsonNat (n : Nat) : toJson n = Json.num ⟨n, 0⟩ := rfl

private theorem getInt_num (n : Int) : (Json.num ⟨n, 0⟩).getInt? = .ok n := rfl
private theorem getNat_num (n : Nat) : (Json.num ⟨(n : Int), 0⟩).getNat? = .ok n := rfl

attribute [local simp] getInt_num getNat_num

@[local simp] private theorem bind_ok {α β : Type} (v : α) (f : α → Except String β) :
    (Except.ok v >>= f) = f v := rfl
@[local simp] private theorem pure_ok {α : Type} (x : α) :
    (pure x : Except String α) = .ok x := rfl

namespace Eval
variable {ρ : String → ℂ} {x y : Json} {a b : ℂ}

theorem literal (ρ : String → ℂ) (n : Int) : Eval ρ (toJson n) n := ⟨.int n, rfl, rfl⟩
theorem input (ρ : String → ℂ) (name : String) : Eval ρ (.str name) (ρ name) :=
  ⟨.input name, rfl, rfl⟩

theorem natLiteral (ha : Eval ρ x a) {n : Nat} (hn : isNatLiteral x n) : a = ↑n := by
  obtain ⟨t, rfl, rfl⟩ := ha
  cases t <;> simp [Term.json, isNatLiteral, JsonNumber.fromNat] at hn
  case int k =>
    change (k : ℂ) = n
    simp [hn]

theorem raw_add (ha : Eval ρ x a) (hb : Eval ρ y b) : Eval ρ (.arr #["+", x, y]) (a + b) := by
  obtain ⟨u, rfl, rfl⟩ := ha
  obtain ⟨v, rfl, rfl⟩ := hb
  exact ⟨.add u v, rfl, rfl⟩

theorem raw_sub (ha : Eval ρ x a) (hb : Eval ρ y b) : Eval ρ (.arr #["-", x, y]) (a - b) := by
  obtain ⟨u, rfl, rfl⟩ := ha
  obtain ⟨v, rfl, rfl⟩ := hb
  exact ⟨.sub u v, rfl, rfl⟩

theorem raw_mul (ha : Eval ρ x a) (hb : Eval ρ y b) : Eval ρ (.arr #["*", x, y]) (a * b) := by
  obtain ⟨u, rfl, rfl⟩ := ha
  obtain ⟨v, rfl, rfl⟩ := hb
  exact ⟨.mul u v, rfl, rfl⟩

theorem raw_div (ha : Eval ρ x a) (hb : Eval ρ y b) : Eval ρ (.arr #["/", x, y]) (a / b) := by
  obtain ⟨u, rfl, rfl⟩ := ha
  obtain ⟨v, rfl, rfl⟩ := hb
  exact ⟨.div u v, rfl, rfl⟩

theorem raw_neg (ha : Eval ρ x a) : Eval ρ (.arr #["neg", x]) (-a) := by
  obtain ⟨u, rfl, rfl⟩ := ha
  exact ⟨.neg u, rfl, rfl⟩

theorem bin_add (ha : Eval ρ x a) (hb : Eval ρ y b) : Eval ρ (bin "+" x y) (a+b) := by
  by_cases hz : isNatLiteral x 0
  · simpa [bin, hz, ha.natLiteral hz] using hb
  by_cases h : isNatLiteral y 0
  · simpa [bin, hz, h, hb.natLiteral h] using ha
  simpa [bin, hz, h] using ha.raw_add hb

theorem bin_sub (ha : Eval ρ x a) (hb : Eval ρ y b) : Eval ρ (bin "-" x y) (a-b) := by
  by_cases h : isNatLiteral y 0
  · simpa [bin, h, hb.natLiteral h] using ha
  simpa [bin, h] using ha.raw_sub hb

theorem bin_mul (ha : Eval ρ x a) (hb : Eval ρ y b) : Eval ρ (bin "*" x y) (a*b) := by
  by_cases hx : isNatLiteral x 0
  · simpa [bin, hx, ha.natLiteral hx] using literal ρ 0
  by_cases hy : isNatLiteral y 0
  · simpa [bin, hx, hy, hb.natLiteral hy] using literal ρ 0
  by_cases h1 : isNatLiteral x 1
  · simpa [bin, hx, hy, h1, ha.natLiteral h1] using hb
  by_cases h2 : isNatLiteral y 1
  · simpa [bin, hx, hy, h1, h2, hb.natLiteral h2] using ha
  simpa [bin, hx, hy, h1, h2] using ha.raw_mul hb

theorem bin_div (ha : Eval ρ x a) (hb : Eval ρ y b) : Eval ρ (bin "/" x y) (a/b) := by
  by_cases hx : isNatLiteral x 0
  · simpa [bin, hx, ha.natLiteral hx] using literal ρ 0
  by_cases h1 : isNatLiteral y 1
  · simpa [bin, hx, h1, hb.natLiteral h1] using ha
  simpa [bin, hx, h1] using ha.raw_div hb

theorem negated (ha : Eval ρ x a) : Eval ρ (ExpressionDerivative.neg x) (-a) := by
  by_cases h : isNatLiteral x 0
  · simpa [ExpressionDerivative.neg, h, ha.natLiteral h] using ha
  simpa [ExpressionDerivative.neg, h] using ha.raw_neg


theorem zero (ρ : String → ℂ) : Eval ρ (toJson (0 : Nat)) 0 := by simpa using literal ρ 0
theorem one (ρ : String → ℂ) : Eval ρ (toJson (1 : Nat)) 1 := by simpa using literal ρ 1

end Eval

/-- A named partial successfully compiles to JSON denoting the structural
    tangent in that coordinate. The proof follows the actual exporter and
    its literal folding; it is independent of any sampled values. -/
theorem derivative_sound (t : Term) (name : String) (ρ : String → ℂ) (hs : t.SmoothAt ρ) :
    ∃ d, derivative name t.json = .ok d ∧ Eval ρ d (t.slope ρ (basis name)) := by
  induction t with
  | int n =>
    refine ⟨_, ?_, Eval.zero ρ⟩
    change derivative name (.num ⟨n, 0⟩) = _
    rw [derivative]
    rfl
  | scientific m k =>
    refine ⟨_, ?_, Eval.zero ρ⟩
    change derivative name (.num ⟨m, k+1⟩) = _
    rw [derivative]
    rfl
  | decimal m e =>
    refine ⟨_, ?_, Eval.zero ρ⟩
    simp only [Term.json]
    rw [derivative]
    rfl
  | input s =>
    by_cases h : s = name
    · refine ⟨toJson (1 : Nat), ?_, ?_⟩
      change derivative name (.str s) = _
      rw [derivative]
      simp [h]
      simpa [Term.slope, basis, h] using Eval.one ρ
    · refine ⟨toJson (0 : Nat), ?_, ?_⟩
      change derivative name (.str s) = _
      rw [derivative]
      simp [h]
      simpa [Term.slope, basis, h] using Eval.zero ρ
  | add a b ia ib =>
    obtain ⟨da, ha, va⟩ := ia hs.1
    obtain ⟨db, hb, vb⟩ := ib hs.2
    refine ⟨_, ?_, va.bin_add vb⟩
    simp only [Term.json]
    rw [derivative] <;> first | decide | simp [ha, hb]
  | sub a b ia ib =>
    obtain ⟨da, ha, va⟩ := ia hs.1
    obtain ⟨db, hb, vb⟩ := ib hs.2
    refine ⟨_, ?_, va.bin_sub vb⟩
    simp only [Term.json]
    rw [derivative] <;> first | decide | simp [ha, hb]
  | mul a b ia ib =>
    obtain ⟨da, ha, va⟩ := ia hs.1
    obtain ⟨db, hb, vb⟩ := ib hs.2
    have pa : Eval ρ a.json (a.value ρ) := ⟨a, rfl, rfl⟩
    have pb : Eval ρ b.json (b.value ρ) := ⟨b, rfl, rfl⟩
    refine ⟨_, ?_, (va.bin_mul pb).bin_add (pa.bin_mul vb)⟩
    simp only [Term.json]
    rw [derivative] <;> first | decide | simp [ha, hb]
  | div a b ia ib =>
    obtain ⟨da, ha, va⟩ := ia hs.1
    obtain ⟨db, hb, vb⟩ := ib hs.2.1
    have pv : Eval ρ (a.div b).json (a.value ρ / b.value ρ) := ⟨a.div b, rfl, rfl⟩
    have pb : Eval ρ b.json (b.value ρ) := ⟨b, rfl, rfl⟩
    have h := (va.bin_sub (vb.bin_mul pv)).bin_div pb
    refine ⟨bin "/" (bin "-" da (bin "*" db (a.div b).json)) b.json, ?_, ?_⟩
    · simp only [Term.json]
      rw [derivative] <;> first | decide | simp [ha, hb]
    · convert h using 1
      dsimp [Term.slope]
      field_simp [hs.2.2]
  | neg a ih =>
    obtain ⟨da, ha, va⟩ := ih hs
    refine ⟨bin "*" da (toJson (-1 : Int)), ?_, ?_⟩
    · simp only [Term.json]
      rw [derivative]
      simp [ha]
    · simpa [Term.slope] using va.bin_mul (Eval.literal ρ (-1))
  | log a ih =>
    obtain ⟨da, ha, va⟩ := ih hs.1
    have pa : Eval ρ a.json (a.value ρ) := ⟨a, rfl, rfl⟩
    refine ⟨bin "*" da (bin "/" (toJson (1 : Nat)) a.json), ?_, ?_⟩
    · simp only [Term.json]
      rw [derivative]
      simp [ha]
    · simpa [Term.slope, mul_comm] using va.bin_mul ((Eval.one ρ).bin_div pa)
  | sin a ih =>
    obtain ⟨da, ha, va⟩ := ih hs
    have c : Eval ρ (Term.cos a).json (Complex.cos (a.value ρ)) := ⟨.cos a, rfl, rfl⟩
    refine ⟨bin "*" da (Term.cos a).json, ?_, ?_⟩
    · simp only [Term.json]
      rw [derivative]
      simp [ha]
    · simpa [Term.slope, mul_comm] using va.bin_mul c
  | cos a ih =>
    obtain ⟨da, ha, va⟩ := ih hs
    have s : Eval ρ (Term.sin a).json (Complex.sin (a.value ρ)) := ⟨.sin a, rfl, rfl⟩
    refine ⟨bin "*" da (neg (Term.sin a).json), ?_, ?_⟩
    · simp only [Term.json]
      rw [derivative]
      simp [ha]
    · simpa [Term.slope, mul_comm] using va.bin_mul s.negated
  | exp a ih =>
    obtain ⟨da, ha, va⟩ := ih hs
    have e : Eval ρ (Term.exp a).json (Complex.exp (a.value ρ)) := ⟨.exp a, rfl, rfl⟩
    refine ⟨bin "*" da (Term.exp a).json, ?_, ?_⟩
    · simp only [Term.json]
      rw [derivative]
      simp [ha]
    · simpa [Term.slope, mul_comm] using va.bin_mul e
  | pow a n d ih =>
    obtain ⟨da, ha, va⟩ := ih hs.1
    have hd : d ≠ 0 := hs.2.1
    by_cases hn : n = 0
    · refine ⟨toJson (0 : Nat), ?_, ?_⟩
      · simp only [Term.json]
        rw [derivative]
        simp [hd, hn, ha]
      · simpa [Term.slope, hn] using Eval.zero ρ
    by_cases hz : isNatLiteral da 0
    · refine ⟨toJson (0 : Nat), ?_, ?_⟩
      · simp only [Term.json]
        rw [derivative]
        simp [hd, hz, ha]
      · simpa [Term.slope, va.natLiteral hz] using Eval.zero ρ
    by_cases he : n = (d : Int)
    · refine ⟨da, ?_, ?_⟩
      · simp only [Term.json]
        rw [derivative]
        simp [hd, he, hz, ha]
      · have nonzero : (d : ℂ) ≠ 0 := by exact_mod_cast hd
        simpa [Term.slope, he, nonzero] using va
    have den : (d : ℂ) ≠ 0 := by exact_mod_cast hd
    have shifted : ((n - (d : Int) : Int) : ℂ) / d = (n : ℂ)/d - 1 := by
      push_cast
      field_simp
    have nd : Eval ρ (toJson d) (d : ℂ) := by simpa using (Eval.literal ρ (d : Int))
    have coeff := (Eval.literal ρ n).bin_div nd
    have power : Eval ρ (Term.pow a (n-d) d).json (a.value ρ ^ ((n : ℂ)/d - 1)) :=
      ⟨.pow a (n-d) d, rfl, by simp only [Term.value, shifted]⟩
    refine ⟨bin "*" da (bin "*" (bin "/" (toJson n) (toJson d)) (Term.pow a (n - d) d).json), ?_, ?_⟩
    · simp only [Term.json]
      rw [derivative]
      simp [ha, hd, hn, he, hz]
    · simpa only [Term.slope, mul_comm (a.slope ρ (basis name)), Term.json] using
        va.bin_mul (coeff.bin_mul power)

end GeneratorProof
