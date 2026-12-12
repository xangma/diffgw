import GeneratorProof
import TaylorCarrierAuthority
import Mathlib.Analysis.SpecialFunctions.Complex.LogDeriv
import Mathlib.Analysis.Calculus.Deriv.ZPow

/-! Soundness of the directional derivative exported by the waveform library.
The independent variable is real. Intermediate values, inputs and tangent
seeds may be complex, as in the Fourier carrier and its polarizations. -/
namespace DirectionalProof
open Lean (Json toJson)
open GeneratorProof ExpressionDerivative

private theorem fixedPower {f : ℝ → ℂ} {x : ℝ} {v : ℂ} (n : ℤ) (d : ℕ)
    (hf : HasDerivAt f v x)
    (h : f x ∈ Complex.slitPlane ∨ (d = 1 ∧ (0 ≤ n ∨ f x ≠ 0))) :
    HasDerivAt (fun t => f t ^ ((n : ℂ) / d))
      (((n : ℂ) / d) * f x ^ ((n : ℂ) / d - 1) * v) x := by
  rcases h with h | ⟨rfl, hn⟩
  · exact (Complex.hasStrictDerivAt_cpow_const h).hasDerivAt.comp x hf
  · have hp := (hasDerivAt_zpow n (f x) hn.symm).comp x hf
    have hn1 : (n : ℂ) - 1 = ((n - 1 : ℤ) : ℂ) := by simp
    simp only [Nat.cast_one, div_one, hn1, Complex.cpow_intCast]
    exact hp

/-- Differentiate the interpretation along a curve of input values. -/
theorem hasDerivAt_value (a : Term) {ρ : ℝ → String → ℂ} {seed : String → ℂ} {x : ℝ}
    (inputs : ∀ s, HasDerivAt (fun t => ρ t s) (seed s) x)
    (smooth : a.SmoothAt (ρ x)) :
    HasDerivAt (fun t => a.value (ρ t)) (a.slope (ρ x) seed) x := by
  induction a with
  | int n => exact hasDerivAt_const x (n : ℂ)
  | scientific m k => exact hasDerivAt_const x ((m : ℂ) / 10 ^ (k+1))
  | decimal m e => exact hasDerivAt_const x ((m : ℂ) * 10 ^ e)
  | input s => exact inputs s
  | add _ _ ha hb => exact (ha smooth.1).add (hb smooth.2)
  | sub _ _ ha hb => exact (ha smooth.1).sub (hb smooth.2)
  | mul _ _ ha hb => exact (ha smooth.1).mul (hb smooth.2)
  | div _ _ ha hb => exact (ha smooth.1).div (hb smooth.2.1) smooth.2.2
  | neg _ ha => exact (ha smooth).neg
  | pow _ n d ha => exact fixedPower n d (ha smooth.1) smooth.2.2
  | log _ ha =>
    simpa only [Term.slope, Term.value, div_eq_inv_mul] using
      (ha smooth.1).clog_real smooth.2
  | exp _ ha => exact (ha smooth).cexp
  | cos a ha => exact (Complex.hasDerivAt_cos (a.value (ρ x))).comp x (ha smooth)
  | sin a ha => exact (Complex.hasDerivAt_sin (a.value (ρ x))).comp x (ha smooth)

private theorem varsUnary (op : String) (a : Json) :
    ExpressionDerivative.variables (.arr #[.str op, a]) = ExpressionDerivative.variables a := by
  rw [ExpressionDerivative.variables]
  simp [List.attach_cons]

private theorem varsBinary (op : String) (a b : Json) :
    ExpressionDerivative.variables (.arr #[.str op, a, b]) = ExpressionDerivative.variables a ++ ExpressionDerivative.variables b := by
  rw [ExpressionDerivative.variables]
  simp [List.attach_cons]

private theorem varsPower (a : Json) (n : Int) (d : Nat) :
    ExpressionDerivative.variables (.arr #["pow", a, toJson n, toJson d]) = ExpressionDerivative.variables a := by
  rw [ExpressionDerivative.variables]
  have num (q : Lean.JsonNumber) : ExpressionDerivative.variables (.num q) = [] := by
    rw [ExpressionDerivative.variables] <;> simp
  simp [List.attach_cons, num]

/-- Repeated variables contribute a single partial, even when their values
    change at multiple places in the expression tree. -/
private theorem eraseDups_nodup (names : List String) : names.eraseDups.Nodup := by
  suffices ∀ seen : List String, seen.Nodup →
      (List.eraseDupsBy.loop (· == ·) names seen).Nodup from this [] (by simp)
  induction names with
  | nil => simp [List.eraseDupsBy.loop]
  | cons n ns ih =>
    intro seen hs
    rw [List.eraseDupsBy.loop]
    split
    · exact ih seen hs
    · next hn =>
      apply ih
      simp only [List.nodup_cons, hs, and_true]
      simp at hn
      exact fun h => hn n h rfl

private theorem slope_congr (a : Term) (ρ v w : String → ℂ)
    (fixed : ∀ s ∈ ["pi","gamma","i"], v s = w s)
    (inputs : ∀ s ∈ ExpressionDerivative.variables a.json, v s = w s) :
    a.slope ρ v = a.slope ρ w := by
  induction a with
  | int | decimal | scientific => rfl
  | input s =>
    by_cases h : s ∈ ["pi","gamma","i"]
    · exact fixed s h
    · apply inputs
      simp [Term.json, ExpressionDerivative.variables, h]
  | add _ _ ha hb | sub _ _ ha hb | mul _ _ ha hb | div _ _ ha hb =>
    simp only [Term.json, varsBinary, List.mem_append] at inputs
    simp only [Term.slope, ha (fun s hs => inputs s (.inl hs)), hb (fun s hs => inputs s (.inr hs))]
  | neg _ ha | log _ ha | sin _ ha | cos _ ha | exp _ ha =>
    simp only [Term.json, varsUnary] at inputs
    simp only [Term.slope, ha inputs]
  | pow _ _ _ ha =>
    simp only [Term.json, varsPower] at inputs
    simp only [Term.slope, ha inputs]

private theorem slope_add_scaled (a : Term) (ρ v w : String → ℂ) (c : ℂ) :
    a.slope ρ (fun s => v s * c + w s) = a.slope ρ v * c + a.slope ρ w := by
  induction a <;> simp only [Term.slope, *] <;> ring

private theorem slope_expand (a : Term) (ρ seed : String → ℂ) (names : Finset String) :
    a.slope ρ (fun s => ∑ n ∈ names, basis n s * seed n) =
      ∑ n ∈ names, a.slope ρ (basis n) * seed n := by
  induction names using Finset.induction_on with
  | empty =>
    induction a <;> simp_all [Term.slope]
  | @insert n ns hn ih =>
    simp only [Finset.sum_insert hn]
    rw [slope_add_scaled, ih]

private theorem sum_partials (a : Term) (ρ seed : String → ℂ)
    (constants : ∀ s ∈ ["pi","gamma","i"], seed s = 0) :
    (∑ n ∈ (ExpressionDerivative.variables a.json).toFinset, a.slope ρ (basis n) * seed n) =
      a.slope ρ seed := by
  rw [← slope_expand]
  apply slope_congr
  · intro s hs
    simp [basis, ite_mul, Finset.sum_ite_eq, constants s hs]
  · intro s hs
    simp [basis, ite_mul, Finset.sum_ite_eq, hs]

/-- Interpret the accumulator inside the actual exporter. Its input list is
    the finite support of the expression after removing duplicate names. -/
private theorem accumulate_sound (a : Term) (ρ seed : String → ℂ)
    (smooth : a.SmoothAt ρ)
    (names : List String) (distinct : names.Nodup)
    (seeds : ∀ s ∈ names, ρ ("d:" ++ s) = seed s)
    {total : Json} {z : ℂ} (init : Eval ρ total z) :
    ∃ out, accumulate a.json total names = .ok out ∧
      Eval ρ out (z + ∑ n ∈ names.toFinset, a.slope ρ (basis n) * seed n) := by
  induction names generalizing total z with
  | nil => exact ⟨total, rfl, by simpa using init⟩
  | cons name names ih =>
    obtain ⟨d, hd, hvalue⟩ := derivative_sound a name ρ smooth
    have hseed := Eval.input ρ ("d:" ++ name)
    rw [seeds name (by simp)] at hseed
    have hn := List.nodup_cons.mp distinct
    obtain ⟨out, ho, he⟩ := ih hn.2 (fun s hs => seeds s (by simp [hs]))
      (init.bin_add (hvalue.bin_mul hseed))
    refine ⟨out, ?_, ?_⟩
    · rw [accumulate, hd]
      exact ho
    · rw [List.toFinset_cons, Finset.sum_insert (by simpa using hn.1), ← add_assoc]
      exact he

private theorem directional_sound (a : Term) (ρ seed : String → ℂ)
    (smooth : a.SmoothAt ρ)
    (constants : ∀ s ∈ ["pi","gamma","i"], seed s = 0)
    (seeds : ∀ s ∈ ExpressionDerivative.variables a.json, ρ ("d:" ++ s) = seed s) :
    ∃ d, directional a.json = .ok d ∧ Eval ρ d (a.slope ρ seed) := by
  obtain ⟨d, h, hd⟩ := accumulate_sound a ρ seed smooth _ (eraseDups_nodup _)
    (fun s hs => seeds s (List.mem_eraseDups.mp hs)) (Eval.zero ρ)
  refine ⟨d, h, ?_⟩
  have hnames : (ExpressionDerivative.variables a.json).eraseDups.toFinset =
      (ExpressionDerivative.variables a.json).toFinset := by ext; simp
  rwa [zero_add, hnames, sum_partials a ρ seed constants] at hd

/-- The semantics of a serialized expression is unambiguous. -/
theorem json_injective : Function.Injective Term.json := by
  intro a b h
  induction a generalizing b <;> cases b <;> simp [Term.json] at h
  all_goals first | subst_vars; rfl | congr 1 <;> solve_by_elim [And.left, And.right]

/-- Every evaluation of the generated tree gives the same value. -/
theorem eval_unique {ρ : String → ℂ} {j : Json} {u v : ℂ}
    (hu : Eval ρ j u) (hv : Eval ρ j v) : u = v := by
  obtain ⟨a, ha, rfl⟩ := hu
  obtain ⟨b, hb, rfl⟩ := hv
  rw [json_injective (ha.trans hb.symm)]

/-- The exporter returns the original expression and a tangent whose unique
    value is the derivative along the supplied input curve. The literal
    constants have zero velocity. The slots named d:s hold the velocity of
    s at x, exactly as in the numerical evaluator. -/
theorem packed_sound (a : Term) {ρ : ℝ → String → ℂ} {seed : String → ℂ} {x : ℝ}
    (inputs : ∀ s, HasDerivAt (fun t => ρ t s) (seed s) x)
    (smooth : a.SmoothAt (ρ x))
    (constants : ∀ s ∈ ["pi","gamma","i"], seed s = 0)
    (seeds : ∀ s ∈ ExpressionDerivative.variables a.json, ρ x ("d:" ++ s) = seed s) :
    ∃ d, packed a.json = .ok (.arr #[a.json, d]) ∧
      ∀ z, Eval (ρ x) d z ↔ HasDerivAt (fun t => a.value (ρ t)) z x := by
  obtain ⟨d, hd, he⟩ := directional_sound a (ρ x) seed smooth constants seeds
  have h := hasDerivAt_value a inputs smooth
  refine ⟨d, ?_, fun z => ⟨fun hz => ?_, fun hz => ?_⟩⟩
  · rw [packed, hd]
    rfl
  · rw [eval_unique hz he]
    exact h
  · rw [hz.unique h]
    exact he

/-- The TaylorF2 Fourier-minus carrier from the checked export table, with
    independent incoming amplitude and phase derivatives. -/
theorem taylorCarrier_sound (ρ : String → ℂ) (hi : ρ "i" = Complex.I) :
    ∃ d, TaylorCarrierAuthority.expressions.getObjVal? "carrier" =
        .ok TaylorCarrierAuthority.carrier.json ∧
      packed TaylorCarrierAuthority.carrier.json =
        .ok (.arr #[TaylorCarrierAuthority.carrier.json, d]) ∧
      Eval ρ d ((ρ "d:amplitude" - Complex.I * ρ "amplitude" * ρ "d:phase") *
        Complex.exp (-Complex.I * ρ "phase")) := by
  let a := Term.mul (.input "amplitude") (.exp (.mul (.neg (.input "i")) (.input "phase")))
  let seed := fun s : String => if s ∈ ["pi","gamma","i"] then (0 : ℂ) else ρ ("d:" ++ s)
  have smooth : a.SmoothAt ρ := by simp [a, Term.SmoothAt]
  have constants : ∀ s ∈ ["pi","gamma","i"], seed s = 0 := by
    intro s hs
    exact ite_eq_left hs
  have seeds : ∀ s ∈ ExpressionDerivative.variables a.json, ρ ("d:" ++ s) = seed s := by
    have names : ExpressionDerivative.variables a.json = ["amplitude", "phase"] := by cbv
    rw [names]
    simp [seed]
  obtain ⟨d, hd, he⟩ := directional_sound a ρ seed smooth constants seeds
  refine ⟨d, by cbv, ?_, ?_⟩
  · change packed a.json = .ok (.arr #[a.json, d])
    rw [packed, hd]
    rfl
  · convert he using 1
    simp [a, Term.slope, Term.value, seed, hi]
    ring

end DirectionalProof
