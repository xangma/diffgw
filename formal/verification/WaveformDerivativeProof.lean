import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import PhysicalTaylorAuthority
import ExpressionDerivative

/-! Real semantics of the actual TaylorF2 restricted-amplitude export.
    The paper amplitude is Arun et al., arXiv:0810.5336v1, Eqs. (6.13), (D1),
    restricted to the leading quadrupole. Mass and distance are in seconds.
    The kernel reduces the same packed JSON producer used by TaylorTestOracle.
    The decoder accepts only the arithmetic operations interpreted below. -/

namespace WaveformDerivativeProof
open Lean

/-- Real arithmetic appearing in the amplitude and its emitted derivative. -/
inductive Arithmetic where
  | integer (n : Int)
  | input (name : String)
  | add (a b : Arithmetic) | sub (a b : Arithmetic)
  | mul (a b : Arithmetic) | div (a b : Arithmetic)
  | neg (a : Arithmetic) | power (a : Arithmetic) (n : Int) (d : Nat)

namespace Arithmetic

def decode (j : Json) : Option Arithmetic := do
  match j with
  | .num ⟨n, 0⟩ => return .integer n
  | .str s => return .input s
  | .arr ⟨[.str "neg", a]⟩ => return .neg (← decode a)
  | .arr ⟨[.str "pow", a, .num ⟨n, 0⟩, .num ⟨.ofNat (d + 1), 0⟩]⟩ =>
    return .power (← decode a) n (d + 1)
  | .arr ⟨[.str op, a, b]⟩ =>
    let a ← decode a
    let b ← decode b
    match op with
    | "+" => return .add a b
    | "-" => return .sub a b
    | "*" => return .mul a b
    | "/" => return .div a b
    | _ => none
  | _ => none
termination_by sizeOf j
decreasing_by all_goals simp +arith

noncomputable def value (ρ : String → ℝ) : Arithmetic → ℝ
  | .integer n => n | .input s => ρ s
  | .add a b => a.value ρ + b.value ρ | .sub a b => a.value ρ - b.value ρ
  | .mul a b => a.value ρ * b.value ρ | .div a b => a.value ρ / b.value ρ
  | .neg a => -a.value ρ | .power a n d => a.value ρ ^ ((n : ℝ) / d)

/-- Sufficient smoothness hypotheses at the point of evaluation. -/
def SmoothAt (ρ : String → ℝ) : Arithmetic → Prop
  | .integer _ | .input _ => True
  | .neg a => a.SmoothAt ρ
  | .add a b | .sub a b | .mul a b => a.SmoothAt ρ ∧ b.SmoothAt ρ
  | .div a b => a.SmoothAt ρ ∧ b.SmoothAt ρ ∧ b.value ρ ≠ 0
  | .power a _ d => a.SmoothAt ρ ∧ 0 < a.value ρ ∧ 0 < d

noncomputable def slope (ρ seed : String → ℝ) : Arithmetic → ℝ
  | .integer _ => 0 | .input s => seed s
  | .add a b => a.slope ρ seed + b.slope ρ seed
  | .sub a b => a.slope ρ seed - b.slope ρ seed
  | .mul a b => a.slope ρ seed * b.value ρ + a.value ρ * b.slope ρ seed
  | .div a b => (a.slope ρ seed * b.value ρ - a.value ρ * b.slope ρ seed) / b.value ρ ^ 2
  | .neg a => -a.slope ρ seed
  | .power a n d => a.slope ρ seed * ((n : ℝ) / d) * a.value ρ ^ ((n : ℝ) / d - 1)

/-- Structural differentiation is sound along any differentiable input curve. -/
theorem hasDerivAt_value (a : Arithmetic) {ρ : ℝ → String → ℝ} {seed : String → ℝ} {x : ℝ}
    (inputs : ∀ s, HasDerivAt (fun u => ρ u s) (seed s) x) (h : a.SmoothAt (ρ x)) :
    HasDerivAt (fun u => a.value (ρ u)) (a.slope (ρ x) seed) x := by
  induction a with
  | integer n => exact hasDerivAt_const x (n : ℝ)
  | input s => exact inputs s
  | add _ _ ha hb => exact (ha h.1).add (hb h.2)
  | sub _ _ ha hb => exact (ha h.1).sub (hb h.2)
  | mul _ _ ha hb => exact (ha h.1).mul (hb h.2)
  | div _ _ ha hb => exact (ha h.1).div (hb h.2.1) h.2.2
  | neg _ ha => exact (ha h).neg
  | power _ _ _ ha => exact (ha h.1).rpow_const (Or.inl h.2.1.ne')

end Arithmetic

/-- The published amplitude and both fields of its TF2G entry are decoded
    independently. A missing row, unsupported node or malformed pair fails. -/
def publishedTree := Arithmetic.decode TaylorCarrierAuthority.amplitude.json
def packedTree : Option (Arithmetic × Arithmetic) := do
  let e ← (TaylorCarrierAuthority.expressions.getObjVal? "amplitude").toOption
  let .arr ⟨[p, d]⟩ ← (ExpressionDerivative.packed e).toOption | none
  return (← Arithmetic.decode p, ← Arithmetic.decode d)

def published := publishedTree.get (by cbv)
def packed := packedTree.get (by cbv)

theorem packed_primal : packed.1 = published := by cbv

private noncomputable def fixed (η M D : ℝ) : String → ℝ
  | "eta" => η | "mass" => M | "distance" => D | "pi" => Real.pi | "d:f" => 1 | _ => 0

/-- Unit tangent in frequency. All other directional seeds are zero. -/
noncomputable def inputs (η M D f : ℝ) (s : String) : ℝ :=
  if s = "f" then f else fixed η M D s

private def frequencySeed (s : String) : ℝ := if s = "f" then 1 else 0

noncomputable def amplitude (η M D f : ℝ) := published.value (inputs η M D f)
noncomputable def exportedFrequencyTangent (η M D f : ℝ) := packed.2.value (inputs η M D f)

/-- Independent paper normalization checks the serialized value, including
    its frequency-independent factors, as well as its power of frequency. -/
theorem amplitude_eq_arun (η M D f : ℝ) :
    amplitude η M D f = (5*η/24) ^ (1/2 : ℝ) * Real.pi ^ (-2/3 : ℝ) *
      M ^ (5/6 : ℝ) * f ^ (-7/6 : ℝ) / D := by
  unfold amplitude
  conv in published => cbv
  norm_num [Arithmetic.value, inputs, fixed]

private theorem slope_at (η M D f : ℝ) (hf : 0 < f) (hD : 0 < D) :
    published.slope (inputs η M D f) frequencySeed = -7 * amplitude η M D f / (6*f) := by
  rw [amplitude_eq_arun]
  conv in published => cbv
  simp [Arithmetic.slope, Arithmetic.value, inputs, fixed, frequencySeed]
  rw [Real.rpow_sub_one hf.ne']
  field_simp

private theorem tangent_at (η M D f : ℝ) (hf : 0 < f) :
    exportedFrequencyTangent η M D f = -7 * amplitude η M D f / (6*f) := by
  unfold exportedFrequencyTangent
  rw [amplitude_eq_arun]
  conv in packed.2 => cbv
  simp [Arithmetic.value, inputs, fixed]
  rw [show (-13 : ℝ)/6 = -7/6 - 1 by norm_num, Real.rpow_sub_one hf.ne']
  ring

/-- At every positive frequency with fixed positive symmetric mass ratio,
    total mass and luminosity distance, the exported frequency tangent is the
    derivative of the published restricted amplitude and equals −7 A/(6 f). -/
theorem taylorAmplitude_frequency (η M D f : ℝ)
    (hη : 0 < η) (hM : 0 < M) (hD : 0 < D) (hf : 0 < f) :
    HasDerivAt (amplitude η M D) (exportedFrequencyTangent η M D f) f ∧
      exportedFrequencyTangent η M D f = -7 * amplitude η M D f / (6*f) := by
  refine ⟨?_, tangent_at η M D f hf⟩
  rw [tangent_at η M D f hf, ← slope_at η M D f hf hD]
  apply published.hasDerivAt_value (seed := frequencySeed)
  · intro s
    by_cases h : s = "f"
    · subst s
      simp only [inputs, frequencySeed]
      exact hasDerivAt_id' f
    · simpa [inputs, frequencySeed, h] using hasDerivAt_const f (fixed η M D s)
  · conv in published => cbv
    simp [Arithmetic.SmoothAt, Arithmetic.value, inputs, fixed, hη, hM, hD.ne', hf, Real.pi_pos]


/-- The real interpretation agrees with the standalone typed carrier for any
    analytic operations whose π and rational powers have their real meanings. -/
theorem amplitude_eq_typed (a : PhysicalTaylorAuthority.Analytic ℝ)
    (hπ : a.π = Real.pi) (hp : ∀ (x : ℝ) (n : Int) (d : Nat), a.pow x n d = x ^ ((n : ℝ) / d))
    (η M D f : ℝ) :
    amplitude η M D f =
      PhysicalTaylorAuthority.value a (inputs η M D f) TaylorCarrierAuthority.amplitude := by
  rw [amplitude_eq_arun]
  change _ = a.pow (5*η/24) 1 2 * a.pow a.π (-2) 3 * a.pow M 5 6 * a.pow f (-7) 6 / D
  simp [hp, hπ]

/-- The exported tangent differentiates the typed physical amplitude itself. -/
theorem typedAmplitude_frequency (a : PhysicalTaylorAuthority.Analytic ℝ)
    (hπ : a.π = Real.pi) (hp : ∀ (x : ℝ) (n : Int) (d : Nat), a.pow x n d = x ^ ((n : ℝ) / d))
    (η M D f : ℝ) (hη : 0 < η) (hM : 0 < M) (hD : 0 < D) (hf : 0 < f) :
    HasDerivAt (fun u => PhysicalTaylorAuthority.value a (inputs η M D u) TaylorCarrierAuthority.amplitude)
      (exportedFrequencyTangent η M D f) f := by
  simpa only [← amplitude_eq_typed a hπ hp] using (taylorAmplitude_frequency η M D f hη hM hD hf).1

end WaveformDerivativeProof
