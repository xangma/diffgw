import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import ExpressionDerivative

/-! Semantics of the smooth arithmetic fragment of the waveform JSON exporter.
    Mathematical inputs and their velocities may be complex. A fixed power
    uses the principal complex power, which agrees with the real power at
    positive real bases. Singularities are excluded explicitly by SmoothAt. -/
namespace GeneratorProof
open Lean

inductive Term where
  | int (n : Int)
  | scientific (mantissa : Int) (fractionalDigitsMinusOne : Nat)
  | decimal (mantissa : Nat) (exponent : Int)
  | input (name : String)
  | add (a b : Term) | sub (a b : Term) | mul (a b : Term) | div (a b : Term)
  | neg (a : Term) | pow (a : Term) (n : Int) (d : Nat)
  | log (a : Term) | sin (a : Term) | cos (a : Term) | exp (a : Term)

def Term.json : Term → Json
  | .int n => toJson n
  | .scientific m k => .num ⟨m, k + 1⟩
  | .decimal m e => .arr #["decimal", toJson m, toJson e]
  | .input s => .str s
  | .add a b => .arr #["+", a.json, b.json]
  | .sub a b => .arr #["-", a.json, b.json]
  | .mul a b => .arr #["*", a.json, b.json]
  | .div a b => .arr #["/", a.json, b.json]
  | .neg a => .arr #["neg", a.json]
  | .pow a n d => .arr #["pow", a.json, toJson n, toJson d]
  | .log a => .arr #["log", a.json] | .sin a => .arr #["sin", a.json]
  | .cos a => .arr #["cos", a.json] | .exp a => .arr #["exp", a.json]

noncomputable def Term.value (ρ : String → ℂ) : Term → ℂ
  | .int n => n
  | .scientific m k => m / (10 : ℂ) ^ (k+1)
  | .decimal m e => m * (10 : ℂ) ^ e
  | .input s => ρ s
  | .add a b => a.value ρ + b.value ρ | .sub a b => a.value ρ - b.value ρ
  | .mul a b => a.value ρ * b.value ρ | .div a b => a.value ρ / b.value ρ
  | .neg a => -a.value ρ | .pow a n d => a.value ρ ^ ((n : ℂ) / d)
  | .log a => Complex.log (a.value ρ) | .sin a => Complex.sin (a.value ρ)
  | .cos a => Complex.cos (a.value ρ) | .exp a => Complex.exp (a.value ρ)

def Term.SmoothAt (ρ : String → ℂ) : Term → Prop
  | .int _ | .scientific _ _ | .decimal _ _ | .input _ => True
  | .add a b | .sub a b | .mul a b => a.SmoothAt ρ ∧ b.SmoothAt ρ
  | .div a b => a.SmoothAt ρ ∧ b.SmoothAt ρ ∧ b.value ρ ≠ 0
  | .neg a | .sin a | .cos a | .exp a => a.SmoothAt ρ
  | .log a => a.SmoothAt ρ ∧ a.value ρ ∈ Complex.slitPlane
  | .pow a n d => a.SmoothAt ρ ∧ d ≠ 0 ∧
      (a.value ρ ∈ Complex.slitPlane ∨ (d = 1 ∧ (0 ≤ n ∨ a.value ρ ≠ 0)))

noncomputable def Term.slope (ρ v : String → ℂ) : Term → ℂ
  | .int _ | .scientific _ _ | .decimal _ _ => 0
  | .input s => v s
  | .add a b => a.slope ρ v + b.slope ρ v | .sub a b => a.slope ρ v - b.slope ρ v
  | .mul a b => a.slope ρ v * b.value ρ + a.value ρ * b.slope ρ v
  | .div a b => (a.slope ρ v * b.value ρ - a.value ρ * b.slope ρ v) / b.value ρ ^ 2
  | .neg a => -a.slope ρ v
  | .pow a n d => ((n : ℂ) / d) * a.value ρ ^ ((n : ℂ) / d - 1) * a.slope ρ v
  | .log a => (a.value ρ)⁻¹ * a.slope ρ v
  | .sin a => Complex.cos (a.value ρ) * a.slope ρ v
  | .cos a => -Complex.sin (a.value ρ) * a.slope ρ v
  | .exp a => Complex.exp (a.value ρ) * a.slope ρ v

def basis (name s : String) : ℂ := if s = name then 1 else 0

/-- A generated JSON program denotes z when it encodes a term with that value. -/
def Eval (ρ : String → ℂ) (j : Json) (z : ℂ) : Prop :=
  ∃ t : Term, t.json = j ∧ t.value ρ = z

end GeneratorProof
