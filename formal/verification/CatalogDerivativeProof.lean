import WaveformAuthority
import DirectionalProof

/-! Check the live scalar derivative request lists. A parser constructs a
candidate syntax tree only. The kernel must establish an exact round trip
for every requested expression before the calculus lemmas can be applied. -/
namespace CatalogDerivativeProof
open Lean (Json)
open GeneratorProof WaveformAuthority
noncomputable section

private def decode : Nat → Json → Option Term
  | 0, _ => none
  | n+1, j =>
    let read := decode n
    match j with
    | .str s => some (.input s)
    | .num ⟨m,0⟩ => some (.int m)
    | .num ⟨m,k+1⟩ => some (.scientific m k)
    | .arr ⟨[.str "+",a,b]⟩ => do return .add (← read a) (← read b)
    | .arr ⟨[.str "-",a,b]⟩ => do return .sub (← read a) (← read b)
    | .arr ⟨[.str "*",a,b]⟩ => do return .mul (← read a) (← read b)
    | .arr ⟨[.str "/",a,b]⟩ => do return .div (← read a) (← read b)
    | .arr ⟨[.str "neg",a]⟩ => do return .neg (← read a)
    | .arr ⟨[.str "log",a]⟩ => do return .log (← read a)
    | .arr ⟨[.str "exp",a]⟩ => do return .exp (← read a)
    | .arr ⟨[.str "cos",a]⟩ => do return .cos (← read a)
    | .arr ⟨[.str "sin",a]⟩ => do return .sin (← read a)
    | .arr ⟨[.str "pow",a,.num ⟨m,0⟩,.num ⟨.ofNat d,0⟩]⟩ => do return .pow (← read a) m d
    | _ => none

def tree (table : Json) (key : String) : Term :=
  ((table.getObjVal? key).toOption.bind (decode 128)).getD (.int 0)

def Covered (table : Json) (keys : List String) : Prop :=
  keys.map table.getObjVal? = keys.map (fun k => .ok (tree table k).json)

theorem Covered.row {table : Json} {keys : List String} (h : Covered table keys)
    {k : String} (hk : k ∈ keys) : table.getObjVal? k = .ok (tree table k).json :=
  List.map_eq_map_iff.mp h k hk

set_option maxHeartbeats 4000000
set_option maxRecDepth 4000

theorem source : Covered SourceCompositions.expressions (sourcePartials.map Prod.fst) := by rfl
theorem radiation : Covered RadiationKernels.expressions (radiationPartials.map Prod.fst) := by rfl
theorem kerr : Covered KerrDerivatives.expressions (KerrDerivatives.requests.map Prod.fst) := by rfl
theorem angles : Covered DetectorAuthority.expressions (KerrDerivatives.detectorRequests.map Prod.fst) := by rfl
theorem spin : Covered KerrDerivatives.expressions spinDirections := by rfl
theorem radial : Covered DetectorAuthority.expressions KerrDerivatives.radialDirections := by rfl
theorem moments : Covered SourceCompositions.expressions momentDirections := by rfl
theorem kernels : Covered RadiationKernels.expressions kernelDirections := by rfl

variable {table : Json} {keys : List String} {k : String} {x : ℝ}
  {ρ : ℝ → String → ℂ} {v : String → ℂ}

/-- Any requested coordinate, with other inputs held fixed to first order. -/
theorem Covered.coordinate (h : Covered table keys) (hk : k ∈ keys) (param : String)
    (inputs : ∀ s, HasDerivAt (fun t => ρ t s) (basis param s) x)
    (smooth : (tree table k).SmoothAt (ρ x)) :
    ∃ j d, table.getObjVal? k = .ok j ∧
      ExpressionDerivative.derivative param j = .ok d ∧
      ∀ z, Eval (ρ x) d z ↔ HasDerivAt (fun t => (tree table k).value (ρ t)) z x := by
  obtain ⟨d,hd,he⟩ := derivative_sound _ param _ smooth
  have deriv := DirectionalProof.hasDerivAt_value _ inputs smooth
  refine ⟨_, d, h.row hk, hd, fun z => ⟨fun hz => ?_, fun hz => ?_⟩⟩
  · rw [DirectionalProof.eval_unique hz he]
    exact deriv
  · rw [hz.unique deriv]
    exact he

/-- The same statement with simultaneous input velocities. The seed keys
are exactly the d: slots read by the exported directional program. -/
theorem Covered.direction (h : Covered table keys) (hk : k ∈ keys)
    (inputs : ∀ s, HasDerivAt (fun t => ρ t s) (v s) x)
    (smooth : (tree table k).SmoothAt (ρ x))
    (constants : ∀ s ∈ ["pi","gamma","i"], v s = 0)
    (seeds : ∀ s ∈ ExpressionDerivative.variables (tree table k).json, ρ x ("d:" ++ s) = v s) :
    ∃ j d, table.getObjVal? k = .ok j ∧
      ExpressionDerivative.directional j = .ok d ∧
      ∀ z, Eval (ρ x) d z ↔ HasDerivAt (fun t => (tree table k).value (ρ t)) z x := by
  obtain ⟨d, hd, he⟩ := DirectionalProof.packed_sound _ inputs smooth constants seeds
  refine ⟨_, d, h.row hk, ?_, he⟩
  unfold ExpressionDerivative.packed at hd
  cases e : ExpressionDerivative.directional (tree table k).json <;> rw [e] at hd
  · contradiction
  · cases hd
    rfl

end
end CatalogDerivativeProof
