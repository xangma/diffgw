import GeneratorSemantics
import WaveformExpression

namespace GeneratorProof
open WaveformExpression

/-- Interpret an authored scalar as a term of the smooth generator language.
    A floor needs a separate, explicit smooth-interval proof. -/
def readScalar : Scalar → Option Term
  | .input s => some (.input s)
  | .integer n => some (.int n)
  | .add a b => do return .add (← readScalar a) (← readScalar b)
  | .sub a b => do return .sub (← readScalar a) (← readScalar b)
  | .mul a b => do return .mul (← readScalar a) (← readScalar b)
  | .div a b => do return .div (← readScalar a) (← readScalar b)
  | .neg a => do return .neg (← readScalar a)
  | .power a n d => do return .pow (← readScalar a) n d
  | .log a => do return .log (← readScalar a)
  | .sin a => do return .sin (← readScalar a)
  | .cos a => do return .cos (← readScalar a)
  | .exp a => do return .exp (← readScalar a)
  | .floor _ => none

/-- The successful reader preserves the exact tree consumed by the exporter. -/
theorem readScalar_json (s : Scalar) {t : Term} (h : readScalar s = some t) : t.json = s.json := by
  induction s generalizing t with
  | input | integer => cases h; rfl
  | floor => cases h
  | add a b ha hb | sub a b ha hb | mul a b ha hb | div a b ha hb =>
    cases ea : readScalar a <;> cases eb : readScalar b <;> simp [readScalar, ea, eb] at h
    subst t
    simp [Term.json, Scalar.json, ha ea, hb eb]
  | neg a ha | power a _ _ ha | log a ha | sin a ha | cos a ha | exp a ha =>
    cases ea : readScalar a <;> simp [readScalar, ea] at h
    subst t
    simp [Term.json, Scalar.json, ha ea]

end GeneratorProof
