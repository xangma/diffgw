import Lean

namespace WaveformExpression

inductive Scalar where
  | input (name : String)
  | integer (value : Nat)
  | add (a b : Scalar) | sub (a b : Scalar) | mul (a b : Scalar) | div (a b : Scalar)
  | neg (a : Scalar) | power (a : Scalar) (numerator : Int) (denominator : Nat)
  | sin (a : Scalar) | floor (a : Scalar) | cos (a : Scalar) | exp (a : Scalar) | log (a : Scalar)
  deriving Inhabited

instance (n : Nat) : OfNat Scalar n := ⟨.integer n⟩
instance : Add Scalar := ⟨.add⟩
instance : Sub Scalar := ⟨.sub⟩
instance : Mul Scalar := ⟨.mul⟩
instance : Div Scalar := ⟨.div⟩
instance : Neg Scalar := ⟨.neg⟩
instance : HPow Scalar Nat Scalar := ⟨fun a n => .power a n 1⟩

/-- Substitute formal scalar inputs when composing equations in Lean. -/
def Scalar.bind (s : Scalar) (f : String → Scalar) : Scalar := match s with
  | .input n => f n
  | .integer n => .integer n
  | .add a b => .add (a.bind f) (b.bind f) | .sub a b => .sub (a.bind f) (b.bind f)
  | .mul a b => .mul (a.bind f) (b.bind f) | .div a b => .div (a.bind f) (b.bind f)
  | .neg a => .neg (a.bind f) | .power a n d => .power (a.bind f) n d
  | .sin a => .sin (a.bind f) | .cos a => .cos (a.bind f) | .floor a => .floor (a.bind f)
  | .exp a => .exp (a.bind f) | .log a => .log (a.bind f)

/-- Rational syntax exported by Lean and interpreted by the optional scalar reference. -/
def Scalar.json : Scalar → Lean.Json
  | .input s => Lean.toJson s
  | .integer n => Lean.toJson n
  | .add a b => .arr #["+", a.json, b.json]
  | .sub a b => .arr #["-", a.json, b.json]
  | .mul a b => .arr #["*", a.json, b.json]
  | .div a b => .arr #["/", a.json, b.json]
  | .neg a => .arr #["neg", a.json]
  | .power a n d => .arr #["pow", a.json, Lean.toJson n, Lean.toJson d]
  | .sin a => .arr #["sin", a.json]
  | .floor a => .arr #["floor", a.json]
  | .cos a => .arr #["cos", a.json]
  | .exp a => .arr #["exp", a.json]
  | .log a => .arr #["log", a.json]

end WaveformExpression
