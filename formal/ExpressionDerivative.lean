import Lean

namespace ExpressionDerivative
open Lean

/-- Test an exact JSON natural without the opaque general-purpose JSON equality. -/
def isNatLiteral (v : Json) (n : Nat) : Bool :=
  match v with
  | .num q => q == JsonNumber.fromNat n
  | _ => false

/-- Eliminate inactive terms before evaluation. In particular, multiplying
    by a zero tangent must not introduce a logarithm or division at zero. -/
def bin (op : String) (a b : Json) : Json :=
  if op == "+" && isNatLiteral a 0 then b
  else if (op == "+" || op == "-") && isNatLiteral b 0 then a
  else if (op == "*" || op == "/") && isNatLiteral a 0 then toJson 0
  else if op == "*" && isNatLiteral b 0 then toJson 0
  else if op == "*" && isNatLiteral a 1 then b
  else if (op == "*" || op == "/" || op == "pow") && isNatLiteral b 1 then a
  else if op == "pow" && isNatLiteral b 0 then toJson 1
  else .arr #[toJson op, a, b]

def neg (a : Json) := if isNatLiteral a 0 then a else Json.arr #["neg", a]

/-- Differentiate an exported scalar on its smooth branch. Fixed rational powers
    retain their exact numerator and denominator. Variable exponents use the
    real logarithm on a positive base; complex exponentials use the chain rule. -/
def derivative (var : String) (v : Json) : Except String Json := do
  match v with
  | .num _ => return toJson 0
  | .str s => return toJson (if s == var then 1 else 0)
  | .arr ⟨[.str "decimal", _, _]⟩ => return toJson 0
  | .arr ⟨[.str "pow", x, numerator, denominator]⟩ =>
    let n ← numerator.getInt?
    let d ← denominator.getNat?
    if d == 0 then throw "zero denominator in a rational power"
    let dx ← derivative var x
    if n == 0 || isNatLiteral dx 0 then return toJson 0
    if n == (d : Int) then return dx
    let coefficient := bin "/" (toJson n) (toJson d)
    let power := Json.arr #["pow", x, toJson (n - d), toJson d]
    return bin "*" dx (bin "*" coefficient power)
  | .arr ⟨[.str op, x, y]⟩ =>
    let dx ← derivative var x
    let dy ← derivative var y
    match op with
    | "+" | "-" => return bin op dx dy
    | "*" => return bin "+" (bin "*" dx y) (bin "*" x dy)
    | "/" => return bin "/" (bin "-" dx (bin "*" dy v)) y
    | "pow" =>
      let base := bin "*" dx (bin "*" y (bin "pow" x (bin "-" y (toJson 1))))
      return bin "+" base (bin "*" dy (bin "*" v (.arr #["log", x])))
    | _ => throw ("unknown binary operation " ++ op)
  | .arr ⟨[.str op, x]⟩ =>
    let dx ← derivative var x
    let slope ← match op with
      | "neg" => pure (toJson (-1 : Int))
      | "exp" => pure v
      | "log" => pure (bin "/" (toJson 1) x)
      | "sqrt" => pure (bin "/" (toJson 1) (bin "*" (toJson 2) v))
      | "atan" => pure (bin "/" (toJson 1) (bin "+" (toJson 1) (bin "*" x x)))
      | "cos" => pure (neg (.arr #["sin", x]))
      | "sin" => pure (Json.arr #["cos", x])
      | "abs" => pure (bin "/" x v)
      | "floor" =>
        if isNatLiteral dx 0 then pure (toJson 0) else throw "floor requires an explicit smooth interval"
      | _ => throw ("unknown unary operation " ++ op)
    return bin "*" dx slope
  | _ => throw ("invalid expression node: " ++ v.compress)

termination_by sizeOf v
decreasing_by all_goals simp +arith <;> omega

/-- Each local differential is an executable Lean expression, including the
    chain rule through its upstream arguments. The consumer supplies numerical
    values and tangent seeds and evaluates the emitted arithmetic verbatim. -/
def variables (j : Json) : List String := match j with
  | .str s => if ["pi", "gamma", "i"].contains s then [] else [s]
  | .arr ⟨_ :: xs⟩ => xs.attach.flatMap fun x => variables x.val
  | _ => []
termination_by sizeOf j
decreasing_by
  have h := List.sizeOf_lt_of_mem x.property
  simp +arith
  omega

/-- Accumulate partial derivatives in the order of first occurrence. Using
    the same simplifier as `derivative` keeps the zero and unit rules shared. -/
def accumulate (e total : Json) : List String → Except String Json
  | [] => .ok total
  | name :: names => do
    let d ← derivative name e
    let term := bin "*" d (.str ("d:" ++ name))
    accumulate e (bin "+" total term) names

def directional (e : Json) : Except String Json :=
  accumulate e (toJson 0) (variables e).eraseDups

/-- Pack the primal and the seeded tangent in the order consumed by TF2G. -/
def packed (e : Json) : Except String Json := do
  return .arr #[e, ← directional e]

end ExpressionDerivative
