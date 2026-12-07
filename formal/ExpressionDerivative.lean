import Lean

namespace ExpressionDerivative
open Lean

/-- Eliminate inactive terms before evaluation. In particular, multiplying
    by a zero tangent must not introduce a logarithm or division at zero. -/
private def bin (op : String) (a b : Json) : Json :=
  if op == "+" && a == toJson 0 then b
  else if (op == "+" || op == "-") && b == toJson 0 then a
  else if (op == "*" || op == "/") && a == toJson 0 then toJson 0
  else if op == "*" && b == toJson 0 then toJson 0
  else if op == "*" && a == toJson 1 then b
  else if (op == "*" || op == "/" || op == "pow") && b == toJson 1 then a
  else if op == "pow" && b == toJson 0 then toJson 1
  else .arr #[toJson op, a, b]

private def neg (a : Json) := if a == toJson 0 then a else Json.arr #["neg", a]

/-- Differentiate an exported scalar on its smooth branch. Fixed rational powers
    retain their exact numerator and denominator. Variable exponents use the
    real logarithm on a positive base; complex exponentials use the chain rule. -/
partial def derivative (var : String) (v : Json) : Except String Json := do
  match v with
  | .num _ => return toJson 0
  | .str s => return toJson (if s == var then 1 else 0)
  | .arr #[.str "decimal", _, _] => return toJson 0
  | .arr #[.str "pow", x, numerator, denominator] =>
    let n ← numerator.getInt?
    let d ← denominator.getNat?
    if d == 0 then throw "zero denominator in a rational power"
    let dx ← derivative var x
    if n == 0 || dx == toJson 0 then return toJson 0
    if n == (d : Int) then return dx
    let coefficient := bin "/" (toJson n) (toJson d)
    let power := Json.arr #["pow", x, toJson (n - d), toJson d]
    return bin "*" dx (bin "*" coefficient power)
  | .arr #[.str op, x, y] =>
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
  | .arr #[.str op, x] =>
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
        if dx == toJson 0 then pure (toJson 0) else throw "floor requires an explicit smooth interval"
      | _ => throw ("unknown unary operation " ++ op)
    return bin "*" dx slope
  | _ => throw ("invalid expression node: " ++ v.compress)

/-- Each local differential is an executable Lean expression, including the
    chain rule through its upstream arguments. The consumer supplies numerical
    values and tangent seeds and evaluates the emitted arithmetic verbatim. -/
private partial def variables : Json → List String
  | .str s => if ["pi", "gamma", "i"].contains s then [] else [s]
  | .arr xs => (xs.toList.drop 1).flatMap variables
  | _ => []

def directional (e : Json) : Except String Json := do
  let mut total := toJson 0
  for name in (variables e).eraseDups do
    let d ← ExpressionDerivative.derivative name e
    unless d == toJson 0 do
      let seed := Json.str ("d:" ++ name)
      let term := if d == toJson 1 then seed else Json.arr #["*", d, seed]
      total := if total == toJson 0 then term else Json.arr #["+",total,term]
  return total

end ExpressionDerivative
