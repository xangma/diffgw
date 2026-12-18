import XASAuthority

/-! Small dense collocation systems for IMRPhenomXAS. The same elimination
order is used for scalar values and directional jets. -/
namespace XASAuthority
open PhenomDAuthority

variable {A : Type} [Scalar A] {n : Nat}

def rowProduct : {k : Nat} → (Fin k → A) → (Fin k → A) → A
  | 0, _, _ => q 0
  | _+1, a, x => a 0 * x 0 + rowProduct (fun j => a j.succ) (fun j => x j.succ)

def schur (m : Fin (n+1) → Fin (n+1) → A) (i j : Fin n) :=
  m i.succ j.succ - (m i.succ 0 / m 0 0) * m 0 j.succ

def reduceRhs (m : Fin (n+1) → Fin (n+1) → A) (b : Fin (n+1) → A) (i : Fin n) :=
  b i.succ - (m i.succ 0 / m 0 0) * b 0

/-- Gaussian elimination in the supplied row order. The real certificates
require nonzero pivots, including those of each successive Schur complement. -/
def solveVector : {n : Nat} → (Fin n → Fin n → A) → (Fin n → A) → Vector A n
  | 0, _, _ => #v[]
  | _+1, m, b =>
    -- Store each stage eagerly, so expensive basis values and recursive
    -- solutions are shared across all row operations.
    let mat := Vector.ofFn (fun i => Vector.ofFn (m i))
    let rhs := Vector.ofFn b
    let a := fun i j => (mat.get i).get j
    let tail := solveVector (schur a) (reduceRhs a rhs.get)
    let x₀ := (rhs.get 0 - rowProduct (fun j => a 0 j.succ) tail.get) / a 0 0
    Vector.ofFn (Fin.cases x₀ tail.get)

def solve (m : Fin n → Fin n → A) (b : Fin n → A) : Fin n → A :=
  (solveVector m b).get

end XASAuthority
