import TaylorEncoding
import ExistingAuthority

/-! The finite spin-induced quadrupole rows from Nagar et al. (50–52) and
    Dietrich et al. (26–27), using the same elaborated paper equations as the
    Taylor numerical oracle. cq1 and cq2 belong to the two individual bodies. -/
namespace TaylorQuadRows
open WaveformExpression

def Q4 : Scalar := taylor_tree% (fun (delta chi1 chi2 cq1 cq2 pi : Rat) =>
  ExistingAuthority.Q4 delta chi1 chi2 cq1 cq2 pi)
def Q6 : Scalar := taylor_tree% (fun (delta chi1 chi2 cq1 cq2 pi : Rat) =>
  ExistingAuthority.Q6 delta chi1 chi2 cq1 cq2 pi)
def Q7_tail : Scalar := taylor_tree% (fun (delta chi1 chi2 cq1 cq2 pi : Rat) =>
  ExistingAuthority.Q7_tail delta chi1 chi2 cq1 cq2 pi)
def Q7_cubic : Scalar := taylor_tree% (fun (delta chi1 chi2 cq1 cq2 : Rat) =>
  ExistingAuthority.Q7_cubic delta chi1 chi2 cq1 cq2)

def rows : List (String × Scalar) :=
  [("Q4", Q4), ("Q6", Q6), ("Q7_tail", Q7_tail), ("Q7_cubic", Q7_cubic)]

def expressions := Lean.Json.mkObj (rows.map fun (k, v) => (k, v.json))

end TaylorQuadRows
