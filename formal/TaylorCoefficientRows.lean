import TaylorEncoding
import ExistingAuthority

/-! Shared spin and tidal rows. The optional proofs check the result of the
elaborator against the underlying functions over the reals. -/
namespace TaylorCoefficientRows
open WaveformExpression

def SO3 : Scalar := taylor_tree% (fun (delta chi1 chi2 : Rat) => ExistingAuthority.SO3 delta chi1 chi2)
def SS4 : Scalar := taylor_tree% (fun (delta chi1 chi2 : Rat) => ExistingAuthority.SS4 delta chi1 chi2)
def SO5 : Scalar := taylor_tree% (fun (delta chi1 chi2 : Rat) => ExistingAuthority.SO5 delta chi1 chi2)
def SO5_log : Scalar := taylor_tree% (fun (delta chi1 chi2 : Rat) => ExistingAuthority.SO5_log delta chi1 chi2)
def SO6 : Scalar := taylor_tree% (fun (delta chi1 chi2 pi : Rat) => ExistingAuthority.SO6 delta chi1 chi2 pi)
def SS6 : Scalar := taylor_tree% (fun (delta chi1 chi2 pi : Rat) => ExistingAuthority.SS6 delta chi1 chi2 pi)
def SO7 : Scalar := taylor_tree% (fun (delta chi1 chi2 : Rat) => ExistingAuthority.SO7 delta chi1 chi2)
def SS7 : Scalar := taylor_tree% (fun (delta chi1 chi2 pi : Rat) => ExistingAuthority.SS7 delta chi1 chi2 pi)
def SSS7 : Scalar := taylor_tree% (fun (delta chi1 chi2 : Rat) => ExistingAuthority.SSS7 delta chi1 chi2)
def lambda_tilde : Scalar := taylor_tree% (fun (delta lambda1 lambda2 : Rat) => ExistingAuthority.lambda_tilde delta lambda1 lambda2)
def delta_lambda_tilde : Scalar := taylor_tree% (fun (delta lambda1 lambda2 : Rat) => ExistingAuthority.delta_lambda_tilde delta lambda1 lambda2)
def T10 : Scalar := taylor_tree% (fun (delta lambda1 lambda2 pi : Rat) => ExistingAuthority.T10 delta lambda1 lambda2 pi)
def T12 : Scalar := taylor_tree% (fun (delta lambda1 lambda2 pi : Rat) => ExistingAuthority.T12 delta lambda1 lambda2 pi)
def T13 : Scalar := taylor_tree% (fun (delta lambda1 lambda2 pi : Rat) => ExistingAuthority.T13 delta lambda1 lambda2 pi)

def rows : List (String × Scalar) := [
  ("SO3", SO3),
  ("SS4", SS4),
  ("SO5", SO5),
  ("SO5_log", SO5_log),
  ("SO6", SO6),
  ("SS6", SS6),
  ("SO7", SO7),
  ("SS7", SS7),
  ("SSS7", SSS7),
  ("lambda_tilde", lambda_tilde),
  ("delta_lambda_tilde", delta_lambda_tilde),
  ("T10", T10),
  ("T12", T12),
  ("T13", T13)
]

def expressions := Lean.Json.mkObj (rows.map fun (k,v) => (k,v.json))

end TaylorCoefficientRows
