import XASSolve

/-! Pratten et al., arXiv:2001.11412v1, Secs. V–VI and Appendix A.
Amplitude calibration for the stationary-peak, constant-normalization
carrier of docs/math/imrphenomxas.md. Frequencies are dimensionless Mf.
Empirical samples and the four frequency landmarks are inputs. -/
namespace XASAuthority

open PhenomDAuthority PhenomXASHMAuthority.XAS
attribute [local instance] XASAuthority.ops

structure AmpInputs (A : Type) where
  meco : A
  isco : A
  rd : A
  damp : A
  gamma3 : A
  gamma2 : A
  v1 : A
  va : A
  residual : Fin 3 → A

variable {A : Type} [Scalar A]

namespace AmpInputs

def left (a : AmpInputs A) := a.meco + (a.isco - a.meco) / q 4

def width (a : AmpInputs A) := a.gamma3 * a.damp

/-- The near-centre root of λz² + 2z + λ = 0 from (84), for 0 < λ < 1. -/
def peak (a : AmpInputs A) :=
  a.rd - a.width * a.gamma2 / (q 1 + Scalar.powQ (q 1 - natPower a.gamma2 2) (1/2))

def unitRing (a : AmpInputs A) := ringAmp a.peak a.rd a.damp a.gamma3 a.gamma2 (q 1)

def height (a : AmpInputs A) := a.v1 / a.unitRing

/-- Eq. (70) scaled by the carrier transition (52). The inputs are
residuals above PN, ordered r2, r3, r4. -/
def node (a : AmpInputs A) (i : Fin 3) := a.left * q ((i.val + 2 : Nat) / (4 : Rat))

def matrix (a : AmpInputs A) (i j : Fin 3) :=
  let v := Scalar.powQ (Scalar.pi * a.node i) (1/3)
  natPower v (7+j.val)

def rho (a : AmpInputs A) := solve a.matrix a.residual

/-- Both endpoint jets differentiate B = A/K in frequency. Only the
frequency varies in this seed, even when A itself is a source jet. -/
def insBoundary (a : AmpInputs A) (s : Source A) : Jet A :=
  let u : Jet A := ⟨a.left, q 1⟩
  let v := Scalar.powQ (Scalar.pi * u) (1/3)
  let c := ampPNCoefficients s.coords.eta s.coords.delta s.chi1 s.chi2
  let r := a.rho
  let tail := series v #v[frozen (r 0), frozen (r 1), frozen (r 2)]
  Scalar.powQ u (-7/6) * (series v (c.map frozen) + natPower v 7 * tail)

def ringBoundary (a : AmpInputs A) : Jet A :=
  let u : Jet A := ⟨a.peak, q 1⟩
  Scalar.powQ u (-7/6) * ringAmp u (frozen a.rd) (frozen a.damp)
    (frozen a.gamma3) (frozen a.gamma2) (frozen a.height)

end AmpInputs

/-- Hermite cubic plus a multiple of t²(1-t)² to set the midpoint.
The endpoint slopes d and e are with respect to t = (Mf-left)/(peak-left). -/
def ampHermite (l m r d e : A) (i : Fin 5) : A :=
  let c := q 16 * m - q 8 * (l+r) - q 2 * (d-e)
  match i.val with
  | 0 => l
  | 1 => d
  | 2 => q 3 * (r-l) - q 2 * d - e + c
  | 3 => q 2 * (l-r) + d + e - q 2 * c
  | _ => c

/-- Table II, applied to the inverse physical amplitude K/A.
Differentiating the reciprocal jets supplies the two endpoint slopes. -/
def AmpInputs.quartic (a : AmpInputs A) (s : Source A) :=
  let h := a.peak - a.left
  let l := q 1 / a.insBoundary s
  let r := q 1 / a.ringBoundary
  ampHermite l.val (q 1 / a.va) r.val (h * l.slope) (h * r.slope)

def ampCalibration (s : Source A) (a : AmpInputs A) : Fits A
  | .ampLeft => a.left
  | .ampRight => a.peak
  | .width => a.width
  | .lam => a.gamma2
  | .ringHeight => a.height
  | .rho i => a.rho i
  | .quartic i => a.quartic s i
  | _ => q 0

end XASAuthority
