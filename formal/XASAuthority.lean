import PhenomDAuthority
import PhenomXASHMAuthority

/-! IMRPhenomXAS aligned-spin dominant mode. Pratten et al., arXiv:2001.11412v1,
Secs. II and V–VII. The XAS v1 carrier in docs/math/imrphenomxas.md supplies
the calibration, QNM data, joins and offsets. Its intermediate amplitude is
the physical quartic K/P, and its intermediate phase uses the positive
Lorentzian convention. Frequencies here are in Hz except for dimensionless u.
The same evaluator accepts physical values and first-order jets. -/
namespace XASAuthority

open PhenomDAuthority PhenomXASHMAuthority.XAS

def exponent : Exponent → Rat
  | .third => 1/3
  | .minusThird => -1/3
  | .twoThirds => 2/3
  | .fiveSixths => 5/6
  | .sevenSixths => 7/6

variable {A : Type} [Scalar A]

/-- Reuse the verified scalar algebra for each operation of the XAS oracle. -/
@[instance_reducible] def ops : Ops A where
  numeral n := ⟨q n⟩
  integerPower := ⟨natPower⟩
  ofScientific n d e := q (OfScientific.ofScientific n d e : Rat)
  power x p := Scalar.powQ x (exponent p)
  circle := Scalar.pi
  euler := Scalar.euler
  exp := Scalar.exp
  log := Scalar.log
  atan := Scalar.atan
  sin := Scalar.sin
  cos := Scalar.cos
  sqrt x := Scalar.powQ x (1/2)
  le a b := !Scalar.lt b a

attribute [local instance] ops

inductive Key where
  | ampLeft | ampRight | phaseLeft | phaseRight
  | rd | damp | width | lam | ringHeight
  | dt | dphi | shift
  | rho (i : Fin 3)
  | quartic (i : Fin 5)
  | sigma (i : Fin 5)
  | mid (i : Fin 5)
  | ring (i : Fin 5)

abbrev Fits (B : Type) := Key → B

def five (p : Fits A) (k : Fin 5 → Key) := #v[p (k 0),p (k 1),p (k 2),p (k 3),p (k 4)]

def denominator (p : Fits A) (u : A) :=
  series ((u-p .ampLeft)/(p .ampRight-p .ampLeft)) (five p .quartic)

def shape (s : Source A) (p : Fits A) (u : A) :=
  match branch u (p .ampLeft) (p .ampRight) with
  | 0 => ampPseudoPN u s.coords.eta s.coords.delta s.chi1 s.chi2
      #v[p (.rho 0),p (.rho 1),p (.rho 2)]
  | 1 => Ops.power u .sevenSixths / denominator p u
  | _ => ringAmp u (p .rd) (p .damp) (p .width / p .damp) (p .lam) (p .ringHeight)

def raw (s : Source A) (p : Fits A) (u : A) :=
  let c := s.coords
  match branch u (p .phaseLeft) (p .phaseRight) with
  | 0 => PhenomXASHMAuthority.XAS.phasePN u c.eta c.delta c.chiS c.chiA +
      spinTail u c.eta c.delta c.chiS c.chiA + phasePseudoPN u c.eta (five p .sigma)
  | 1 => (intermediate (q 1) u c.eta (p .rd) (p .damp) (p (.ring 4)) (five p .mid))[1]
  | _ => (ringPhase u c.eta (p .rd) (p .damp) (q 1) (five p .ring))[1] +
      p .dt*u + p .dphi

def mass (s : Source A) := (s.m1+s.m2)*q 132712440000000000000/natPower (q 299792458) 3

def reference (s : Source A) (p : Fits A) (ref : Option A) :=
  ref.map fun f => (raw s p (mass s*f), f)

def amplitude (s : Source A) (p : Fits A) (o : Observer A) :=
  spaScale o.frequency (mass s) o.distance s.coords.eta * shape s p (mass s * o.frequency)

def phase (s : Source A) (p : Fits A) (o : Observer A) :=
  PhenomXASHMAuthority.XAS.phaseAdapter (raw s p (mass s*o.frequency))
    (reference s p o.referenceHz) o.frequency (mass s * p .shift) o.tc o.phic

def strain (amp psi inclination : A) : Strain A :=
  let h := PhenomXASHMAuthority.XAS.polarizations amp psi inclination
  ⟨h.1.1,h.1.2,h.2.1,h.2.2,psi⟩

def zero : Strain A := ⟨q 0,q 0,q 0,q 0,q 0⟩

def waveform (s : Source A) (p : Fits A) (o : Observer A) : Strain A :=
  if masked o.frequency then zero else strain (amplitude s p o) (phase s p o) o.inclination

def tangent (s : Source (Jet A)) (p : Fits (Jet A)) (o : Observer (Jet A)) :=
  strainTangent (waveform s p o)

end XASAuthority
