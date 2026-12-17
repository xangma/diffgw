import XASCalibrationData
import XASSolve

/-! Pratten et al., arXiv:2001.11412v1, sections V and VII, Appendix A.
The v1 conventions are those documented in docs/math/imrphenomxas.md.
Use the same phase functions at collocation points, joins and observation.
All frequencies in this file are dimensionless. -/
namespace XASAuthority
open PhenomDAuthority PhenomXASHMAuthority.XAS
attribute [local instance] XASAuthority.ops
variable {A : Type} [Scalar A]

namespace Landmarks
def start (l : Landmarks A) := q 0.6 * (l.rd / q 2 + l.isco)
def span (l : Landmarks A) := q 0.03 * (l.start - l.meco)
def left (l : Landmarks A) := l.meco - l.span
def right (l : Landmarks A) := l.start + l.span / q 2

/-- The carrier includes the lower offset for both interior nodes. -/
def insNode (l : Landmarks A) (i : Fin 4) :=
  let low := q 0.0026
  let high := q 1.02*l.meco
  let w := high-low
  #v[low,low+w/q 4,low+q 3*w/q 4,high][i.val]

def ringNode (l : Landmarks A) (i : Fin 5) :=
  let high := l.rd+q (5/4)*l.damp
  let w := high-l.start
  #v[l.start,l.start+(q 1-Scalar.powQ (q 2) (-1/2))*w/q 2,l.start+w/q 2,l.rd,high][i.val]

def midNode (l : Landmarks A) (i : Fin 5) :=
  let w := l.right-l.left
  let x := Scalar.powQ (q 2) (-1/2)
  #v[l.left,l.left+w*(q 1-x)/q 2,l.left+w/q 2,l.left+w*(q 1+x)/q 2,l.right][i.val]

def insMatrix (l : Landmarks A) (i j : Fin 4) := natPower (Scalar.powQ (l.insNode i) (1/3)) j.val
def midMatrix (l : Landmarks A) (i j : Fin 5) := natPower (q 1 / l.midNode i) j.val
end Landmarks

abbrev Five (B : Type) := Fin 5 → B
def asVector (x : Five A) := #v[x 0,x 1,x 2,x 3,x 4]
def unitColumn (j i : Fin 5) : A := q (if i = j then 1 else 0)

def ringAt (l : Landmarks A) (c : Five A) (e f : A) :=
  ringPhase f e l.rd l.damp (q 1) (asVector c)
def midAt (l : Landmarks A) (b : Five A) (ca e f : A) :=
  intermediate (q 1) f e l.rd l.damp ca (asVector b)
def Landmarks.ringMatrix (l : Landmarks A) (i j : Fin 5) :=
  (ringAt l (unitColumn j) (q 1) (l.ringNode i))[0]

def insTarget (p : Samples A) (i : Fin 4) :=
  let x := p .ins_phase_v3_104
  #v[x+p .ins_phase_d13_104,x+p .ins_phase_d23_104,x,x+p .ins_phase_d43_104][i.val]

def ringTarget (p : Samples A) (i : Fin 5) :=
  let v := -p .rd_phase_v4
  let y := v-p .rd_phase_d24
  #v[y-p .rd_phase_d12,y,v-p .rd_phase_d34,v,v-p .rd_phase_d54][i.val]

def insFit (l : Landmarks A) (p : Samples A) :=
  let a := solveVector l.insMatrix (insTarget p)
  fun i => -(q 5*a.get i)/(q 128*Scalar.powQ Scalar.pi (5/3))

/-- Inner unit seed gives the frequency slope at the moving join. -/
def pnAt (c : Coordinates A) (f : A) : Jet A :=
  let x : Jet A := ⟨f,q 1⟩
  let d := liftCoordinates c
  PhenomXASHMAuthority.XAS.phasePN x d.eta d.delta d.chiS d.chiA +
    spinTail x d.eta d.delta d.chiS d.chiA

def extraSlope (a : Fin 4 → A) (f : A) :=
  let v := Scalar.powQ f (1/3)
  a 1*v + a 2*natPower v 2 + a 3*f

/-- The Lorentzian is already fixed by the ringdown. Subtract it from
each target before solving for the five free inverse-power coefficients. -/
def midTarget (l : Landmarks A) (p : Samples A) (c : Five A) (initial : A) (i : Fin 5) :=
  let v := -p .rd_phase_v4
  let v2 := (q 3*(v-p .int_phase_v2m_rdv4)-p .int_phase_v2)/q 4
  let v3 := v-p .int_phase_v3m_rdv4
  let last := (ringAt l c (q 1) l.start)[0]
  #v[initial,v2,v3,v3-p .int_phase_d43,last][i.val] -
    (midAt l (fun _ => q 0) (c 4) (q 1) (l.midNode i))[0]

/-- Recover the inspiral affine terms from value and derivative matching. -/
def joinSigma (f e : A) (pn : Jet A) (mid : Vector A 2) (a : Fin 4 → A) : Five A :=
  let linear := e*(mid[0]-pn.slope)-extraSlope a f
  let offset := e*(mid[1]-pn.val-phasePseudoPN f e #v[q 0,linear,a 1,a 2,a 3])
  fun i => #v[offset,linear,a 1,a 2,a 3][i.val]

def phaseCalibration (z : Coordinates A) (l : Landmarks A) (p : Samples A) : Fits A :=
  let a := insFit l p
  let cVec := solveVector l.ringMatrix (ringTarget p)
  let c := cVec.get
  let pn := pnAt z l.left
  let initial := z.eta*pn.slope + a 0 + extraSlope a l.left
  let bVec := solveVector l.midMatrix (midTarget l p c initial)
  let b := bVec.get
  let mid := midAt l b (c 4) z.eta
  let ring := ringAt l c z.eta
  let sig := joinSigma l.left z.eta pn (mid l.left) a
  let dt := (mid l.right)[0]-(ring l.right)[0]
  let dphi := (mid l.right)[1]-(ring l.right)[1]-dt*l.right
  let shift := alignment z - (ring (l.rd-l.damp))[0] - dt
  fun k => match k with
    | .phaseLeft => l.left
    | .phaseRight => l.right
    | .rd => l.rd
    | .damp => l.damp
    | .dt => dt
    | .dphi => dphi
    | .shift => shift
    | .sigma i => sig i
    | .mid i => b i
    | .ring i => c i
    | _ => q 0

end XASAuthority
