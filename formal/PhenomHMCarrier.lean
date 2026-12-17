import Lean
import PhenomDAuthority
import PhenomXASHMAuthority

/-! Published-calibration IMRPhenomHM with six positive-m modes. London et al.,
https://arxiv.org/pdf/1708.00404v4 (1)–(9), Mishra et al.,
https://arxiv.org/pdf/1601.05588v1 (11), (12a–d,f–g), and London &
Fauchon-Jones, https://arxiv.org/pdf/1810.03550v2 (19)–(21).
DiffGW's signed-mode, PN-truncation and reference conventions are at MIT
revision 06198dbd, docs/math/imrphenomhm-waveform.md. Data consist of the
published D model's Kerr inputs and the versioned numerical N=61 QNM fits.
The calculation starts at ordered positive component masses, aligned spins,
positive distance and positive frequency. Analytic directional derivatives
apply off moving support edges, amplitude nodes and nonsmooth boundaries. -/
namespace PhenomHMCarrier
open PhenomDAuthority

variable {A : Type} [Scalar A]
local instance (n : Nat) : OfNat A n := ⟨Scalar.rational n⟩
def equal (x y : A) := !Scalar.lt x y && !Scalar.lt y x

inductive Multipole where | m22 | m21 | m33 | m32 | m44 | m43 deriving BEq, Repr
def allModes := [Multipole.m22,.m21,.m33,.m32,.m44,.m43]
def Multipole.ell : Multipole → Nat | .m22 | .m21 => 2 | .m33 | .m32 => 3 | .m44 | .m43 => 4
def Multipole.order : Multipole → Nat | .m21 => 1 | .m22 | .m32 => 2 | .m33 | .m43 => 3 | .m44 => 4

structure Assets where
  dominant : QNMData
  /-- Rectangular complex coefficients in ascending κ powers, generated on
      61 spin points on |a|≤0.995. At larger spins the project evaluates the
      same polynomial by extrapolation. The Kerr solve and fit are external inputs. -/
  n61 : Multipole → List (Rat × Rat)

/-- London & Fauchon-Jones (19)–(21), including distinct zero-damping and
ordinary polynomial families. Both dimensions are converted from final-mass
angular units to total-mass cyclic units. -/
def qnmArgument (mode : Multipole) (spin : A) :=
  Scalar.powQ (Scalar.log (2-spin)/Scalar.log 3)
    (1/((2+mode.ell-mode.order : Nat) : Rat))

def horner (coeffs : List (Rat × Rat)) (k : A) : A × A :=
  coeffs.foldr (fun (a,b) (r,i) => (q a+k*r,q b+k*i)) (0,0)

def pole (mode : Multipole) (k : A) (z : A × A) : A × A :=
  match mode with
  | .m21 | .m32 => z
  | _ => (q (mode.order : Rat)/2+k*z.1,k*z.2)

def poleValue (assets : Assets) (mode : Multipole) (spin total finalMass : A) : A × A :=
  let k := qnmArgument mode spin
  let z := pole mode k (horner (assets.n61 mode) k)
  let scale := total/(2*Scalar.pi*finalMass)
  (scale*z.1,scale*absolute z.2)

def modeQNM (assets : Assets) (mode : Multipole) (spin total finalMass : A) : Option (A × A) :=
  if (assets.n61 mode).isEmpty then none else some (poleValue assets mode spin total finalMass)

inductive Transition where | london2018 | phenomDRuntime deriving BEq
/-- London below (5) prints .018 for amplitude and .014 for phase. The
versioned runtime option interchanges those two transition scales. -/
def cutoffs (option : Transition) (rd rd22 : A) : A × A :=
  let a : A := q 0.018
  let p : A := q 0.014
  let scale := rd/rd22
  match option with
  | .london2018 => (a*scale,p*scale)
  | .phenomDRuntime => (p*scale,a*scale)

/-- Eq. (5). The PhenomD-specific third phase branch comes from (8). -/
def mapped (isPhase : Bool) (m f f0 rd rd22 : A) : A :=
  let lo := 2*f0/m
  if !Scalar.lt f0 f then 2*f/m
  else if !Scalar.lt rd f then lo+(rd22-lo)*(f-f0)/(rd-f0)
  else if isPhase then rd22*f/rd else rd22+(f-rd)

/-- Mishra (11), (12a–d,f–g). This is the magnitude of the complex SPA
envelope after removing its common dimensional prefactor and phase. The
project's declared source variants retain the displayed v⁴ term of 21 and
43, the v³ spin term of 32, and only the leading powers of 22, 33 and 44. -/
def velocity (mode : Multipole) (frequency : A) :=
  Scalar.powQ (2*Scalar.pi*frequency/q (mode.order : Rat)) (1/3)

def envelopeCore (mode : Multipole) (c : Coordinates A) (v : A) : A :=
  let e := c.eta
  let d := c.delta
  let s := c.chiS
  let a := c.chiA
  let v2 := v*v
  let v3 := v2*v
  let v4 := v2*v2
  let sqrt (z : A) := Scalar.powQ z (1/2)
  let h := match mode with
    | .m22 => 1
    | .m21 =>
      let re := d*v-3*(a+d*s)*v2/2+d*(335/672+117*e/56)*v3 +
        (a*(4771/1344-11941*e/336)+d*s*(4771/1344-2549*e/336)-d*Scalar.pi)*v4
      let im := -d*(1/2+2*Scalar.log 2)*v4
      sqrt 2*sqrt (re*re+im*im)/3
    | .m33 => 3*sqrt (5/7)*absolute (d*v)/4
    | .m32 => sqrt (5/7)*absolute ((1-3*e)*v2+4*e*s*v3)/3
    | .m44 => 4*sqrt (10/7)*absolute ((1-3*e)*v2)/9
    | .m43 => 3*sqrt (3/35)*absolute (d*(1-2*e)*v3+5*e*(a-d*s)*v4/2)/4
  h

def envelope (mode : Multipole) (c : Coordinates A) (frequency : A) : A :=
  let v := velocity mode frequency
  envelopeCore mode c v*Scalar.powQ v (-7/2)

/-- London Eq. (4) with the SPA factors of Mishra Eq. (11). For m=2 the
frequency-remapping ratio is identically one, by continuous extension. -/
def amplitudeRatio (mode : Multipole) (c : Coordinates A) (u g : A) : Option A := do
  if mode == .m22 then return 1
  let base := envelope mode c g / envelope .m22 c g
  if mode.order == 2 then return base
  let den := envelope mode c (2*u/q (mode.order : Rat))
  if equal den 0 then none else return base*envelope mode c u/den

structure Carrier (B : Type) where
  coords : Coordinates B
  rem : Remnant B
  rd22 : B
  damp22 : B
  mSec : B
  dSec : B
  slope : B
  /-- Signed phase offset C(r) for a finite reference. -/
  offset : B
  /-- s·r for the legacy finite-reference convention. -/
  legacyShift : B

def referenceShift (c : Coordinates A) (rem : Remnant A) (slope ms : A)
    (reference : Option A) : A × A :=
  match reference with
  | none => (0,0)
  | some f =>
    let r := ms*f
    (Scalar.pi/4-phase c rem.rd rem.damp r+slope*r,slope*r)

def massTime (mass : A) : A :=
  let light : A := 299792458
  mass*132712440000000000000/(light*light*light)

def assemble (assets : Assets) (source : Source A) (obs : Observer A)
    (rem : Remnant A) : Carrier A :=
  let mass := source.m1+source.m2
  let c := source.coords
  let light : A := 299792458
  let ms := massTime mass
  let ds := obs.distance*1000000*648000*149597870700/(Scalar.pi*light)
  let (rd22,damp22) := poleValue assets .m22 rem.spin mass rem.mass
  let slope := peakGauge c rem.rd rem.damp
  let (off,shift) := referenceShift c rem slope ms obs.referenceHz
  ⟨c,rem,rd22,damp22,ms,ds,slope,off,shift⟩

def makeCarrier (assets : Assets) (source : Source A) (obs : Observer A) : Option (Carrier A) := do
  let rem ← remnantQNM assets.dominant source
  if (assets.n61 .m22).isEmpty then none else return assemble assets source obs rem

/-- Source-frame dimensionful |h22|. The positive-frequency helicity
normalization of the spin −2 harmonic gives the divisor √(5/(16π)). -/
def supportedAmplitude (c : Carrier A) (u : A) : A :=
  absolute (physicalScale (u/c.mSec) c.mSec c.dSec c.coords.eta *
    amplitude c.coords c.rem.rd c.rem.damp u)/Scalar.powQ (5/(16*Scalar.pi)) (1/2)

def carrierAmplitude (c : Carrier A) (u : A) : A :=
  if !withinCutoff u then 0 else supportedAmplitude c u

def carrierPhase (c : Carrier A) (u : A) : A :=
  if withinCutoff u then phase c.coords c.rem.rd c.rem.damp u-Scalar.pi/4-c.slope*u+c.offset else 0

/-- London (9) modifies the merger arctangent. The project anchors its center
and base width on the D pair and transfers only the HM QNM ratios. Subtracting
the value and tangent at the D merger join recovers C¹ attachment. -/
def attachedRing (eta a4 a5 rd22 rd damp22 damp baseRd baseDamp u : A) : A :=
  let join := baseRd/2
  if !Scalar.lt join u then 0 else
    let r := rd22/rd
    let w := baseDamp*r*damp/damp22
    let center := a5*baseRd
    let amplitude := a4/eta
    let delta (x : A) := r*Scalar.atan ((x-center)/w)-Scalar.atan ((x-center)/baseDamp)
    let d := join-center
    let tangent := r*w/(w*w+d*d)-baseDamp/(baseDamp*baseDamp+d*d)
    amplitude*(delta u-delta join-(u-join)*tangent)

def ringCorrection (c : Carrier A) (rd damp u : A) : A :=
  attachedRing c.coords.eta (alpha4Fit c.coords.eta c.coords.chiPN)
    (alpha5Fit c.coords.eta c.coords.chiPN) c.rd22 rd c.damp22 damp c.rem.rd c.rem.damp u

/-- London (6). Each phase multiplier is the reciprocal of its affine
    frequency-map slope. This algebra also admits an exact field check. -/
def phaseStretches {K : Type} [Mul K] [Div K] [Sub K] (two m f0 rd rd22 : K) : K × K × K :=
  (m/two, (rd-f0)/(rd22-two*f0/m), rd/rd22)

/-- The one-sided frequency derivatives of the transferred phase equal the
    supplied carrier derivatives at both mapped anchors. The chain rule gives
    κ Φ′(g) g′, with the three map slopes from London (5), (8). -/
theorem transferJoinSlopes {K : Type} [Lean.Grind.Field K] [Lean.Grind.IsCharP K 0]
    (m f0 rd rd22 leftSlope rightSlope : K) (order : m ≠ 0) (width : rd-f0 ≠ 0)
    (mappedWidth : rd22-2*f0/m ≠ 0) (pole : rd ≠ 0) (anchor : rd22 ≠ 0) :
    let (k0,k1,k2) := phaseStretches 2 m f0 rd rd22
    let middle := (rd22-2*f0/m)/(rd-f0)
    k0*(leftSlope*(2/m)) = leftSlope ∧ k1*(leftSlope*middle) = leftSlope ∧
      k1*(rightSlope*middle) = rightSlope ∧ k2*(rightSlope*(rd22/rd)) = rightSlope := by
  unfold phaseStretches
  grind

/-- London (3),(6–8). Integrate the piecewise-constant reciprocal map
slope by accumulating exact phase increments from each preceding join. -/
def transferPhase (mode : Multipole) (u f0 rd rd22 : A) (raw : A → A) : A :=
  let m : A := q (mode.order : Rat)
  let (k0,k1,k2) := phaseStretches 2 m f0 rd rd22
  let y0 := 2*f0/m
  let base := Scalar.pi*(q ((3*mode.ell+(mode.ell+mode.order)%2-2 : Nat) : Rat))/2
  let y := mapped true m u f0 rd rd22
  if !Scalar.lt f0 u then base+k0*raw y
  else
    let atFirst := base+k0*raw y0
    if !Scalar.lt rd u then atFirst+k1*(raw y-raw y0)
    else atFirst+k1*(raw rd22-raw y0)+k2*(raw y-raw rd22)


def modePhase (c : Carrier A) (mode : Multipole) (u f0 rd damp : A) : A :=
  if mode == .m22 then carrierPhase c u else
    transferPhase mode u f0 rd c.rd22 (fun y => carrierPhase c y + ringCorrection c rd damp y)

def signedMode (mode : Multipole) (c : Carrier A) (u g f0P rd damp sign : A) :
    Option (A × A) := do
  let a22 := carrierAmplitude c g
  if equal a22 0 then return (0,0)
  let beta ← amplitudeRatio mode c.coords u g
  let phi := modePhase c mode u f0P rd damp
  return (sign*a22*beta*Scalar.cos phi,-sign*a22*beta*Scalar.sin phi)

def modeValue (assets : Assets) (option : Transition) (src : Source A) (c : Carrier A)
    (mode : Multipole) (u : A) : Option (A × A) :=
  let m : A := q (mode.order : Rat)
  let (rd,damp) := poleValue assets mode c.rem.spin (src.m1+src.m2) c.rem.mass
  let (f0A,f0P) := cutoffs option rd c.rd22
  let g := mapped false m u f0A rd c.rd22
  let sign : A := if mode.order % 2 == 0 then 1
    else if Scalar.lt src.m1 src.m2 || (equal src.m1 src.m2 && Scalar.lt src.chi1 src.chi2) then -1 else 1
  signedMode mode c u g f0P rd damp sign

/-- Unsummed, unprojected native positive-frequency carrier. The exactly
symmetric odd modes and the leading 33 mass-difference zero use the documented
body-exchange continuation of the otherwise singular Eq. (4) ratio. -/
def unprojected (assets : Assets) (option : Transition) (src : Source A) (c : Carrier A)
    (mode : Multipole) (u : A) : Option (A × A) := do
  let sameMass := equal src.m1 src.m2
  if (mode == .m33 && sameMass) || (mode.order % 2 == 1 && sameMass && equal src.chi1 src.chi2) then
    return (0,0)
  if (assets.n61 mode).isEmpty then none else modeValue assets option src c mode u

structure Physical (B : Type) where
  source : Source B
  observer : Observer B
  azimuth : B

abbrev J := Jet Float

def Physical.constant (p : Physical Float) : Physical J :=
  let s := p.source
  let o := p.observer
  ⟨⟨frozen s.m1,frozen s.m2,frozen s.chi1,frozen s.chi2⟩,
   ⟨frozen o.frequency,frozen o.distance,frozen o.inclination,frozen o.tc,
    frozen o.phic,o.referenceHz.map frozen⟩,frozen p.azimuth⟩

private def invalid (p : Physical J) :=
  let o := p.observer
  p.source.m2.val ≤ 0 || p.source.m1.val < p.source.m2.val ||
     p.source.chi1.val.abs > 1 || p.source.chi2.val.abs > 1 || o.distance.val ≤ 0 ||
     o.frequency.val ≤ 0 || o.referenceHz.any (fun r => r.val ≤ 0)

/-- Compute the values and full physical tangents for the angular projection.
An actual finite-reference phase is evaluated at every mapped D frequency.
This also implements the project's masked phase when an individual mapped
point exceeds the D cutoff. The final rotation accounts for the remaining
legacy shift, orbital phase, reference azimuth and time. -/
def prepare (assets : Assets) (transition : Transition) (p : Physical J)
    (modes : List Multipole) : Option (PhenomXASHMAuthority.Gauge × List PhenomXASHMAuthority.Mode) := do
  let o := p.observer
  if invalid p then none else
    let c ← makeCarrier assets p.source o
    let u := o.frequency*c.mSec
    let terms ← modes.mapM fun mode => do
      let (r,i) ← unprojected assets transition p.source c mode u
      return (⟨mode.ell,mode.order,(r.val,i.val),(r.slope,i.slope)⟩ : PhenomXASHMAuthority.Mode)
    let g : PhenomXASHMAuthority.Gauge := {
      frequency := o.frequency.val, dFrequency := o.frequency.slope
      time := o.tc.val, dTime := o.tc.slope, orbital := o.phic.val, dOrbital := o.phic.slope
      inclination := o.inclination.val, dInclination := o.inclination.slope
      azimuth := p.azimuth.val, dAzimuth := p.azimuth.slope, offset := 0
      legacyShift := c.legacyShift.val, dLegacyShift := c.legacyShift.slope }
    return (g,terms)

/-- Finite spin −2 Wigner sum, with the same sign convention as
PhenomXASHMAuthority.harmonic (García-Quirós et al., Eqs. 2, 4–9).
Integer powers keep the derivative regular at the inclination poles. -/
def factorial (n : Nat) : Nat := (List.range n).foldl (fun a k => a*(k+1)) 1

def angularSquare (l : Multipole) (m : Int) : Rat :=
  let e := l.ell
  let n := (2*e+1)*factorial (e+2)*factorial (e-2)*
    factorial (e+m.natAbs)*factorial (e-m.natAbs)
  (n : Rat)/4

def wignerTerm (e m : Int) (incl : A) (k0 : Nat) : A :=
  let k := Int.ofNat k0
  if e+2-k ≥ 0 && m-2+k ≥ 0 && e-m-k ≥ 0 then
    let fact (x : Int) := factorial x.toNat
    let den := fact (e+2-k)*fact k*fact (m-2+k)*fact (e-m-k)
    let weight : Rat := (if (m-2+k)%2 == 0 then 1 else -1) / (den : Rat)
    q weight*natPower (Scalar.cos (incl/2)) (2*e+2-m-2*k).toNat *
      natPower (Scalar.sin (incl/2)) (m-2+2*k).toNat
  else 0

def wignerSum (e m : Int) (incl : A) : List Nat → A
  | [] => 0
  | k :: ks => wignerTerm e m incl k + wignerSum e m incl ks

def harmonicValue (l : Multipole) (m : Int) (incl : A) :=
  Scalar.powQ (q (angularSquare l m)/Scalar.pi) (1/2) *
    wignerSum l.ell m incl (List.range (l.ell+3))

abbrev Strains (B : Type) := (B × B) × (B × B)

/-- Orbital, legacy and SPA/SXS conventions share the same physical carrier.
The finite-reference offset is already present inside each transferred phase. -/
def angle (orbital spa : Bool) (p : Physical A) (c : Carrier A) (l : Multipole) :=
  let m : A := q (l.order : Rat)
  let o := p.observer
  m*(o.phic+p.azimuth)-2*Scalar.pi*o.frequency*o.tc +
    (m/2-1)*((if orbital then 0 else c.legacyShift)+(if spa then 3*Scalar.pi/4 else 0))

def projectMode (orbital spa : Bool) (p : Physical A) (c : Carrier A) (l : Multipole)
    (z : A × A) : Strains A :=
  let a := angle orbital spa p c l
  let re := Scalar.cos a*z.1-Scalar.sin a*z.2
  let im := Scalar.cos a*z.2+Scalar.sin a*z.1
  let sign : A := q (if l.ell%2 == 0 then 1 else -1)
  let neg := sign*harmonicValue l (-(l.order : Int)) p.observer.inclination
  let pos := harmonicValue l l.order p.observer.inclination
  let plus := (neg+pos)/2
  let cross := (neg-pos)/2
  ((plus*re,plus*im),(-(cross*im),cross*re))

def addStrains (z w : Strains A) : Strains A :=
  ((z.1.1+w.1.1,z.1.2+w.1.2),(z.2.1+w.2.1,z.2.2+w.2.2))

def sumModes (orbital spa : Bool) (data : Assets) (mapping : Transition)
    (p : Physical A) (c : Carrier A) : List Multipole → Strains A → Option (Strains A)
  | [], acc => some acc
  | l :: ls, acc => do
    let z ← unprojected data mapping p.source c l (p.observer.frequency*c.mSec)
    sumModes orbital spa data mapping p c ls (addStrains acc (projectMode orbital spa p c l z))

/-- One program for the real strain and its forward jet. -/
def strain (orbital spa : Bool) (data : Assets) (mapping : Transition)
    (p : Physical A) (modes : List Multipole) : Option (Strains A) := do
  let c ← makeCarrier data p.source p.observer
  sumModes orbital spa data mapping p c modes ((0,0),(0,0))

def readStrain {B : Type} (derivative : Bool) (z : Strains (Jet B)) : Strains B :=
  let get (j : Jet B) := if derivative then j.slope else j.val
  ((get z.1.1,get z.1.2),(get z.2.1,get z.2.2))

private def project (orbital spa derivative : Bool) (data : Assets) (mapping : Transition)
    (p : Physical J) (modes : List Multipole) : Option PhenomXASHMAuthority.Pol :=
  if invalid p then none else (strain orbital spa data mapping p modes).map (readStrain derivative)

def legacyPolarizations (data : Assets) (mapping : Transition) (p : Physical Float)
    (modes := allModes) := project false false false data mapping p.constant modes
def legacyDerivatives (data : Assets) (mapping : Transition) (p : Physical J)
    (modes := allModes) := project false false true data mapping p modes
def orbitalPolarizations (data : Assets) (mapping : Transition) (p : Physical Float)
    (modes := allModes) := project true false false data mapping p.constant modes
def orbitalDerivatives (data : Assets) (mapping : Transition) (p : Physical J)
    (modes := allModes) := project true false true data mapping p modes
def spaPolarizations (orbital : Bool) (data : Assets) (mapping : Transition) (p : Physical Float)
    (modes := allModes) := project orbital true false data mapping p.constant modes
def spaDerivatives (orbital : Bool) (data : Assets) (mapping : Transition) (p : Physical J)
    (modes := allModes) := project orbital true true data mapping p modes

/-- Predict the finite-reference orbital polarizations from the physical
no-reference modes and C(r). The identity holds when every mapped phase
evaluation in the supported terms lies below the D hard cutoff. -/
def orbitalCovariance (data : Assets) (mapping : Transition) (p : Physical Float)
    (modes := allModes) : Option PhenomXASHMAuthority.Pol := do
  let c ← makeCarrier data p.source p.observer
  let noRef := { p with observer := { p.observer with referenceHz := none } }
  let (g,terms) ← prepare data mapping noRef.constant modes
  return PhenomXASHMAuthority.hmSum true false false { g with offset := c.offset } terms

def components : List (String × Lean.Name) := [
  ("hm.waveform.independent_published.v1", ``PhenomHMCarrier.legacyPolarizations),
  ("hm.waveform.independent_published_derivatives.v1", ``PhenomHMCarrier.legacyDerivatives),
  ("hm.waveform.orbital_reference.polarizations.v1", ``PhenomHMCarrier.orbitalPolarizations),
  ("hm.waveform.orbital_reference.derivatives.v1", ``PhenomHMCarrier.orbitalDerivatives),
  ("hm.waveform.orbital_reference.covariance.v1", ``PhenomHMCarrier.orbitalCovariance),
  ("hm.waveform.spa_sxs.polarizations.v1", ``PhenomHMCarrier.spaPolarizations),
  ("hm.waveform.spa_sxs.derivatives.v1", ``PhenomHMCarrier.spaDerivatives)
]

end PhenomHMCarrier
