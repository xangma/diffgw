import TaylorCarrierAuthority
import ExistingAuthority
import EccentricAuthority

namespace PhysicalTaylorAuthority
open Lean.Grind WaveformExpression TaylorCarrierAuthority
variable {K : Type} [Field K]
attribute [local instance] Semiring.natCast

/-- Interpretation of the named transcendental functions (real positive mass,
    frequency and distance). i and complex exp implement the Fourier convention.
    All rational arithmetic is performed in K. -/
structure Analytic (K : Type) where
  π : K
  γ : K
  i : K
  pow : K → Int → Nat → K
  cos : K → K
  sin : K → K
  exp : K → K
  log : K → K
  floor : K → K

def value (a : Analytic K) (get : String → K) : Scalar → K
  | .input "pi" => a.π | .input "gamma" => a.γ | .input "i" => a.i
  | .input n => get n | .integer n => (n : K)
  | .add x y => value a get x + value a get y | .sub x y => value a get x - value a get y
  | .mul x y => value a get x * value a get y | .div x y => value a get x / value a get y
  | .neg x => -value a get x
  | .power x n d => if d == 1 then
      match n with
      | .ofNat k => value a get x ^ k | .negSucc k => 1 / value a get x ^ (k+1)
    else a.pow (value a get x) n d
  | .cos x => a.cos (value a get x) | .sin x => a.sin (value a get x)
  | .exp x => a.exp (value a get x) | .log x => a.log (value a get x)
  | .floor x => a.floor (value a get x)

inductive Family where | circular | blackHole | tides | quadrupole
deriving BEq
structure Binary (K : Type) where
  delta : K
  mass : K
  χ₁ : K
  χ₂ : K
  Λ₁ : K
  Λ₂ : K
  C₁ : K
  C₂ : K

/-- These names select the individual physical corrections exposed in the v1
    catalogs. SO5 controls its associated logarithm, including when deselected. -/
abbrev Selection := String → Bool
private def inputs (pairs : List (String × K)) (key : String) : K :=
  letI : Inhabited K := ⟨0⟩
  match pairs.lookup key with
  | some v => v
  | none => panic! s!"unbound Taylor input {key}"
private def η (b : Binary K) := (1-b.delta^2)/4

def circularPhase (a : Analytic K) (v eta : K) : K :=
  let get := inputs [("eta",eta)]
  let ev := value a get
  value a (inputs [("eta",eta),("v",v),("phi0",ev phi0),("phi2",ev phi2),("phi3",ev phi3),
    ("phi4",ev phi4),("phi5",ev phi5),("phi5_log",ev phi5Log),("phi6",ev phi6),
    ("phi6_log",ev phi6Log),("phi7",ev phi7)]) intrinsicPhase
def circularPaperPhase (a : Analytic K) (v eta : K) : K :=
  value a (inputs [("intrinsic",circularPhase a v eta),("eta",eta),("phi5",value a (inputs [("eta",eta)]) phi5)]) paperPhase

/-- Complete intrinsic phase from individual-body inputs and a named selection.
    ExistingAuthority derives the coefficient values from the independent
    spin, tidal and finite-size equations in TaylorF2Family. -/
def intrinsic (family : Family) (a : Analytic K) (b : Binary K) (on : Selection) (v : K) : K := Id.run do
  let ηv := η b
  let δ := b.delta
  let p := b.χ₁
  let q := b.χ₂
  let π := a.π
  let start := circularPhase a v ηv
  if family == .circular then return start
  let enabled (name : String) (term : K) := if on name then term else 0
  let ev (expr : Scalar) (terms : List (String × K)) := value a (inputs ([("eta",ηv),("v",v)] ++ terms)) expr
  let spin := start + ev spinCorrection [
    ("SO3",enabled "SO3" (ExistingAuthority.SO3 δ p q)), ("SS4",enabled "SS4" (ExistingAuthority.SS4 δ p q)),
    ("SO5",enabled "SO5" (ExistingAuthority.SO5 δ p q)), ("SO5_log",enabled "SO5" (ExistingAuthority.SO5_log δ p q)),
    ("SO6",enabled "SO6" (ExistingAuthority.SO6 δ p q π)), ("SS6",enabled "SS6" (ExistingAuthority.SS6 δ p q π)),
    ("SO7",enabled "SO7" (ExistingAuthority.SO7 δ p q)), ("SS7",enabled "SS7" (ExistingAuthority.SS7 δ p q π)),
    ("SSS7",enabled "SSS7" (ExistingAuthority.SSS7 δ p q))]
  if family == .blackHole then return spin
  let tides := spin + ev tidalCorrection [
    ("T10",enabled "T10" (ExistingAuthority.T10 δ b.Λ₁ b.Λ₂ π)),
    ("T12",enabled "T12" (ExistingAuthority.T12 δ b.Λ₁ b.Λ₂ π)), ("T13",enabled "T13" (ExistingAuthority.T13 δ b.Λ₁ b.Λ₂ π))]
  if family == .tides then return tides
  return tides + ev quadrupoleCorrection [
    ("Q4",enabled "Q4" (ExistingAuthority.Q4 δ p q b.C₁ b.C₂ π)),
    ("Q6",enabled "Q6" (ExistingAuthority.Q6 δ p q b.C₁ b.C₂ π)),
    ("Q7_tail",enabled "Q7_tail" (ExistingAuthority.Q7_tail δ p q b.C₁ b.C₂ π)),
    ("Q7_cubic",enabled "Q7_cubic" (ExistingAuthority.Q7_cubic δ p q b.C₁ b.C₂))]

structure Source (K : Type) where
  binary : Binary K
  distance : K
  inclination : K
  azimuth : K
  tc : K
  phic : K

def atFrequency (fam : Family) (a : Analytic K) (s : Source K) (on : Selection) (f : K) : K :=
  intrinsic fam a s.binary on (a.pow (a.π*s.binary.mass*f) 1 3)
def observedPhase (fam : Family) (a : Analytic K) (s : Source K) (on : Selection) (f : K) (ref : Option K) : K :=
  let vars := [("intrinsic",atFrequency fam a s on f),("f",f),("tc",s.tc),("phic",s.phic)]
  match ref with
  | none => value a (inputs vars) coalescencePhase
  | some r => value a (inputs (("atReference",atFrequency fam a s on r)::vars)) referencePhase
def restrictedAmplitude (a : Analytic K) (s : Source K) (f : K) : K :=
  value a (inputs [("f",f),("mass",s.binary.mass),("distance",s.distance),("eta",η s.binary)]) amplitude
/-- Explicit real and imaginary parts in the Fourier-minus convention. -/
abbrev Polarizations (K : Type) := (K × K) × (K × K)
def project (a : Analytic K) (amplitude phase inclination : K) : Polarizations K :=
  let c := a.cos inclination
  let re := amplitude*a.cos phase
  let im := -amplitude*a.sin phase
  let g := (1+c^2)/2
  ((g*re,g*im),(c*im,-c*re))
def strain (fam : Family) (a : Analytic K) (s : Source K) (on : Selection) (f : K) (ref : Option K) : Polarizations K :=
  project a (restrictedAmplitude a s f) (observedPhase fam a s on f ref) s.inclination

/-- Moore's fixed eccentricity epoch f₀ and the waveform gauge frequency r
    are independent inputs. The eccentric term vanishes exactly at r. -/
def eccentricReference (a : Analytic K) (s : Source K) (e₀ f₀ f r : K) (order : Nat) : K :=
  let v (z : K) := a.pow (a.π*s.binary.mass*z) 1 3
  let term (z : K) := value a (inputs [("eta",η s.binary),("v",v z),("v0",v f₀),("e0",e₀)]) (EccentricAuthority.phase order)
  term f-term r
def eccentricStrain (a : Analytic K) (s : Source K) (e₀ f₀ f r : K) : Polarizations K :=
  let base := observedPhase .circular a s (fun _ => false) f (some r)
  project a (restrictedAmplitude a s f) (base+eccentricReference a s e₀ f₀ f r 6) s.inclination

/-- Harmonic map at both evaluation and reference frequencies. The constant
    conversion is fixed by García-Quirós (29,34), with the versioned gauge. -/
def harmonicPhase (a : Analytic K) (s : Source K) (on : Selection) (m : Nat) (f : K) (ref : Option K) : K :=
  let scale (z : K) := value a (inputs [("f",z),("m",(m:K))]) harmonicFrequency
  let phase22 := observedPhase .blackHole a s on (scale f) (ref.map scale)
  value a (inputs [("m",(m:K)),("phase22",phase22)]) modePhase

/-- A single positive-m pair, including both helicities. -/
def modePair (a : Analytic K) (s : Source K) (on : Selection) (f : K) (ref : Option K)
    (l m : Nat) : Polarizations K :=
  let r (n d : Nat) := a.pow (n : K) 1 d
  let v := a.pow (a.π*s.binary.mass*f) 1 3
  let c := a.cos (s.inclination/2)
  let u := a.sin (s.inclination/2)
  let amp := restrictedAmplitude a s f
  let velocity := TaylorF2Family.harmonicVelocity m (r 2 6) (r 3 6) v
  let factor := TaylorF2Family.harmonicPrefactor m (r 2 6) (r 3 6)
  let ratio := factor.1/factor.2*TaylorF2Family.mishraMode l m s.binary.delta velocity (r 2 6) (r 3 6) (r 5 2) (r 7 2)
  let magnitude := value a (inputs [("amplitude22",amp),("ratio",ratio)]) modeAmplitude
  let norm := (2*l+1)*TaylorF2Family.factorial (l+m)*TaylorF2Family.factorial (l-m)*
    TaylorF2Family.factorial (l+2)*TaylorF2Family.factorial (l-2)
  let y := a.pow ((norm : K)/(4*a.π)) 1 2 / 2
  let n := TaylorF2Family.reducedHarmonic l (l-m) c u
  let p := (-1:K)^l*TaylorF2Family.reducedHarmonic l (l+m) c u
  let angle := harmonicPhase a s on m f ref+(m:K)*s.azimuth
  let re := magnitude*a.cos angle
  let im := -magnitude*a.sin angle
  ((y*(n+p)*re,y*(n+p)*im),(-(y*(n-p)*im),y*(n-p)*re))

def addPair (x y : Polarizations K) : Polarizations K :=
  ((x.1.1+y.1.1,x.1.2+y.1.2),(x.2.1+y.2.1,x.2.2+y.2.2))

/-- Signed eight-mode sum. l,m are drawn from the catalog's positive-m
    inventory. The source azimuth multiplies both helicities by exp(−imφ).
    The cutoff is a separate component applied by the native adapter. -/
def higherModes (a : Analytic K) (s : Source K) (on : Selection) (f : K) (ref : Option K)
    (modes : List (Nat × Nat)) : Polarizations K :=
  modes.foldl (fun acc lm => addPair acc (modePair a s on f ref lm.1 lm.2)) ((0,0),(0,0))

def nsCoalescence (a : Analytic K) (s : Source K) (on : Selection) (f : K) := observedPhase .circular a s on f none
def nsReference (a : Analytic K) (s : Source K) (on : Selection) (f r : K) := observedPhase .circular a s on f (some r)
def nsStrain (a : Analytic K) (s : Source K) (on : Selection) (f : K) (ref : Option K) := strain .circular a s on f ref
def spinIntrinsic (a : Analytic K) (b : Binary K) (on : Selection) (v : K) := intrinsic .blackHole a b on v
def spinCoalescence (a : Analytic K) (s : Source K) (on : Selection) (f : K) := observedPhase .blackHole a s on f none
def spinReference (a : Analytic K) (s : Source K) (on : Selection) (f r : K) := observedPhase .blackHole a s on f (some r)
def spinStrain (a : Analytic K) (s : Source K) (on : Selection) (f : K) (ref : Option K) := strain .blackHole a s on f ref
def tidalIntrinsic (a : Analytic K) (b : Binary K) (on : Selection) (v : K) := intrinsic .tides a b on v
def tidalCoalescence (a : Analytic K) (s : Source K) (on : Selection) (f : K) := observedPhase .tides a s on f none
def tidalReference (a : Analytic K) (s : Source K) (on : Selection) (f r : K) := observedPhase .tides a s on f (some r)
def tidalStrain (a : Analytic K) (s : Source K) (on : Selection) (f : K) (ref : Option K) := strain .tides a s on f ref
def quadIntrinsic (a : Analytic K) (b : Binary K) (on : Selection) (v : K) := intrinsic .quadrupole a b on v
def quadCoalescence (a : Analytic K) (s : Source K) (on : Selection) (f : K) := observedPhase .quadrupole a s on f none
def quadReference (a : Analytic K) (s : Source K) (on : Selection) (f r : K) := observedPhase .quadrupole a s on f (some r)
def quadStrain (a : Analytic K) (s : Source K) (on : Selection) (f : K) (ref : Option K) := strain .quadrupole a s on f ref

def components : List (String × Lean.Name) := [
  ("tf2.ns35.intrinsic_phase.v1",``circularPhase),
  ("tf2.ns35.coalescence_phase.v1",``nsCoalescence),
  ("tf2.ns35.reference_phase.v1",``nsReference),
  ("tf2.ns35.polarizations.v1",``nsStrain),
  ("tf2.bhspin.intrinsic_phase.v1",``spinIntrinsic),
  ("tf2.bhspin.coalescence_phase.v1",``spinCoalescence),
  ("tf2.bhspin.reference_phase.v1",``spinReference),
  ("tf2.bhspin.polarizations.v1",``spinStrain),
  ("tf2.tidal65.intrinsic_phase.v1",``tidalIntrinsic),
  ("tf2.tidal65.coalescence_phase.v1",``tidalCoalescence),
  ("tf2.tidal65.reference_phase.v1",``tidalReference),
  ("tf2.tidal65.polarizations.v1",``tidalStrain),
  ("tf2.spinq.intrinsic_phase.v1",``quadIntrinsic),
  ("tf2.spinq.coalescence_phase.v1",``quadCoalescence),
  ("tf2.spinq.reference_phase.v1",``quadReference),
  ("tf2.spinq.polarizations.v1",``quadStrain),
  ("tf2.ecc.reference_phase.v1",``eccentricReference),("tf2.ecc.polarizations.v1",``eccentricStrain),
  ("tf2.ns35.paper_phase.v1",``circularPaperPhase),("tf2.hm.mode_phase.v1",``harmonicPhase),
  ("tf2.hm.polarizations.v1",``higherModes)]
end PhysicalTaylorAuthority
