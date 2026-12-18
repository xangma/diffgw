import WaveformExpression

namespace SourceCompositions
open WaveformExpression
private def x := Scalar.input
private def π := x "pi"

/-- Pratten et al. (2001.11412v1), Eqs. 67, 71–72. Physical frequencies
    and the supplied collocation polynomial share the same coordinate. -/
def xasNewtonian : Scalar := x "k" * .power (x "f") (-7) 6
def xasPolynomial (degree : Nat) : Scalar :=
  let t := (x "f"-x "lo")/(x "hi"-x "lo")
  (List.range (degree+1)).foldr (fun j z => x ("c" ++ toString j) + t*z) 0
def xasQuartic : Scalar := xasNewtonian / xasPolynomial 4
def xasCarrier : Scalar := x "k" / xasPolynomial 4
def xasQuintic : Scalar := xasNewtonian / xasPolynomial 5

/-- Barack & Cutler (gr-qc/0310125v3), Eqs. 7–10. J is the cylindrical
    Bessel function of signed integer order. The first harmonic uses J₋₁.
    The catalog's maximum harmonic N is between two and eight. -/
structure Moments where
  difference : Scalar
  shear : Scalar
  trace : Scalar

def besselArgument (n : Nat) : Scalar := .integer n * x "ecc"

/-- DLMF 10.6.1, second identity. Valid for integer orders including zero
    and at zero argument. The two inputs are the neighboring Bessel values. -/
def besselTangent : Scalar := (x "previous"-x "next")/2 * x "argumentTangent"

def momentsAt (n : Nat) (besselAtArgument : Int → Scalar) : Moments :=
  let k := Scalar.integer n
  let e := x "ecc"
  let j := fun (offset : Int) => besselAtArgument ((n : Int)+offset)
  let a := x "mu"*(1-e^2)/x "p"
  let cp := Scalar.cos (k*x "phase")
  let sp := Scalar.sin (k*x "phase")
  ⟨-a*cp*(k*(j (-2)-j 2+2*e*(j 1-j (-1)))+2*j 0),
   -a*k* .power (1-e^2) 1 2*sp*(j (-2)+j 2-2*j 0), 2*a*cp*j 0⟩

def moments (n : Nat) (bessel : Int → Scalar → Scalar) : Moments :=
  momentsAt n (fun j => bessel j (besselArgument n))

def harmonics (highest : Nat) (bessel : Int → Scalar → Scalar) : Moments :=
  (List.range highest).foldl (fun z k =>
    let v := moments (k+1) bessel
    ⟨z.difference+v.difference,z.shear+v.shear,z.trace+v.trace⟩) ⟨0,0,0⟩

def projectMoments (v : Moments) : Scalar × Scalar :=
  let u := Scalar.cos (x "inclination")
  let c := Scalar.cos (2*x "periapsis")
  let s := Scalar.sin (2*x "periapsis")
  (((1-u^2)*v.trace-(1+u^2)*(c*v.difference-s*v.shear))/x "distance",
   2*u*(s*v.difference+c*v.shear)/x "distance")

def observer (highest : Nat) (bessel : Int → Scalar → Scalar) : Scalar × Scalar :=
  projectMoments (harmonics highest bessel)

/-- Ruiz et al. 0707.4654v3 Eq. (2.8). Positive amplitude of a single
    unit-normalized mode after integrating its energy flux to infinity. -/
def kerrEnergy : Scalar :=
  .power (32*π*x "energy"*x "mass"*x "decay"/((x "decay")^2+(x "omega")^2)) 1 2 / x "distance"

/-- Real causal oscillator and its Fourier-minus poles, including onset.
    One angular projection is supplied for each of the two polarizations.
    The second complex numerator is the conjugate of the first one. -/
def kerrTime (afterOnset : Bool) : Scalar :=
  if afterOnset then
    let u := x "time"-x "onset"
    x "amplitude"* .exp (-x "decay"*u) *
      (x "projectionRe"* .cos (x "omega"*u)-x "projectionIm"* .sin (x "omega"*u))
  else 0
def kerrFourier : Scalar :=
  let w := 2*π*x "f"
  let i := x "i"
  let p := x "projectionRe" + i*x "projectionIm"
  let m := x "projectionRe" - i*x "projectionIm"
  x "amplitude"* .exp (-i*w*x "onset")*
    (p/(x "decay"+i*(w-x "omega"))+m/(x "decay"+i*(w+x "omega")))/2
def causalMode (afterOnset : Bool) : Scalar × Scalar := (kerrTime afterOnset,kerrFourier)

/-- Yunes–Pretorius (0909.3328v2), Eq. 1, and the MIT project SI conversions
    at 973399a5. Positive f,m₁,m₂. Arbitrary real exponents use exp(z log u). -/
def solarSeconds : Scalar := (66743/10^15)*(19884098706980507*10^14)/(299792458^3 : Scalar)
def chirpMass : Scalar := .power (x "mass1"*x "mass2") 3 5 / .power (x "mass1"+x "mass2") 1 5
def chirpUAt (mass : Scalar) : Scalar := π*x "f"*solarSeconds*mass
def chirpU : Scalar := chirpUAt chirpMass
def amplitudeAt (mass : Scalar) : Scalar := 1+x "alpha"* .exp (x "a"* .log (chirpUAt mass))
def ppeAmplitude : Scalar := amplitudeAt chirpMass
def ppePhase : Scalar := x "beta"* .exp (x "n"* .log chirpU/3)

/-- Mirshekari–Yunes–Will (1110.2720v2), Eqs. 15–16,28–30. -/
def metresPerMpc : Scalar := 3085677581491367*10^7
def inverseHubble (t : Scalar) : Scalar := .power (x "matter"*(1+t)^3+x "lambda") (-1) 2
def gravitonKernel (t : Scalar) : Scalar := inverseHubble t/(1+t)^2
/-- For t = zu, cancel the common factor z in the luminosity-distance ratio. -/
def meanKernel (k : Scalar → Scalar) (u : Scalar) := k (x "redshift"*u)
def directDistance (integral : Scalar) : Scalar :=
  (1+x "redshift")*299792458*metresPerMpc*integral/(1000*x "h0")
def distanceFromLuminosity (i2 i0 : Scalar) : Scalar := x "distanceMpc"*metresPerMpc*i2/i0
def dispersionAt (distance : Scalar) : Scalar :=
  (-π)*distance*299792458/((x "wavelength")^2*(1+x "redshift")*x "f")

/-- First-order variation of the luminosity-distance form of the dispersion.
    i2 and i0 are the averages ∫₀¹ K(zu) du, including their limits at z=0.
    Their z derivatives are the integrals of the differentiated kernels. -/
def dispersionVariation : Scalar :=
  let dz := x "dz"
  let distance := distanceFromLuminosity (x "i2"+dz*x "di2") (x "i0"+dz*x "di0")
  (dispersionAt distance).bind (fun key => if key == "redshift" then x key+dz else x key)
def dispersion (fromLuminosity : Bool) (integral : (Scalar → Scalar) → Scalar → Scalar → Scalar) : Scalar :=
  if fromLuminosity then
    let mean := fun k => integral (meanKernel k) 0 1
    dispersionAt (distanceFromLuminosity (mean gravitonKernel) (mean inverseHubble))
  else dispersionAt (directDistance (integral gravitonKernel 0 (x "redshift")))

-- Check both kernels and bounds in the registered expression. At z = 0
-- these unit-interval means coincide and are positive for E(0) > 0.
example (integral : (Scalar → Scalar) → Scalar → Scalar → Scalar) :
    dispersion true integral = dispersionAt (distanceFromLuminosity
      (integral (fun u => gravitonKernel (x "redshift"*u)) 0 1)
      (integral (fun u => inverseHubble (x "redshift"*u)) 0 1)) := rfl

/-- Negative-Fourier-phase convention used by the versioned ppE wrapper. -/
def ppeMultiplier := ppeAmplitude * .exp (-(x "i")*(ppePhase+dispersionAt (x "d0")))

private def emriKernels : List (String × Scalar) :=
  let projected := projectMoments ⟨x "difference",x "shear",x "trace"⟩
  [("emri_plus",projected.1),("emri_cross",projected.2)] ++
    (List.range 8).flatMap fun index =>
      let n := index+1
      let v := momentsAt n (fun j => x ("J" ++ toString j))
      [("emri_bessel_arg_",besselArgument n),("emri_difference_",v.difference),
       ("emri_shear_",v.shear),("emri_trace_",v.trace)].map fun (key,expr) => (key ++ toString n,expr)

def expressions : Lean.Json := Lean.Json.mkObj <| (emriKernels ++ [
  ("xas_newtonian",xasNewtonian),("xas_den4",xasPolynomial 4),("xas_den5",xasPolynomial 5),
  ("xas_quartic",xasQuartic),("xas_carrier",xasCarrier),("xas_quintic",xasQuintic),
  ("kerr_energy",kerrEnergy),("kerr_time",kerrTime true),("kerr_time_before",kerrTime false),
  ("kerr_fourier",kerrFourier),
  ("solar_seconds",solarSeconds),("metres_per_mpc",metresPerMpc),("chirp_mass",chirpMass),("ppe_u",chirpU),
  ("bessel_tangent",besselTangent),
  ("ppe_amplitude",ppeAmplitude),("ppe_amplitude_chirp",amplitudeAt (x "chirpMass")),
  ("ppe_phase",ppePhase),("ppe_multiplier",ppeMultiplier),("dispersion_variation",dispersionVariation),
  ("dispersion_at",dispersionAt (x "d0")),("cosmology_integrand_0",inverseHubble (x "t")),
  ("cosmology_integrand_m2",gravitonKernel (x "t")),
  ("cosmology_mean_0",meanKernel inverseHubble (x "u")),
  ("cosmology_mean_m2",meanKernel gravitonKernel (x "u")),
  ("distance_direct",directDistance (x "integral")),
  ("distance_from_luminosity",distanceFromLuminosity (x "i2") (x "i0"))
  ]).map fun (k,v) => (k,v.json)

/-- Physical inputs shared by the Taylor test oracle and its verification.
    Component masses are in solar masses and distance is in Mpc. -/
def taylorPhysicalRows : List (String × Scalar) :=
  let mass := x "mass1" + x "mass2"
  [("phase_sum", x "base" + x "correction"),
   ("mass_seconds", mass * solarSeconds),
   ("distance_seconds", x "distance" * metresPerMpc / 299792458),
   ("signed_delta", (x "mass1" - x "mass2") / mass),
   ("symmetric_eta", x "mass1" * x "mass2" / mass^2)]

def taylorPhysicalExpressions : Lean.Json :=
  Lean.Json.mkObj (taylorPhysicalRows.map fun (k, v) => (k, v.json))

end SourceCompositions
