import WaveformExpression

/-! Restricted TaylorF2, in geometric seconds. This finite expression language
lets Lean export the same definitions to an exact symbolic consumer. Every
numeric literal and fractional power is serialized without floating-point
evaluation. Inputs named "intrinsic" and "correction" are the corresponding
versioned phase components, evaluated at the specified frequency. -/
namespace TaylorCarrierAuthority

open WaveformExpression

private def x := Scalar.input
private def pi := x "pi"
private def imaginary := x "i"

/-- Arun et al., arXiv:0810.5336v1, Eqs. (6.13), (D1): n=0, k=2 with
    V=(πMf)^(1/3). Fourier conjugation fixes the cross sign below. -/
def amplitude : Scalar :=
  .power (5*x "eta"/24) 1 2 * .power pi (-2) 3 *
    .power (x "mass") 5 6 * .power (x "f") (-7) 6 / x "distance"

/-- Buonanno et al., 0907.0700v1, Eq. (3.18). The orbital phase parameter
    contributes twice its value. The two constant origins are the MIT
    project convention at 973399a5, torchwave/approximants/taylorf2.py. -/
def coalescencePhase : Scalar := x "intrinsic" + 2*pi*x "f"*x "tc" - 2*x "phic" - pi/4
def anchoredIntrinsic : Scalar := x "intrinsic" - x "atReference"
def referencePhase : Scalar := anchoredIntrinsic + 2*pi*x "f"*x "tc" - 2*x "phic" + 3*pi/4

def velocity : Scalar := .power (pi*x "mass"*x "f") 1 3

/-- Direct stationary-phase solution, Buonanno et al. Eq. (3.18). The
    independently derived energy/flux equations in TaylorF2Family test it. -/
def phi0 : Scalar := 1
def phi2 : Scalar := 3715/756 + 55*x "eta"/9
def phi3 : Scalar := -16*pi
def phi4 : Scalar := 10*(3058673/1016064 + 5429*x "eta"/1008 + 617*(x "eta")^2/144)
def phi5 : Scalar := pi*(38645/756 - 65*x "eta"/9)
def phi5Log : Scalar := 3*phi5
def phi6 : Scalar :=
  let e := x "eta"
  11583231236531/4694215680 - 640*pi^2/3 - 6848*x "gamma"/21 +
    (2255*pi^2/12-15737765635/3048192)*e + 76055*e^2/1728 - 127825*e^3/1296
def phi6Log : Scalar := -(6848/21)
def phi7 : Scalar := pi*(77096675/254016 + 378515*x "eta"/1512 - 74045*(x "eta")^2/756)

private def prefactor : Scalar := 3/(128*x "eta"*(x "v")^5)
def intrinsicPhase : Scalar :=
  let v := x "v"
  prefactor*(x "phi0" + x "phi2"*v^2 + x "phi3"*v^3 + x "phi4"*v^4 +
    (x "phi5"+x "phi5_log" * .log v)*v^5 + (x "phi6"+x "phi6_log" * .log (4*v))*v^6 + x "phi7"*v^7)
def paperPhase : Scalar :=
  x "intrinsic" - 9*x "phi5"* .log (.power 6 (-1) 2) / (128*x "eta")

/-- Selected coefficients in the 3/(128ηv⁵) bracket. An excluded term is
    exactly zero. The three corrections compose successively with the previous
    family. Spin inputs use Pratten Appendix A and Nagar Eqs. (46–47), tides
    use Wade Eq. (A26) and Damour Eqs. (B8–12), finite quadrupoles use
    Nagar Eqs. (50–52) and Dietrich Eqs. (26–27). -/
def spinCorrection : Scalar :=
  let v := x "v"
  prefactor*(x "SO3"*v^3 + x "SS4"*v^4 + (x "SO5" + x "SO5_log"* .log v)*v^5 +
    (x "SO6"+x "SS6")*v^6 + (x "SO7"+x "SS7"+x "SSS7")*v^7)
def tidalCorrection : Scalar :=
  let v := x "v"
  prefactor*(x "T10"*v^10 + x "T12"*v^12 + x "T13"*v^13)
def quadrupoleCorrection : Scalar :=
  let v := x "v"
  prefactor*(x "Q4"*v^4 + x "Q6"*v^6 + (x "Q7_tail"+x "Q7_cubic")*v^7)
def alignedIntrinsic : Scalar := x "background" + spinCorrection
def tidalIntrinsic : Scalar := x "background" + tidalCorrection
def quadrupoleIntrinsic : Scalar := x "background" + quadrupoleCorrection

/-- Leading quadrupole detector-independent polarizations in the project's
    Fourier-minus convention (Arun Eqs. (6.13), (D1)). -/
def carrier : Scalar := x "amplitude" * .exp (-imaginary*x "phase")
def polarizations : Scalar × Scalar :=
  let c := Scalar.cos (x "inclination")
  ((1+c*c)*carrier/2, -imaginary*c*carrier)

/-- Moore et al., 1605.00304v2 Eq. (6.26) contributes phase only in this
    low-eccentricity slice. Its fixed eccentricity epoch is distinct from the
    Fourier-phase anchoring frequency. -/
def eccentricPolarizations : Scalar × Scalar :=
  let shift := Scalar.exp (-imaginary*anchoredIntrinsic)
  (x "plus"*shift, x "cross"*shift)

/-- García-Quirós et al., 2001.10914v1 Eqs. (29), (34) for real leading modes.
    Evaluate the dominant phase at 2f/m before the constant phase conversion. -/
def harmonicFrequency : Scalar := 2*x "f"/x "m"
def modePhase : Scalar := x "m"*x "phase22"/2 + 3*pi/4*(1-x "m"/2)

/-- Geometry and positive-frequency sign from García-Quirós Eqs. (2), (4–9).
    The pair coefficients have their own Wigner-sum definitions. -/
def modeAmplitude : Scalar := .power (16*pi/5) 1 2 * x "amplitude22" * x "ratio"
def modePolarizations : Scalar × Scalar := (x "plusWeight"*carrier, x "crossWeight"*carrier)

/-- Schwarzschild circular geodesic at r=6M, f_m=m Ω/(2π) (G=c=1).
    The upper threshold is included by the project hard cutoff. -/
def modeCutoff : Scalar := x "m"/(2*pi*x "mass" * .power 6 3 2)

def expressions : Lean.Json := Lean.Json.mkObj <| [
  ("phi0", phi0), ("phi2", phi2), ("phi3", phi3), ("phi4", phi4), ("phi5", phi5),
  ("phi5_log", phi5Log), ("phi6", phi6), ("phi6_log", phi6Log), ("phi7", phi7),
  ("intrinsic_phase", intrinsicPhase), ("paper_phase", paperPhase), ("spin_correction", spinCorrection),
  ("tidal_correction", tidalCorrection), ("quadrupole_correction", quadrupoleCorrection),
  ("aligned_intrinsic", alignedIntrinsic), ("tidal_intrinsic", tidalIntrinsic), ("quadrupole_intrinsic", quadrupoleIntrinsic),
  ("amplitude", amplitude), ("coalescence_phase", coalescencePhase), ("reference_phase", referencePhase),
  ("anchored_intrinsic", anchoredIntrinsic), ("velocity", velocity),
  ("carrier", carrier), ("plus", polarizations.1), ("cross", polarizations.2),
  ("eccentric_plus", eccentricPolarizations.1), ("eccentric_cross", eccentricPolarizations.2),
  ("harmonic_frequency", harmonicFrequency), ("mode_phase", modePhase), ("mode_amplitude", modeAmplitude),
  ("mode_plus", modePolarizations.1), ("mode_cross", modePolarizations.2), ("mode_cutoff", modeCutoff)
  ].map fun (key, val) => (key, val.json)

def components : List (String × Lean.Name) := [
  ("tf2.ns35.phi0.v1", ``phi0), ("tf2.ns35.phi2.v1", ``phi2), ("tf2.ns35.phi3.v1", ``phi3),
  ("tf2.ns35.phi4.v1", ``phi4), ("tf2.ns35.phi5.v1", ``phi5), ("tf2.ns35.phi5_log.v1", ``phi5Log),
  ("tf2.ns35.phi6.v1", ``phi6), ("tf2.ns35.phi6_log.v1", ``phi6Log), ("tf2.ns35.phi7.v1", ``phi7),
  ("tf2.ns35.amplitude.v1", ``amplitude), ("tf2.hm.cutoff_frequency.v1", ``modeCutoff)]

end TaylorCarrierAuthority
