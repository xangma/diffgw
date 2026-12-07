import DetectorAuthority
import SourceCompositions

namespace KerrDerivatives
open WaveformExpression
private def x := Scalar.input

/-- Ruiz et al. (arXiv:0707.4654v3), Eq. (2.8), with the direct class's
    positive/mirror pair normalization. Mass is in seconds, distance in Mpc.
    Hold the selected QNM rates and its normalized angular projection fixed. -/
def pairAmplitude : Scalar :=
  .power 2 1 2 * SourceCompositions.kerrEnergy.bind fun name =>
    if name == "distance" then x "distance" * SourceCompositions.metresPerMpc / 299792458
    else x name

private def withEnergy (mode : Scalar) : Scalar :=
  mode.bind fun name => if name == "amplitude" then pairAmplitude else x name

private def modes : List (String × Scalar) := [
  ("kerr_pair_amplitude", pairAmplitude),
  ("kerr_pair_time", withEnergy (SourceCompositions.kerrTime true)),
  ("kerr_pair_time_before", withEnergy (SourceCompositions.kerrTime false)),
  ("kerr_pair_fourier", withEnergy SourceCompositions.kerrFourier)]

/-- Cook–Zalutskiy Eqs. 48–57. Use the Galerkin residual and unit Hermitian
    norm of the eigenvector. The matrix is holomorphic in c. Fix Im(c)
    when varying Re(c), and keep the chosen nonzero anchor real and positive. -/
def eigenTerm : Scalar :=
  DetectorAuthority.angularRowTerm DetectorAuthority.angularMatrix
    (x "eigenvalue") (x "diagonal") (x "coefficient")

def normTerm : Scalar := (x "re")^2 + (x "im")^2

/-- Cook–Zalutskiy Eqs. 4, 32, 39–43, 48–57. For a simple angular
    eigenvalue the real-c slope from the normalized eigenpair is its local
    holomorphic derivative. Thus dA = A_c dc also for complex dc. At a
    simple zero of the coupled radial residual, R_a + R_ω ω' = 0. -/
def oblateness : Scalar := x "a" * x "omega"
def angularChange : Scalar := x "angularC" * x "dc"
def implicitRootSlope {K : Type} [Neg K] [Div K] (r w : K) : K := -r / w
def rootSlope : Scalar := implicitRootSlope (x "residualSpin") (x "residualOmega")

open Lean.Grind in
theorem rootSlope_closes {K : Type} [Field K] (r w : K) (hw : w ≠ 0) :
    r + w * implicitRootSlope r w = 0 := by
  unfold implicitRootSlope
  grind

def expressions : Lean.Json := Lean.Json.mkObj <|
  (modes ++ [("kerr_eigen_term", eigenTerm), ("kerr_norm_term", normTerm),
    ("kerr_oblateness", oblateness), ("kerr_angular_change", angularChange),
    ("kerr_root_slope", rootSlope)]).map
    fun (name, expr) => (name, expr.json)

def requests : List (String × List String) :=
  (modes.map fun (name, _) => (name, ["distance", "energy"])) ++
  [("kerr_eigen_term", ["c", "coefficient", "eigenvalue"]), ("kerr_norm_term", ["re", "im"])]

/-- Angle partials hold the spheroidal expansion coefficients fixed. -/
def detectorRequests : List (String × List String) :=
  DetectorAuthority.sphericalModes.map fun (l,m) =>
    ("basis_" ++ toString l ++ toString m, ["theta", "phi"])

/-- The finite backward fraction starts with a constant zero tail. Propagate
    both physical directions through the five Heun coefficients and every
    recurrence step, keeping its natural-number index and depth fixed. -/
def radialDirections : List String :=
  ((List.range 5).map fun n => "radial_d" ++ toString n) ++ ["radial_step", "radial_finish"]

end KerrDerivatives
