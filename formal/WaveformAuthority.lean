import PhysicalTaylorAuthority
import PhenomHMCarrier
import RadiationKernels
import ExpressionDerivative
import KerrDerivatives

namespace WaveformAuthority
/-- Each identifier points to an elaborated declaration in the standalone
    specification. Quotation resolves names when Lean builds the module. -/
def components : List (String × Lean.Name) :=
  PhysicalTaylorAuthority.components ++ TaylorCarrierAuthority.components ++ EccentricAuthority.components ++
  DetectorAuthority.components ++ ExistingAuthority.components ++
  [("cw.direct_h1.spindown.v1",``RadiationKernels.h1SpinStrain)] ++
  PhenomDAuthority.components ++ PhenomXASHMAuthority.components ++ PhenomHMCarrier.components

def partials (group : Lean.Json) (requests : List (String × List String)) :
    Except String (List (String × Lean.Json)) :=
  requests.mapM fun (name, params) => do
    let tree ← group.getObjVal? name
    let gradients ← params.mapM fun p => do
      return (p, ← ExpressionDerivative.derivative p tree)
    return (name, Lean.Json.mkObj gradients)

def directions (group : Lean.Json) (names : List String) :
    Except String (List (String × Lean.Json)) :=
  names.mapM fun name => do
    return (name, ← ExpressionDerivative.directional (← group.getObjVal? name))

/-- These lists drive both the production export and the optional coverage
proof. The two H1 responses and delay depend on a floor-valued clock. -/
def sourcePartials : List (String × List String) := [
    ("xas_den4",["f"]), ("xas_quartic",["f"]), ("xas_carrier",["f","c0"]), ("xas_quintic",["f"]),
    ("ppe_amplitude_chirp",["f","alpha","chirpMass","a"]), ("ppe_amplitude",["alpha"]),
    ("ppe_phase",["f","beta"]), ("ppe_multiplier",["mass1","mass2","alpha","a","beta","n","d0","wavelength"]),
    ("dispersion_at",["f","wavelength"]), ("dispersion_variation",["dz"]),
    ("cosmology_mean_0",["redshift"]), ("cosmology_mean_m2",["redshift"])]
def radiationPartials : List (String × List String) := [
    ("peters_p",["p"]), ("peters_e",["p","e"]), ("cw_h0",["frequency"]),
    ("cw_barycentric_phase",["frequency","f1","f2"]), ("cw_jks_phase",["frequency","f1","f2"]),
    ("memory_linear",["slopeRe","distance"]), ("memory_plus_from_h20",["inclination"]),
    ("sample_polynomial",["quadratic"])] ++
  RadiationKernels.spinKernels.map (fun (name, _, axes) => (name, axes))
def h1Partials : List (String × List String) := [("cw_h1_fixed_h0",["frequency","origin"]), ("cw_h1_triaxial",["frequency","origin"])]
def detectorPartials : List (String × List String) := [("cw_delay_phase",["frequency"])]

def spinDirections := ["kerr_oblateness"]
def momentDirections : List String :=
  let modes := (List.range 8).flatMap fun j =>
    ["bessel_arg","difference","shear","trace"].map fun field => "emri_" ++ field ++ "_" ++ toString (j+1)
  ["emri_plus","emri_cross"] ++ modes

def kernelDirections : List String :=
  let fields := ["p","e","phase"]
  let stages := (List.range 4).flatMap fun j => fields.map fun name => "rk_stage_" ++ toString j ++ "_" ++ name
  stages ++ fields.map ("peters_" ++ ·) ++
    fields.map ("rk_result_" ++ ·) ++ ["memory_h20"] ++
    ["two","first","interior","last"].map ("memory_edge_" ++ ·)

def exportJson : Except String Lean.Json := do
  let source ← partials SourceCompositions.expressions sourcePartials
  let radiation ← partials RadiationKernels.expressions (radiationPartials ++ h1Partials)
  let detector ← partials DetectorAuthority.expressions detectorPartials
  let kerr ← partials KerrDerivatives.expressions KerrDerivatives.requests
  let kerrAngles ← partials DetectorAuthority.expressions KerrDerivatives.detectorRequests
  let kerrSpin ← directions KerrDerivatives.expressions spinDirections
  let kerrRadial ← directions DetectorAuthority.expressions KerrDerivatives.radialDirections
  let moments ← directions SourceCompositions.expressions momentDirections
  let kernels ← directions RadiationKernels.expressions kernelDirections
  return Lean.Json.mkObj [
  ("schema_version",1),
  ("components", Lean.toJson <| components.map fun (id,decl) =>
    [id, decl.toString, "formal/" ++ decl.getRoot.toString ++ ".lean"]),
  ("expression_groups",Lean.Json.arr #[TaylorCarrierAuthority.expressions,EccentricAuthority.expressions,
      DetectorAuthority.expressions,SourceCompositions.expressions,RadiationKernels.expressions,KerrDerivatives.expressions]),
  ("partials", Lean.Json.mkObj (source ++ radiation ++ detector ++ kerr ++ kerrAngles)),
  ("directions", Lean.Json.mkObj (moments ++ kernels ++ kerrSpin ++ kerrRadial)),
  ("h1_survey", Lean.Json.mkObj <| DetectorAuthority.h1Survey.map fun (k,v) => (k, Lean.toJson v))]
end WaveformAuthority
