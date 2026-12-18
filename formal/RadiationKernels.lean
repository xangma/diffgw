import ExistingAuthority

namespace RadiationKernels
open WaveformExpression ExistingAuthority
private abbrev x := Scalar.input
private def π := x "pi"
private def sqrt (v : Scalar) := Scalar.power v 1 2

private def quantities (stem : String) (value : Orbit Scalar) : List (String × Scalar) :=
  [(stem ++ "p",value.1),(stem ++ "e",value.2.1),(stem ++ "phase",value.2.2)]
private def orbit (stem : String) : Orbit Scalar :=
  (x (stem ++ "p"),x (stem ++ "e"),x (stem ++ "phase"))

/-- Record the inputs of the actual RK4 calls. Each later stage can then refer
    to the previous rates by name instead of duplicating their expression trees. -/
private def recordStage (state : Orbit Scalar) : StateM (Array (Orbit Scalar)) (Orbit Scalar) := do
  let previous ← get
  set (previous.push state)
  pure (orbit ("k" ++ toString previous.size ++ "_"))

private def orbitalKernels : List (String × Scalar) :=
  let start := orbit ""
  let rates := orbitRates (x "mass") (x "secondary") (fun e => sqrt (1-e^2))
    (fun p => Scalar.power p 3 2) start
  let (result,stages) := (orbitStages (x "dt") start recordStage).run #[]
  quantities "peters_" rates ++ quantities "rk_result_" result ++
    stages.toList.zipIdx.flatMap (fun (state,k) => quantities ("rk_stage_" ++ toString k ++ "_") state)

/-- Integral on one edge of the sampled-memory grid. Its two endpoint slopes
    need at most one neighboring sample on either side. Specializing the same
    integrator covers the first, last, interior and two-sample cases. -/
private def edge (size index : Nat) : Scalar :=
  let samples := (List.range size).map (fun j => (x ("t" ++ toString j),x ("y" ++ toString j)))
  let cumulative := integratedSampleFlux (fun v => v^2) samples
  cumulative[index+1]! - cumulative[index]!

private def h20 (flux : Scalar) := h20FromFlux sqrt (x "distance") π flux
private def memoryPlus (flux : Scalar) :=
  Radiation.memoryNumerator (x "distance") flux (.cos (x "inclination")) / (1344*π*Radiation.lightSpeed)

private def amplitude (difference : Scalar) : Scalar :=
  Radiation.triaxialNumerator (x "frequency") difference π / (x "distance"*Radiation.lightSpeed^4)
private def triaxial : Scalar := amplitude (x "inertiaDifference")
private def detectorStrain (h phase : Scalar) : Scalar :=
  Radiation.helicityNumerator h (x "cosIota") (x "fplus") (x "fcross") (.cos phase) (.sin phase) / 4

private abbrev PhaseLaw := Scalar → Scalar → Scalar → Scalar → Scalar → Scalar → Scalar → Scalar
private def spinPhase (phase : PhaseLaw) (dt delay : Scalar) :=
  phase dt delay (x "frequency") (x "f1") (x "f2") (x "origin") π

/-- JKS (gr-qc/9804014v1) Eqs. 1–6, 14, 18–24 at twice the rotation frequency.
    Use the same sidereal angle for the rotating vertex and both arm projections.
    For source derivatives the clock is evaluated once at fixed GPS time. The
    barycentric variant retains the higher delay powers in the cubic phase. -/
def h1SpinStrain (law : PhaseLaw) (h : Scalar) : Scalar :=
  let delay := DetectorAuthority.roemerDelayAt (x "gmst")
  let phase := spinPhase law (x "gps" - x "epoch") delay
  let (fp,fx) := DetectorAuthority.antenna
  let c := x "cosIota"
  h * ((1+c^2)/2 * fp * .cos phase + c * fx * .sin phase)

/-- Only physical source coordinates vary. Keeping the requests beside the
    kernels avoids exporting unused survey, clock and epoch derivatives. -/
def spinKernels : List (String × Scalar × List String) :=
  let laws : List (String × PhaseLaw) :=
    [("barycentric", Radiation.barycentricPhase), ("jks", Radiation.jksPhase)]
  let axes := ["ra","dec","frequency","f1","f2","cosIota","psi","origin"]
  let h := amplitude (x "ellipticity" * x "inertia")
  laws.flatMap fun (name,law) =>
    [("cw_h1_" ++ name ++ "_fixed_h0", h1SpinStrain law (x "h0"), axes ++ ["h0"]),
     ("cw_h1_" ++ name ++ "_triaxial", h1SpinStrain law h, axes ++ ["ellipticity","distance","inertia"])]

private def samplePolynomial : Scalar := x "linear"*x "time"+x "quadratic"*(x "time")^2
private def linearMemory : Scalar := h20 (((x "slopeRe")^2+(x "slopeIm")^2)*(x "time"-x "start"))

private def kernels : List (String × Scalar) := orbitalKernels ++ [
  ("memory_edge_two",edge 2 0),("memory_edge_first",edge 3 0),("memory_edge_last",edge 3 1),
  ("memory_edge_interior",edge 4 1),("memory_h20",h20 (x "flux")),
  ("memory_linear",linearMemory), ("sample_polynomial",samplePolynomial),
  ("memory_plus",memoryPlus (x "flux")),("memory_plus_from_h20",memoryPlus (x "h20" / h20 1)),
  ("cw_barycentric_phase",spinPhase Radiation.barycentricPhase (x "dt") (x "delay")),
  ("cw_jks_phase",spinPhase Radiation.jksPhase (x "dt") (x "delay")),
  ("cw_h0",triaxial), ("cw_strain",detectorStrain (x "h0") (x "phase")),
  ("cw_h1_fixed_h0",detectorStrain (x "h0") DetectorAuthority.delayPhase),
  ("cw_h1_triaxial",detectorStrain triaxial DetectorAuthority.delayPhase)] ++
    spinKernels.map (fun (name, strain, _) => (name, strain))

def expressions : Lean.Json := Lean.Json.mkObj <| kernels.map fun (k,v) => (k,v.json)
end RadiationKernels
