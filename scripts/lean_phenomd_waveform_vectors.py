"""Physical PhenomD regression grids, with inherited empirical digits as supplied data.

Test vectors include the waveform, both complex polarizations and exact forward
jets of the binary64 Lean equations. The default published Lean instance still
uses Khan Table V and Husa's printed coefficients. Only this driver binds the
separately archived inherited decimal rows.
"""
from functools import lru_cache
import cmath
import math

from scripts.phenom_test_vectors import check, compare_values, read

MULTI_GRID_CASES = (
    (30., 30., 0., 0.), (45., 15., .45, -.25), (150., 1., .999, .999),
    (1000., 1., 1., 1.), (2000., 1., -1., -1.), (1000., 1., .9998, .9998),
    (2000., 1., -.999, -.999), (30., 30., .35, -.2), (40., 20., -.6, -.3),
)
# Physical remnant, native strain and first derivatives on the high.grid
# probes. The reference Mf is converted to Hz once, before seeding jets.
JOIN_REFERENCES = {
    (35., 28., .8, .4): .011,
    (40., 20., -.6, -.3): .024,
    (45., 15., .45, -.25): .024,
    (64., 8., -.8, .35): .090,
    (90., 5., .1, .45): .020,
}
CASES = MULTI_GRID_CASES + tuple(c for c in JOIN_REFERENCES if c not in MULTI_GRID_CASES)
HELD_GRID = (.010,.014-1e-6,.014+1e-6,.018-1e-6,.018+1e-6,.024,.045-1e-6,.045+1e-6,.070,.095,.150,.199,.201)
SMOOTH = (.012,.028,.080)


def _calibration_setup():
    from scripts import lean_phenomd_authority as authority
    from scripts.lean_phenomhm_carrier import _assets

    digits = read("phenomd_inherited_inputs")
    def row(v):
        return "#v[" + ",".join(map(str,v)) + "]"
    script = [authority._PRELUDE, _assets().split("def n61")[0],
              "def oldRow : Parameter → Vector Rat 11"]
    for p in authority.FITS:
        script.append(f"  | .{p} => {row(digits[p])}")
    script += ["def inherited : Calibration where", "  row := oldRow"]
    for name in ("spinEta","spinLinear","spinQuadratic","energyNS","energyNum","energyDen"):
        script.append(f"  {name} := {row(digits[name])}")
    script.append("local instance (priority := high) : Scalar Float := { binary64 with calibration := inherited }")
    return script


def _program():
    from scripts import lean_phenomd_authority as authority

    script = _calibration_setup()
    script += ["""def secs (s : Source Float) := (s.m1+s.m2)*132712440000000000000/(299792458.0^3)
def observer (s : Source Float) (u : Float) (anchor : Bool) (refMf : Float := 0.024) : Observer Float :=
  ⟨u/secs s,400,0.7,0.003,0.23,if anchor then some (refMf/secs s) else none⟩
def seeds (s : Source Float) : List (String × Source Float) :=
  let ratio := s.m1/s.m2
  let dm := (s.m1+s.m2)/((1+ratio)*(1+ratio))
  [("mass_ratio", ⟨dm,-dm,0,0⟩),("chi1",⟨0,0,1,0⟩),("chi2",⟨0,0,0,1⟩)]
def checkCase (idx : Nat) (s : Source Float) (heldGrid : List Float)
    (joinRef : Option Float) (joinsOnly : Bool) : IO Unit := do
  let rem ← match remnantQNM kerrData s with
    | some r => pure r | none => throw (IO.userError "missing QNM datum")
  let peak := amplitudePeak rem.rd rem.damp (gamma2Fit s.coords.eta s.coords.chiPN)
    (gamma3Fit s.coords.eta s.coords.chiPN)
  let joins := [0.014,peak,0.018,rem.rd/2]
  let key := toString idx ++ "."
  emit (key++"rem") [rem.mass,rem.spin,rem.rd,rem.damp,finalSpin s.coords.eta s.coords.spin]
  emit (key++"joins") joins
  if idx == 1 then
    -- For this 60-solar-mass binary the binary64 cutoff round-trips
    -- through Hz. Step by one representable frequency on each side.
    let edge := (observer s 0.2 false).frequency
    let hz := [Float.ofBits (edge.toBits-1), edge, Float.ofBits (edge.toBits+1)]
    emit (key++"cutoff.hz") hz
    for anchor in [false,true] do
      for (f,i) in hz.zipIdx do
        let o := {observer s 0.2 anchor with frequency := f}
        let label := key++"cutoff."++toString anchor++"."++toString i
        emit label (strain (waveform s o rem.rd rem.damp))
        if i != 1 then
          let df := intrinsicDerivative kerrData (liftSource s ⟨0,0,0,0⟩) (liftObs o 1 0 0 0 0)
          emit (label++".frequency_hz") (df.toList.flatMap strain)
    -- Stencils for a spin crossing a spline knot and a moving merger join.
    -- Both frequency and tangent come from the physical carrier.
    let samples : List (String × Source Float × Float × Source Float) :=
      [("knot", {s with chi1 := 0.4485}, 0.08, ⟨0,0,1,0⟩),
       ("join", s, peak+1e-7, ⟨0,0,0,1⟩)]
    for (tag,source,u,seed) in samples do
      let o := observer source u false
      let tangent := intrinsicDerivative kerrData (liftSource source seed) (liftObs o 0 0 0 0 0)
      emit (key++"stencil."++tag) (o.frequency :: tangent.toList.flatMap strain)
      emit (key++"frame.stencil."++tag) ((intrinsicWaveform kerrData source o).toList.map (·.phase))
  for (param,seed) in seeds s do
    emit (key++"drem."++param) (remSlopes (remnantQNM kerrData (liftSource s seed)))
  let near := [peak-0.0002,peak+0.0002,rem.rd/2-0.0002,rem.rd/2+0.0002]
  for (tag,grid) in [("held",heldGrid),("smooth",[0.012,0.028,0.080]),("near",near),
      ("high",[0.010,0.025,0.199,0.201] ++ joins.flatMap (fun u => [u-0.00001,u+0.00001]))] do
    if joinsOnly && tag != "high" then continue
    let physical := tag == "high" && joinRef.isSome
    emit (key++tag++".grid") grid
    for anchor in [false,true] do
      -- Gradients share the carrier rotation. These grids have no stored primal.
      if tag == "near" then
        emit (key++"frame.near."++toString anchor)
          (grid.map fun u => (waveform s (observer s u anchor) rem.rd rem.damp).phase)
      if tag == "smooth" && idx == 1 then
        emit (key++"frame.held."++toString anchor)
          (grid.map fun u => (waveform s (observer s u anchor) 0.09 0.014).phase)
      for (u,j) in grid.zipIdx do
        let o := if tag == "high" then observer s u anchor (joinRef.getD 0.024)
          else observer s u anchor
        let label := key++tag++"."++toString anchor++"."++toString j
        if tag == "held" then
          emit label (strain (waveform s o 0.09 0.014))
        else if tag != "near" then
          emit label (strain (waveform s o rem.rd rem.damp))
        if physical then
          let fixed := liftSource s ⟨0,0,0,0⟩
          let mass := liftSource s ⟨s.m1,s.m2,0,0⟩
          let obs := liftObs o 0 0 0 0 0
          emit (label++".mass_scale") ((intrinsicDerivative kerrData mass obs).toList.flatMap strain)
          emit (label++".frequency_hz") ((intrinsicDerivative kerrData fixed
            (liftObs o 1 0 0 0 0)).toList.flatMap strain)
          if anchor then
            let ref := {obs with referenceHz := o.referenceHz.map (fun f => ⟨f,1⟩)}
            emit (label++".reference_hz") ((intrinsicDerivative kerrData fixed ref).toList.flatMap strain)
        if tag == "smooth" || tag == "near" || physical then
          for (param,seed) in seeds s do
            emit (label++"."++param) ((intrinsicDerivative kerrData (liftSource s seed)
                (liftObs o 0 0 0 0 0)).toList.flatMap strain)
        if tag == "smooth" && idx == 1 then
          for (name,k) in ["frequency_hz","distance_mpc","inclination","tc","phic","mass_scale"].zipIdx do
            let bit (j : Nat) : Float := if j == k then 1 else 0
            let ds : Source Float := ⟨bit 5*s.m1,bit 5*s.m2,0,0⟩
            let dobs := liftObs o (bit 0) (bit 1) (bit 2) (bit 3) (bit 4)
            emit (label++".held."++name) (strain (polarizationDerivative (liftSource s ds) dobs 0.09 0.014))
#eval do"""]
    for idx, c in enumerate(CASES):
        fixed = "["+",".join(format(x,".17g") for x in HELD_GRID)+"]" if idx in (0,1) else "[]"
        ref = f"(some {JOIN_REFERENCES[c]})" if c in JOIN_REFERENCES else "none"
        script.append(f"  checkCase {idx} {authority._source(c)} {fixed} {ref} "
                      f"{str(c not in MULTI_GRID_CASES).lower()}")
    return "\n".join([*script,"end PhenomDProbe",""])


def _produce():
    from scripts import lean_phenomd_authority as authority

    return {k:list(v) for k,v in authority._compile_expectations(_program()).values.items()}


def _phase_location(parts):
    """Locate the primal phase that rotates this strain or physical tangent."""
    case, grid, *rest = parts
    if grid == "stencil":
        return f"{case}.frame.stencil.{rest[0]}", 0
    if grid not in {"held", "high", "smooth", "near", "cutoff"} or len(rest) < 2:
        return None
    anchored, index, *parameter = rest
    if grid == "near" or parameter[:1] == ["held"]:
        frame = "near" if grid == "near" else "held"
        return f"{case}.frame.{frame}.{anchored}", int(index)
    return ".".join(parts[:4]), 4


def compare_waveforms(stored, generated, name):
    """Compare quadratures at the same carrier phase on different binary64 libms."""
    if stored.keys() != generated.keys():
        raise ValueError(f"stale {name} keys")

    # Reference anchoring subtracts two large phases. Even a small anchored
    # phase inherits the rounding scale of the unwrapped coalescence phase.
    scales = {}
    for label, row in stored.items():
        parts = label.split(".")
        if len(parts) == 4 and parts[1] in {"held", "smooth", "high"} and parts[2] == "false":
            case = parts[0]
            scales[case] = max(scales.get(case, 0.), abs(row[4]))
    for label, expected in stored.items():
        actual = generated[label]
        parts = label.split(".")
        location = _phase_location(parts)
        if location is not None:
            source, index = location
            offset = 1 if parts[1] == "stencil" else 0
            if len(expected) != offset + 5 or len(actual) != offset + 5:
                raise ValueError(f"stale {name}.{label} shape")
            delta = generated[source][index] - stored[source][index]
            # Darwin/arm64 and Linux/x86_64 differ by up to three ULPs of the
            # unwrapped scale for q=2000. Bound the allowed common rotation
            # independently of the strict comparison of each real component.
            if not abs(delta) <= max(5e-12, 4 * math.ulp(scales[parts[0]])):
                raise ValueError(f"stale {name}.{label} carrier phase difference: {delta!r} rad")
            if delta:
                rot = cmath.rect(1., delta)  # h = A exp(-i psi), including its derivatives.
                actual = actual.copy()
                for i in (offset, offset + 2):
                    z = complex(*actual[i:i+2]) * rot
                    actual[i:i+2] = [z.real, z.imag]
        compare_values(expected, actual, f"{name}.{label}")


def check_vectors(*, write=False):
    check("phenomd_waveforms", _produce, write, compare=compare_waveforms)


@lru_cache(maxsize=1)
def records():
    return read("phenomd_waveforms")


def datum(case, label):
    return records()[f"{CASES.index(tuple(case))}.{label}"]


def strain(case, grid, u, convention, parameter=None):
    nodes = datum(case, grid+".grid")
    index = min(range(len(nodes)), key=lambda i: abs(u-nodes[i]))
    if abs(u-nodes[index]) > 2e-13:
        raise KeyError(f"Mf {u} outside validated {grid} grid")
    label = grid + "." + str(convention=="reference_frequency").lower() + "." + str(index)
    terms = datum(case, label + ("."+parameter if parameter else ""))
    return complex(*terms[:2]), complex(*terms[2:4]), terms[4]
