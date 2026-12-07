"""Lean inputs/values for D amplitude, phase, remnant and QNM unit-level grids."""
from functools import lru_cache
from scripts.phenom_test_vectors import check, read

CASES = ((30.,30.,0.,0.), (45.,15.,.45,-.25), (60.,15.,.99,.99),
         (75.,25.,.8,.6), (15.,45.,-.25,.45),(150.,1.,.999,.999),(1000.,1.,1.,1.))
SPINS = (-.7312,-.1234,.1234,.7312,-.999,-.998,-.9941,-.994,.994,.9941,.998,.999,-.9971,.9971)


def _produce():
    from scripts import lean_phenomd_authority as authority
    from scripts.lean_phenomd_waveform_vectors import _calibration_setup
    s = _calibration_setup()
    s += ["""def seriesProbe (id : String) (s : Source Float) : IO Unit := do
  let tag := fun (k : String) => id++"."++k
  let c := s.coords
  let jet := (liftSource s ⟨0,0,0,0⟩).coords
  let rd : Float := 0.09
  let damp : Float := 0.014
  let get (p : Parameter) := fit p c.eta c.chiPN
  let g1 := get .gamma1
  let g2 := get .gamma2
  let g3 := get .gamma3
  let left : Float := 0.014
  let peak := amplitudePeak rd damp g2 g3
  let il := amplitudeInspiral jet ⟨left,1⟩
  let mr := amplitudeMR (⟨peak,1⟩ : Jet Float) (frozen rd) (frozen damp) (frozen g1) (frozen g2) (frozen g3)
  emit (tag "coords") [c.eta,c.delta,c.chiS,c.chiA,c.chiPN]
  emit (tag "ampPN") (amplitudePN c).toList
  emit (tag "phasePN") (phasePNCoefficients c).toList
  emit (tag "boundary") [left,peak,il.val,get .v2,mr.val,il.slope,mr.slope]
  let middle := [0.0,0.2,0.5,0.8,1.0].map (fun t => left+t*(peak-left))
  emit (tag "quartic") (middle.map (fun u => collocation u left peak il.val (get .v2) mr.val il.slope mr.slope))
  let ampGrid := [0.010,left-1e-7,left,left+1e-7,left+0.2*(peak-left),left+0.7*(peak-left),
                  peak-1e-7,peak,peak+1e-7,peak+0.008,0.12]
  let amp (u : Float) := amplitude c rd damp u * u.pow (-7/6)
  emit (tag "ampGrid") ampGrid
  emit (tag "ampNormalized") (ampGrid.map (fun u => amp u / amp 0.010))
  let us := [0.010,left+0.4*(peak-left),peak+0.010]
  emit (tag "ampTangentGrid") us
  emit (tag "ampSlopes") (us.map (fun u =>
    let x : Jet Float := ⟨u,1⟩
    (amplitude jet (frozen rd) (frozen damp) x * Scalar.powQ x (-7/6)).slope / amp 0.010))
  let p1 : Float := 0.018
  let p2 := rd/2
  let phased := fun (u : Float) (ref : Option Float) =>
    phaseAdapter (phase c rd damp u) u (peakGauge c rd damp) 0 0 0
       (ref.map (fun r => (r,phase c rd damp r)))
  let phaseGrid := [0.01,p1-1e-7,p1,p1+1e-7,(p1+p2)/2,p2-1e-7,p2,p2+1e-7,0.07,0.10]
  emit (tag "phaseGrid") phaseGrid
  emit (tag "phase") (phaseGrid.map (phased · none))
  emit (tag "phaseRef") ([0.01,0.024,0.045,0.08].map (phased · (some 0.024)))
  let sec := (s.m1+s.m2)*132712440000000000000/299792458.0^3
  emit (tag "phaseSlopes") ([0.012,0.028,0.08].map (fun u =>
    let dp := phase jet (frozen rd) (frozen damp) ⟨u,sec⟩
    dp.slope-peakGauge c rd damp*sec))
  let rem := remnantQNM kerrData s
  emit (tag "rem") (rems rem)
  emit (tag "rawRem") [finalSpin c.eta c.spin,radiated c.eta c.spinHat]
  emit (tag "published") [@finalSpin Float binary64 c.eta c.spin,@radiated Float binary64 c.eta c.spinHat]
  emit (tag "remSlope") (remSlopes (remnantQNM kerrData (liftSource s ⟨0,0,1,0⟩)))
"""]
    for fit in authority.FITS:
        s.append(f'  emit (tag "{fit}") [get .{fit}]')
    s.append("#eval do")
    for i,c in enumerate(CASES):
        s.append(f'  seriesProbe "{i}" {authority._source(c)}')
    for i,spin in enumerate(SPINS):
        s += [f"  let a : Jet Float := ⟨{spin},1⟩",f'  emit "qnm.{i}" ((cyclicQNM kerrData a).toList.flatMap (fun (p : Jet Float × Jet Float) => [p.1.val,p.2.val,p.1.slope,p.2.slope]))']
    src = "\n".join([*s,"end PhenomDProbe",""])
    return {k:list(v) for k,v in authority._compile_expectations(src).values.items()}


def check_vectors(*, write=False):
    check("phenomd_components", _produce, write)


@lru_cache(maxsize=1)
def records():
    return read("phenomd_components")


def datum(case, name):
    return records()[f"{CASES.index(tuple(case))}.{name}"]


def qnm_at(spin):
    return records()[f"qnm.{SPINS.index(spin)}"]
