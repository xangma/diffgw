import PhenomHMCarrier

/-! Regression grids for the six London modes, preserving the published and
    runtime map transitions. Each join is sampled below, at and above it.
    Angle transport of the unprojected carrier follows the same London signed
    mode convention as the authority's harmonic projection, with azimuth zero
    in the API's raw returned modes. Jets include the full carrier and gauge. -/
open PhenomDAuthority PhenomHMCarrier PhenomXASHMAuthority
namespace PhenomHMTestGrid

def point (s : Source Float) (f : Float) (fr : Option Float) (inc : Float := 0.93) : Physical Float :=
  ⟨s,⟨f,100,inc,0.008,0.37,fr⟩,0.27⟩

def series (g : Gauge) (terms : List Mode) (orbit spa deriv : Bool) :=
  let z := hmSum orbit spa deriv g terms
  flat z ++ terms.flatMap (fun t =>
    let m := Float.ofInt t.m
    let baseAngle := m*(g.orbital-g.offset/2)-2*pi*g.frequency*g.time
    let a := baseAngle+(m/2-1)*((if orbit then 0 else g.legacyShift)+(if spa then 3*pi/4 else 0))
    let da := m*(g.dOrbital-g.dOffset/2)-2*pi*(g.dFrequency*g.time+g.frequency*g.dTime)+
              (m/2-1)*(if orbit then 0 else g.dLegacyShift)
    let h := mul (cis a) (if deriv then add t.dbase (scale da (timesI t.base)) else t.base)
    [h.1,h.2])

def geometry (s : Source Float) (c : Carrier Float) (assets : Assets) (map : Transition)
    (mode : Multipole) : Option (List Float) := do
  let (rd,_) ← modeQNM assets mode c.rem.spin (s.m1+s.m2) c.rem.mass
  let (a0,p0) := cutoffs map rd c.rd22
  let m := mode.order.toFloat
  let ac := [0.014,amplitudePeak c.rem.rd c.rem.damp
    (gamma2Fit c.coords.eta c.coords.chiPN) (gamma3Fit c.coords.eta c.coords.chiPN)]
  let pc := [0.018,c.rem.rd/2]
  let inverse (ph : Bool) (f0 g : Float) :=
    let left := 2*f0/m
    if g ≤ left then m*g/2 else if g ≤ c.rd22 then f0+(g-left)*(rd-f0)/(c.rd22-left)
    else if ph then g*rd/c.rd22 else g+rd-c.rd22
  let images := if mode == .m22 then ac++pc else ac.map (inverse false a0) ++ pc.map (inverse true p0)
  let joins := [a0,p0,rd] ++ images
  return ([0.005,0.035,0.12] ++ joins.flatMap (fun x => [x*0.999999,x,x*1.000001])).eraseDups.mergeSort

def jet (p : Physical Float) (axis : Nat) : Physical J :=
  let seed (n : Nat) (v : Float) : J := ⟨v,if n == axis then 1 else 0⟩
  let s := p.source
  let o := p.observer
  ⟨⟨seed 7 s.m1,frozen s.m2,frozen s.chi1,frozen s.chi2⟩,
   ⟨seed 0 o.frequency,seed 5 o.distance,seed 1 o.inclination,seed 4 o.tc,
    seed 3 o.phic,o.referenceHz.map (seed 6)⟩,seed 2 p.azimuth⟩

def options := [(false,false,0.93),(true,false,0.93),(false,true,0.93),
                (false,true,2.2),(true,true,0.93),(true,true,2.2)]
def output (id : String) (values : List Float) : IO Unit :=
  IO.println ("HM " ++ id ++ " " ++ String.intercalate " " (values.map (fun x => toString x.toBits.toNat)))

def one (assets : Assets) (s : Source Float) (caseIdx : Nat) : IO Unit := do
  let c ← match makeCarrier assets s (point s 55 none).observer with
    | some c => pure c | none => throw (IO.userError "missing HM grid carrier")
  let key := toString caseIdx ++ "."
  output (key++"secs") [c.mSec]
  for (ref,ri) in ([none,some 30,some 40] : List (Option Float)).zipIdx do
    let p := point s 55 ref
    let offset := (makeCarrier assets s p.observer).map Carrier.offset
    output (key++"offset."++toString ri) offset.toList
  for (trans,ti) in [Transition.london2018,.phenomDRuntime].zipIdx do
    for (ref,ri) in ([none,some 40] : List (Option Float)).zipIdx do
      let label := key++toString ti++"."++toString ri++"."
      for (modes,mi) in (allModes.map (fun m => [m]) ++ [allModes]).zipIdx do
        let grid := if let [mode] := modes then (geometry s c assets trans mode).getD []
                    else [0.005,0.035,0.12]
        output (label++toString mi++".grid") (grid.map (·/c.mSec))
        for (u,j) in grid.zipIdx do
          let f := u/c.mSec
          let p := point s f ref
          let some (g,ts) := prepare assets trans p.constant modes | throw (IO.userError "bad mode")
          for ((orbit,spa,angle),oi) in options.zipIdx do
            output (label++toString mi++"."++toString j++"."++toString oi)
              (series {g with inclination := angle} ts orbit spa false)
    if caseIdx == 0 then
      for (u,j) in ([0.005,0.035,0.12] : List Float).zipIdx do
        let p := point s (u/c.mSec) (some 40)
        for axis in List.range 6 do
          let some (g,ts) := prepare assets trans (jet p axis) allModes | throw (IO.userError "bad jet")
          for (spa,k) in [false,true].zipIdx do
            output ("smooth."++toString ti++"."++toString j++"."++toString k++"."++toString axis)
              (series g ts false spa true)
  for (ref,ri) in ([some 30,some 40] : List (Option Float)).zipIdx do
    for (f,j) in ([20,90,210] : List Float).zipIdx do
      let some (g,ts) := prepare assets .london2018 (point s f ref).constant allModes
        | throw (IO.userError "bad batch")
      for (spa,k) in [false,true].zipIdx do
        output (key++"batch."++toString ri++"."++toString j++"."++toString k) (series g ts true spa false)
      if caseIdx == 0 && ri == 1 then
        for (mode,mi) in ts.zipIdx do
          for (orb,oi) in [false,true].zipIdx do
            output ("spaMode."++toString mi++"."++toString j++"."++toString oi) (series g [mode] orb true false)
  if caseIdx == 0 then
    for (f,j) in ([20,100,400] : List Float).zipIdx do
      let p := point ⟨30,30,0.2,0.2⟩ f (some 40)
      let some (g,ts) := prepare assets .london2018 p.constant allModes
        | throw (IO.userError "bad symmetric binary")
      output ("symmetric."++toString j) (series g ts false false false)
    for axis in [6,7] do
      let some (g,ts) := prepare assets .london2018 (jet (point s 130 (some 40)) axis) allModes
        | throw (IO.userError "bad gauge jet")
      for (spa,k) in [false,true].zipIdx do
        output ("ref."++toString k++"."++toString axis) (series g ts true spa true)
end PhenomHMTestGrid
