import PhenomHMCarrier

/-! Smooth derivatives of the London maps and restored ringdown phase, and
    the physical mode/ratio grids used by diffGW's component regression tests.
    The synthetic polynomial isolates phase matching from carrier calibration. -/
open PhenomDAuthority PhenomHMCarrier PhenomXASHMAuthority
namespace PhenomHMComponentGrid

def emit (key : String) (terms : List Float) : IO Unit :=
  IO.println ("HM "++key++" "++String.intercalate " " (terms.map (fun x => toString x.toBits.toNat)))
def flatC (z : Float × Float) := [z.1,z.2]
def tag (i : Nat) (kind : String) := toString i++"."++kind

def four (values : Vector Float 4) (fn : Vector J 4 → J) : List Float :=
  (List.range 4).map (fun axis => (fn (Vector.ofFn (fun i => ⟨values[i],if i.val == axis then 1 else 0⟩))).slope)
def synth (mode : Multipole) (rd : Float) (k : Nat) : IO Unit := do
  let m := mode.order.toFloat
  let rd22 := 0.05
  for (phase,ph) in [false,true].zipIdx do
    let f0 := (if phase then 0.014 else 0.018)*rd/rd22
    let h := 1e-8
    let xs := [f0/2,f0-h,f0,f0+h,(f0+rd)/2,rd-h,rd,rd+h,rd*1.3]
    let label := tag k ("map."++toString ph)
    emit label (xs.map (fun x => mapped phase m x f0 rd rd22))
    emit (label++".slopes") ([f0/2,(f0+rd)/2,rd*1.3].map (fun x =>
      (mapped phase (frozen m) (⟨x,1⟩ : J) (frozen f0) (frozen rd) (frozen rd22)).slope))
    if mode == .m33 then
      for (f,j) in ([0.01,0.02,0.04,0.08,0.10] : List Float).zipIdx do
        emit ("params."++toString ph++"."++toString j)
          (four #v[f,0.02,0.08,0.05] (fun v => mapped phase (frozen m) v[0] v[1] v[2] v[3]))
    if phase && mode != .m22 then
      let raw (y : Float) := (1+y)*(1+y)
      emit (tag k "offset") (xs.map (fun x => transferPhase mode x f0 rd rd22 raw))
      -- transferJoinSlopes identifies both one-sided limits with the
      -- carrier tangent at the common mapped frequency.
      let rawJet (y : J) := (frozen 1.0+y)*(frozen 1.0+y)
      emit (tag k "joinSlopes") ([2*f0/m,rd22].map (fun y => (rawJet ⟨y,1⟩).slope))
      for (x,j) in [f0/2,(f0+rd)/2,rd*1.3].zipIdx do
        emit (tag k ("offset."++toString j)) (four #v[x,f0,rd,rd22] (fun v =>
          transferPhase mode v[0] v[1] v[2] v[3] rawJet))

def ring (idx : Nat) (c : Vector Float 9) : IO Unit := do
  let fn (f a4 : J) := attachedRing (frozen c[0]) a4 (frozen c[2]) (frozen c[3]) (frozen c[4])
    (frozen c[5]) (frozen c[6]) (frozen c[7]) (frozen c[8]) f
  let j := c[7]/2
  let near := j+1e-4
  -- The C¹ remainder just above the join subtracts two O(1) arctangents
  -- per width. Evaluate their difference as the angle between (w,d)
  -- and (w,d+h) to check the original, cancellation-prone carrier value.
  let h := near-j
  let d := j-c[2]*c[7]
  let remainder (w : Float) :=
    Float.atan2 (h*w) (w*w+d*(d+h)) - h*w/(w*w+d*d)
  let r := c[3]/c[4]
  let scale := c[1]/c[0]
  let stable := scale*(r*remainder (c[8]*r*c[6]/c[5]) - remainder c[8])
  -- One binary64 ulp per original angle, each in [-π/2,π/2].
  let budget := 2*2.220446049250313e-16*scale.abs*(1+r)
  unless ((fn (frozen near) (frozen c[1])).val-stable).abs ≤ budget do
    throw (IO.userError ("unstable C1 ringdown residual at "++tag idx "ring"))
  let grid := [j*0.8,j,near,c[2]*c[7],j*1.7,j*3]
  emit (tag idx "ring") (grid.map (fun f => (fn (frozen f) (frozen c[1])).val))
  emit (tag idx "ringSlope") [(fn ⟨j*1.7,1⟩ (frozen c[1])).slope,
    (fn (frozen (j*1.7)) ⟨c[1],1⟩).slope,(fn ⟨j+1e-6,1⟩ (frozen c[1])).slope]
  -- The inclusive branch supplies the left derivative. The next
  -- representable positive frequency exercises the attached right branch.
  emit (tag idx "ringJoin") ([j,Float.ofBits (j.toBits+1)].map (fun f =>
    (fn ⟨f,1⟩ (frozen c[1])).slope))

def weights (mode : Multipole) (id : String) (i az : Float) : IO Unit := do
  let g : Gauge := { frequency := 0,time := 0,orbital := 0,offset := 0,
                      legacyShift := 0,inclination := i,azimuth := az }
  let t : Mode := ⟨mode.ell,mode.order,(1,0),(0,0)⟩
  emit id (flat (hmSum false false false g [t]))

def physical [Scalar Float] (assets : Assets) (s : Source Float) (idx : Nat) : IO Unit := do
  let zero : Observer Float := ⟨50,100,0,0,0,none⟩
  let c ← match makeCarrier assets s zero with
    | some r => pure r
    | none => throw (IO.userError "missing physical HM carrier")
  let fixed := (⟨s,zero,0⟩ : Physical Float).constant
  let some tangentCarrier := makeCarrier assets fixed.source fixed.observer
    | throw (IO.userError "missing physical HM tangent carrier")
  for (mode,mi) in allModes.zipIdx do
    let m := mode.order.toFloat
    let some (rd,damp) := modeQNM assets mode c.rem.spin (s.m1+s.m2) c.rem.mass
      | throw (IO.userError "missing N61 mode")
    for (variant,vi) in [Transition.london2018,.phenomDRuntime].zipIdx do
      let (a,p) := cutoffs variant rd c.rd22
      let key := toString idx++"."++toString mi++"."++toString vi++"."
      let h := 1e-7
      let xs := [a/2,a-h,a,a+h,(a+rd)/2,rd-h,rd,rd+h,rd*1.1]
      emit (key++"poles") [rd,c.rd22,a,p]
      emit (key++"betaGrid") xs
      emit (key++"betaMap") (xs.map (fun f => mapped false m f a rd c.rd22))
      let symmetric := s.m1 == s.m2 && s.chi1 == s.chi2 && mode.order % 2 == 1
      -- The physical unprojected odd carrier vanishes by body exchange. At
      -- this exact symmetry point the raw envelope quotient would be 0/0.
      let beta (f : Float) := if symmetric then some 0 else
        amplitudeRatio mode c.coords f (mapped false m f a rd c.rd22)
      emit (key++"beta") (xs.filterMap beta)
      let jet := (⟨frozen s.m1,frozen s.m2,frozen s.chi1,frozen s.chi2⟩ : Source J).coords
      let betaPrime (f : Float) :=
        let x : J := ⟨f,1⟩
        let g := mapped false (frozen m) x (frozen a) (frozen rd) (frozen c.rd22)
        if symmetric then some 0 else (amplitudeRatio mode jet x g).map Jet.slope
      let above (x : Float) := Float.ofBits (x.toBits+1)
      emit (key++"betaSlopes") ([a,above a,rd,above rd].filterMap betaPrime)
      if idx == 0 || idx == 3 then
        let step := 1e-6
        let maps := ([a/2,p/2,(max a p+rd)/2,rd*1.1] ++ [a,p,rd].flatMap
          (fun v => [v-step,v,v+step])).eraseDups.mergeSort
        emit (key++"mapGrid") maps
        for (isPhase,which) in [false,true].zipIdx do
          let join := if isPhase then p else a
          emit (key++"map."++toString which) (maps.map (fun x => mapped isPhase m x join rd c.rd22))
          emit (key++"mapSlope."++toString which) ([join/2,(join+rd)/2,rd*1.3].map (fun x =>
            (mapped isPhase (frozen m) (⟨x,1⟩ : J) (frozen join) (frozen rd) (frozen c.rd22)).slope))
        if mode != .m22 then
          let y := 2*p/m
          let mid := p+(c.rem.rd/2-y)*(rd-p)/(c.rd22-y)
          let phaseGrid := [0.7*p,p-h,p,p+h,(p+mid)/2,mid-h,mid,mid+h,(mid+rd)/2,rd-h,rd,rd+h,rd*1.08]
          emit (key++"phaseGrid") phaseGrid
          emit (key++"phase") (phaseGrid.map (fun f => modePhase c mode f p rd damp))
          -- A one-sided secant of width h approximates the derivative at
          -- its midpoint to second order. Probe each smooth side of all
          -- three joins without differentiating a difference of phases.
          let probes := [p,mid,rd].flatMap (fun f => [f-h/2,f+h/2])
          emit (key++"phaseSlopes") (probes.map (fun f =>
            (modePhase tangentCarrier mode ⟨f,1⟩ (frozen p) (frozen rd) (frozen damp)).slope))
      if idx == 0 then
        let grid := [0.6*min a p,a-h,a,a+h,p-h,p,p+h,(max a p+rd)/2,rd-h,rd,rd+h,1.1*rd]
        emit (key++"modeGrid") grid
        for (ref,ri) in ([none,some 40] : List (Option Float)).zipIdx do
          let src ← match makeCarrier assets s { zero with referenceHz := ref } with
            | some r => pure r
            | none => throw (IO.userError "missing finite-reference carrier")
          let raw (u : Float) := (unprojected assets variant s src mode u).map (fun z =>
            let angle := m*0.37-2*pi*u/src.mSec*0.008+(m/2-1)*src.legacyShift
            mul (cis angle) z)
          emit (key++"mode."++toString ri) ((grid.filterMap raw).flatMap flatC)
end PhenomHMComponentGrid
