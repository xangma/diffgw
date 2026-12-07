import Lean

/-! Independent, executable binary64 equations. Run
    PYTHONPATH=src python -m scripts.lean_xas_hm_authority
with the repository's pinned Lean toolchain. Numerical agreement has a declared
tolerance. Float evaluation is not a real-arithmetic proof or a fit calibration.

Pratten et al. https://arxiv.org/html/2001.11412v1, Secs. II, V–VII, App. A.
Equation numbers below refer to the HTML revision. Frequency in the model
equations is dimensionless Mf. Source spin labels follow m1 ≥ m2.
In the pinned PDF, HTML (52),(59),(84),(90),(96) are (5.7),(5.14),(6.19),
(7.6),(7.12). The amplitude and phase coefficients are PDF (A1)–(A8) and
(A11)–(A20). All fits, QNM frequencies and their jets are supplied data.
Intrinsic branches use positive frequency and η, with nonzero denominators.
Stationary-peak comparison uses 0 < λ < 1 and positive damping width.
Tangents apply inside smooth branches and off hard support boundaries.
The explicitly marked carrier choices are the MIT diffGW conventions in
docs/math/imrphenomxas.md and docs/math/imrphenomhm-waveform.md.
-/
namespace PhenomXASHMAuthority

abbrev F := Float
local instance : HPow F Nat F := ⟨fun x n => x.pow n.toFloat⟩
abbrev V (n : Nat) := Vector F n
def pi : F := 4 * Float.atan 1
def gammaE : F := 0.5772156649015328606065120900824

def series (v : F) (coeffs : V n) := coeffs.toList.foldr (fun c higher => c + v*higher) 0

/- Pratten (119)–(126). Group paired body contributions using δ ↦ −δ when
   exchanging the two bodies. This includes all printed spin-body terms. -/
def ampPNCoefficients (e d x y : F) : V 7 := Id.run do
  let so3 (δ : F) := (27/16)*(1+δ) - (11/12)*e
  let ss4 (δ : F) := (-81/64)*(1+δ-2*e)
  let cubic5 (δ : F) := 3/16*(1-3*e+(1-e)*δ)
  let so5 (δ : F) := 287213/32256 - 15569/1344*e - 2227/2016*e^2 +
    δ*(287213/32256 - 2083/8064*e)
  let ss6 (δ : F) := -49039/14336 + 158633/64512*e + 163199/16128*e^2 -
    δ*(141359/32256*e + 49039/14336)
  return #v[1, 0, -323/224 + 451/168*e, x*so3 d + y*so3 (-d),
    105271/24192*e^2 - 1975055/338688*e - 27312085/8128512 -
      47/16*e*x*y + x^2*ss4 d + y^2*ss4 (-d),
    x^3*cubic5 d + y^3*cubic5 (-d) + x*so5 d + y*so5 (-d) + 85*pi*(4*e-1)/64,
    -177520268561/8583708672 + (545384828789/5007163392 - 205*pi^2/48)*e -
      3248849057/178827264*e^2 + 34473079/6386688*e^3 +
      pi*((x+y)*(5*e/3-17/12) - 17*d*(x-y)/12) +
      x*y*(-133249/8064*e^2-319321/32256*e) + x^2*ss6 d + y^2*ss6 (-d)]

def ampPN (f e d x y : F) := series ((pi*f).pow (1/3)) (ampPNCoefficients e d x y)

/-- Pratten (68). Residual of the full normalized inspiral amplitude above PN. -/
def ampResidual (f : F) (ρ : V 3) := let v := (pi*f).pow (1/3); v^7 * series v ρ

def ampPseudoPN (f e d x y : F) (ρ : V 3) := ampPN f e d x y + ampResidual f ρ

/-- Pratten (52),(70). The paper uses MECO. The carrier supplies its Eq. (52)
    transition instead. The three fitting constraints apply to the PN residual. -/
def ampCollocation (meco isco : F) (carrier : Bool) (ρ : V 3) : V 3 × V 3 :=
  let t := if carrier then meco+(isco-meco)/4 else meco
  let nodes : V 3 := #v[t/2,3*t/4,t]
  (nodes, nodes.map (ampResidual · ρ))

/-- Pratten (84). -/
def ringAmp (f rd damp σ lam a : F) :=
  let w := σ*damp
  let z := (f-rd)/w
  a*Float.exp (-lam*z)/(w*(1+z^2))

/-- Frequency-dependent physical amplitude with the constant normalization
    divided out, used to fix the carrier quartic at either join (67)–(72). -/
def boundaryAmplitude (f shape : F) := f.pow (-7/6)*shape

/-- (59) as printed. The stationary maximum of (84) solves λz²+2z+λ=0. -/
def peakPrinted (rd damp σ lam : F) := (rd + σ*damp*((1-lam).sqrt-1)/lam).abs
def peakStationary (rd damp σ lam : F) := rd - σ*damp*lam/(1+(1-lam^2).sqrt)

/- Pratten (129)–(138), symmetric and antisymmetric spins s,a. The core
   3.5PN series and optional 4PN spin-orbit tail have independent entries. -/
def phasePNCoefficients (f e d s a : F) : V 8 := Id.run do
  let L := (pi*f).log
  let c5 := (1+L)*(d*a*(-140*e/9-732985/2268) +
    s*(340/9*e^2+24260/81*e-732985/2268) + pi*(38645/756-65*e/9))
  let c6 := 11583231236531/4694215680 - 6848/21*gammaE - 13696/21*Float.log 2 -
    640/3*pi^2 + e*(2255/12*pi^2-15737765635/3048192) + 76055/1728*e^2 -
    127825/1296*e^3 - 6848/63*L + s*a*d*(75515/144-8225/18*e) +
    pi*(2270/3*d*a+(2270/3-520*e)*s) +
    a^2*(-480*e^2-263245/252*e+75515/288) + s^2*(1255/9*e^2-232415/504*e+75515/288)
  let c7 := pi*(-74045/756*e^2+378515/1512*e+77096675/254016) +
    d*a*(-1985/48*e^2+26804935/6048*e-25150083775/3048192) +
    s*(-1140*pi*d*a + 5345/36*e^3 + (80*e^2-7270*e+14585/8)*a^2 -
      1042165/3024*e^2+10566655595/762048*e-25150083775/3048192) +
    d*a^3*(14585/24-2380*e) + s^2*(a*d*(14585/8-215/2*e)+pi*(40*e-570)) +
    s^3*(100/3*e^2-475/6*e+14585/24) + pi*(2240*e-570)*a^2
  return #v[1, 0, 55*e/9+3715/756, (113*d*a+(113-76*e)*s)/3-16*pi,
    -405/4*d*a*s+(200*e-405/8)*a^2+(5/2*e-405/8)*s^2 +
      15293365/508032+27145/504*e+3085/72*e^2, c5, c6, c7]

def phasePN (f e d s a : F) :=
  let v := (pi*f).pow (1/3)
  3*series v (phasePNCoefficients f e d s a)/(128*e*v^5) - pi/4

def spinTail (f e d s a : F) :=
  let v := (pi*f).pow (1/3)
  let c8 := pi*(1-(pi*f).log)*(d*a*(233915/168-99185/252*e) +
    s*(19655/189*e^2-3970375/2268*e+233915/168))
  3*c8*v^3/(128*e)

/-- Default four fitted terms in Pratten (85), plus the integration constant. -/
def phasePseudoPN (f e : F) (σ : V 5) :=
  let v := f.pow (1/3)
  (σ[0]+f*(σ[1]+(0.75 : F)*σ[2]*v+(0.6 : F)*σ[3]*v^2+σ[4]*f/2))/e

/-- The printed (88) omits the lower offset of the two inner nodes. The
    carrier restores it and scales its fitted derivative basis by −5/(128π^(5/3)). -/
def inspCollocation (meco : F) (carrier : Bool) (a : V 4) : V 4 × V 4 :=
  let low := 0.0026
  let high := 1.02*meco
  let off := if carrier then low else 0
  let width := high-low
  let nodes : V 4 := #v[low,off+width/4,off+3*width/4,high]
  (nodes, nodes.map fun f => series (f.pow (1/3)) a)

def sigmaFitScale (a : F) := -5*a/(128*pi.pow (5/3))

/-- Solve (85) and its frequency derivative for the two free affine terms,
    given the PN and intermediate phase value and slope at the common join. -/
def inspJoin (f e pn dp mid dm : F) (s : V 3) : V 2 :=
  let v := f.pow (1/3)
  let linear := e*(dm-dp)-s[0]*v-s[1]*v^2-s[2]*f
  #v[e*(mid-pn-phasePseudoPN f e #v[0,linear,s[0],s[1],s[2]]),linear]

/-- Pratten (96), and its primitive with zero integration constant. -/
def ringPhase (f e rd damp a : F) (c : V 5) : V 2 :=
  let z := (f-rd)/damp
  #v[(c[0]+c[1]*f.pow (-1/3)+c[2]/f^2+c[3]/f^4+c[4]*a/(damp^2*(1+z^2)))/e,
     (c[0]*f+1.5*c[1]*f.pow (2/3)-c[2]/f-c[3]/(3.0*f^3)+c[4]*a/damp*z.atan)/e]

def ringPhaseGrid (low rd damp : F) : V 5 :=
  let high := rd+5*damp/4
  let w := high-low
  #v[low,low+(1-1/Float.sqrt 2)*w/2,low+w/2,rd,high]

def ringPhaseCollocation (nodes : V 5) (rd damp a : F) (c : V 5) :=
  nodes.map fun f => (ringPhase f 1 rd damp a c)[0]

/-- The carrier stores differences between the five ringdown data and v4. -/
def ringFitValues (v4 d12 d24 d34 d54 : F) : V 5 :=
  #v[v4+d24+d12,v4+d24,v4+d34,v4,v4+d54]

/-- Pratten (90) gives a negative Lorentzian. The native intermediate
    derivative and its corresponding integral choose the positive sign. -/
def intermediate (sgn f e rd damp ca : F) (b : V 5) : V 2 :=
  let z := (f-rd)/(2*damp)
  #v[(series (1/f) b + sgn*ca/(damp^2*(1+z^2)))/e,
     (b[0]*f+b[1]*f.log-b[2]/f-b[3]/(2.0*f^2)-b[4]/(3.0*f^3)+sgn*2*ca/damp*z.atan)/e]

def printedIntermediate := intermediate (-1)
def carrierIntermediate := intermediate 1

def intermediateGrid (low high : F) : V 5 :=
  let w := high-low
  #v[low,low+w*(1-1/Float.sqrt 2)/2,low+w/2,low+w*(1+1/Float.sqrt 2)/2,high]

def intermediateCollocation (nodes : V 5) (carrier : Bool) (rd damp ca : F) (b : V 5) :=
  nodes.map fun f => (intermediate (if carrier then 1 else -1) f 1 rd damp ca b)[0]

/-- Pratten (93)–(95). The central three intermediate values combine the
    differences relative to the ringdown anchor with an independent fit at v2. -/
def intermediateFitValues (rd4 delta2 direct2 delta3 d43 : F) : V 3 :=
  let v3 := rd4+delta3
  #v[(3*(rd4+delta2)+direct2)/4,v3,v3+d43]

/- Pratten (14)–(16),(66)–(67). Real/imaginary coordinates preserve both
   cross-polarization and Fourier signs. C=299792458 m/s, AU=149597870700 m
   and pc=648000 AU/π are the SI/IAU conventions used by the public API. -/
abbrev C := F × F
abbrev Pol := C × C
def add (a b : C) : C := (a.1+b.1,a.2+b.2)
def scale (s : F) (a : C) : C := (s*a.1,s*a.2)
def mul (a b : C) : C := (a.1*b.1-a.2*b.2,a.1*b.2+a.2*b.1)
def cis (x : F) : C := (x.cos,x.sin)
def timesI (a : C) : C := (-a.2,a.1)
def flat (p : Pol) := [p.1.1,p.1.2,p.2.1,p.2.2]

def branch (u lo hi : F) : Nat := if u ≤ lo then 0 else if u ≤ hi then 1 else 2
def masked (f : F) : Bool := f ≤ 0
def maskWaveform (f : F) (h : Pol) (psi : F) : List F :=
  if masked f then [0,0,0,0,0] else flat h ++ [psi]
def spaScale (f m dist e : F) :=
  let dsec := dist*1000000*648000*149597870700/(pi*299792458)
  (5*e/24).sqrt*m.pow (5/6)/(pi.pow (2/3)*f.pow (7/6)*dsec)

def phaseAdapter (raw : F) (reference : Option (F × F)) (f shift tc phic : F) :=
  let (refPhase, refHz) := reference.getD (0,0)
  raw-refPhase+shift*(f-refHz)+2*pi*f*tc-2*phic+3*pi/4

def project (z : C) (i : F) : Pol :=
  let c := i.cos
  (scale ((1+c*c)/2) z, scale (-c) (timesI z))

def polarizations (amp psi i : F) := project (scale amp (cis (-psi))) i

/-- Product and chain rule of A exp(-iψ) and of the inclination multipliers. -/
def polTangent (A ψ i dA dψ di : F) : Pol :=
  let z := cis (-ψ)
  let h := scale A z
  let p := project (mul z (dA,-A*dψ)) i
  (add p.1 (scale (-i.cos*i.sin*di) h), add p.2 (scale (i.sin*di) (timesI h)))

inductive Extrinsic | distance | time | orbital | inclination
def extrinsic (which : Extrinsic) (f dist A ψ i : F) :=
  match which with
  | .distance => polTangent A ψ i (-A/dist) 0 0
  | .time => polTangent A ψ i 0 (2*pi*f) 0
  | .orbital => polTangent A ψ i 0 (-2) 0
  | .inclination => polTangent A ψ i 0 0 1

def frequencyTangent (f m e dist shape shapeSlope phaseSlope shift tc ψ i : F) :=
  let norm := spaScale f m dist e
  polTangent (norm*shape) ψ i (norm*(m*shapeSlope-7*shape/(6*f))) (m*phaseSlope+shift+2*pi*tc) 0

/-- Under M↦kM, f↦f/k, f_ref↦f_ref/k, t_c↦k t_c at fixed q/spins and
    distance, Mf and the complete phase are invariant. The Fourier strain
    scales by k², with the fitted dimensionful time shift scaling by k. -/
def massScaling (k m shift : F) (h : Pol) (psi : F) : List F :=
  [k*m,k*shift] ++ flat (scale (k*k) h.1,scale (k*k) h.2) ++ [psi]

def massTangent (f fref m e dist shape shapeSlope phaseSlope refSlope shift ψ i : F) : Pol × F :=
  let norm := spaScale f m dist e
  let dψ := m*(f*phaseSlope-fref*refSlope)+shift*(f-fref)
  (polTangent (norm*shape) ψ i (norm*(5*shape/6+m*f*shapeSlope)) dψ 0,dψ)

/-- Fixed physical f,M,D,i,t_c,φ_c and f_ref. dshape,draw,dref include all
    coefficient, collocation, QNM and angular-spin dependence of each selected
    smooth branch. These are explicitly supplied fit jets, not fit predictions. -/
def intrinsicTangent (f fref m e dist shape ψ i de dshape draw dref dshift : F) : Pol × F :=
  let norm := spaScale f m dist e
  let dψ := draw-dref+dshift*(f-fref)
  (polTangent (norm*shape) ψ i (norm*(dshape+shape*de/(2*e))) dψ 0,dψ)

/-- Central directional differences of the independent branch expressions at
    three supplied fit samples. The analytic product rule transports their jets. -/
def sampleIntrinsic (h f fref m dist i tc phic : F)
    (η amp raw ref shift : V 3) : List F :=
  let d (v : V 3) := (v[2]-v[0])/(2*h)
  let ψ := phaseAdapter raw[1] (some (ref[1],fref)) f shift[1] tc phic
  let (pol, dp) := intrinsicTangent f fref m η[1] dist amp[1] ψ i (d η) (d amp) (d raw) (d ref) (d shift)
  flat pol ++ [dp]

/- London https://arxiv.org/html/1708.00404v4 (1),(2),(8);
   García-Quirós https://arxiv.org/html/2001.10914v2 (2),(4)–(9),(14).
   Projection below expands the spin −2 harmonic with the factorial Wigner
   small-d sum. The native carrier is (−1)^ℓ times the paper carrier, with
   azimuth reversed. These two conventions act on the whole projected pair.
   The real harmonic and its inclination derivative are evaluated together. -/
def fact (n : Int) : F := (List.range n.toNat).foldl (fun a k => a*(k+1).toFloat) 1
def parity (k : Int) : F := if k%2 == 0 then 1 else -1
def powNat (x : F) (n : Int) := x.pow n.toNat.toFloat
def harmonic (ell m : Int) (i : F) : F × F := Id.run do
  let norm := (((2*Float.ofInt ell+1)/(4*pi))*fact (ell+2)*fact (ell-2)*fact (ell+m)*fact (ell-m)).sqrt
  let c := (i/2).cos
  let s := (i/2).sin
  let mut y := 0.0
  let mut dy := 0.0
  for k0 in List.range (ell+3).toNat do
    let k := Int.ofNat k0
    if ell+2-k ≥ 0 && m-2+k ≥ 0 && ell-m-k ≥ 0 then
      let p := 2*ell+2-m-2*k
      let q := m-2+2*k
      let b := parity (m-2+k)*norm/(fact (ell+2-k)*fact k*fact (m-2+k)*fact (ell-m-k))
      y := y+b*powNat c p*powNat s q
      dy := dy + b/2*(Float.ofInt q*powNat c (p+1)*powNat s (q-1) -
        Float.ofInt p*powNat c (p-1)*powNat s (q+1))
  return (y,dy)

structure Mode where
  ell : Int
  m : Int
  /-- Zero-reference London positive-frequency mode and its total tangent. -/
  base : C
  dbase : C

/-- C(r)=π/4−φ_D(r)+s r. Valid below the mapped carrier cutoff. -/
def referenceOffset (phase slope r : F) := pi/4-phase+slope*r
def covariance (m : Int) (phase slope r : F) (z : C) :=
  mul (cis (-Float.ofInt m*referenceOffset phase slope r/2)) z

/- Boyle https://arxiv.org/abs/1904.04831v2 App. C (C21)–(C24);
   Blanchet et al. https://arxiv.org/abs/0802.1249v3 (9.3)–(9.4).
   The project's SPA/SXS gauge combines the SXS leading-mode sign with the
   π/4 stationary-phase term and anchors m=2, yielding 3π(m/2−1)/4.
   Continuing this phase factor beyond inspiral is a project convention. -/
structure Gauge where
  frequency : F
  time : F
  orbital : F
  offset : F
  legacyShift : F
  inclination : F
  azimuth : F
  dFrequency : F := 0
  dTime : F := 0
  dOrbital : F := 0
  dOffset : F := 0
  dLegacyShift : F := 0
  dInclination : F := 0
  dAzimuth : F := 0

/-- Sum García-Quirós's two helicity coefficients multiplied by each signed
    complex carrier. Differentiate the carrier, harmonic and all shift factors. -/
def hmSum (orbital spa derivative : Bool) (g : Gauge) (modes : List Mode) : Pol := Id.run do
  let mut plus : C := (0,0)
  let mut cross : C := (0,0)
  for mode in modes do
    let m := Float.ofInt mode.m
    let shift := if orbital then 0 else g.legacyShift
    let dShift := if orbital then 0 else g.dLegacyShift
    let angle := m*(g.orbital+g.azimuth-g.offset/2)-2*pi*g.frequency*g.time +
      (m/2-1)*(shift + (if spa then 3*pi/4 else 0))
    let dAngle := m*(g.dOrbital+g.dAzimuth-g.dOffset/2) -
      2*pi*(g.dFrequency*g.time+g.frequency*g.dTime) + (m/2-1)*dShift
    let h := mul (cis angle) mode.base
    let dh := mul (cis angle) (add mode.dbase (scale dAngle (timesI mode.base)))
    let (ym,dym) := harmonic mode.ell (-mode.m) g.inclination
    let (yp,dyp) := harmonic mode.ell mode.m g.inclination
    let sign := parity mode.ell
    let weight (a da : F) := if derivative then add (scale a dh) (scale (da*g.dInclination) h) else scale a h
    plus := add plus (weight ((sign*ym+yp)/2) ((sign*dym+dyp)/2))
    cross := add cross (timesI (weight ((sign*ym-yp)/2) ((sign*dym-dyp)/2)))
  return (plus,cross)

def legacyDerivatives := hmSum false false true
def orbitalPolarizations := hmSum true false false
def orbitalDerivatives := hmSum true false true
def spaPolarizations (orbital : Bool) := hmSum orbital true false
def spaDerivatives (orbital : Bool) := hmSum orbital true true

/-- Conditional projection kernels also exercised separately from the physical HM carrier. -/
def projectionKernels : List (String × Lean.Name) := [
  ("hm.waveform.independent_published_derivatives.v1", ``PhenomXASHMAuthority.legacyDerivatives),
  ("hm.waveform.orbital_reference.polarizations.v1", ``PhenomXASHMAuthority.orbitalPolarizations),
  ("hm.waveform.orbital_reference.derivatives.v1", ``PhenomXASHMAuthority.orbitalDerivatives),
  ("hm.waveform.orbital_reference.covariance.v1", ``PhenomXASHMAuthority.covariance),
  ("hm.waveform.spa_sxs.polarizations.v1", ``PhenomXASHMAuthority.spaPolarizations),
  ("hm.waveform.spa_sxs.derivatives.v1", ``PhenomXASHMAuthority.spaDerivatives)]

def components : List (String × Lean.Name) := [
  ("phenomxas.amp.inspiral.pn.v1", ``PhenomXASHMAuthority.ampPN),
  ("phenomxas.amp.inspiral.pseudo_pn.v1", ``PhenomXASHMAuthority.ampPseudoPN),
  ("phenomxas.amp.inspiral.collocation.v1", ``PhenomXASHMAuthority.ampCollocation),
  ("phenomxas.amp.ringdown.lorentzian.v1", ``PhenomXASHMAuthority.ringAmp),
  ("phenomxas.amp.ringdown.peak_printed.v1", ``PhenomXASHMAuthority.peakPrinted),
  ("phenomxas.amp.ringdown.peak_stationary.v1", ``PhenomXASHMAuthority.peakStationary),
  ("phenomxas.phase.ringdown.ansatz.v1", ``PhenomXASHMAuthority.ringPhase),
  ("phenomxas.phase.ringdown.collocation.v1", ``PhenomXASHMAuthority.ringPhaseCollocation),
  ("phenomxas.phase.intermediate.printed.v1", ``PhenomXASHMAuthority.printedIntermediate),
  ("phenomxas.phase.intermediate.collocation.v1", ``PhenomXASHMAuthority.intermediateCollocation),
  ("phenomxas.phase.intermediate.carrier_sign.v1", ``PhenomXASHMAuthority.carrierIntermediate),
  ("phenomxas.phase.inspiral.pn.v1", ``PhenomXASHMAuthority.phasePN),
  ("phenomxas.phase.inspiral.spin_tail_4pn.v1", ``PhenomXASHMAuthority.spinTail),
  ("phenomxas.phase.inspiral.pseudo_pn.v1", ``PhenomXASHMAuthority.phasePseudoPN),
  ("phenomxas.phase.inspiral.collocation.v1", ``PhenomXASHMAuthority.inspCollocation),
  ("phenomxas.phase.inspiral.join.v1", ``PhenomXASHMAuthority.inspJoin),
  ("phenomxas.waveform.branch_selection.v1", ``PhenomXASHMAuthority.branch),
  ("phenomxas.waveform.physical_scale.v1", ``PhenomXASHMAuthority.spaScale),
  ("phenomxas.waveform.phase_adapter.v1", ``PhenomXASHMAuthority.phaseAdapter),
  ("phenomxas.waveform.polarizations.v1", ``PhenomXASHMAuthority.polarizations),
  ("phenomxas.waveform.nonpositive_mask.v1", ``PhenomXASHMAuthority.maskWaveform),
  ("phenomxas.waveform.extrinsic_derivatives.v1", ``PhenomXASHMAuthority.extrinsic),
  ("phenomxas.waveform.frequency_derivatives.v1", ``PhenomXASHMAuthority.frequencyTangent),
  ("phenomxas.waveform.mass_scaling.v1", ``PhenomXASHMAuthority.massScaling),
  ("phenomxas.waveform.mass_derivatives.v1", ``PhenomXASHMAuthority.massTangent),
  ("phenomxas.waveform.intrinsic_composition_derivatives.v1", ``PhenomXASHMAuthority.intrinsicTangent)
]

end PhenomXASHMAuthority
