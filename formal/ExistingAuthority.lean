import Lean
import TaylorF2Family
import PhenomFamilies
import Radiation
import SourceCompositions
import DetectorAuthority

namespace ExistingAuthority
open Lean.Grind TaylorF2Family
variable {K : Type} [Field K]

/-- Extract the individual terms of the independently transcribed Kerr spin
    phase in Pratten Appendix A. Even/odd powers and the single logarithm
    uniquely select its four coefficients. -/
def SS4 (δ a b : K) : K := (spinThrough25PN 1 δ a b 0 + spinThrough25PN (-1) δ a b 0)/2
def SO5 (δ a b : K) : K := spinThrough25PN 1 δ a b (1/3) - spinThrough25PN 1 δ a b 0
def SO3 (δ a b : K) : K := spinThrough25PN 1 δ a b 0 - SS4 δ a b - SO5 δ a b
def SO5_log (δ a b : K) : K := 3*SO5 δ a b
def SO6 (δ a b π : K) : K := nagar6Phase true 1 δ a b π
def SS6 (δ a b π : K) : K := nagar6Phase false 1 δ a b π
def SO7 (δ a b : K) : K := nagarSO7Phase 1 δ a b
def SS7 (δ a b π : K) : K := spinSquaredPhase7 1 δ a b π
def SSS7 (δ a b : K) : K := marsatCubicPhase 1 δ a b
def T10 (δ a b π : K) : K := tidalBracket 10 1 δ a b π
def T12 (δ a b π : K) : K := tidalBracket 12 1 δ a b π
def T13 (δ a b π : K) : K := tidalBracket 13 1 δ a b π
def lambda_tilde (δ a b : K) : K := (effectiveTides δ a b).1
def delta_lambda_tilde (δ a b : K) : K := (effectiveTides δ a b).2
private def finite (k : Nat) (δ a b ca cb π : K) : K :=
  let w := massSpins δ a b
  (128/3)*nagarFinite k δ ((ca-1)*w.1^2) ((cb-1)*w.2^2) π
def Q4 (δ a b ca cb π : K) : K := finite 4 δ a b ca cb π
def Q6 (δ a b ca cb π : K) : K := finite 6 δ a b ca cb π
def Q7_tail (δ a b ca cb π : K) : K := finite 7 δ a b ca cb π
def Q7_cubic (δ a b ca cb : K) : K := finiteQuadrupolePhase7 1 δ a b ca cb 0

/-- Mishra's mode ratios at observed f, including the stationary-phase
    frequency conversion. Projection laws use the finite Wigner sum. -/
private def ratio (l m : Nat) (v δ r₂ r₃ r₅ r₇ : K) : K :=
  let s := harmonicPrefactor m r₂ r₃
  s.1*mishraMode l m δ (harmonicVelocity m r₂ r₃ v) r₂ r₃ r₅ r₇/s.2
def ratio21 (v δ a b c d : K) : K := ratio 2 1 v δ a b c d
def projection21 (c s plus cross : K) : Prop := projectionLaw 2 1 c s plus cross
def ratio22 (v δ a b c d : K) : K := ratio 2 2 v δ a b c d
def projection22 (c s plus cross : K) : Prop := projectionLaw 2 2 c s plus cross
def ratio31 (v δ a b c d : K) : K := ratio 3 1 v δ a b c d
def projection31 (c s plus cross : K) : Prop := projectionLaw 3 1 c s plus cross
def ratio32 (v δ a b c d : K) : K := ratio 3 2 v δ a b c d
def projection32 (c s plus cross : K) : Prop := projectionLaw 3 2 c s plus cross
def ratio33 (v δ a b c d : K) : K := ratio 3 3 v δ a b c d
def projection33 (c s plus cross : K) : Prop := projectionLaw 3 3 c s plus cross
def ratio42 (v δ a b c d : K) : K := ratio 4 2 v δ a b c d
def projection42 (c s plus cross : K) : Prop := projectionLaw 4 2 c s plus cross
def ratio43 (v δ a b c d : K) : K := ratio 4 3 v δ a b c d
def projection43 (c s plus cross : K) : Prop := projectionLaw 4 3 c s plus cross
def ratio44 (v δ a b c d : K) : K := ratio 4 4 v δ a b c d
def projection44 (c s plus cross : K) : Prop := projectionLaw 4 4 c s plus cross

section
variable {S : Type} [∀ n : Nat, OfNat S n] [Add S] [Sub S] [Mul S] [Div S] [Neg S] [HPow S Nat S]

/-- Unequally spaced samples of the dominant mode (Talbot Eqs. 1–9,
    project sampled-flux integration convention). Squares are squared complex
    moduli, endpoint derivatives are one-sided, interiors differentiate the
    local interpolating parabola; integrate squared slopes by trapezoids. -/
def integratedSampleFlux (normSq : S → S) (samples : List (S × S)) : List S := Id.run do
  let pairs := samples.zip (samples.drop 1)
  if pairs.isEmpty then return []
  let secants := pairs.map fun ((t,h),(u,g)) => (u-t,(g-h)/(u-t))
  let interior := (secants.zip (secants.drop 1)).map fun ((l,a),(r,b)) => (r*a+l*b)/(l+r)
  let slopes := [(secants.headD (0,0)).2] ++ interior ++ [(secants.getLastD (0,0)).2]
  let powers := slopes.map normSq
  let increments := secants.zipWith (fun (dt,_) (a,b) => dt*(a+b)/2) (powers.zip (powers.drop 1))
  return increments.scanl (·+·) 0

/-- Favata Eq. (21) projected onto the unit spin-weighted Y₂₀. Distance
    in metres, c in m/s. Apply the coefficient to each cumulative flux. -/
def h20FromFlux (sqrt : S → S) (distance π flux : S) : S :=
  distance/Radiation.lightSpeed*sqrt (5/(6*π))/7*flux
def sampledFlux (normSq sqrt : S → S) (distance π : S) (samples : List (S × S)) : List S :=
  (integratedSampleFlux normSq samples).map (h20FromFlux sqrt distance π)

/-- Classical four-stage Runge–Kutta for the three Peters–Kepler state
    variables. The caller supplies the real positive sqrt(1−e²) and p^(3/2);
    Peters (5.6–5.7) fixes the vector field in semilatus rectum coordinates. -/
abbrev Orbit (K : Type) := K × K × K
def orbitRates (m μ : S) (root p32 : S → S) (y : Orbit S) : Orbit S :=
  let p := y.1
  let e := y.2.1
  let r := root e
  let c := 1+121*e^2/304
  (μ*r*(-64*(1+73*e^2/24+37*e^4/96)/5+608*e^2*c/15)/(m^2*p^3),
   -304*μ*e*r^3*c/(15*m^2*p^4),r^3/(m*p32 p))
private def addScaled (a b : Orbit S) (h : S) : Orbit S :=
  (a.1+h*b.1,a.2.1+h*b.2.1,a.2.2+h*b.2.2)
/-- The same four stages can be evaluated numerically or recorded as an
    expression for each stage. Naming intermediate rates keeps the export small. -/
def orbitStages {F : Type → Type} [Monad F] (h : S) (y : Orbit S)
    (rates : Orbit S → F (Orbit S)) : F (Orbit S) := do
  let a ← rates y
  let b ← rates (addScaled y a (h/2))
  let c ← rates (addScaled y b (h/2))
  let d ← rates (addScaled y c h)
  pure (addScaled y (addScaled (addScaled (addScaled a b 2) c 2) d 1) (h/6))
def orbitStep (m μ h : S) (root p32 : S → S) (y : Orbit S) : Orbit S :=
  Id.run (orbitStages h y (fun state => pure (orbitRates m μ root p32 state)))
end

def components : List (String × Lean.Name) := [
  ("cw.direct_h1.amplitude.v1",``Radiation.triaxialAmplitude),
  ("cw.direct_h1.delay_phase.v1",``DetectorAuthority.delayPhase),
  ("cw.direct_h1.strain.v1",``Radiation.helicityResponse),
  ("kerr.direct220.energy_amplitude.v1",``SourceCompositions.kerrEnergy),
  ("kerr.direct220.causal_td_fd.v1",``SourceCompositions.causalMode),
  ("memory.dominant_22.v1",``Radiation.memoryMultipoles),
  ("memory.sampled_flux.v1",``sampledFlux),
  ("emri.orbit.peters_kepler_rk4.v1",``orbitStep),
  ("emri.harmonics.peters_mathews.v1",``SourceCompositions.harmonics),
  ("emri.observer.fixed_polarizations.v1",``SourceCompositions.observer),
  ("ppe.inspiral.fa.v1",``SourceCompositions.ppeAmplitude),
  ("ppe.inspiral.deltapsi_ppe.v1",``SourceCompositions.ppePhase),
  ("ppe.dispersion.deltapsi_disp.v1",``SourceCompositions.dispersion),
  ("phenomd.amp.intermediate.v1",``PhenomFamilies.PhenomDQuartic),
  ("phenomd.phase.joins.v1",``PhenomFamilies.PhenomDPhaseJoins),
  ("phenomxas.phase.intermediate_ringdown.join.v1",``PhenomFamilies.PhenomXASJoin),
  ("phenomxas.amp.intermediate.quartic.v1",``SourceCompositions.xasQuartic),
  ("phenomxas.amp.intermediate.newtonian_factor.v1",``SourceCompositions.xasNewtonian),
  ("phenomxas.amp.intermediate.constant_normalization.v1",``SourceCompositions.xasCarrier),
  ("phenomxas.amp.intermediate.collocation.v1",``PhenomFamilies.XASQuarticData),
  ("phenomxas.amp.intermediate.fifth_order.v1",``SourceCompositions.xasQuintic),
  ("phenomxas.amp.intermediate.fifth_order_collocation.v1",``PhenomFamilies.XASQuinticData),
  ("tf2.bhspin.SO3.v1",``SO3),
  ("tf2.bhspin.SS4.v1",``SS4),
  ("tf2.bhspin.SO5.v1",``SO5),
  ("tf2.bhspin.SO5_log.v1",``SO5_log),
  ("tf2.bhspin.SO6.v1",``SO6),
  ("tf2.bhspin.SS6.v1",``SS6),
  ("tf2.bhspin.SO7.v1",``SO7),
  ("tf2.bhspin.SS7.v1",``SS7),
  ("tf2.bhspin.SSS7.v1",``SSS7),
  ("tf2.spinq.Q4.v1",``Q4),
  ("tf2.spinq.Q6.v1",``Q6),
  ("tf2.spinq.Q7_tail.v1",``Q7_tail),
  ("tf2.spinq.Q7_cubic.v1",``Q7_cubic),
  ("tf2.tidal65.T10.v1",``T10),
  ("tf2.tidal65.T12.v1",``T12),
  ("tf2.tidal65.T13.v1",``T13),
  ("tf2.tidal65.lambda_tilde.v1",``lambda_tilde),
  ("tf2.tidal65.delta_lambda_tilde.v1",``delta_lambda_tilde),
  ("tf2.hm.ratio_21.v1",``ratio21),
  ("tf2.hm.projection_21.v1",``projection21),
  ("tf2.hm.ratio_22.v1",``ratio22),
  ("tf2.hm.projection_22.v1",``projection22),
  ("tf2.hm.ratio_31.v1",``ratio31),
  ("tf2.hm.projection_31.v1",``projection31),
  ("tf2.hm.ratio_32.v1",``ratio32),
  ("tf2.hm.projection_32.v1",``projection32),
  ("tf2.hm.ratio_33.v1",``ratio33),
  ("tf2.hm.projection_33.v1",``projection33),
  ("tf2.hm.ratio_42.v1",``ratio42),
  ("tf2.hm.projection_42.v1",``projection42),
  ("tf2.hm.ratio_43.v1",``ratio43),
  ("tf2.hm.projection_43.v1",``projection43),
  ("tf2.hm.ratio_44.v1",``ratio44),
  ("tf2.hm.projection_44.v1",``projection44)]
end ExistingAuthority
