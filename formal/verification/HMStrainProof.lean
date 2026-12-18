import HMProjectionProof

namespace HMProof
open PhenomDAuthority PhenomHMCarrier PhenomProjectionProof PhenomSourceProof
open PhenomAssemblyProof PhenomPeakProof PhenomCyclicProof
open scoped Topology
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section
set_option maxHeartbeats 1600000
set_option maxRecDepth 3000

variable {t : ℝ} {p : ℝ → Physical ℝ} {jp : Physical D} {c : ℝ → Carrier ℝ} {jc : Carrier D}
variable {a : Assets} {opt : Transition} {ls : List Multipole}

def RegularModes (a : Assets) (opt : Transition) (ls : List Multipole)
    (p : Physical ℝ) (c : Carrier ℝ) : Prop :=
  ∀ l ∈ ls, ModeDomain a opt l p.source c (p.observer.frequency*c.mSec)

/-- Preserve the actual successful option through a finite, ordered sum.
Each mode has its own moving amplitude and phase branches. -/
theorem sum_tracks (orbital spa : Bool) (hp : PhysicalTracks t p jp) (hc : CarrierTracks t c jc)
    (order : (p t).source.m2 < (p t).source.m1) (ok : RegularModes a opt ls (p t) (c t))
    {z : ℝ → Strains ℝ} {jz : Strains D} (hz : StrainTracks t z jz) :
    TracksSome t (fun x => sumModes orbital spa a opt (p x) (c x) ls (z x))
      (sumModes orbital spa a opt jp jc ls jz) (StrainTracks t) := by
  induction ls generalizing z jz with
  | nil => exact ⟨z,jz,Filter.Eventually.of_forall (fun _ => rfl),rfl,hz⟩
  | cons l ls ih =>
    have h := ok l List.mem_cons_self
    obtain ⟨w,jw,real,jet,track⟩ :=
      unprojected_tracks hp.source hc (hp.freq.mul hc.mass) order h
    have next := add_tracks hz (project_tracks orbital spa l hp hc track)
    obtain ⟨v,j,rest,last,hv⟩ := ih (fun m hm => ok m (List.mem_cons_of_mem _ hm)) next
    refine ⟨v,j,?_,?_,hv⟩
    · filter_upwards [real,rest] with x hx hy
      rw [sumModes, hx]
      exact hy
    · rw [sumModes, jet]
      exact last

structure Regular (a : Assets) (opt : Transition) (ls : List Multipole)
    (p : ℝ → Physical ℝ) (t : ℝ) : Prop where
  source : SourceDomain (p t).source
  order : (p t).source.m2 < (p t).source.m1
  lookup : StableLookup a.dominant t (fun x => sourceSpin (p x).source)
  assembly : ∀ r, remnantQNM a.dominant (p t).source = some r → AssemblyDomain a (p t) r
  modes : ∀ c, makeCarrier a (p t).source (p t).observer = some c → RegularModes a opt ls (p t) c

theorem strain_tracks (orbital spa : Bool) (hp : PhysicalTracks t p jp) (ok : Regular a opt ls p t) :
    TracksSome t (fun x => strain orbital spa a opt (p x) ls)
      (strain orbital spa a opt jp ls) (StrainTracks t) := by
  obtain ⟨c,j,real,jet,hc⟩ := carrier_tracks hp ok.source ok.lookup ok.assembly
  have h := ok.modes (c t) real.self_of_nhds
  let k := Tracks.constant t 0
  have zero : StrainTracks t (fun _ => ((0,0),(0,0))) ((frozen 0,frozen 0),(frozen 0,frozen 0)) :=
    ⟨⟨k,k⟩,⟨k,k⟩⟩
  obtain ⟨z,jz,eq,ej,hz⟩ := sum_tracks orbital spa hp hc ok.order h zero
  refine ⟨z,jz,?_,?_,hz⟩
  · filter_upwards [real,eq] with x hx hy
    unfold strain
    rw [hx]
    exact hy
  · unfold strain
    rw [jet]
    exact ej

def channel (cross : Bool) (z : Strains ℝ) : ℂ :=
  let pair := if cross then z.2 else z.1
  (pair.1 : ℂ) + pair.2 * Complex.I

theorem complex_derivative {z : ℝ → Strains ℝ} {j : Strains D} (h : StrainTracks t z j)
    (cross : Bool) :
    HasDerivAt (fun x => channel cross (z x)) (channel cross (readStrain true j)) t := by
  cases cross
  · exact h.1.1.deriv.ofReal_comp.add (h.1.2.deriv.ofReal_comp.mul_const Complex.I)
  · exact h.2.1.deriv.ofReal_comp.add (h.2.2.deriv.ofReal_comp.mul_const Complex.I)

/-- Both complex polarizations of the physical HM carrier, for either
transition and both phase conventions, with or without the SPA rotation.
The production jet readout returns the slope of the same scalar strain. -/
theorem strain_parameters (orbital spa : Bool) (hp : PhysicalTracks t p jp)
    (ok : Regular a opt ls p t) :
    ∃ z : ℝ → Strains ℝ, ∃ j,
      (∀ᶠ x in 𝓝 t, strain orbital spa a opt (p x) ls = some (z x)) ∧
      strain orbital spa a opt jp ls = some j ∧
      readStrain false j = z t ∧
      ∀ cross, HasDerivAt (fun x => channel cross (z x)) (channel cross (readStrain true j)) t := by
  obtain ⟨z,j,real,jet,h⟩ := strain_tracks orbital spa hp ok
  refine ⟨z,j,real,jet,?_,complex_derivative h⟩
  exact Prod.ext (Prod.ext h.1.1.value h.1.2.value) (Prod.ext h.2.1.value h.2.2.value)

end
end HMProof
