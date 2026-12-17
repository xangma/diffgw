import PhenomParameterProof
import PhenomHMCarrier

namespace HMProof
open PhenomDAuthority PhenomHMCarrier PhenomProjectionProof PhenomSourceProof
open PhenomAssemblyProof PhenomPeakProof PhenomCyclicProof
open scoped Topology
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section
set_option maxHeartbeats 1600000
set_option maxRecDepth 3000

abbrev Curve := ℝ → ℝ
abbrev D := Jet ℝ

variable {t : ℝ} {s m r : Curve} {js jm jr : D} {a : Assets} {l : Multipole}

structure PoleDomain (a : Assets) (l : Multipole) (spin mass : ℝ) : Prop where
  available : (a.n61 l).isEmpty = false
  spin_lt : spin < 1
  mass_ne : mass ≠ 0
  width : let k := qnmArgument l spin
          (pole l k (horner (a.n61 l) k)).2 ≠ 0

theorem horner_tracks (xs : List (Rat × Rat)) (hs : Tracks t s js) :
    PairTracks t (fun x => horner xs (s x)) (horner xs js) := by
  induction xs with
  | nil => exact ⟨Tracks.constant t 0, Tracks.constant t 0⟩
  | cons p xs ih =>
    exact ⟨(Tracks.constant t (p.1 : ℝ)).add (hs.mul ih.1),
      (Tracks.constant t (p.2 : ℝ)).add (hs.mul ih.2)⟩

theorem pole_tracks (hs : Tracks t s js) (hm : Tracks t m jm) (hr : Tracks t r jr)
    (ok : PoleDomain a l (s t) (r t)) :
    PairTracks t (fun x => poleValue a l (s x) (m x) (r x)) (poleValue a l js jm jr) := by
  let c := Tracks.constant t
  have pos : 1 < 2 - s t := by linarith [ok.spin_lt]
  have k : Tracks t (fun x => qnmArgument l (s x)) (qnmArgument l js) :=
    ((((c 2).sub hs).log (by linarith)).div ((c 3).log (by norm_num))
       (Real.log_pos (by norm_num)).ne').powQ _ (div_pos (Real.log_pos pos) (Real.log_pos (by norm_num)))
  have poly := horner_tracks (a.n61 l) k
  have pair : PairTracks t (fun x => pole l (qnmArgument l (s x))
      (horner (a.n61 l) (qnmArgument l (s x))))
      (pole l (qnmArgument l js) (horner (a.n61 l) (qnmArgument l js))) := by
    have shifted := And.intro (((c (q (l.order : Rat))).divConst 2).add (k.mul poly.1)) (k.mul poly.2)
    cases l <;> first | exact poly | exact shifted
  have scale := hm.div (((c 2).mul (c Real.pi)).mul hr)
    (mul_ne_zero (mul_ne_zero (by norm_num) Real.pi_pos.ne') ok.mass_ne)
  exact ⟨scale.mul pair.1, scale.mul (absolute_source pair.2 ok.width)⟩

inductive Reference (t : ℝ) : (ℝ → Option ℝ) → Option D → Prop
  | none {f} (h : ∀ x, f x = none) : Reference t f none
  | some {f g j} (h : ∀ x, f x = some (g x)) (hg : Tracks t g j) : Reference t f (some j)

structure PhysicalTracks (t : ℝ) (p : ℝ → Physical ℝ) (j : Physical D) : Prop where
  source : SourceTracks t (fun x => (p x).source) j.source
  freq : Tracks t (fun x => (p x).observer.frequency) j.observer.frequency
  distance : Tracks t (fun x => (p x).observer.distance) j.observer.distance
  inc : Tracks t (fun x => (p x).observer.inclination) j.observer.inclination
  time : Tracks t (fun x => (p x).observer.tc) j.observer.tc
  phase : Tracks t (fun x => (p x).observer.phic) j.observer.phic
  az : Tracks t (fun x => (p x).azimuth) j.azimuth
  reference : Reference t (fun x => (p x).observer.referenceHz) j.observer.referenceHz

structure CarrierTracks (t : ℝ) (c : ℝ → Carrier ℝ) (j : Carrier D) : Prop where
  coords : CoordinateTracks t (fun x => (c x).coords) j.coords
  rem : RemnantTracks t (fun x => (c x).rem) j.rem
  rd : Tracks t (fun x => (c x).rd22) j.rd22
  damp : Tracks t (fun x => (c x).damp22) j.damp22
  mass : Tracks t (fun x => (c x).mSec) j.mSec
  distance : Tracks t (fun x => (c x).dSec) j.dSec
  slope : Tracks t (fun x => (c x).slope) j.slope
  offset : Tracks t (fun x => (c x).offset) j.offset
  shift : Tracks t (fun x => (c x).legacyShift) j.legacyShift

variable {p : ℝ → Physical ℝ} {jp : Physical D} {rem : ℝ → Remnant ℝ} {jrem : Remnant D}

structure AssemblyDomain (a : Assets) (p : Physical ℝ) (r : Remnant ℝ) : Prop where
  shape : Shape p.source.coords r.rd r.damp
  pole22 : PoleDomain a .m22 r.spin r.mass
  ref : ∀ f, p.observer.referenceHz = some f →
    PhasePoint r.rd (massTime (p.source.m1+p.source.m2)*f)

theorem reference_tracks {c : ℝ → Coordinates ℝ} {jc : Coordinates D}
    {f : ℝ → Option ℝ} {jf : Option D}
    (hc : CoordinateTracks t c jc) (hr : RemnantTracks t rem jrem)
    (hs : Tracks t s js) (hm : Tracks t m jm) (hf : Reference t f jf)
    (shape : Shape (c t) (rem t).rd (rem t).damp)
    (ok : ∀ z, f t = some z → PhasePoint (rem t).rd (m t*z)) :
    PairTracks t (fun x => referenceShift (c x) (rem x) (s x) (m x) (f x))
      (referenceShift jc jrem js jm jf) := by
  cases hf with
  | none h =>
    simp only [h, referenceShift]
    exact ⟨Tracks.constant t 0, Tracks.constant t 0⟩
  | some h g =>
    have ph := phase_source hc hr.rd hr.damp (hm.mul g) shape (ok _ (h t))
    have shift := hs.mul (hm.mul g)
    simp only [h, referenceShift]
    exact ⟨(((Tracks.constant t Real.pi).divConst 4).sub ph).add shift, shift⟩

theorem assemble_tracks (hp : PhysicalTracks t p jp) (hr : RemnantTracks t rem jrem)
    (dom : SourceDomain (p t).source) (ok : AssemblyDomain a (p t) (rem t)) :
    CarrierTracks t (fun x => assemble a (p x).source (p x).observer (rem x))
      (assemble a jp.source jp.observer jrem) := by
  have c := coordinates_source hp.source dom.mass1_pos dom.mass2_pos
  let k := Tracks.constant t
  let light := k 299792458
  have mass := hp.source.m1.add hp.source.m2
  have sec := (mass.mul (k 132712440000000000000)).div ((light.mul light).mul light) (by norm_num)
  have ds := (((hp.distance.mul (k 1000000)).mul (k 648000)).mul (k 149597870700)).div
    ((k Real.pi).mul light) (mul_ne_zero Real.pi_pos.ne' (by norm_num))
  have pole22 := pole_tracks hr.spin mass hr.mass ok.pole22
  have slope := gauge_source c hr.rd hr.damp ok.shape
  have shift := reference_tracks c hr slope sec hp.reference ok.shape ok.ref
  exact ⟨c,hr,pole22.1,pole22.2,sec,ds,slope,shift.1,shift.2⟩

private theorem carrier_of_remnant {B : Type} [Scalar B] {s : Source B} {r : Remnant B}
    (o : Observer B) (good : (a.n61 .m22).isEmpty = false)
    (h : remnantQNM a.dominant s = some r) :
    makeCarrier a s o = some (assemble a s o r) := by
  unfold makeCarrier
  rw [h]
  simp [good]

theorem carrier_tracks (hp : PhysicalTracks t p jp) (dom : SourceDomain (p t).source)
    (stable : StableLookup a.dominant t (fun x => sourceSpin (p x).source))
    (ok : ∀ r, remnantQNM a.dominant (p t).source = some r → AssemblyDomain a (p t) r) :
    TracksSome t (fun x => makeCarrier a (p x).source (p x).observer)
      (makeCarrier a jp.source jp.observer) (CarrierTracks t) := by
  obtain ⟨r,j,real,jet,hr⟩ := remnantQNM_source a.dominant hp.source dom
    (fun h => cyclicQNM_source h stable)
  have ha := ok _ real.self_of_nhds
  refine ⟨_,_,?_, carrier_of_remnant _ ha.pole22.available jet, assemble_tracks hp hr dom ha⟩
  filter_upwards [real] with x hx using carrier_of_remnant _ ha.pole22.available hx

end
end HMProof
