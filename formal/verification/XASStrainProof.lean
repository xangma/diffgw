import XASBranchProof

/-! The signed polarizations and unwrapped Fourier phase of the XAS v1
carrier. The physical input paths and the independently supplied calibration
paths vary simultaneously. A reference, if present, can move through a
different phase branch. -/
namespace XASProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof PhenomPhysicalProof
open XASAuthority PhenomXASHMAuthority.XAS
attribute [local instance] PhenomProjectionProof.realScalar XASAuthority.ops
open scoped Topology
noncomputable section

set_option maxHeartbeats 2400000
set_option maxRecDepth 5000

variable {t : ℝ} {s : ℝ → Source ℝ} {js : Source (Jet ℝ)}
  {p : ℝ → Fits ℝ} {jp : Fits (Jet ℝ)} {u : ℝ → ℝ} {ju : Jet ℝ}
variable {o : ℝ → Observer ℝ} {jo : Observer (Jet ℝ)}

inductive ReferenceTracks (t : ℝ) (o : ℝ → Observer ℝ) (jo : Observer (Jet ℝ)) : Prop
  | absent (h : ∀ v, (o v).referenceHz = none) (e : jo.referenceHz = none)
  | present (r : ℝ → ℝ) (jr : Jet ℝ) (hr : Tracks t r jr)
      (h : ∀ v, (o v).referenceHz = some (r v)) (e : jo.referenceHz = some jr)

structure ObserverTracks (t : ℝ) (o : ℝ → Observer ℝ) (jo : Observer (Jet ℝ)) : Prop where
  f : Tracks t (fun v => (o v).frequency) jo.frequency
  dist : Tracks t (fun v => (o v).distance) jo.distance
  inc : Tracks t (fun v => (o v).inclination) jo.inclination
  tc : Tracks t (fun v => (o v).tc) jo.tc
  phic : Tracks t (fun v => (o v).phic) jo.phic
  ref : ReferenceTracks t o jo

/-- For externally supplied coefficients, check the incident branches only
at the actual signal and reference. Calibration proves these conditions. -/
structure Matched (s : Source (Jet ℝ)) (p : Fits (Jet ℝ)) (o : Observer (Jet ℝ)) : Prop where
  amp : ShapeMatch s p (mass s * o.frequency)
  phase : PhaseMatch s p (mass s * o.frequency)
  ref : ∀ f, o.referenceHz = some f → PhaseMatch s p (mass s * f)

structure Regular (s : Source ℝ) (p : Fits ℝ) (o : Observer ℝ) : Prop where
  m1 : 0 < s.m1
  m2 : 0 < s.m2
  f : 0 < o.frequency
  dist : 0 < o.distance
  amp : ShapeDomain p (mass s * o.frequency)
  phase : PhaseDomain p (mass s * o.frequency)
  ref : ∀ f, o.referenceHz = some f → PhaseDomain p (mass s * f)

theorem Regular.massPos {s : Source ℝ} {p : Fits ℝ} {o : Observer ℝ} (h : Regular s p o) :
    0 < mass s := by
  unfold mass
  rw [Tracks.natPower_real]
  exact div_pos (mul_pos (add_pos h.m1 h.m2) (by change (0:ℝ) < 132712440000000000000; norm_num))
    (pow_pos (by change (0:ℝ) < 299792458; norm_num) _)

theorem Regular.etaPos {s : Source ℝ} {p : Fits ℝ} {o : Observer ℝ} (h : Regular s p o) :
    0 < s.coords.eta :=
  mul_pos (div_pos h.m1 (add_pos h.m1 h.m2)) (div_pos h.m2 (add_pos h.m1 h.m2))

theorem scale_parameters {m f d e : ℝ → ℝ} {jm jf jd je : Jet ℝ}
    (hf : Tracks t f jf) (hm : Tracks t m jm) (hd : Tracks t d jd) (he : Tracks t e je)
    (pf : 0 < f t) (pm : 0 < m t) (pd : 0 < d t) (pe : 0 < e t) :
    Tracks t (fun v => spaScale (f v) (m v) (d v) (e v)) (spaScale jf jm jd je) := by
  let k := Tracks.constant t
  let dist := (((hd.mul (k 1000000)).mul (k 648000)).mul (k 149597870700)).div
    ((k Real.pi).mul (k 299792458)) (mul_ne_zero Real.pi_pos.ne' (by norm_num))
  let num := ((((k 5).mul he).divConst 24).powQ (1/2) (show 0 < 5*e t/24 by positivity)).mul
    (hm.powQ (5/6) pm)
  let den := (((k Real.pi).powQ (2/3) Real.pi_pos).mul (hf.powQ (7/6) pf)).mul dist
  exact num.div den (mul_pos (mul_pos (Real.rpow_pos_of_pos Real.pi_pos _)
    (Real.rpow_pos_of_pos pf _)) (by
      change 0 < d t*1000000*648000*149597870700/(Real.pi*299792458)
      positivity)).ne'

theorem amplitude_parameters (hs : SourceTracks t s js) (hp : FitTracks t p jp)
    (ho : ObserverTracks t o jo) (h : Regular (s t) (p t) (o t)) (hmatches : Matched js jp jo) :
    Tracks t (fun v => XASAuthority.amplitude (s v) (p v) (o v)) (XASAuthority.amplitude js jp jo) := by
  let hc := coordinates_source hs h.m1 h.m2
  let hm := massSec_source hs
  let ha := shape_parameters hs hc (hm.mul ho.f) hp h.amp hmatches.amp
  exact (scale_parameters ho.f hm ho.dist hc.eta h.f h.massPos h.dist h.etaPos).mul ha

theorem phase_parameters (hs : SourceTracks t s js) (hp : FitTracks t p jp)
    (ho : ObserverTracks t o jo) (h : Regular (s t) (p t) (o t)) (hmatches : Matched js jp jo) :
    Tracks t (fun v => XASAuthority.phase (s v) (p v) (o v)) (XASAuthority.phase js jp jo) := by
  let k := Tracks.constant t
  let hc := coordinates_source hs h.m1 h.m2
  let hm := massSec_source hs
  let sig := raw_parameters hs hc (hm.mul ho.f) hp h.phase hmatches.phase h.etaPos
  let shift := hm.mul (hp .shift)
  let time := (((k 2).mul (k Real.pi)).mul ho.f).mul ho.tc
  let orbit := (k 2).mul ho.phic
  let offset := ((k 3).mul (k Real.pi)).divConst 4
  unfold XASAuthority.phase reference
  cases ho.ref with
  | absent eq je =>
    simp only [eq,je, Option.map_none]
    exact ((((sig.sub (k 0)).add (shift.mul (ho.f.sub (k 0)))).add time).sub orbit).add offset
  | present r jr hr eq je =>
    simp only [eq,je, Option.map_some]
    let ref := raw_parameters hs hc (hm.mul hr) hp (h.ref _ (eq t)) (hmatches.ref _ je) h.etaPos
    exact ((((sig.sub ref).add (shift.mul (ho.f.sub hr))).add time).sub orbit).add offset

theorem polarization_parameters {a ψ i : ℝ → ℝ} {ja jψ ji : Jet ℝ}
    (ha : Tracks t a ja) (hψ : Tracks t ψ jψ) (hi : Tracks t i ji) :
    StrainTracks t (fun v => strain (a v) (ψ v) (i v)) (strain ja jψ ji) := by
  let c := hi.cos
  let re := ha.mul hψ.neg.cos
  let im := ha.mul hψ.neg.sin
  let w := ((Tracks.constant t 1).add (c.mul c)).divConst 2
  exact ⟨w.mul re,w.mul im,c.neg.mul im.neg,c.neg.mul re,hψ⟩

/-- All five real outputs of the full composition, in any smooth direction
through the component masses, spins, observation and supplied fit data. -/
theorem strain_parameters (hs : SourceTracks t s js) (hp : FitTracks t p jp)
    (ho : ObserverTracks t o jo) (h : Regular (s t) (p t) (o t)) (hmatches : Matched js jp jo) :
    StrainDerivatives t (fun v => XASAuthority.waveform (s v) (p v) (o v))
      (tangent js jp jo) := by
  let z := fun v => strain (XASAuthority.amplitude (s v) (p v) (o v))
    (XASAuthority.phase (s v) (p v) (o v)) (o v).inclination
  have localEq : (fun v => XASAuthority.waveform (s v) (p v) (o v)) =ᶠ[𝓝 t] z := by
    filter_upwards [ho.f.deriv.continuousAt.eventually (lt_mem_nhds h.f)] with v hv
    have unmask : masked (o v).frequency = false := by
      change (!decide ((0 : ℝ) < (o v).frequency)) = false
      simp [hv]
    simp [XASAuthority.waveform,unmask,z]
  have unmask : masked jo.frequency = false := by
    change masked jo.frequency.val = false
    rw [ho.f.value]
    change (!decide ((0 : ℝ) < (o t).frequency)) = false
    simp [h.f]
  have hd := (polarization_parameters (amplitude_parameters hs hp ho h hmatches)
    (phase_parameters hs hp ho h hmatches) ho.inc).derivatives
  unfold tangent
  simp only [XASAuthority.waveform, unmask, Bool.false_eq_true, ↓reduceIte]
  exact ⟨hd.plusRe.congr_of_eventuallyEq (localEq.mono fun v hv => congrArg Strain.plusRe hv),
    hd.plusIm.congr_of_eventuallyEq (localEq.mono fun v hv => congrArg Strain.plusIm hv),
    hd.crossRe.congr_of_eventuallyEq (localEq.mono fun v hv => congrArg Strain.crossRe hv),
    hd.crossIm.congr_of_eventuallyEq (localEq.mono fun v hv => congrArg Strain.crossIm hv),
    hd.phase.congr_of_eventuallyEq (localEq.mono fun v hv => congrArg Strain.phase hv)⟩

/-- Inside a masked interval all components and their tangents vanish.
This includes a fixed zero frequency, without taking derivatives across
the zero-frequency boundary. -/
theorem masked_parameters (s : ℝ → Source ℝ) (p : ℝ → Fits ℝ) (js : Source (Jet ℝ)) (jp : Fits (Jet ℝ))
    (ho : ObserverTracks t o jo) (h : ∀ᶠ v in 𝓝 t, (o v).frequency ≤ 0) :
    StrainDerivatives t (fun v => XASAuthority.waveform (s v) (p v) (o v))
      (tangent js jp jo) := by
  have isMasked (f : ℝ) (hf : f ≤ 0) : masked f = true := by
    change (!decide ((0:ℝ) < f)) = true
    simp [not_lt.mpr hf]
  have ec : (fun v => XASAuthority.waveform (s v) (p v) (o v)) =ᶠ[𝓝 t] fun _ => zero := by
    filter_upwards [h] with v hv
    simp [XASAuthority.waveform, isMasked _ hv]
  have hzero : masked jo.frequency = true := by
    change masked jo.frequency.val = true
    rw [ho.f.value]
    exact isMasked _ h.self_of_nhds
  unfold tangent
  simp only [XASAuthority.waveform,hzero,↓reduceIte]
  let d := (Tracks.constant t (0:ℝ)).deriv
  exact ⟨d.congr_of_eventuallyEq (ec.mono fun v hv => congrArg Strain.plusRe hv),
    d.congr_of_eventuallyEq (ec.mono fun v hv => congrArg Strain.plusIm hv),
    d.congr_of_eventuallyEq (ec.mono fun v hv => congrArg Strain.crossRe hv),
    d.congr_of_eventuallyEq (ec.mono fun v hv => congrArg Strain.crossIm hv),
    d.congr_of_eventuallyEq (ec.mono fun v hv => congrArg Strain.phase hv)⟩

end
end XASProof
