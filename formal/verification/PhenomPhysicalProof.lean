import PhenomSourceProof

/-! IMRPhenomD's source derivative at fixed detector frequency, distance,
inclination, epoch, orbital phase and optional reference Hz. The dimensional
conversions and quadratures use the live authority: Cutler & Flanagan,
gr-qc/9402014v1, Eqs. (62)–(63), and Khan et al., arXiv:1508.07253v2, Eq. (7). A finite reference frequency
still moves in mass units. The local inputs needed from the intrinsics are
listed in `BranchTracks`. -/
namespace PhenomPhysicalProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof
open scoped Topology
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

def massSec {A : Type} [Scalar A] (s : Source A) : A :=
  (s.m1+s.m2)*q 132712440000000000000 / natPower (q 299792458) 3

def distanceSec {A : Type} [Scalar A] (o : Observer A) : A :=
  o.distance*q 1000000*q 648000*q 149597870700/(Scalar.pi*q 299792458)

def mf {A : Type} [Scalar A] (s : Source A) (f : A) : A := massSec s*f

def fixedObserver (o : Observer ℝ) : Observer (Jet ℝ) :=
  ⟨frozen o.frequency, frozen o.distance, frozen o.inclination, frozen o.tc, frozen o.phic,
   o.referenceHz.map frozen⟩

structure Domain (s : Source ℝ) (o : Observer ℝ) : Prop where
  frequency : 0 < o.frequency
  distance : 0 < o.distance
  inside : mf s o.frequency < (q (1/5) : ℝ)

/-- Only these selected intrinsic quantities are needed by the physical evaluator. -/
structure BranchTracks (t : ℝ) (s : ℝ → Source ℝ) (js : Source (Jet ℝ)) (o : Observer ℝ)
    (rd damp : ℝ → ℝ) (jr jd : Jet ℝ) : Prop where
  amplitude : Tracks t (fun v => amplitude (s v).coords (rd v) (damp v) (mf (s v) o.frequency))
    (amplitude js.coords jr jd (mf js (frozen o.frequency)))
  phase : Tracks t (fun v => phase (s v).coords (rd v) (damp v) (mf (s v) o.frequency))
    (phase js.coords jr jd (mf js (frozen o.frequency)))
  gauge : Tracks t (fun v => peakGauge (s v).coords (rd v) (damp v)) (peakGauge js.coords jr jd)
  reference : ∀ f, o.referenceHz = some f →
    Tracks t (fun v => PhenomDAuthority.phase (s v).coords (rd v) (damp v) (mf (s v) f))
      (PhenomDAuthority.phase js.coords jr jd (mf js (frozen f)))

structure StrainTracks (t : ℝ) (z : ℝ → Strain ℝ) (j : Strain (Jet ℝ)) : Prop where
  plusRe : Tracks t (fun v => (z v).plusRe) j.plusRe
  plusIm : Tracks t (fun v => (z v).plusIm) j.plusIm
  crossRe : Tracks t (fun v => (z v).crossRe) j.crossRe
  crossIm : Tracks t (fun v => (z v).crossIm) j.crossIm
  phase : Tracks t (fun v => (z v).phase) j.phase

structure StrainDerivatives (t : ℝ) (z : ℝ → Strain ℝ) (d : Strain ℝ) : Prop where
  plusRe : HasDerivAt (fun v => (z v).plusRe) d.plusRe t
  plusIm : HasDerivAt (fun v => (z v).plusIm) d.plusIm t
  crossRe : HasDerivAt (fun v => (z v).crossRe) d.crossRe t
  crossIm : HasDerivAt (fun v => (z v).crossIm) d.crossIm t
  phase : HasDerivAt (fun v => (z v).phase) d.phase t

variable {t : ℝ} {s : ℝ → Source ℝ} {js : Source (Jet ℝ)}
variable {rd damp : ℝ → ℝ} {jr jd : Jet ℝ}

theorem massSec_source (hs : SourceTracks t s js) :
    Tracks t (fun v => massSec (s v)) (massSec js) := by
  let k := Tracks.constant t
  exact ((hs.m1.add hs.m2).mul (k 132712440000000000000)).div ((k 299792458).natPower 3)
    (by rw [Tracks.natPower_real]; change (299792458 : ℝ)^3 ≠ 0; norm_num)

theorem mf_source (hs : SourceTracks t s js) (f : ℝ) :
    Tracks t (fun v => mf (s v) f) (mf js (frozen f)) :=
  (massSec_source hs).mul (Tracks.constant t f)

private theorem distanceSec_fixed (o : Observer ℝ) :
    Tracks t (fun _ => distanceSec o) (distanceSec (fixedObserver o)) := by
  let k := Tracks.constant t
  exact ((((k o.distance).mul (k 1000000)).mul (k 648000)).mul (k 149597870700)).div
    ((k Real.pi).mul (k 299792458)) (mul_ne_zero Real.pi_pos.ne' (by change (299792458 : ℝ) ≠ 0; norm_num))

theorem physicalScale_source {f m d e : ℝ → ℝ} {jf jm jdist je : Jet ℝ}
    (hf : Tracks t f jf) (hm : Tracks t m jm) (hd : Tracks t d jdist) (he : Tracks t e je)
    (freq : 0 < f t) (mass : 0 < m t) (dist : 0 < d t) (eta : 0 < e t) :
    Tracks t (fun v => physicalScale (f v) (m v) (d v) (e v)) (physicalScale jf jm jdist je) := by
  let k := Tracks.constant t
  let num := ((((k 5).mul he).divConst 24).powQ (1/2) (show 0 < 5*e t/24 by positivity)).mul
    (hm.powQ (5/6) mass)
  let den := (((k Real.pi).powQ (2/3) Real.pi_pos).mul hd).mul (hf.powQ (7/6) freq)
  exact num.div den (mul_pos (mul_pos (Real.rpow_pos_of_pos Real.pi_pos _) dist)
    (Real.rpow_pos_of_pos freq _)).ne'

private def adapted {A : Type} [Scalar A] (s : Source A) (o : Observer A) (rd damp : A) : A :=
  let ref := o.referenceHz.map fun f => (mf s f, phase s.coords rd damp (mf s f))
  phaseAdapter (phase s.coords rd damp (mf s o.frequency)) (mf s o.frequency) (peakGauge s.coords rd damp)
    o.frequency o.tc o.phic ref

private theorem adapted_source (o : Observer ℝ) (hs : SourceTracks t s js)
    (h : BranchTracks t s js o rd damp jr jd) :
    Tracks t (fun v => adapted (s v) o (rd v) (damp v)) (adapted js (fixedObserver o) jr jd) := by
  let k := Tracks.constant t
  let hu := mf_source hs o.frequency
  let time := (((k 2).mul (k Real.pi)).mul (k o.frequency)).mul (k o.tc)
  let orbit := (k 2).mul (k o.phic)
  unfold adapted
  cases ref : o.referenceHz with
  | none =>
    simp only [fixedObserver, ref, Option.map_none]
    exact (((h.phase.sub ((k Real.pi).divConst 4)).sub (h.gauge.mul hu)).add time).sub orbit
  | some f =>
    simp only [fixedObserver, ref, Option.map_some]
    exact (((h.phase.sub (h.reference f ref)).sub (h.gauge.mul (hu.sub (mf_source hs f)))).add time).sub orbit

private theorem projected {a p i : ℝ → ℝ} {ja jp ji : Jet ℝ}
    (ha : Tracks t a ja) (hp : Tracks t p jp) (hi : Tracks t i ji) :
    StrainTracks t (fun v => polarizations (a v) (p v) (i v)) (polarizations ja jp ji) := by
  let c := hi.cos
  let re := ha.mul hp.cos
  let im := ha.neg.mul hp.sin
  let weight := (Tracks.constant t 1).add (c.natPower 2)
  exact ⟨(weight.mul re).divConst 2, (weight.mul im).divConst 2, c.mul im, c.neg.mul re, hp⟩

private def projectedAt {A : Type} [Scalar A] (s : Source A) (o : Observer A) (rd damp : A) : Strain A :=
  let scale := physicalScale o.frequency (massSec s) (distanceSec o) s.coords.eta
  polarizations (scale*amplitude s.coords rd damp (mf s o.frequency)) (adapted s o rd damp) o.inclination

private theorem within_eq {A : Type} [Scalar A] (s : Source A) (o : Observer A) (rd damp : A)
    (h : withinCutoff (mf s o.frequency) = true) : waveform s o rd damp = projectedAt s o rd damp := by
  change (if (!withinCutoff (mf s o.frequency)) = true then _ else _) = _
  rw [h]
  rfl

private theorem below {x : ℝ} (h : x < q (1/5)) : withinCutoff x = true := by
  change (!decide ((q (1/5) : ℝ) < x)) = true
  rw [decide_eq_false (not_lt.mpr h.le)]
  rfl

private theorem StrainTracks.congr {a b : ℝ → Strain ℝ} {j : Strain (Jet ℝ)}
    (hb : StrainTracks t b j) (h : a =ᶠ[𝓝 t] b) : StrainTracks t a j := by
  have coord (k : Strain ℝ → ℝ) {w : Jet ℝ} (hk : Tracks t (fun v => k (b v)) w) :
      Tracks t (fun v => k (a v)) w := by
    refine ⟨hk.value.trans (congrArg k h.self_of_nhds).symm, ?_⟩
    exact hk.deriv.congr_of_eventuallyEq (h.mono fun v hv => congrArg k hv)
  exact ⟨coord _ hb.plusRe, coord _ hb.plusIm, coord _ hb.crossRe, coord _ hb.crossIm, coord _ hb.phase⟩

/-- Variable binary, fixed detector and tracked live branch values, strictly
inside the physical cutoff. Both reference gauges are covered. -/
theorem waveform_source (o : Observer ℝ) (hs : SourceTracks t s js)
    (hm : 0 < (s t).m1) (hn : 0 < (s t).m2) (dom : Domain (s t) o)
    (branches : BranchTracks t s js o rd damp jr jd) :
    StrainTracks t (fun v => waveform (s v) o (rd v) (damp v)) (waveform js (fixedObserver o) jr jd) := by
  have coords := coordinates_source hs hm hn
  have posM : 0 < massSec (s t) := by
    change 0 < ((s t).m1+(s t).m2)*132712440000000000000/natPower (299792458 : ℝ) 3
    rw [Tracks.natPower_real]
    positivity
  have posD : 0 < distanceSec o := by
    change 0 < o.distance*1000000*648000*149597870700/(Real.pi*299792458)
    have := dom.distance
    positivity
  have posE : 0 < (s t).coords.eta :=
    mul_pos (div_pos hm (add_pos hm hn)) (div_pos hn (add_pos hm hn))
  have scale := physicalScale_source (Tracks.constant t o.frequency) (massSec_source hs) (distanceSec_fixed o)
    coords.eta dom.frequency posM posD posE
  have pu := mf_source hs o.frequency
  have keep : withinCutoff (mf js (frozen o.frequency)) = true := by
    change withinCutoff (mf js (frozen o.frequency)).val = true
    rw [pu.value]
    exact below dom.inside
  rw [within_eq _ _ _ _ keep]
  apply StrainTracks.congr (projected (scale.mul branches.amplitude) (adapted_source o hs branches)
    (Tracks.constant t o.inclination))
  filter_upwards [pu.deriv.continuousAt.eventually (gt_mem_nhds dom.inside)] with v hv
  exact within_eq _ _ _ _ (below hv)


theorem StrainTracks.derivatives {z : ℝ → Strain ℝ} {j : Strain (Jet ℝ)} (h : StrainTracks t z j) :
    StrainDerivatives t z (strainTangent j) :=
  ⟨h.plusRe.deriv, h.plusIm.deriv, h.crossRe.deriv, h.crossIm.deriv, h.phase.deriv⟩

/-- The held-QNM public derivative freezes only the supplied pole frequencies. -/
theorem polarizationDerivative_source (o : Observer ℝ) (rd damp : ℝ) (hs : SourceTracks t s js)
    (hm : 0 < (s t).m1) (hn : 0 < (s t).m2) (dom : Domain (s t) o)
    (branches : BranchTracks t s js o (fun _ => rd) (fun _ => damp) (frozen rd) (frozen damp)) :
    StrainDerivatives t (fun v => waveform (s v) o rd damp)
      (polarizationDerivative js (fixedObserver o) rd damp) :=
  (waveform_source o hs hm hn dom branches).derivatives

/-- The branch conditions may use the actual returned remnant at the point. -/
def RemnantBranchTracks (data : QNMData) (t : ℝ) (s : ℝ → Source ℝ) (js : Source (Jet ℝ))
    (o : Observer ℝ) : Prop :=
  ∀ (r : ℝ → Remnant ℝ) (j : Remnant (Jet ℝ)), remnantQNM data (s t) = some (r t) →
    RemnantTracks t r j → BranchTracks t s js o (fun v => (r v).rd) (fun v => (r v).damp) j.rd j.damp

private theorem intrinsic_eq {A : Type} [Scalar A] (data : QNMData) (s : Source A) (o : Observer A)
    (r : Remnant A) (hr : remnantQNM data s = some r) :
    intrinsicWaveform data s o = some (waveform s o r.rd r.damp) := by
  unfold intrinsicWaveform
  rw [hr]
  rfl

theorem intrinsicWaveform_source (data : QNMData) (o : Observer ℝ) (hs : SourceTracks t s js)
    (sourceDom : SourceDomain (s t)) (dom : Domain (s t) o)
    (lookup : Tracks t (fun v => sourceSpin (s v)) (sourceSpin js) →
      CyclicQNMTracks data t (fun v => sourceSpin (s v)) (sourceSpin js))
    (branches : RemnantBranchTracks data t s js o) :
    TracksSome t (fun v => intrinsicWaveform data (s v) o)
      (intrinsicWaveform data js (fixedObserver o)) (StrainTracks t) := by
  obtain ⟨r,j,hr,hj,rem⟩ := remnantQNM_source data hs sourceDom lookup
  refine ⟨fun v => waveform (s v) o (r v).rd (r v).damp, waveform js (fixedObserver o) j.rd j.damp,
    ?_, intrinsic_eq data js (fixedObserver o) j hj, ?_⟩
  · filter_upwards [hr] with v hv
    exact intrinsic_eq data (s v) o (r v) hv
  · exact waveform_source o hs sourceDom.mass1_pos sourceDom.mass2_pos dom (branches r j hr.self_of_nhds rem)

/-- The exact four quadrature derivatives and phase derivative returned by the
production `intrinsicDerivative`. The scalar waveform succeeds locally, so
these are ordinary real derivatives of its successful outputs. -/
theorem intrinsicDerivative_source (data : QNMData) (o : Observer ℝ) (hs : SourceTracks t s js)
    (sourceDom : SourceDomain (s t)) (dom : Domain (s t) o)
    (lookup : Tracks t (fun v => sourceSpin (s v)) (sourceSpin js) →
      CyclicQNMTracks data t (fun v => sourceSpin (s v)) (sourceSpin js))
    (branches : RemnantBranchTracks data t s js o) :
    TracksSome t (fun v => intrinsicWaveform data (s v) o)
      (intrinsicDerivative data js (fixedObserver o)) (StrainDerivatives t) := by
  obtain ⟨z,j,hz,hj,h⟩ := intrinsicWaveform_source data o hs sourceDom dom lookup branches
  refine ⟨z, strainTangent j, hz, ?_, h.derivatives⟩
  unfold intrinsicDerivative
  rw [hj]
  rfl

end
end PhenomPhysicalProof
