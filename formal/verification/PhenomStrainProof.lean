import PhenomFrequencyProof

/-! Real frequency derivative of the physical IMRPhenomD evaluator below
the hard cutoff. Source, reference frequency and remnant are fixed. The
intrinsic derivatives include the matching points (Khan et al., Eqs. 21–26,
35). The SI conversion is the one used by PhenomDAuthority.waveform. -/
namespace PhenomStrainProof
open PhenomDAuthority PhenomProjectionProof PhenomFrequencyProof PhenomJoinProof
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

def mass (s : Source ℝ) : ℝ :=
  (s.m1+s.m2)*132712440000000000000 / natPower (299792458 : ℝ) 3

theorem mass_eq (s : Source ℝ) :
    mass s = (s.m1+s.m2)*132712440000000000000 / (299792458 : ℝ)^3 := by
  rw [mass, Tracks.natPower_real]

def distance (o : Observer ℝ) : ℝ :=
  o.distance*1000000*648000*149597870700/(Real.pi*299792458)

def amp (s : Source ℝ) (o : Observer ℝ) (rd damp f : ℝ) :=
  physicalScale f (mass s) (distance o) s.coords.eta * amplitude s.coords rd damp (mass s*f)

def psi (s : Source ℝ) (o : Observer ℝ) (rd damp f : ℝ) :=
  let c := s.coords
  let ref := o.referenceHz.map fun r => (mass s*r, phase c rd damp (mass s*r))
  phaseAdapter (phase c rd damp (mass s*f)) (mass s*f) (peakGauge c rd damp)
    f o.tc o.phic ref

def scaleJet (m d e f : ℝ) :=
  physicalScale (unit f) (frozen m) (frozen d) (frozen e)

theorem scale_tracks {f m d e : ℝ} (hf : 0 < f) (hm : 0 < m) (hd : 0 < d) (he : 0 < e) :
    Tracks f (fun u => physicalScale u m d e) (scaleJet m d e f) := by
  let k := Tracks.constant f
  have ne : Scalar.powQ Real.pi (2/3)*d*Scalar.powQ f (7/6) ≠ 0 := by
    exact (mul_pos (mul_pos (Real.rpow_pos_of_pos Real.pi_pos _) hd)
      (Real.rpow_pos_of_pos hf _)).ne'
  have den := (((k Real.pi).powQ (2/3) Real.pi_pos).mul (k d)).mul
    ((unit_tracks f).powQ (7/6) hf)
  have num := ((((k 5).mul (k e)).divConst 24).powQ (1/2)
    (show 0 < 5*e/24 by positivity)).mul ((k m).powQ (5/6) hm)
  exact num.div den ne

structure Domain (s : Source ℝ) (o : Observer ℝ) (rd damp f : ℝ) : Prop where
  freq : 0 < f
  total : 0 < mass s
  dist : 0 < distance o
  eta : 0 < s.coords.eta
  width : fitted s.coords .gamma3*damp ≠ 0
  ampOrder : ampLeft < peak s.coords rd damp
  phaseOrder : phaseLeft < rd/2
  inside : mass s*f < (1:ℝ)/5

def ampSlope (s : Source ℝ) (o : Observer ℝ) (rd damp f : ℝ) :=
  let m := mass s
  let c := s.coords
  (scaleJet m (distance o) c.eta f).slope * amplitude c rd damp (m*f) +
    physicalScale f m (distance o) c.eta * (amplitudeSlope c rd damp (m*f)*m)

def psiSlope (s : Source ℝ) (o : Observer ℝ) (rd damp f : ℝ) :=
  (phaseSlope s.coords rd damp (mass s*f) - peakGauge s.coords rd damp) * mass s +
    2*Real.pi*o.tc

variable {s : Source ℝ} {o : Observer ℝ} {rd damp f : ℝ}

theorem amp_deriv (dom : Domain s o rd damp f) :
    HasDerivAt (amp s o rd damp) (ampSlope s o rd damp f) f := by
  have sc := scale_tracks dom.freq dom.total dom.dist dom.eta
  have dh := amplitude_frequency s.coords rd damp _ (mul_pos dom.total dom.freq)
    dom.width dom.ampOrder
  have dm := (hasDerivAt_id' f).const_mul (mass s)
  rw [mul_one] at dm
  exact sc.deriv.mul (dh.comp f dm)

theorem psi_deriv (dom : Domain s o rd damp f) :
    HasDerivAt (psi s o rd damp) (psiSlope s o rd damp f) f := by
  have hd := (mul_ne_zero_iff.mp dom.width).2
  have dp := phase_frequency s.coords rd damp _ (mul_pos dom.total dom.freq)
    dom.eta.ne' hd dom.phaseOrder
  have dm := (hasDerivAt_id' f).const_mul (mass s)
  rw [mul_one] at dm
  have time := ((hasDerivAt_id' f).const_mul (2*Real.pi)).mul_const o.tc
  rw [mul_one] at time
  unfold psi
  cases o.referenceHz with
  | none =>
    have base := ((dp.comp f dm).sub_const (Real.pi/4)).sub (dm.const_mul (peakGauge s.coords rd damp))
    apply (((base.add time).sub_const (2*o.phic))).congr_deriv
    unfold psiSlope
    ring
  | some r =>
    have base := ((dp.comp f dm).sub_const (phase s.coords rd damp (mass s*r))).sub
      ((dm.sub_const (mass s*r)).const_mul (peakGauge s.coords rd damp))
    apply (((base.add time).sub_const (2*o.phic))).congr_deriv
    unfold psiSlope
    ring

theorem waveform_eq (s : Source ℝ) (o : Observer ℝ) (rd damp f : ℝ) (hf : mass s*f < 1/5) :
    waveform s {o with frequency := f} rd damp =
      polarizations (amp s o rd damp f) (psi s o rd damp f) o.inclination := by
  have cut : (!withinCutoff (mass s*f)) = false := by
    have eq : (q (1/5) : ℝ) = (1:ℝ)/5 := by
      change ((1/5 : Rat) : ℝ) = _
      norm_num
    unfold withinCutoff
    rw [eq, Bool.not_not]
    change decide ((1:ℝ)/5 < mass s*f) = false
    exact decide_eq_false (not_lt.mpr hf.le)
  dsimp only [waveform]
  split
  · rename_i h
    change (!withinCutoff (mass s*f)) = true at h
    rw [cut] at h
    contradiction
  · rfl

inductive Component where
  | plusRe | plusIm | crossRe | crossIm | phase

def Component.read (k : Component) (z : Strain ℝ) : ℝ :=
  match k with
  | .plusRe => z.plusRe | .plusIm => z.plusIm
  | .crossRe => z.crossRe | .crossIm => z.crossIm | .phase => z.phase

def tangent (s : Source ℝ) (o : Observer ℝ) (rd damp f : ℝ) :=
  strainTangent (polarizations
    (⟨amp s o rd damp f, ampSlope s o rd damp f⟩ : Jet ℝ)
    ⟨psi s o rd damp f, psiSlope s o rd damp f⟩ ⟨o.inclination, 0⟩)

/-- Both polarizations and the reported phase of the physical evaluator.
    The final projection uses the proved jet rule. The two join derivatives
    are formed from the adjacent branch slopes. The reference is fixed. -/
theorem waveform_frequency (dom : Domain s o rd damp f) (k : Component) :
    HasDerivAt (fun t => k.read (waveform s {o with frequency := t} rd damp))
      (k.read (tangent s o rd damp f)) f := by
  have projected := polarizations_hasDerivAt
    ⟨_, _, amp_deriv dom⟩ ⟨_, _, psi_deriv dom⟩
    ⟨fun _ => o.inclination, 0, hasDerivAt_const f _⟩
  have h : HasDerivAt (fun t => k.read
      (polarizations (amp s o rd damp t) (psi s o rd damp t) o.inclination))
      (k.read (tangent s o rd damp f)) f := by
    obtain ⟨pr, pi, cr, ci, ph⟩ := projected
    cases k
    · exact pr
    · exact pi
    · exact cr
    · exact ci
    · exact ph
  apply h.congr_of_eventuallyEq
  filter_upwards [(continuousAt_id.const_mul (mass s)).eventually
    (gt_mem_nhds dom.inside)] with t ht
  exact congrArg k.read (waveform_eq s o rd damp t ht)

end
end PhenomStrainProof
