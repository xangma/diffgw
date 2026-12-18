import PhenomJoinProof

/-! Derivatives of the complete IMRPhenomD intrinsic amplitude and phase
as functions of dimensionless frequency u = Mf, including the matching
frequencies. All binary, calibration and ringdown inputs are fixed. -/
namespace PhenomFrequencyProof
open PhenomJoinProof PhenomIntrinsicProof PhenomProjectionProof PhenomDAuthority
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

private theorem pieces {u l r : ℝ} (order : l < r)
    {f i m h di dm dh : ℝ → ℝ}
    (eq : f = joined l i (joined r m h))
    (hi : HasDerivAt i (di u) u) (hm : HasDerivAt m (dm u) u) (hh : HasDerivAt h (dh u) u)
    (ends : HasDerivAt f (di l) l ∧ HasDerivAt f (dm r) r) :
    HasDerivAt f (joined l di (joined r dm dh) u) u := by
  rcases lt_trichotomy u l with low | rfl | high
  · simp only [joined, ite_eq_left low.le]
    apply hi.congr_of_eventuallyEq
    filter_upwards [gt_mem_nhds low] with v hv
    simp [eq, joined, hv.le]
  · simpa [joined] using ends.1
  rcases lt_trichotomy u r with mid | rfl | upper
  · simp only [joined, ite_eq_right (not_le.mpr high), ite_eq_left mid.le]
    apply hm.congr_of_eventuallyEq
    filter_upwards [lt_mem_nhds high, gt_mem_nhds mid] with v hv hv'
    simp [eq, joined, not_le.mpr hv, hv'.le]
  · simpa [joined, not_le.mpr order] using ends.2
  · simp only [joined, ite_eq_right (not_le.mpr high), ite_eq_right (not_le.mpr upper)]
    apply hh.congr_of_eventuallyEq
    filter_upwards [lt_mem_nhds upper] with v hv
    simp [eq, joined, not_le.mpr (order.trans hv), not_le.mpr hv]

def phaseSlope (c : Coordinates ℝ) (rd damp : ℝ) : ℝ → ℝ :=
  let mr := fun u => (phaseMR (liftCoordinates c) (frozen rd) (frozen damp) (unit u)).slope
  joined phaseLeft (fun u => (phaseInspiral (liftCoordinates c) (unit u)).slope)
    (joined (rd/2) (pmSlope c) (fun u => mr u + (pmSlope c (rd/2) - mr (rd/2))))

theorem phase_frequency (c : Coordinates ℝ) (rd damp u : ℝ) (positive : 0 < u)
    (he : c.eta ≠ 0) (hd : damp ≠ 0) (order : phaseLeft < rd/2) :
    HasDerivAt (phase c rd damp) (phaseSlope c rd damp u) u := by
  unfold phaseSlope
  refine pieces order (phase_eq c rd damp) ?_ ?_ ?_ ?_
  · exact (phaseInspiral_frequency c (unit_tracks u) positive he).deriv
  · exact shift_deriv _ _ (phaseIntermediate_frequency c (unit_tracks u) positive he).deriv
  · exact shift_deriv _ _ (phaseMR_frequency c rd damp (unit_tracks u) positive he hd).deriv
  · exact phase_joins c rd damp he hd order

private def fixed (u v : ℝ) : InputAt u := ⟨fun _ => v, 0, hasDerivAt_const u v⟩
private def variableAt (u : ℝ) : InputAt u := ⟨id, 1, hasDerivAt_id u⟩

def middleAmpSlope (c : Coordinates ℝ) (rd damp u : ℝ) : ℝ :=
  let j := fun v => (fixed u v).jet
  (collocation (unit u) (j ampLeft) (j (peak c rd damp)) (j (leftJet c).val)
    (j (fitted c .v2)) (j (rightJet c rd damp).val) (j (leftJet c).slope)
    (j (rightJet c rd damp).slope)).slope

def amplitudeSlope (c : Coordinates ℝ) (rd damp : ℝ) : ℝ → ℝ :=
  joined ampLeft (fun u => (amplitudeInspiral (liftCoordinates c) (unit u)).slope)
    (joined (peak c rd damp) (middleAmpSlope c rd damp)
      (fun u => (amplitudeMR (unit u) (frozen rd) (frozen damp)
        (frozen (fitted c .gamma1)) (frozen (fitted c .gamma2)) (frozen (fitted c .gamma3))).slope))

theorem amplitude_frequency (c : Coordinates ℝ) (rd damp u : ℝ) (positive : 0 < u)
    (width : fitted c .gamma3*damp ≠ 0) (order : ampLeft < peak c rd damp) :
    HasDerivAt (amplitude c rd damp) (amplitudeSlope c rd damp u) u := by
  have interp (v : ℝ) : HasDerivAt (interpolated c rd damp) (middleAmpSlope c rd damp v) v :=
    (collocation_deriv (variableAt v) (fixed v ampLeft) (fixed v (peak c rd damp))
      (fixed v (leftJet c).val) (fixed v (fitted c .v2)) (fixed v (rightJet c rd damp).val)
      (fixed v (leftJet c).slope) (fixed v (rightJet c rd damp).slope) order).deriv
  have ends := amplitude_joins c rd damp width order
  have edge := collocation_endpoints ampLeft (peak c rd damp) (leftJet c).val
    (fitted c .v2) (rightJet c rd damp).val (leftJet c).slope (rightJet c rd damp).slope order
  have same := (interp (peak c rd damp)).unique edge.2.2.2.2
  unfold amplitudeSlope
  refine pieces order (amplitude_eq c rd damp) ?_ (interp u) ?_ ?_
  · exact (amplitudeInspiral_frequency c (unit_tracks u) positive).deriv
  · exact (amplitudeMR_frequency rd damp (fitted c .gamma1) (fitted c .gamma2)
      (fitted c .gamma3) (unit_tracks u) width).deriv
  · exact ⟨ends.1, ends.2.congr_deriv same.symm⟩

end
end PhenomFrequencyProof
