import PhenomMixedProof

/-! Simultaneous source and frequency derivatives of the IMRPhenomD branches
in Khan et al., arXiv:1508.07253v2, Eqs. (14), (16), (19), (27)–(30)
and Appendix B. The coordinates and fitted rows vary along arbitrary curves.
The ringdown and damping frequencies can vary along the same curve. -/
namespace PhenomMovingProof
open PhenomMixedProof PhenomDAuthority PhenomProjectionProof PhenomSourceProof
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section
variable {t : ℝ} {c : ℝ → Coordinates ℝ} {jc : Coordinates (Jet ℝ)}
variable {u rd damp : ℝ → ℝ} {ju jr jd : Jet ℝ}

/- Project the value field of the nested proof. This checks the ordinary
branch and the frequency slope against the same arithmetic. -/
set_option maxHeartbeats 1200000

theorem amplitudeInspiral_source (hc : CoordinateTracks t c jc) (hu : Tracks t u ju)
    (positive : 0 < u t) :
    Tracks t (fun v => amplitudeInspiral (c v) (u v)) (amplitudeInspiral jc ju) :=
  (amplitudeInspiral_mixed hc hu positive).val

theorem phasePN_source (hc : CoordinateTracks t c jc) (hu : Tracks t u ju)
    (positive : 0 < u t) (eta : (c t).eta ≠ 0) :
    Tracks t (fun v => phasePN (c v) (u v)) (phasePN jc ju) :=
  (phasePN_mixed hc hu positive eta).val

theorem phaseInspiral_source (hc : CoordinateTracks t c jc) (hu : Tracks t u ju)
    (positive : 0 < u t) (eta : (c t).eta ≠ 0) :
    Tracks t (fun v => phaseInspiral (c v) (u v)) (phaseInspiral jc ju) :=
  (phaseInspiral_mixed hc hu positive eta).val

theorem phaseIntermediate_source (hc : CoordinateTracks t c jc) (hu : Tracks t u ju)
    (positive : 0 < u t) (eta : (c t).eta ≠ 0) :
    Tracks t (fun v => phaseIntermediate (c v) (u v)) (phaseIntermediate jc ju) :=
  (phaseIntermediate_mixed hc hu positive eta).val

theorem phaseMR_source (hc : CoordinateTracks t c jc) (hr : Tracks t rd jr) (hd : Tracks t damp jd)
    (hu : Tracks t u ju) (positive : 0 < u t) (eta : (c t).eta ≠ 0) (width : damp t ≠ 0) :
    Tracks t (fun v => phaseMR (c v) (rd v) (damp v) (u v)) (phaseMR jc jr jd ju) :=
  (phaseMR_mixed hc hr hd hu positive eta width).val

theorem amplitudeMR_source {g1 g2 g3 : ℝ → ℝ} {j1 j2 j3 : Jet ℝ}
    (hu : Tracks t u ju) (hr : Tracks t rd jr) (hd : Tracks t damp jd)
    (h1 : Tracks t g1 j1) (h2 : Tracks t g2 j2) (h3 : Tracks t g3 j3) (width : g3 t * damp t ≠ 0) :
    Tracks t (fun v => amplitudeMR (u v) (rd v) (damp v) (g1 v) (g2 v) (g3 v))
      (amplitudeMR ju jr jd j1 j2 j3) :=
  (amplitudeMR_mixed hu hr hd h1 h2 h3 width).val

/-- Specialize the moving Lorentzian to the actual three fitted rows. -/
theorem amplitudeMR_fitted_source (hc : CoordinateTracks t c jc) (hu : Tracks t u ju)
    (hr : Tracks t rd jr) (hd : Tracks t damp jd) (width : fitted (c t) .gamma3 * damp t ≠ 0) :
    Tracks t (fun v => amplitudeMR (u v) (rd v) (damp v)
      (fitted (c v) .gamma1) (fitted (c v) .gamma2) (fitted (c v) .gamma3))
      (amplitudeMR ju jr jd (fitted jc .gamma1) (fitted jc .gamma2) (fitted jc .gamma3)) :=
  amplitudeMR_source hu hr hd (fitted_source hc _) (fitted_source hc _) (fitted_source hc _) width

end
end PhenomMovingProof
