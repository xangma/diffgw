import PhenomProjectionProof

/-! Mass and aligned-spin derivatives in IMRPhenomD, along arbitrary real curves.
The coordinates and calibration rows are those of Khan et al., arXiv:1508.07253v2,
Eqs. (2)–(4), (31) and Table V. The remnant spin, radiated energy and mass use
Husa et al., arXiv:1508.07250v2, Eqs. (3.6)–(3.8). The spin cap and the cyclic
Kerr frequency lookup are the project conventions in `PhenomDAuthority`. -/
namespace PhenomSourceProof
open PhenomDAuthority PhenomProjectionProof
open scoped Topology
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

structure SourceTracks (t : ℝ) (s : ℝ → Source ℝ) (j : Source (Jet ℝ)) : Prop where
  m1 : Tracks t (fun v => (s v).m1) j.m1
  m2 : Tracks t (fun v => (s v).m2) j.m2
  chi1 : Tracks t (fun v => (s v).chi1) j.chi1
  chi2 : Tracks t (fun v => (s v).chi2) j.chi2

structure CoordinateTracks (t : ℝ) (c : ℝ → Coordinates ℝ) (j : Coordinates (Jet ℝ)) : Prop where
  eta : Tracks t (fun v => (c v).eta) j.eta
  delta : Tracks t (fun v => (c v).delta) j.delta
  chiS : Tracks t (fun v => (c v).chiS) j.chiS
  chiA : Tracks t (fun v => (c v).chiA) j.chiA
  chiPN : Tracks t (fun v => (c v).chiPN) j.chiPN
  spin : Tracks t (fun v => (c v).spin) j.spin
  spinHat : Tracks t (fun v => (c v).spinHat) j.spinHat

structure RemnantTracks (t : ℝ) (r : ℝ → Remnant ℝ) (j : Remnant (Jet ℝ)) : Prop where
  mass : Tracks t (fun v => (r v).mass) j.mass
  spin : Tracks t (fun v => (r v).spin) j.spin
  rd : Tracks t (fun v => (r v).rd) j.rd
  damp : Tracks t (fun v => (r v).damp) j.damp

/-- The scalar program succeeds throughout a neighbourhood of t. Its jet also
succeeds, and its returned fields carry the derivatives of those scalar values. -/
def TracksSome {V J : Type} (t : ℝ) (real : ℝ → Option V) (jet : Option J)
    (tracks : (ℝ → V) → J → Prop) : Prop :=
  ∃ (v : ℝ → V) (j : J), (∀ᶠ x in 𝓝 t, real x = some (v x)) ∧ jet = some j ∧ tracks v j

def PairTracks (t : ℝ) (p : ℝ → ℝ × ℝ) (j : Jet ℝ × Jet ℝ) : Prop :=
  Tracks t (fun v => (p v).1) j.1 ∧ Tracks t (fun v => (p v).2) j.2

def CyclicQNMTracks (data : QNMData) (t : ℝ) (spin : ℝ → ℝ) (j : Jet ℝ) : Prop :=
  TracksSome t (fun v => cyclicQNM data (spin v)) (cyclicQNM data j) (PairTracks t)

def sourceSpin {A : Type} [Scalar A] (s : Source A) : A :=
  capFinalSpin (finalSpin s.coords.eta s.coords.spin)

def sourceMass {A : Type} [Scalar A] (s : Source A) : A :=
  finalMass (s.m1+s.m2) (radiated s.coords.eta s.coords.spinHat)

structure SourceDomain (s : Source ℝ) : Prop where
  mass1_pos : 0 < s.m1
  mass2_pos : 0 < s.m2
  energyDen : radiatedDenominator s.coords.eta s.coords.spinHat ≠ 0
  remnantMass : sourceMass s ≠ 0
  lowerCap : finalSpin s.coords.eta s.coords.spin ≠ -(q 0.999 : ℝ)
  upperCap : finalSpin s.coords.eta s.coords.spin ≠ (q 0.999 : ℝ)

variable {t : ℝ} {s : ℝ → Source ℝ} {js : Source (Jet ℝ)}

theorem coordinates_source (hs : SourceTracks t s js) (hm : 0 < (s t).m1) (hn : 0 < (s t).m2) :
    CoordinateTracks t (fun v => (s v).coords) js.coords := by
  let total := hs.m1.add hs.m2
  have ht : (s t).m1+(s t).m2 ≠ 0 := (add_pos hm hn).ne'
  let x := hs.m1.div total ht
  let y := hs.m2.div total ht
  let eta := x.mul y
  let spin := ((x.natPower 2).mul hs.chi1).add ((y.natPower 2).mul hs.chi2)
  have hnorm : 1-2*((s t).m1/((s t).m1+(s t).m2)*((s t).m2/((s t).m1+(s t).m2))) ≠ 0 := by
    intro hz
    field_simp [ht] at hz
    nlinarith [sq_pos_of_pos hm, sq_nonneg (s t).m2]
  let sum := hs.chi1.add hs.chi2
  let cn := Tracks.constant t
  exact ⟨eta, x.sub y, sum.divConst 2, (hs.chi1.sub hs.chi2).divConst 2,
    ((x.mul hs.chi1).add (y.mul hs.chi2)).sub ((((cn 38).mul eta).mul sum).divConst 113),
    spin, spin.div ((cn 1).sub ((cn 2).mul eta)) hnorm⟩

variable {e z : ℝ → ℝ} {je jz : Jet ℝ}

theorem evaluateFit_source (row : Vector Rat 11) (he : Tracks t e je) (hz : Tracks t z jz) :
    Tracks t (fun x => evaluateFit row (e x) (z x)) (evaluateFit row je jz) := by
  let p (i : Fin 11) := Tracks.constant t ((row[i] : Rat) : ℝ)
  let x := hz.sub (Tracks.constant t 1)
  let a := (p 2).add (he.mul ((p 3).add (he.mul (p 4))))
  let b := (p 5).add (he.mul ((p 6).add (he.mul (p 7))))
  let c := (p 8).add (he.mul ((p 9).add (he.mul (p 10))))
  exact ((p 0).add ((p 1).mul he)).add (x.mul (a.add (x.mul (b.add (x.mul c)))))

/-- Every fitted parameter uses the published row selected by the live model. -/
theorem fitted_source {c : ℝ → Coordinates ℝ} {jc : Coordinates (Jet ℝ)}
    (hc : CoordinateTracks t c jc) (p : Parameter) :
    Tracks t (fun v => fitted (c v) p) (fitted jc p) :=
  evaluateFit_source (printedRow p) hc.eta hc.chiPN

theorem calibrationPolynomial_source {n : Nat} (v : Vector Rat n) (hx : Tracks t z jz) :
    Tracks t (fun x => calibrationPolynomial (z x) v) (calibrationPolynomial jz v) := by
  unfold calibrationPolynomial
  generalize v.toList = coeffs
  induction coeffs with
  | nil => exact Tracks.constant t 0
  | cons a cs ih => exact (Tracks.constant t (a : ℝ)).add (hx.mul ih)

theorem finalSpin_source (he : Tracks t e je) (hs : Tracks t z jz) :
    Tracks t (fun v => finalSpin (e v) (z v)) (finalSpin je jz) := by
  let cal := Scalar.calibration (A := ℝ)
  let root := (Tracks.constant t 3).powQ (1/2) (by norm_num)
  let etaFit := calibrationPolynomial_source cal.spinEta he
  let linear := calibrationPolynomial_source cal.spinLinear hs
  let quadratic := calibrationPolynomial_source cal.spinQuadratic hs
  exact (hs.add (he.mul (((Tracks.constant t 2).mul root).add (he.mul etaFit)))).add
    ((he.mul hs).mul (linear.add (he.mul quadratic)))

theorem radiatedDenominator_source (he : Tracks t e je) (hs : Tracks t z jz) :
    Tracks t (fun v => radiatedDenominator (e v) (z v)) (radiatedDenominator je jz) :=
  (Tracks.constant t 1).add (hs.mul (calibrationPolynomial_source realScalar.calibration.energyDen he))

theorem radiated_source (he : Tracks t e je) (hs : Tracks t z jz)
    (nonzero : radiatedDenominator (e t) (z t) ≠ 0) :
    Tracks t (fun v => radiated (e v) (z v)) (radiated je jz) := by
  let ns := he.mul (calibrationPolynomial_source realScalar.calibration.energyNS he)
  let numerator := (Tracks.constant t 1).add (hs.mul (calibrationPolynomial_source realScalar.calibration.energyNum he))
  exact (ns.mul numerator).div (radiatedDenominator_source he hs) nonzero

theorem finalMass_source (hm : Tracks t e je) (hf : Tracks t z jz) :
    Tracks t (fun v => finalMass (e v) (z v)) (finalMass je jz) :=
  hm.mul ((Tracks.constant t 1).sub hf)

theorem qnmTotalMass_source {ordinate : ℝ → ℝ} {jo : Jet ℝ}
    (hm : Tracks t e je) (hr : Tracks t z jz) (ho : Tracks t ordinate jo) (nonzero : z t ≠ 0) :
    Tracks t (fun v => qnmTotalMass (e v) (z v) (ordinate v)) (qnmTotalMass je jz jo) :=
  (hm.mul ho).div hr nonzero

private abbrev limit : ℝ := q 0.999

private theorem cap_real (a : ℝ) :
    capFinalSpin a = if a < -limit then -limit else if limit < a then limit else a := by
  change (if decide (a < -limit) = true then -limit else
    if decide (limit < a) = true then limit else a) = _
  simp only [decide_eq_true_eq]

private theorem cap_jet (a : Jet ℝ) :
    capFinalSpin a = if a.val < -limit then -frozen limit else
      if limit < a.val then frozen limit else a := by
  change (if decide (a.val < -limit) = true then -frozen limit else
    if decide (limit < a.val) = true then frozen limit else a) = _
  simp only [decide_eq_true_eq]

private theorem tracks_of_eventuallyEq {f g : ℝ → ℝ} {j : Jet ℝ}
    (hg : Tracks t g j) (h : f =ᶠ[𝓝 t] g) : Tracks t f j :=
  ⟨hg.value.trans h.self_of_nhds.symm, hg.deriv.congr_of_eventuallyEq h⟩

/-- The exact switching spins are excluded. In each saturated open interval
the jet is constant; the interior retains the full fitted spin derivative. -/
theorem capFinalSpin_source (hz : Tracks t z jz) (lower : z t ≠ -(q 0.999 : ℝ))
    (upper : z t ≠ (q 0.999 : ℝ)) :
    Tracks t (fun v => capFinalSpin (z v)) (capFinalSpin jz) := by
  rw [cap_jet, hz.value]
  by_cases low : z t < -limit
  · rw [ite_eq_left low]
    apply tracks_of_eventuallyEq (Tracks.constant t limit).neg
    filter_upwards [hz.deriv.continuousAt.eventually_lt (g := fun _ => -limit) continuousAt_const low] with x hx
    exact (cap_real _).trans (ite_eq_left hx)
  rw [ite_eq_right low]
  have gt : -limit < z t := lt_of_le_of_ne (not_lt.mp low) lower.symm
  have above := (continuousAt_const (y := -limit)).eventually_lt hz.deriv.continuousAt gt
  by_cases high : limit < z t
  · rw [ite_eq_left high]
    apply tracks_of_eventuallyEq (Tracks.constant t limit)
    have upperRegion := (continuousAt_const (y := limit)).eventually_lt hz.deriv.continuousAt high
    filter_upwards [above, upperRegion] with x hx hy
    simp only [cap_real, ite_eq_right (not_lt.mpr hx.le), ite_eq_left hy]
  rw [ite_eq_right high]
  apply tracks_of_eventuallyEq hz
  have lt : z t < limit := lt_of_le_of_ne (not_lt.mp high) upper
  have below := hz.deriv.continuousAt.eventually_lt (g := fun _ => limit) continuousAt_const lt
  filter_upwards [above, below] with x hx hy
  simp only [cap_real, ite_eq_right (not_lt.mpr hx.le), ite_eq_right (not_lt.mpr hy.le)]

theorem sourceMass_tracks (hs : SourceTracks t s js) (hm : 0 < (s t).m1) (hn : 0 < (s t).m2)
    (den : radiatedDenominator (s t).coords.eta (s t).coords.spinHat ≠ 0) :
    Tracks t (fun v => sourceMass (s v)) (sourceMass js) := by
  have hc := coordinates_source hs hm hn
  exact finalMass_source (hs.m1.add hs.m2) (radiated_source hc.eta hc.spinHat den)

theorem sourceSpin_tracks (hs : SourceTracks t s js) (hm : 0 < (s t).m1) (hn : 0 < (s t).m2)
    (lower : finalSpin (s t).coords.eta (s t).coords.spin ≠ -(q 0.999 : ℝ))
    (upper : finalSpin (s t).coords.eta (s t).coords.spin ≠ (q 0.999 : ℝ)) :
    Tracks t (fun v => sourceSpin (s v)) (sourceSpin js) := by
  have hc := coordinates_source hs hm hn
  exact capFinalSpin_source (finalSpin_source hc.eta hc.spin) lower upper

private def fromCyclic {A : Type} [Scalar A] (s : Source A) (p : A × A) : Remnant A :=
  ⟨sourceMass s,sourceSpin s,qnmTotalMass (s.m1+s.m2) (sourceMass s) p.1,
    qnmTotalMass (s.m1+s.m2) (sourceMass s) p.2⟩

private theorem remnant_of_cyclic {A : Type} [Scalar A] (data : QNMData) (s : Source A)
    (p : A × A) (h : cyclicQNM data (sourceSpin s) = some p) :
    remnantQNM data s = some (fromCyclic s p) := by
  change (cyclicQNM data (sourceSpin s)).bind (fun p => some (fromCyclic s p)) = _
  rw [h]
  rfl

/-- A successfully differentiable cyclic lookup suffices for all four outputs
of the live optional remnant program, with both masses and spins varying. -/
theorem remnantQNM_source (data : QNMData) (hs : SourceTracks t s js) (dom : SourceDomain (s t))
    (lookup : Tracks t (fun v => sourceSpin (s v)) (sourceSpin js) →
      CyclicQNMTracks data t (fun v => sourceSpin (s v)) (sourceSpin js)) :
    TracksSome t (fun v => remnantQNM data (s v)) (remnantQNM data js) (RemnantTracks t) := by
  have hm := sourceMass_tracks hs dom.mass1_pos dom.mass2_pos dom.energyDen
  have ha := sourceSpin_tracks hs dom.mass1_pos dom.mass2_pos dom.lowerCap dom.upperCap
  obtain ⟨p,jp,eqReal,eqJet,hre,hdamp⟩ := lookup ha
  refine ⟨fun v => fromCyclic (s v) (p v), fromCyclic js jp, ?_,
    remnant_of_cyclic data js jp eqJet, hm, ha, ?_, ?_⟩
  · filter_upwards [eqReal] with v hv
    exact remnant_of_cyclic data (s v) (p v) hv
  · exact qnmTotalMass_source (hs.m1.add hs.m2) hm hre dom.remnantMass
  · exact qnmTotalMass_source (hs.m1.add hs.m2) hm hdamp dom.remnantMass

end
end PhenomSourceProof
