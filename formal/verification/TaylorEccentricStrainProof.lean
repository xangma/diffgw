import TaylorEccentricProof

/-! Physical TaylorF2Ecc strain from the second-harmonic small-eccentricity
phase in Moore et al., arXiv:1605.00304v2, Eq. (6.26). Its correction is
evaluated at both the signal and phase-reference frequencies, with the same
physical eccentricity epoch. The live strain selects the complete 3PN row. -/
namespace TaylorEccentricProof
open PhysicalTaylorAuthority TaylorParameterProof TaylorPhaseProof TaylorProjectionProof
noncomputable section

def inputsAt (a : Analytic ℝ) (b : BinaryPath) (e f₀ f : Curve) : Bindings :=
  bindings a b.ratio (vAt b.mass f) (vAt b.mass f₀) e

def correction (o : Order) (a : Analytic ℝ) (b : BinaryPath) (e f₀ f : Curve) : Curve :=
  rowValue o a b.ratio (vAt b.mass f) (vAt b.mass f₀) e

def referenceTangent (o : Order) (a : Analytic ℝ) (b : BinaryPath) (e f₀ r : Curve) (x : ℝ) :=
  deriv (correction o a b e f₀ b.f) x - deriv (correction o a b e f₀ r) x

/-- The typed authority binds the same η, v, v₀, e₀ and constants as the packed
rows. Its second phase uses the reference frequency while v₀ is shared. -/
theorem reference_eq (o : Order) {a : Analytic ℝ} (op : RealPhase a)
    (b : BinaryPath) (e f₀ r : Curve) (t : ℝ) :
    eccentricReference a (b.source t) (e t) (f₀ t) (b.f t) (r t) o.degree =
      correction o a b e f₀ b.f t - correction o a b e f₀ r t := by
  dsimp only [eccentricReference]
  have speedEq (f : Curve) : a.pow (a.π * (b.source t).binary.mass * f t) 1 3 = vAt b.mass f t := by
    simp [op.pi, op.pow, BinaryPath.source, vAt, speed]
  rw [speedEq b.f, speedEq f₀, speedEq r]
  cases o <;> rfl

def totalPhase (a : Analytic ℝ) (b : BinaryPath) (e f₀ r : Curve) : Curve := fun t =>
  observedPhase .circular a (b.source t) (fun _ => false) (b.f t) (some (r t)) +
    eccentricReference a (b.source t) (e t) (f₀ t) (b.f t) (r t) 6

def phaseTangent (a : Analytic ℝ) (b : BinaryPath) (e f₀ r : Curve) (x : ℝ) :=
  b.phaseTangent a x + referenceTangent .n6 a b e f₀ r x

structure EccentricStages (a : Analytic ℝ) (b : BinaryPath) (e f₀ r : Curve) (x : ℝ) : Prop where
  circular : BinaryPath.PhaseStages b a (fun _ => false) x
  epoch : Stage "velocity" (speedInputs b.mass f₀) (vAt b.mass f₀) x
  signal : ∀ o, Stage o.key (inputsAt a b e f₀ b.f) (correction o a b e f₀ b.f) x
    EccentricAuthority.phaseExpressions
  reference : ∀ o, Stage o.key (inputsAt a b e f₀ r) (correction o a b e f₀ r) x
    EccentricAuthority.phaseExpressions
  difference : ∀ o, HasDerivAt (fun t =>
    eccentricReference a (b.source t) (e t) (f₀ t) (b.f t) (r t) o.degree) (referenceTangent o a b e f₀ r x) x
  derivative : HasDerivAt (totalPhase a b e f₀ r) (phaseTangent a b e f₀ r x) x

/-- The eccentricity may also be zero. Only masses, distance and the three
physical frequencies must be positive. No velocity is imposed on e₀ or f₀. -/
theorem phase_parameters {a : Analytic ℝ} (op : RealPhase a) {b : BinaryPath} {e f₀ r : Curve} {x : ℝ}
    (h : b.Regular x) (gauge : b.ref = some r)
    (de : DifferentiableAt ℝ e x) (d₀ : DifferentiableAt ℝ f₀ x) (p₀ : 0 < f₀ x) :
    EccentricStages a b e f₀ r x := by
  obtain ⟨dr, pr⟩ := h.reference r (by simp [gauge])
  have circ := BinaryPath.phase_parameters op (fun _ => false) h
  have epoch := speed_stage h.mass d₀ h.mass_pos p₀
  have stageAt (o : Order) (f : Curve) (df : DifferentiableAt ℝ f x) (pf : 0 < f x) :
      Stage o.key (inputsAt a b e f₀ f) (correction o a b e f₀ f) x EccentricAuthority.phaseExpressions := by
    have positive (z : Curve) (pz : 0 < z x) : 0 < vAt b.mass z x := by
      unfold vAt speed
      have := h.mass_pos
      positivity
    exact phase_stage o op h.ratio (speed_stage h.mass df h.mass_pos pf).diff epoch.diff de h.ratio_pos
      (positive f pf) (positive f₀ p₀)
  have difference (o : Order) : HasDerivAt (fun t =>
      eccentricReference a (b.source t) (e t) (f₀ t) (b.f t) (r t) o.degree)
      (referenceTangent o a b e f₀ r x) x := by
    simp only [reference_eq o op b e f₀ r]
    exact (stageAt o b.f h.f h.positiveF).diff.hasDerivAt.sub (stageAt o r dr pr).diff.hasDerivAt
  have base : HasDerivAt (fun t => observedPhase .circular a (b.source t) (fun _ => false) (b.f t)
      (some (r t))) (b.phaseTangent a x) x := by
    have atRef : b.phase a (fun _ => false) = fun t => observedPhase .circular a (b.source t)
        (fun _ => false) (b.f t) (some (r t)) := by
      funext t
      unfold BinaryPath.phase
      rw [gauge]
      rfl
    exact atRef ▸ circ.derivative
  exact ⟨circ, epoch, fun o => stageAt o b.f h.f h.positiveF, fun o => stageAt o r dr pr,
    difference, base.add (difference .n6)⟩

structure StrainCertificate (a : Analytic ℝ) (b : BinaryPath) (e f₀ r : Curve) (x : ℝ) : Prop where
  phase : EccentricStages a b e f₀ r x
  amplitude : Export "amplitude" (b.ampEnv x) (b.amp a x) (b.ampTangent x)
  projected : VaryingProjected a (b.amp a) (totalPhase a b e f₀ r) b.inclination x (b.ampTangent x)
    (phaseTangent a b e f₀ r x) (deriv b.inclination x)
  derivative : ∀ c, HasDerivAt (fun t => component c
      (eccentricStrain a (b.source t) (e t) (f₀ t) (b.f t) (r t)))
    (varyingTangent c (b.amp a x) (totalPhase a b e f₀ r x) (b.inclination x)
      (b.ampTangent x) (phaseTangent a b e f₀ r x) (deriv b.inclination x)) x

/-- Both complex polarizations, including the physical parameter and epoch
chain through the actual order-six eccentric strain. -/
theorem strain_parameters {a : Analytic ℝ} (op : RealPhase a)
    (hc : a.cos = Real.cos) (hs : a.sin = Real.sin) {b : BinaryPath} {e f₀ r : Curve} {x : ℝ}
    (h : b.Regular x) (gauge : b.ref = some r)
    (de : DifferentiableAt ℝ e x) (d₀ : DifferentiableAt ℝ f₀ x) (p₀ : 0 < f₀ x) :
    StrainCertificate a b e f₀ r x := by
  have ph := phase_parameters op h gauge de d₀ p₀
  obtain ⟨amp, packed⟩ := BinaryPath.amplitude_parameters op h
  have projected := project_varying a hc hs amp ph.derivative h.inclination.hasDerivAt
  refine ⟨ph, packed, projected, fun c => ?_⟩
  obtain ⟨_, _, _, _, _, physical⟩ := projected c
  exact physical

end
end TaylorEccentricProof
