import TaylorModeGeometryProof
import TaylorModeScalarProof

/-! Arbitrary fixed lists of catalog harmonics of the unwindowed TaylorF2
carrier. Only the phase is evaluated at 2f/m. A reference frequency follows
the same map. The result is the signed, complex polarization sum. -/
namespace TaylorModeProof
open TaylorParameterProof TaylorPhaseProof TaylorSpinProof TaylorModeRows
open TaylorProjectionProof PhysicalTaylorAuthority
noncomputable section

def mapped (b : SpinPath) (p : Mode) : SpinPath :=
  { b with f := scaled p b.f, ref := b.ref.map (scaled p) }

def source (b : SpinPath) (az : Curve) (t : ℝ) : Source ℝ :=
  { b.source t with azimuth := az t }

def delta (b : SpinPath) : Curve := fun y => (b.source y).binary.delta

def modeRow (a : Analytic ℝ) (b : SpinPath) (p : Mode) :=
  result a (delta b) (vAt b.toBinaryPath.mass b.f) (halfCos b.inclination) (halfSin b.inclination) p

def mag (a : Analytic ℝ) (b : SpinPath) (p : Mode) :=
  magnitude a (b.toBinaryPath.amp a) (modeRow a b p .ratio)

def psi (a : Analytic ℝ) (b : SpinPath) (on : Selection) (p : Mode) :=
  converted p (phase .alignedSpin a (mapped b p) on)

def wp (a : Analytic ℝ) (b : SpinPath) (az : Curve) (p : Mode) :=
  geometry .plus (angular a p az) (modeRow a b p .plus)

def wc (a : Analytic ℝ) (b : SpinPath) (az : Curve) (p : Mode) :=
  geometry .cross (angular a p az) (modeRow a b p .cross)

def output (a : Analytic ℝ) (b : SpinPath) (az : Curve) (on : Selection) (c : Channel) (p : Mode) :=
  signal c (mag a b p) (psi a b on p) (wp a b az p) (wc a b az p)

variable {a : Analytic ℝ} {b : SpinPath} {az : Curve} {x : ℝ}

private theorem regular_map (op : RealPhase a) (p : Mode) (h : b.Regular x) :
    (mapped b p).Regular x := by
  have pos (f : Curve) (hf : 0 < f x) : 0 < scaled p f x :=
    div_pos (mul_pos (by norm_num) hf) (m_pos p)
  have d (f : Curve) (hf : DifferentiableAt ℝ f x) : DifferentiableAt ℝ (scaled p f) x :=
    (scalar_stage op p .frequency hf).diff
  refine ⟨⟨h.binary.m1,h.binary.m2,h.binary.distance,h.binary.inclination,h.binary.tc,h.binary.phic,
    d b.f h.binary.f,h.binary.positive1,h.binary.positive2,h.binary.positiveD,
    pos b.f h.binary.positiveF,?_⟩, h.chi1,h.chi2,h.lambda1,h.lambda2⟩
  intro r hr
  change r ∈ b.ref.map (scaled p) at hr
  cases e : b.ref with
  | none => simp [e] at hr
  | some f =>
    simp [e] at hr
    subst r
    obtain ⟨df,pf⟩ := h.binary.reference f (by simp [e])
    exact ⟨d f df,pos f pf⟩

structure Certificate (a : Analytic ℝ) (b : SpinPath) (az : Curve) (on : Selection) (p : Mode) (x : ℝ) : Prop where
  frequency : ScalarStage a p .frequency b.f x
  reference : ∀ r ∈ b.ref, ScalarStage a p .frequency r x
  phase22 : TaylorSpinProof.PhaseStages .alignedSpin a (mapped b p) on x
  phase : ScalarStage a p .phase (TaylorSpinProof.phase .alignedSpin a (mapped b p) on) x
  velocity : Stage "velocity" (speedInputs b.toBinaryPath.mass b.f) (vAt b.toBinaryPath.mass b.f) x
  amplitude22 : Export "amplitude" (b.toBinaryPath.ampEnv x) (b.toBinaryPath.amp a x) (b.toBinaryPath.ampTangent x)
  amplitude : ScalarStage a p .amplitude (b.toBinaryPath.amp a) x (modeRow a b p .ratio)
  cutoff : ScalarStage a p .cutoff b.toBinaryPath.mass x
  roots : ∀ q ∈ [Step.r2, .r3, .r5, .r7], ScalarStage a p q (fun _ => 0) x
  cos : ScalarStage a p .cos b.inclination x
  sin : ScalarStage a p .sin b.inclination x
  polynomial : ∀ r : Row, Stage (r.key p)
    (args a (delta b) (vAt b.toBinaryPath.mass b.f) (halfCos b.inclination) (halfSin b.inclination))
    (modeRow a b p r) x TaylorModeRows.expressions
  angular : Packed expressions ("angular" ++ p.tag) (azArgs az) (TaylorModeProof.angular a p az) x
  plus : Packed expressions "wigner_plus"
    (weightArgs (TaylorModeProof.angular a p az) (modeRow a b p .plus)) (wp a b az p) x
  cross : Packed expressions "wigner_cross"
    (weightArgs (TaylorModeProof.angular a p az) (modeRow a b p .cross)) (wc a b az p) x
  strain : ∀ c : Channel, Packed TaylorCarrierAuthority.expressions ("mode_" ++ c.name)
    (modeArgs (mag a b p) (psi a b on p) (wp a b az p) (wc a b az p)) (output a b az on c p) x

theorem certify_mode (op : RealPhase a) (on : Selection) (p : Mode) (h : b.Regular x)
    (hz : DifferentiableAt ℝ az x) : Certificate a b az on p x := by
  have hm := regular_map op p h
  have ph := phase_of_raw .alignedSpin op on hm (rawDifferentiable a hm)
  have convertedPhase := scalar_stage op p .phase ph.derivative.differentiableAt
  have speed := speed_stage h.binary.mass h.binary.f h.binary.mass_pos h.binary.positiveF
  have hd : DifferentiableAt ℝ (delta b) x :=
    (TaylorUnitsProof.delta_deriv h.binary.m1.hasDerivAt h.binary.m2.hasDerivAt
      h.binary.positive1 h.binary.positive2).differentiableAt
  have hc := scalar_stage op p .cos h.binary.inclination
  have hs := scalar_stage op p .sin h.binary.inclination
  have poly := polynomial_stage op hd speed.diff hc.diff hs.diff p
  obtain ⟨amp, exp⟩ := BinaryPath.amplitude_parameters op h.binary
  have magStep := scalar_stage op p .amplitude amp.differentiableAt
    (w := modeRow a b p .ratio) (hw := (poly .ratio).diff)
  have azStep := angular_stage op p hz
  have hp := wigner_stage .plus azStep.diff (poly .plus).diff
  have hx := wigner_stage .cross azStep.diff (poly .cross).diff
  refine ⟨scalar_stage op p .frequency h.binary.f,
    fun r hr => scalar_stage op p .frequency (h.binary.reference r hr).1, ph, convertedPhase,
    speed, exp, magStep, scalar_stage op p .cutoff h.binary.mass (fun _ => h.binary.mass_pos),
    ?_, hc, hs, poly, azStep, hp, hx,
    fun c => signal_stage c magStep.diff convertedPhase.diff hp.diff hx.diff⟩
  intro q hq
  exact scalar_stage op p q (differentiableAt_const _) (by intro e; subst q; simp at hq)

private theorem phase_eq (op : RealPhase a) (b : SpinPath) (az : Curve) (on : Selection) (p : Mode) (t : ℝ) :
    harmonicPhase a (source b az t) on p.indices.2 (b.f t) (b.ref.map (· t)) =
      psi a b on p t := by
  unfold psi converted phase
  rw [← op.pi]
  cases e : b.ref <;> simp only [mapped, e] <;> rfl

private def pair (A P n h N : ℝ) : Polarizations ℝ :=
  let re := A * Real.cos P
  let im := -A * Real.sin P
  ((N*(n+h)*re,N*(n+h)*im),(-(N*(n-h)*im),N*(n-h)*re))

private theorem pair_eq (c : Channel) (A P n h N m z : ℝ) :
    component c (pair A (P+m*z) n h (N/2)) =
      signal c (fun _ => A) (fun _ => P)
        (geometry .plus (fun _ => N * Complex.exp (-Complex.I*m*z) / 2) (fun _ => n+h))
        (geometry .cross (fun _ => N * Complex.exp (-Complex.I*m*z) / 2) (fun _ => n-h)) 0 := by
  have E : Complex.exp (-Complex.I*m*z) * Complex.exp (-Complex.I*P) =
      (Real.cos (P+m*z) : ℂ) - (Real.sin (P+m*z) : ℂ)*Complex.I := by
    rw [← Complex.exp_add, show -Complex.I*m*z + -Complex.I*P =
      ((-(P+m*z) : ℝ) : ℂ)*Complex.I by push_cast; ring, Complex.exp_ofReal_mul_I]
    simp only [Real.cos_neg, Real.sin_neg, Complex.ofReal_neg, neg_mul, sub_eq_add_neg]
  let gain : ℂ := match c with
    | .plus => (N:ℂ)/2*(n+h : ℝ)
    | .cross => Complex.I*N/2*(n-h : ℝ)
  trans gain * A * ((Real.cos (P+m*z) : ℂ) - (Real.sin (P+m*z) : ℂ)*Complex.I)
  · cases c <;> apply Complex.ext <;> simp [component, pair, gain, -Complex.ofReal_cos, -Complex.ofReal_sin] <;> ring
  · rw [← E]
    cases c <;> simp [gain, signal, geometry] <;> ring

set_option maxHeartbeats 1000000 in
theorem mode_eq (op : RealPhase a) (hc : a.cos = Real.cos) (hs : a.sin = Real.sin)
    (b : SpinPath) (az : Curve) (on : Selection) (c : Channel) (p : Mode) (t : ℝ) :
    component c (modePair a (source b az t) on (b.f t) (b.ref.map (· t))
      p.indices.1 p.indices.2) = output a b az on c p t := by
  have velocity : a.pow (a.π * (source b az t).binary.mass * b.f t) 1 3 =
      vAt b.toBinaryPath.mass b.f t := by
    rw [op.pow, op.pi]
    simp [vAt, speed]
    rfl
  let l := p.indices.1
  let m := p.indices.2
  let u := halfCos b.inclination t
  let v := halfSin b.inclination t
  let n := TaylorF2Family.reducedHarmonic l (l-m) u v
  let h := (-1:ℝ)^l * TaylorF2Family.reducedHarmonic l (l+m) u v
  unfold modePair
  simp only [hc, hs, phase_eq op, velocity]
  erw [div_mul_eq_mul_div (TaylorF2Family.harmonicPrefactor p.indices.2 (root a 2 6) (root a 3 6)).1]
  trans component c (pair (mag a b p t) (psi a b on p t + m * az t) n h (norm a p/2))
  · rfl
  · rw [pair_eq]
    have hp : modeRow a b p .plus t = n+h := rfl
    have hx : modeRow a b p .cross t = n-h := rfl
    cases c <;> simp only [output, signal, wp, wc, geometry, angular, Complex.ofReal_natCast, m, hp, hx]

private theorem read_add (c : Channel) (x y : Polarizations ℝ) :
    component c (addPair x y) = component c x + component c y := by cases c <;> rfl

private theorem sum_eq (op : RealPhase a) (hc : a.cos = Real.cos) (hs : a.sin = Real.sin)
    (b : SpinPath) (az : Curve) (on : Selection) (c : Channel) (t : ℝ)
    (ps : List Mode) (z : Polarizations ℝ) :
    component c ((ps.map Mode.indices).foldl (fun acc lm => addPair acc
      (modePair a (source b az t) on (b.f t) (b.ref.map (· t)) lm.1 lm.2)) z) =
      component c z + (ps.map fun p => output a b az on c p t).sum := by
  induction ps generalizing z with
  | nil => simp
  | cons p ps ih =>
    rw [List.map_cons, List.foldl_cons, ih, read_add, mode_eq op hc hs, List.map_cons,
      List.sum_cons, add_assoc]

/-- The complex tangent is the sum of the individually certified mode
tangents. A singleton selects one component; the full list gives all eight. -/
theorem strain_parameters (op : RealPhase a) (hc : a.cos = Real.cos) (hs : a.sin = Real.sin)
    (on : Selection) (ps : List Mode) (h : b.Regular x) (hz : DifferentiableAt ℝ az x) :
    (∀ p, Certificate a b az on p x) ∧
    ∀ c, HasDerivAt (fun t => component c (higherModes a (source b az t) on (b.f t)
      (b.ref.map (· t)) (ps.map Mode.indices)))
      (ps.map fun p => deriv (output a b az on c p) x).sum x := by
  have cert := fun p => certify_mode op on p h hz
  refine ⟨cert, fun c => ?_⟩
  have eq (t : ℝ) : component c (higherModes a (source b az t) on (b.f t)
      (b.ref.map (· t)) (ps.map Mode.indices)) = (ps.map fun p => output a b az on c p t).sum := by
    unfold higherModes
    rw [sum_eq op hc hs]
    cases c <;> exact zero_add _
  rw [funext eq]
  clear eq
  induction ps with
  | nil => simpa using (hasDerivAt_const x (0:ℂ))
  | cons p ps ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (cert p).strain c |>.diff.hasDerivAt.add ih

end
end TaylorModeProof
