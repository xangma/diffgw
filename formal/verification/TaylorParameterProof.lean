import TaylorUnitsProof

/-! The physical velocity, intrinsic phase, and both Fourier phase conventions
along differentiable input curves, including a moving reference frequency. -/
namespace TaylorParameterProof
open TaylorUnitsProof TaylorPhaseProof TaylorCarrierAuthority PhysicalTaylorAuthority GeneratorProof
open scoped Topology
noncomputable section

def speedInputs (M f : Curve) : Bindings
  | "mass" => M | "f" => f | "pi" => fun _ => Real.pi | _ => fun _ => 0

def vAt (M f : Curve) : Curve := fun t => speed (M t) (f t)

theorem speed_stage {M f : Curve} {x : ℝ} (hm : DifferentiableAt ℝ M x)
    (hf : DifferentiableAt ℝ f x) (pm : 0 < M x) (pf : 0 < f x) :
    Stage "velocity" (speedInputs M f) (vAt M f) x := by
  apply stage _ velocityTree
  · cbv
  · intro k
    unfold speedInputs
    split <;> first | exact hm | exact hf | exact differentiableAt_const _
  · simp [speedInputs]
  · have names : ExpressionDerivative.variables velocityTree.json = ["mass","f"] := by cbv
    rw [names]
    simp [seed]
  · conv in velocityTree => cbv
    simp [Term.SmoothAt, Term.value, environment, speedInputs, ← Complex.ofReal_mul]
    positivity
  · filter_upwards [hm.continuousAt.eventually (lt_mem_nhds pm),
      hf.continuousAt.eventually (lt_mem_nhds pf)] with t ht ht'
    conv in velocityTree => cbv
    simp [Term.value, environment, speedInputs, vAt, speed,
      Complex.ofReal_cpow (show 0 ≤ Real.pi * M t * f t by positivity)]


def intrinsicInputs (a : Analytic ℝ) (η v : Curve) : Bindings :=
  let p := fun s t => Slot.get (coefficients a (η t)) s
  fun k => match k with
  | "v" => v | "eta" => η | "phi0" => p .p0 | "phi2" => p .p2
  | "phi3" => p .p3 | "phi4" => p .p4 | "phi5" => p .p5 | "phi5_log" => p .l5
  | "phi6" => p .p6 | "phi6_log" => p .l6 | "phi7" => p .p7 | _ => fun _ => 0

def intrinsicAt (a : Analytic ℝ) (η M f : Curve) : Curve := fun t =>
  series (coefficients a (η t)) (η t) (vAt M f t)

theorem intrinsic_stage (a : Analytic ℝ) {η M f : Curve} {x : ℝ}
    (he : DifferentiableAt ℝ η x) (hm : DifferentiableAt ℝ M x)
    (hf : DifferentiableAt ℝ f x) (pe : 0 < η x) (pm : 0 < M x) (pf : 0 < f x) :
    Stage "intrinsic_phase" (intrinsicInputs a η (vAt M f)) (intrinsicAt a η M f) x := by
  have dv := (speed_stage hm hf pm pf).diff
  have pv : 0 < vAt M f x := by unfold vAt speed; positivity
  apply stage _ seriesTree
  · cbv
  · intro k
    dsimp only [intrinsicInputs]
    split <;> first | exact dv | exact he | exact differentiableAt_const _ |
      exact (pn_stage a he _).diff
  · simp [intrinsicInputs]
  · conv in ExpressionDerivative.variables _ => cbv
    simp [seed]
  · conv in seriesTree => cbv
    simp [Term.SmoothAt, Term.value, environment, intrinsicInputs, pe.ne', pv.ne', pv]
    simpa using (Complex.ofReal_mem_slitPlane.mpr (show 0 < 4*vAt M f x by positivity))
  · filter_upwards [dv.continuousAt.eventually (lt_mem_nhds pv)] with y hy
    conv in seriesTree => cbv
    simp [Term.value, environment, intrinsicInputs, Slot.get, intrinsicAt, series,
      Complex.ofReal_log hy.le, Complex.ofReal_log (show 0 ≤ 4*vAt M f y by positivity)]


def observerInputs (I f tc phic : Curve) (r : Option Curve) : Bindings
  | "intrinsic" => I | "atReference" => r.getD (fun _ => 0)
  | "f" => f | "tc" => tc | "phic" => phic | "pi" => fun _ => Real.pi | _ => fun _ => 0

def gaugeAt (I f tc phic : Curve) (r : Option Curve) : Curve := fun t =>
  gauge (tc t) (phic t) (r.map (· t)) (fun _ => I t) (f t)

/-- A varying reference phase enters with the opposite sign to the signal
    phase. Both frequency and coalescence time contribute to the time shift. -/
def observerSlope (I f tc phic : Curve) (r : Option Curve) (x : ℝ) :=
  deriv I x - deriv (r.getD (fun _ => 0)) x +
    2*Real.pi*(deriv f x * tc x + f x * deriv tc x) - 2*deriv phic x

theorem gauge_stage {I f tc phic : Curve} {x : ℝ} (r : Option Curve)
    (hi : DifferentiableAt ℝ I x) (hf : DifferentiableAt ℝ f x)
    (ht : DifferentiableAt ℝ tc x) (hp : DifferentiableAt ℝ phic x)
    (hr : DifferentiableAt ℝ (r.getD (fun _ => 0)) x) :
    Stage (gaugeKey (r.map (· x))) (observerInputs I f tc phic r) (gaugeAt I f tc phic r) x ∧
    deriv (gaugeAt I f tc phic r) x = observerSlope I f tc phic r x := by
  have inputs : ∀ k, DifferentiableAt ℝ (observerInputs I f tc phic r k) x := by
    intro k
    unfold observerInputs
    split <;> first | exact hi | exact hr | exact hf | exact ht | exact hp |
      exact differentiableAt_const _
  have time := (hf.hasDerivAt.const_mul (2*Real.pi)).mul ht.hasDerivAt
  have orbital := hp.hasDerivAt.const_mul 2
  cases r with
  | none =>
    constructor
    · apply stage _ coalTree _ _ _ (by cbv) inputs
      · simp [observerInputs]
      · conv in ExpressionDerivative.variables _ => cbv
        simp [seed]
      · conv in coalTree => cbv
        simp [Term.SmoothAt, Term.value]
      · apply Filter.Eventually.of_forall
        intro y
        conv in coalTree => cbv
        simp [Term.value, environment, observerInputs, gaugeAt, gauge]
    · have d := (((hi.hasDerivAt.add time).sub orbital).sub_const (Real.pi/4)).deriv
      convert d using 1
      · rfl
      · simp [observerSlope]
        ring
  | some reference =>
    constructor
    · apply stage _ refTree _ _ _ (by cbv) inputs
      · simp [observerInputs]
      · conv in ExpressionDerivative.variables _ => cbv
        simp [seed]
      · conv in refTree => cbv
        simp [Term.SmoothAt, Term.value]
      · apply Filter.Eventually.of_forall
        intro y
        conv in refTree => cbv
        simp [Term.value, environment, observerInputs, gaugeAt, gauge]
    · have d := ((((hi.hasDerivAt.sub hr.hasDerivAt).add time).sub orbital).add_const (3*Real.pi/4)).deriv
      convert d using 1
      · rfl
      · simp [observerSlope]
        ring


/-- Solar masses, Mpc, radians, seconds and Hz, in the native input convention. -/
structure BinaryPath where
  m1 : Curve
  m2 : Curve
  distance : Curve
  inclination : Curve
  tc : Curve
  phic : Curve
  f : Curve
  ref : Option Curve

namespace BinaryPath

def mass (b : BinaryPath) : Curve := fun t => massSeconds (b.m1 t) (b.m2 t)

def dist (b : BinaryPath) : Curve := fun t => distanceSeconds (b.distance t)

def source (b : BinaryPath) (t : ℝ) : Source ℝ :=
  ⟨⟨signedDelta (b.m1 t) (b.m2 t), b.mass t, 0, 0, 0, 0, 1, 1⟩,
    b.dist t, b.inclination t, 0, b.tc t, b.phic t⟩

def ratio (b : BinaryPath) : Curve := fun t => eta (b.source t)

structure Regular (b : BinaryPath) (x : ℝ) : Prop where
  m1 : DifferentiableAt ℝ b.m1 x
  m2 : DifferentiableAt ℝ b.m2 x
  distance : DifferentiableAt ℝ b.distance x
  inclination : DifferentiableAt ℝ b.inclination x
  tc : DifferentiableAt ℝ b.tc x
  phic : DifferentiableAt ℝ b.phic x
  f : DifferentiableAt ℝ b.f x
  positive1 : 0 < b.m1 x
  positive2 : 0 < b.m2 x
  positiveD : 0 < b.distance x
  positiveF : 0 < b.f x
  reference : ∀ r ∈ b.ref, DifferentiableAt ℝ r x ∧ 0 < r x

variable {b : BinaryPath} {x : ℝ}

theorem Regular.mass (h : b.Regular x) : DifferentiableAt ℝ b.mass x :=
  (mass_seconds_deriv h.m1.hasDerivAt h.m2.hasDerivAt).differentiableAt

theorem Regular.dist (h : b.Regular x) : DifferentiableAt ℝ b.dist x :=
  (distance_seconds_deriv h.distance.hasDerivAt).differentiableAt

theorem Regular.mass_pos (h : b.Regular x) : 0 < b.mass x :=
  massSeconds_pos h.positive1 h.positive2

theorem Regular.ratio_eq (h : b.Regular x) :
    b.ratio =ᶠ[𝓝 x] (fun t => symmetricEta (b.m1 t) (b.m2 t)) := by
  filter_upwards [h.m1.continuousAt.eventually (lt_mem_nhds h.positive1),
    h.m2.continuousAt.eventually (lt_mem_nhds h.positive2)] with t h1 h2
  exact (eta_from_delta h1 h2).symm

theorem Regular.ratio (h : b.Regular x) : DifferentiableAt ℝ b.ratio x :=
  ((eta_deriv h.m1.hasDerivAt h.m2.hasDerivAt h.positive1 h.positive2).congr_of_eventuallyEq
    h.ratio_eq).differentiableAt

theorem Regular.ratio_pos (h : b.Regular x) : 0 < b.ratio x := by
  rw [h.ratio_eq.self_of_nhds]
  exact symmetricEta_pos h.positive1 h.positive2

def phaseAt (b : BinaryPath) (a : Analytic ℝ) (f : Curve) : Curve :=
  intrinsicAt a b.ratio b.mass f

def phase (b : BinaryPath) (a : Analytic ℝ) (on : Selection) : Curve :=
  fun t => observedPhase .circular a (b.source t) on (b.f t) (b.ref.map (· t))

def refPhase (b : BinaryPath) (a : Analytic ℝ) := b.ref.map (b.phaseAt a)

def phaseTangent (b : BinaryPath) (a : Analytic ℝ) (x : ℝ) :=
  observerSlope (b.phaseAt a b.f) b.f b.tc b.phic (b.refPhase a) x

theorem phase_eq {a : Analytic ℝ} (op : RealPhase a) (on : Selection) :
    b.phase a on = gaugeAt (b.phaseAt a b.f) b.f b.tc b.phic (b.refPhase a) := by
  funext t
  unfold phase
  rw [congrFun (observed_eq op (b.source t) on _) (b.f t)]
  unfold gaugeAt refPhase
  cases b.ref <;> simp only [Option.map, gauge, intrinsic_eq op] <;> rfl

structure PhaseStages (b : BinaryPath) (a : Analytic ℝ) (on : Selection) (x : ℝ) : Prop where
  units : PhysicalStages b.m1 b.m2 b.distance x
  etaSeed : deriv b.ratio x = deriv (fun t => symmetricEta (b.m1 t) (b.m2 t)) x
  pn : ∀ s : Slot, Stage s.name (pnInputs a b.ratio)
    (fun t => s.get (coefficients a (b.ratio t))) x
  velocity : ∀ f, DifferentiableAt ℝ f x → 0 < f x →
    Stage "velocity" (speedInputs b.mass f) (vAt b.mass f) x
  intrinsic : ∀ f, DifferentiableAt ℝ f x → 0 < f x →
    Stage "intrinsic_phase" (intrinsicInputs a b.ratio (vAt b.mass f)) (b.phaseAt a f) x
  observer : Stage (gaugeKey ((b.refPhase a).map (· x)))
    (observerInputs (b.phaseAt a b.f) b.f b.tc b.phic (b.refPhase a)) (b.phase a on) x
  derivative : HasDerivAt (b.phase a on) (b.phaseTangent a x) x

theorem phase_parameters {a : Analytic ℝ} (op : RealPhase a) (on : Selection)
    (h : b.Regular x) : PhaseStages b a on x := by
  have intrinsic (f : Curve) (hf : DifferentiableAt ℝ f x) (pf : 0 < f x) :=
    intrinsic_stage a h.ratio h.mass hf h.ratio_pos h.mass_pos pf
  have hr : DifferentiableAt ℝ ((b.refPhase a).getD (fun _ => 0)) x := by
    unfold refPhase
    cases h' : b.ref with
    | none => exact differentiableAt_const _
    | some r =>
      obtain ⟨dr, pr⟩ := h.reference r (by simp [h'])
      exact (intrinsic r dr pr).diff
  obtain ⟨obs, eq⟩ := gauge_stage (b.refPhase a) (intrinsic b.f h.f h.positiveF).diff
    h.f h.tc h.phic hr
  refine ⟨conversions h.m1 h.m2 h.distance h.positive1 h.positive2, h.ratio_eq.deriv_eq,
    pn_stage _ h.ratio, fun _ hf pf => speed_stage h.mass hf h.mass_pos pf, intrinsic, ?_, ?_⟩
  · rw [phase_eq op]
    exact obs
  · rw [phase_eq op]
    have hd := obs.diff.hasDerivAt
    rw [eq] at hd
    exact hd

end BinaryPath
end
end TaylorParameterProof
