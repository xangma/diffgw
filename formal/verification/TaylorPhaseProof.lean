import DirectionalProof
import WaveformDerivativeProof

/-! Frequency derivatives of the nonspinning 3.5PN TaylorF2 phase.
Buonanno et al., arXiv:0907.0700v1, Eq. (3.18). The project fixes the
logarithm scale by a frequency-independent shift. Differentiate the PN
series analytically, then check the packed velocity, phase and gauge rows
against that result. The binary and optional reference frequency stay fixed. -/
namespace TaylorPhaseProof
noncomputable section
open PhysicalTaylorAuthority GeneratorProof TaylorCarrierAuthority
open scoped Topology

/-- The constants used in the series, including the two log coefficients. -/
structure Coefficients where
  p0 : ℝ
  p2 : ℝ
  p3 : ℝ
  p4 : ℝ
  p5 : ℝ
  l5 : ℝ
  p6 : ℝ
  l6 : ℝ
  p7 : ℝ

def coefficients (a : Analytic ℝ) (η : ℝ) : Coefficients :=
  let ev := value a (fun _ => η)
  ⟨ev phi0, ev phi2, ev phi3, ev phi4, ev phi5, ev phi5Log, ev phi6, ev phi6Log, ev phi7⟩

def series (c : Coefficients) (η v : ℝ) : ℝ :=
  3 / (128 * η * v^5) * (c.p0 + c.p2*v^2 + c.p3*v^3 + c.p4*v^4 +
    (c.p5 + c.l5*Real.log v)*v^5 + (c.p6 + c.l6*Real.log (4*v))*v^6 + c.p7*v^7)

/-- The constant 2.5PN term cancels. The log terms survive differentiation. -/
def seriesSlope (c : Coefficients) (η v : ℝ) : ℝ :=
  3 / (128 * η * v^6) * (-5*c.p0 - 3*c.p2*v^2 - 2*c.p3*v^3 - c.p4*v^4 +
    c.l5*v^5 + (c.p6 + c.l6*(Real.log (4*v) + 1))*v^6 + 2*c.p7*v^7)

theorem series_deriv (c : Coefficients) {η v : ℝ} (he : 0 < η) (hv : 0 < v) :
    HasDerivAt (series c η) (seriesSlope c η v) v := by
  have d := hasDerivAt_id' v
  have log4 := (d.const_mul 4).log (by dsimp; positivity)
  have den := (d.pow 5).const_mul (128 * η)
  have pref := (hasDerivAt_const v (3 : ℝ)).div den (by simp only [Pi.pow_apply]; positivity)
  have low := ((((d.pow 2).const_mul c.p2).const_add c.p0).add
    ((d.pow 3).const_mul c.p3)).add ((d.pow 4).const_mul c.p4)
  have fifth := (((d.log hv.ne').const_mul c.l5).const_add c.p5).mul (d.pow 5)
  have sixth := ((log4.const_mul c.l6).const_add c.p6).mul (d.pow 6)
  have h := pref.mul (((low.add fifth).add sixth).add ((d.pow 7).const_mul c.p7))
  convert h using 1
  · rfl
  simp only [seriesSlope, Pi.mul_apply, Pi.div_apply, Pi.add_apply, Pi.pow_apply]
  field_simp
  ring

theorem circular_eq (a : Analytic ℝ) (hl : a.log = Real.log) (η v : ℝ) :
    circularPhase a v η = series (coefficients a η) η v := by
  change 3 / (128 * η * v^5) * ((coefficients a η).p0 + (coefficients a η).p2*v^2 +
    (coefficients a η).p3*v^3 + (coefficients a η).p4*v^4 +
    ((coefficients a η).p5 + (coefficients a η).l5*a.log v)*v^5 +
    ((coefficients a η).p6 + (coefficients a η).l6*a.log (4*v))*v^6 +
    (coefficients a η).p7*v^7) = _
  rw [hl]
  rfl

def speed (M f : ℝ) := (Real.pi * M * f) ^ (1/3 : ℝ)

theorem speed_deriv {M f : ℝ} (hm : 0 < M) (hf : 0 < f) :
    HasDerivAt (speed M) (speed M f / (3*f)) f := by
  have h : 0 < Real.pi * M * f := by positivity
  have d := ((hasDerivAt_id' f).const_mul (Real.pi*M)).rpow_const (p := 1/3) (Or.inl h.ne')
  convert d using 1
  · rfl
  rw [Real.rpow_sub_one h.ne']
  unfold speed
  field_simp


/-- An export certificate identifies both fields of the actual packed row
    and evaluates them in a single environment including its input seeds. -/
def Export (key : String) (ρ : String → ℂ) (p d : ℝ)
    (table : Lean.Json := expressions) : Prop :=
  ∃ j t, table.getObjVal? key = .ok j ∧
    ExpressionDerivative.packed j = .ok (.arr #[j, t]) ∧
    Eval ρ j p ∧ Eval ρ t d

theorem certify (key : String) (e : Term) {table : Lean.Json}
    (row : table.getObjVal? key = .ok e.json)
    (ρ : ℝ → String → ℂ) (seed : String → ℂ) {x d : ℝ} {g : ℝ → ℝ}
    (inputs : ∀ s, HasDerivAt (fun t => ρ t s) (seed s) x)
    (smooth : e.SmoothAt (ρ x))
    (constants : ∀ s ∈ ["pi","gamma","i"], seed s = 0)
    (slots : ∀ s ∈ ExpressionDerivative.variables e.json, ρ x ("d:" ++ s) = seed s)
    (primal : ∀ᶠ y in 𝓝 x, e.value (ρ y) = (g y : ℂ))
    (h : HasDerivAt g d x) : Export key (ρ x) (g x) d table := by
  obtain ⟨t, ht, he⟩ := DirectionalProof.packed_sound e inputs smooth constants slots
  exact ⟨e.json, t, row, ht, ⟨e, rfl, primal.self_of_nhds⟩,
    (he _).mpr (h.ofReal_comp.congr_of_eventuallyEq primal)⟩

/-- Read the original scalar syntax without re-entering coefficients. Only
    the subset needed by these rows can pass the subsequent JSON equality. -/
def readTerm : WaveformExpression.Scalar → Option Term
  | .input s => some (.input s)
  | .integer n => some (.int n)
  | .add a b => do return .add (← readTerm a) (← readTerm b)
  | .sub a b => do return .sub (← readTerm a) (← readTerm b)
  | .mul a b => do return .mul (← readTerm a) (← readTerm b)
  | .div a b => do return .div (← readTerm a) (← readTerm b)
  | .neg a => do return .neg (← readTerm a)
  | .power a n d => do return .pow (← readTerm a) n d
  | .log a => do return .log (← readTerm a)
  | _ => none

def coefficientEnv (a : Analytic ℝ) (η : ℝ) : String → ℂ
  | "pi" => a.π | "gamma" => a.γ | "eta" => η | _ => 0

/-- The nine entries passed to the intrinsic phase are exactly the named
    exports. Their frequency derivatives vanish at fixed mass ratio. -/
def CoefficientExports (a : Analytic ℝ) (η : ℝ) : Prop :=
  let c := coefficients a η
  let row := fun k z => Export k (coefficientEnv a η) z 0
  row "phi0" c.p0 ∧ row "phi2" c.p2 ∧ row "phi3" c.p3 ∧ row "phi4" c.p4 ∧
  row "phi5" c.p5 ∧ row "phi5_log" c.l5 ∧ row "phi6" c.p6 ∧
  row "phi6_log" c.l6 ∧ row "phi7" c.p7

private theorem constant_row (a : Analytic ℝ) (η : ℝ) (k : String) (e : Term) (z : ℝ)
    (row : expressions.getObjVal? k = .ok e.json)
    (smooth : e.SmoothAt (coefficientEnv a η))
    (primal : e.value (coefficientEnv a η) = (z : ℂ)) :
    Export k (coefficientEnv a η) z 0 := by
  apply certify k e row (fun _ => coefficientEnv a η) (fun _ => 0)
    (fun s => hasDerivAt_const (0 : ℝ) _) smooth (by simp) _ _ (hasDerivAt_const 0 z)
  · intro s _
    unfold coefficientEnv
    split <;> first | rfl | (rename_i h; apply_fun String.toList at h; simp at h)
  · exact Filter.Eventually.of_forall (fun _ => primal)

set_option maxHeartbeats 1800000 in
theorem coefficients_export (a : Analytic ℝ) (η : ℝ) : CoefficientExports a η := by
  refine ⟨
    constant_row a η _ ((readTerm phi0).get (by rfl)) _ (by cbv) ?_ ?_,
    constant_row a η _ ((readTerm phi2).get (by rfl)) _ (by cbv) ?_ ?_,
    constant_row a η _ ((readTerm phi3).get (by rfl)) _ (by cbv) ?_ ?_,
    constant_row a η _ ((readTerm phi4).get (by rfl)) _ (by cbv) ?_ ?_,
    constant_row a η _ ((readTerm phi5).get (by rfl)) _ (by cbv) ?_ ?_,
    constant_row a η _ ((readTerm phi5Log).get (by rfl)) _ (by cbv) ?_ ?_,
    constant_row a η _ ((readTerm phi6).get (by rfl)) _ (by cbv) ?_ ?_,
    constant_row a η _ ((readTerm phi6Log).get (by rfl)) _ (by cbv) ?_ ?_,
    constant_row a η _ ((readTerm phi7).get (by rfl)) _ (by cbv) ?_ ?_⟩
  all_goals
    first
    | (conv => lhs; arg 2; cbv)
      simp only [coefficients]
      conv => rhs; arg 1; arg 3; cbv
      simp [Term.value, coefficientEnv, value]
    | (conv => arg 2; cbv)
      simp [Term.SmoothAt, Term.value]

def velocityTree := (readTerm velocity).get (by rfl)
def seriesTree := (readTerm intrinsicPhase).get (by rfl)

def velocityEnv (M f : ℝ) (s : String) : ℂ :=
  if s = "f" then f else if s = "pi" then Real.pi else if s = "mass" then M
  else if s = "d:f" then 1 else 0

theorem velocity_export {M f : ℝ} (hm : 0 < M) (hf : 0 < f) :
    Export "velocity" (velocityEnv M f) (speed M f) (speed M f / (3*f)) := by
  apply certify "velocity" velocityTree (by cbv) (velocityEnv M) (basis "f")
    _ _ _ _ _ (speed_deriv hm hf)
  · intro s
    by_cases h : s = "f"
    · subst s
      simpa [basis, velocityEnv] using (hasDerivAt_id' f).ofReal_comp
    · simp [basis, velocityEnv, h, hasDerivAt_const]
  · conv in velocityTree => cbv
    simp [Term.SmoothAt, Term.value, velocityEnv, ← Complex.ofReal_mul]
    positivity
  · simp [basis]
  · have h : ExpressionDerivative.variables velocityTree.json = ["mass", "f"] := by cbv
    rw [h]
    simp [basis, velocityEnv]
  · filter_upwards [lt_mem_nhds hf] with y hy
    conv in velocityTree => cbv
    simp [Term.value, velocityEnv, speed, Complex.ofReal_cpow (show 0 ≤ Real.pi * M * y by positivity)]


def seriesEnv (c : Coefficients) (η dv v : ℝ) (s : String) : ℂ :=
  if s = "v" then v else match s with
  | "eta" => η | "d:v" => dv
  | "phi0" => c.p0 | "phi2" => c.p2 | "phi3" => c.p3 | "phi4" => c.p4
  | "phi5" => c.p5 | "phi5_log" => c.l5 | "phi6" => c.p6 | "phi6_log" => c.l6
  | "phi7" => c.p7 | _ => 0

theorem series_value (c : Coefficients) (η dv v : ℝ) (hv : 0 < v) :
    seriesTree.value (seriesEnv c η dv v) = (series c η v : ℂ) := by
  conv in seriesTree => cbv
  simp [Term.value, seriesEnv, series, Complex.ofReal_log hv.le,
    Complex.ofReal_log (show 0 ≤ 4*v by positivity)]

theorem series_export (c : Coefficients) {η : ℝ} (he : 0 < η)
    {x dv : ℝ} {v : ℝ → ℝ} (h : HasDerivAt v dv x) (hv : 0 < v x) :
    Export "intrinsic_phase" (seriesEnv c η dv (v x)) (series c η (v x))
      (seriesSlope c η (v x) * dv) := by
  let seed : String → ℂ := fun s => if s = "v" then dv else 0
  apply certify "intrinsic_phase" seriesTree (by cbv) (fun y => seriesEnv c η dv (v y)) seed
    _ _ _ _ _ ((series_deriv c he hv).comp x h)
  · intro s
    by_cases hs : s = "v"
    · subst s
      simpa [seriesEnv, seed] using h.ofReal_comp
    · simp [seriesEnv, seed, hs, hasDerivAt_const]
  · conv in seriesTree => cbv
    simp [Term.SmoothAt, Term.value, seriesEnv, hv, hv.ne', he.ne']
    simpa using (Complex.ofReal_mem_slitPlane.mpr (show 0 < 4*v x by positivity))
  · simp [seed]
  · have names : ExpressionDerivative.variables seriesTree.json =
        ["eta","v","phi0","phi2","v","phi3","v","phi4","v","phi5","phi5_log","v","v",
         "phi6","phi6_log","v","v","phi7","v"] := by cbv
    rw [names]
    simp [seriesEnv, seed]
  · filter_upwards [h.continuousAt.eventually (lt_mem_nhds hv)] with y hy
    exact series_value c η dv (v y) hy


def gaugeKey : Option ℝ → String
  | none => "coalescence_phase"
  | some _ => "reference_phase"

def gauge (tc phic : ℝ) (ref : Option ℝ) (I : ℝ → ℝ) (f : ℝ) : ℝ :=
  match ref with
  | none => I f + 2*Real.pi*f*tc - 2*phic - Real.pi/4
  | some r => I f - r + 2*Real.pi*f*tc - 2*phic + 3*Real.pi/4

def gaugeEnv (tc phic : ℝ) (ref : Option ℝ) (I : ℝ → ℝ) (d f : ℝ) (s : String) : ℂ :=
  if s = "intrinsic" then I f else if s = "f" then f else match s with
  | "atReference" => ref.getD 0 | "tc" => tc | "phic" => phic | "pi" => Real.pi
  | "d:intrinsic" => d | "d:f" => 1 | _ => 0

def coalTree := (readTerm coalescencePhase).get (by rfl)
def refTree := (readTerm referencePhase).get (by rfl)

theorem gauge_deriv (tc phic : ℝ) (ref : Option ℝ) {I : ℝ → ℝ} {d f : ℝ}
    (h : HasDerivAt I d f) :
    HasDerivAt (gauge tc phic ref I) (d + 2*Real.pi*tc) f := by
  have time := ((hasDerivAt_id' f).const_mul (2*Real.pi)).mul_const tc
  rw [mul_one] at time
  cases ref with
  | none => exact ((h.add time).sub_const (2*phic)).sub_const (Real.pi/4)
  | some r => exact ((((h.sub_const r).add time).sub_const (2*phic)).add_const (3*Real.pi/4))

theorem gauge_export (tc phic : ℝ) (ref : Option ℝ) {I : ℝ → ℝ} {d f : ℝ}
    (h : HasDerivAt I d f) :
    Export (gaugeKey ref) (gaugeEnv tc phic ref I d f)
      (gauge tc phic ref I f) (d + 2*Real.pi*tc) := by
  let seed : String → ℂ := fun s => if s = "intrinsic" then d else basis "f" s
  have inputs : ∀ s, HasDerivAt (fun t => gaugeEnv tc phic ref I d t s) (seed s) f := by
    intro s
    by_cases hi : s = "intrinsic"
    · subst s
      simpa [gaugeEnv, seed] using h.ofReal_comp
    by_cases hf : s = "f"
    · subst s
      simpa [gaugeEnv, seed, basis] using (hasDerivAt_id' f).ofReal_comp
    · simp [gaugeEnv, seed, basis, hi, hf, hasDerivAt_const]
  have constants : ∀ s ∈ ["pi","gamma","i"], seed s = 0 := by simp [seed, basis]
  have slope := gauge_deriv tc phic ref h
  cases ref with
  | none =>
    apply certify _ coalTree (by cbv) _ _ inputs _ constants _ _ slope
    · conv in coalTree => cbv
      simp [Term.SmoothAt, Term.value]
    · have names : ExpressionDerivative.variables coalTree.json =
          ["intrinsic","f","tc","phic"] := by cbv
      rw [names]
      simp [gaugeEnv, seed, basis]
    · apply Filter.Eventually.of_forall
      intro y
      conv in coalTree => cbv
      simp [Term.value, gaugeEnv, gauge]
  | some r =>
    apply certify _ refTree (by cbv) _ _ inputs _ constants _ _ slope
    · conv in refTree => cbv
      simp [Term.SmoothAt, Term.value]
    · have names : ExpressionDerivative.variables refTree.json =
          ["intrinsic","atReference","f","tc","phic"] := by cbv
      rw [names]
      simp [gaugeEnv, seed, basis]
    · apply Filter.Eventually.of_forall
      intro y
      conv in refTree => cbv
      simp [Term.value, gaugeEnv, gauge]


def eta (s : Source ℝ) := (1 - s.binary.delta^2)/4

def intrinsicSlope (a : Analytic ℝ) (s : Source ℝ) (f : ℝ) :=
  let v := speed s.binary.mass f
  seriesSlope (coefficients a (eta s)) (eta s) v * (v/(3*f))

def phaseSlope (a : Analytic ℝ) (s : Source ℝ) (f : ℝ) :=
  intrinsicSlope a s f + 2*Real.pi*s.tc

/-- Real operations used by the unwindowed, nonspinning phase. The theorem
    holds for any fixed Euler constant, coalescence time and orbital phase. -/
structure RealPhase (a : Analytic ℝ) : Prop where
  pi : a.π = Real.pi
  pow : ∀ (x : ℝ) (n : Int) (d : Nat), a.pow x n d = x ^ ((n : ℝ) / d)
  log : a.log = Real.log

theorem intrinsic_eq {a : Analytic ℝ} (op : RealPhase a) (s : Source ℝ) (on : Selection) (f : ℝ) :
    atFrequency .circular a s on f = series (coefficients a (eta s)) (eta s) (speed s.binary.mass f) := by
  change circularPhase a (a.pow (a.π*s.binary.mass*f) 1 3) (eta s) = _
  rw [circular_eq a op.log, op.pi, op.pow]
  simp [speed]

theorem observed_eq_for (family : Family) {a : Analytic ℝ} (op : RealPhase a) (s : Source ℝ) (on : Selection)
    (ref : Option ℝ) : (fun f => observedPhase family a s on f ref) =
      gauge s.tc s.phic (ref.map (atFrequency family a s on)) (atFrequency family a s on) := by
  funext f
  cases ref with
  | none =>
    change atFrequency family a s on f + 2*a.π*f*s.tc - 2*s.phic - a.π/4 = _
    rw [op.pi]
    rfl
  | some r =>
    change atFrequency family a s on f - atFrequency family a s on r +
      2*a.π*f*s.tc - 2*s.phic + 3*a.π/4 = _
    rw [op.pi]
    rfl

theorem observed_eq {a : Analytic ℝ} (op : RealPhase a) (s : Source ℝ) (on : Selection)
    (ref : Option ℝ) : (fun f => observedPhase .circular a s on f ref) =
      gauge s.tc s.phic (ref.map (atFrequency .circular a s on)) (atFrequency .circular a s on) :=
  observed_eq_for .circular op s on ref

/-- The tangent returned by each named stage supplies the next stage's seed.
    The reference is fixed while the evaluation frequency varies. -/
structure PhaseCertificate (a : Analytic ℝ) (s : Source ℝ) (on : Selection)
    (ref : Option ℝ) (f : ℝ) : Prop where
  constants : CoefficientExports a (eta s)
  velocity : Export "velocity" (velocityEnv s.binary.mass f)
    (speed s.binary.mass f) (speed s.binary.mass f / (3*f))
  intrinsic : Export "intrinsic_phase"
    (seriesEnv (coefficients a (eta s)) (eta s) (speed s.binary.mass f / (3*f)) (speed s.binary.mass f))
    (atFrequency .circular a s on f) (intrinsicSlope a s f)
  observed : Export (gaugeKey (ref.map (atFrequency .circular a s on)))
    (gaugeEnv s.tc s.phic (ref.map (atFrequency .circular a s on))
      (atFrequency .circular a s on) (intrinsicSlope a s f) f)
    (observedPhase .circular a s on f ref) (phaseSlope a s f)
  derivative : HasDerivAt (fun u => observedPhase .circular a s on u ref) (phaseSlope a s f) f

theorem phase_frequency {a : Analytic ℝ} (op : RealPhase a) (s : Source ℝ) (on : Selection)
    (ref : Option ℝ) {f : ℝ} (hm : 0 < s.binary.mass) (he : 0 < eta s) (hf : 0 < f) :
    PhaseCertificate a s on ref f := by
  have dv := speed_deriv hm hf
  have hv : 0 < speed s.binary.mass f := by unfold speed; positivity
  have di : HasDerivAt (atFrequency .circular a s on) (intrinsicSlope a s f) f := by
    rw [funext (intrinsic_eq op s on)]
    exact (series_deriv _ he hv).comp f dv
  refine ⟨coefficients_export a (eta s), velocity_export hm hf, ?_, ?_, ?_⟩
  · rw [intrinsic_eq op]
    exact series_export _ he dv hv
  · rw [congrFun (observed_eq op s on ref) f]
    exact gauge_export _ _ _ di
  · rw [observed_eq op]
    exact gauge_deriv _ _ _ di

end
end TaylorPhaseProof
