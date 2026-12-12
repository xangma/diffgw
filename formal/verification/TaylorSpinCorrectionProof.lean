import TaylorSpinPath

/-! The four published Taylor rows that accumulate aligned-spin and tidal
    corrections. Every enabled coefficient follows the physical binary path.
    The SO5 logarithm uses the SO5 switch, also when the switch is off. -/
namespace TaylorSpinProof
open TaylorParameterProof TaylorPhaseProof PhysicalTaylorAuthority GeneratorProof
noncomputable section

def selected (s : Coefficient) (a : Analytic ℝ) (b : SpinPath) (on : Selection) : Curve := fun t =>
  if on s.selector then raw s a b t else 0

private theorem selected_diff (s : Coefficient) {a : Analytic ℝ} {b : SpinPath} {x : ℝ}
    (on : Selection) (hr : RawDifferentiable a b x) : DifferentiableAt ℝ (selected s a b on) x := by
  unfold selected
  by_cases h : on s.selector
  · simpa [h] using hr s
  · simp [h]

inductive Row where | spin | tides | aligned | tidal

def Row.key : Row → String
  | .spin => "spin_correction" | .tides => "tidal_correction"
  | .aligned => "aligned_intrinsic" | .tidal => "tidal_intrinsic"

def Row.expression : Row → WaveformExpression.Scalar
  | .spin => TaylorCarrierAuthority.spinCorrection | .tides => TaylorCarrierAuthority.tidalCorrection
  | .aligned => TaylorCarrierAuthority.alignedIntrinsic | .tidal => TaylorCarrierAuthority.tidalIntrinsic

private def Row.tree (r : Row) := (readTerm r.expression).get (by cases r <;> rfl)

def correctionInputs (a : Analytic ℝ) (b : SpinPath) (on : Selection) (v background : Curve) : Bindings
  | "eta" => b.toBinaryPath.ratio | "v" => v | "background" => background
  | "SO3" => selected .so3 a b on | "SS4" => selected .ss4 a b on
  | "SO5" => selected .so5 a b on | "SO5_log" => selected .so5Log a b on
  | "SO6" => selected .so6 a b on | "SS6" => selected .ss6 a b on
  | "SO7" => selected .so7 a b on | "SS7" => selected .ss7 a b on
  | "SSS7" => selected .sss7 a b on
  | "T10" => selected .t10 a b on | "T12" => selected .t12 a b on | "T13" => selected .t13 a b on
  | _ => fun _ => 0

def rowValue (r : Row) (a : Analytic ℝ) (b : SpinPath) (on : Selection) (v background : Curve) :
    Curve := fun t => value a (fun k => correctionInputs a b on v background k t) r.expression

set_option maxHeartbeats 1200000 in
theorem row_stage (r : Row) {a : Analytic ℝ} (op : RealPhase a) {b : SpinPath} (on : Selection)
    {v background : Curve} {x : ℝ} (h : b.toBinaryPath.Regular x) (hr : RawDifferentiable a b x)
    (hv : DifferentiableAt ℝ v x) (hb : DifferentiableAt ℝ background x) (pv : 0 < v x) :
    Stage r.key (correctionInputs a b on v background) (rowValue r a b on v background) x := by
  apply stage _ r.tree
  · cases r <;> cbv
  · intro k
    unfold correctionInputs
    split <;> first | exact h.ratio | exact hv | exact hb |
      exact selected_diff _ on hr | exact differentiableAt_const _
  · simp [correctionInputs]
  · cases r <;> (conv in ExpressionDerivative.variables _ => cbv) <;> simp [seed]
  · cases r <;> (conv => arg 2; cbv) <;>
      simp [Term.SmoothAt, Term.value, environment, correctionInputs, h.ratio_pos.ne', pv.ne', pv]
  · filter_upwards [hv.continuousAt.eventually (lt_mem_nhds pv)] with y hy
    cases r <;> (conv => lhs; arg 2; cbv) <;> simp only [rowValue, Row.expression] <;>
      (conv => rhs; arg 1; arg 3; cbv) <;>
      simp [Term.value, environment, value, correctionInputs, op.log, Complex.ofReal_log hy.le]

def background (a : Analytic ℝ) (b : SpinPath) (f : Curve) : Curve := fun t =>
  circularPhase a (vAt b.toBinaryPath.mass f t) (b.toBinaryPath.ratio t)

def alignedAt (a : Analytic ℝ) (b : SpinPath) (on : Selection) (f : Curve) :=
  rowValue .aligned a b on (vAt b.toBinaryPath.mass f) (background a b f)

def tidalAt (a : Analytic ℝ) (b : SpinPath) (on : Selection) (f : Curve) :=
  rowValue .tidal a b on (vAt b.toBinaryPath.mass f) (alignedAt a b on f)

inductive Model where | alignedSpin | tidal

def Model.family : Model → Family | .alignedSpin => .blackHole | .tidal => .tides

def Model.intrinsic (m : Model) (a : Analytic ℝ) (b : SpinPath) (on : Selection) (f : Curve) : Curve :=
  match m with | .alignedSpin => alignedAt a b on f | .tidal => tidalAt a b on f

/-- Verify the physical PN rows at any differentiable positive frequency, so
    the identical stage proof applies to the signal and its optional reference. -/
structure CorrectionStages (a : Analytic ℝ) (b : SpinPath) (on : Selection) (f : Curve) (x : ℝ) : Prop where
  circular : Stage "intrinsic_phase" (intrinsicInputs a b.toBinaryPath.ratio (vAt b.toBinaryPath.mass f))
    (background a b f) x
  spin : Stage "spin_correction" (correctionInputs a b on (vAt b.toBinaryPath.mass f) (background a b f))
    (rowValue .spin a b on (vAt b.toBinaryPath.mass f) (background a b f)) x
  aligned : Stage "aligned_intrinsic" (correctionInputs a b on (vAt b.toBinaryPath.mass f) (background a b f))
    (alignedAt a b on f) x
  tides : Stage "tidal_correction" (correctionInputs a b on (vAt b.toBinaryPath.mass f) (alignedAt a b on f))
    (rowValue .tides a b on (vAt b.toBinaryPath.mass f) (alignedAt a b on f)) x
  tidal : Stage "tidal_intrinsic" (correctionInputs a b on (vAt b.toBinaryPath.mass f) (alignedAt a b on f))
    (tidalAt a b on f) x

theorem corrections {a : Analytic ℝ} (op : RealPhase a) {b : SpinPath} (on : Selection) {x : ℝ}
    (h : b.toBinaryPath.Regular x) (hr : RawDifferentiable a b x)
    {f : Curve} (hf : DifferentiableAt ℝ f x) (pf : 0 < f x) : CorrectionStages a b on f x := by
  have hb : background a b f = intrinsicAt a b.toBinaryPath.ratio b.toBinaryPath.mass f := by
    funext t
    apply circular_eq a op.log
  have circ := intrinsic_stage a h.ratio h.mass hf h.ratio_pos h.mass_pos pf
  rw [← hb] at circ
  have dv := (speed_stage h.mass hf h.mass_pos pf).diff
  have pv : 0 < vAt b.toBinaryPath.mass f x := by unfold vAt speed; have := h.mass_pos; positivity
  have al := row_stage .aligned op on h hr dv circ.diff pv
  exact ⟨circ, row_stage .spin op on h hr dv circ.diff pv, al,
    row_stage .tides op on h hr dv al.diff pv, row_stage .tidal op on h hr dv al.diff pv⟩

set_option maxHeartbeats 1000000 in
/-- Name binding and selection are checked against the typed physical model,
    including the logarithmic SO5 slot and the order of tidal composition. -/
theorem atFrequency_eq (m : Model) {a : Analytic ℝ} (op : RealPhase a) (b : SpinPath)
    (on : Selection) (f : Curve) (t : ℝ) :
    atFrequency m.family a (b.source t) on (f t) = m.intrinsic a b on f t := by
  change intrinsic m.family a (b.source t).binary on (a.pow (a.π*b.toBinaryPath.mass t*f t) 1 3) = _
  have v : a.pow (a.π*b.toBinaryPath.mass t*f t) 1 3 = vAt b.toBinaryPath.mass f t := by
    simp [op.pi, op.pow, vAt, speed]
  rw [v]
  cases m <;> rfl

end
end TaylorSpinProof
