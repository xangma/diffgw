import TaylorModePolynomialProof

/-! Scalar steps of the leading higher-mode carrier. The amplitude uses
the observed frequency. The phase uses the harmonic map at both the signal
and reference. A moving hard threshold is separate from the smooth strain. -/
namespace TaylorModeProof
open TaylorModeRows TaylorParameterProof TaylorPhaseProof PhysicalTaylorAuthority GeneratorProof
noncomputable section

def scaled (p : Mode) (f : Curve) : Curve := fun t => 2*f t / p.indices.2

def converted (p : Mode) (phase : Curve) : Curve := fun t =>
  p.indices.2 * phase t / 2 + 3*Real.pi/4*(1-(p.indices.2 : ℝ)/2)

def magnitude (a : Analytic ℝ) (amp r : Curve) : Curve := fun t =>
  a.pow (16*a.π/5) 1 2 * amp t * r t

def cutoff (a : Analytic ℝ) (p : Mode) (mass : Curve) : Curve := fun t =>
  p.indices.2 / (2*a.π * mass t * a.pow 6 3 2)

def halfCos (i : Curve) : Curve := fun t => Real.cos (i t/2)
def halfSin (i : Curve) : Curve := fun t => Real.sin (i t/2)

inductive Step where
  | frequency | phase | amplitude | cutoff | cos | sin | r2 | r3 | r5 | r7

def Step.key : Step → String
  | .frequency => "harmonic_frequency" | .phase => "mode_phase"
  | .amplitude => "mode_amplitude" | .cutoff => "mode_cutoff"
  | .cos => "half_cos" | .sin => "half_sin"
  | .r2 => "root2" | .r3 => "root3" | .r5 => "root5" | .r7 => "root7"

def Step.table : Step → Lean.Json
  | .frequency | .phase | .amplitude | .cutoff => TaylorCarrierAuthority.expressions
  | _ => TaylorModeRows.expressions

def Step.tree : Step → Term
  | .frequency => .div (.mul (.int 2) (.input "f")) (.input "m")
  | .phase => .add (.div (.mul (.input "m") (.input "phase22")) (.int 2))
      (.mul (.div (.mul (.int 3) (.input "pi")) (.int 4)) (.sub (.int 1) (.div (.input "m") (.int 2))))
  | .amplitude => .mul (.mul (.pow (.div (.mul (.int 16) (.input "pi")) (.int 5)) 1 2)
      (.input "amplitude22")) (.input "ratio")
  | .cutoff => .div (.input "m") (.mul (.mul (.mul (.int 2) (.input "pi")) (.input "mass"))
      (.pow (.int 6) 3 2))
  | .cos => .cos (.div (.input "inclination") (.int 2))
  | .sin => .sin (.div (.input "inclination") (.int 2))
  | .r2 => .pow (.int 2) 1 6 | .r3 => .pow (.int 3) 1 6
  | .r5 => .pow (.int 5) 1 2 | .r7 => .pow (.int 7) 1 2

def Step.inputs (p : Mode) (z w : Curve) : Bindings
  | "m" => fun _ => p.indices.2 | "pi" => fun _ => Real.pi
  | "f" | "phase22" | "amplitude22" | "mass" | "inclination" => z
  | "ratio" => w | _ => fun _ => 0

def Step.output (a : Analytic ℝ) (p : Mode) (z w : Curve) : Step → Curve
  | .frequency => scaled p z | .phase => converted p z
  | .amplitude => magnitude a z w | .cutoff => TaylorModeProof.cutoff a p z
  | .cos => halfCos z | .sin => halfSin z
  | .r2 => fun _ => root a 2 6 | .r3 => fun _ => root a 3 6
  | .r5 => fun _ => root a 5 2 | .r7 => fun _ => root a 7 2

def ScalarStage (a : Analytic ℝ) (p : Mode) (q : Step) (z : Curve) (x : ℝ)
    (w : Curve := fun _ => 0) :=
  Stage q.key (Step.inputs p z w) (Step.output a p z w q) x q.table

theorem m_pos (p : Mode) : 0 < (p.indices.2 : ℝ) := by
  have h : 0 < p.indices.2 := by cases p <;> decide
  exact_mod_cast h

set_option maxHeartbeats 1500000 in
theorem scalar_stage {a : Analytic ℝ} (op : RealPhase a) (p : Mode) (q : Step)
    {z : Curve} {x : ℝ} (hz : DifferentiableAt ℝ z x)
    (pos : q = .cutoff → 0 < z x := by intro e; contradiction)
    (w : Curve := fun _ => 0) (hw : DifferentiableAt ℝ w x := by exact differentiableAt_const _) :
    ScalarStage a p q z x w := by
  apply stage _ q.tree
  · cases q <;> rfl
  · intro k
    unfold Step.inputs
    split <;> first | exact hz | exact hw | exact differentiableAt_const _
  · simp [Step.inputs]
  · intro k _
    unfold seed
    split
    · unfold Step.inputs
      split <;> simp_all
    · rfl
  · have h : (16:ℂ)*Real.pi/5 ∈ Complex.slitPlane := by
      have hp : 0 < (16:ℝ)*Real.pi/5 := by positivity
      simpa using Complex.ofReal_mem_slitPlane.mpr hp
    have hn := (m_pos p).ne'
    cases q <;> norm_num [Step.tree, Term.SmoothAt, Term.value, Step.inputs, environment, h,
      Real.pi_ne_zero, Complex.ofReal_mem_slitPlane] at *
    all_goals first | assumption | positivity
  · apply Filter.Eventually.of_forall
    intro y
    have hp : 0 ≤ (16:ℝ)*Real.pi/5 := by positivity
    cases q <;> simp [Step.tree, Term.value, environment, Step.inputs, Step.output, scaled,
      converted, magnitude, cutoff, halfCos, halfSin, root, op.pi, op.pow,
      Complex.ofReal_cos, Complex.ofReal_sin, Complex.ofReal_cpow hp,
      Complex.ofReal_cpow (by norm_num : (0:ℝ) ≤ 6),
      Complex.ofReal_cpow (by norm_num : (0:ℝ) ≤ 2),
      Complex.ofReal_cpow (by norm_num : (0:ℝ) ≤ 3),
      Complex.ofReal_cpow (by norm_num : (0:ℝ) ≤ 5),
      Complex.ofReal_cpow (by norm_num : (0:ℝ) ≤ 7)]

end
end TaylorModeProof
