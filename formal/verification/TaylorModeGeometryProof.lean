import TaylorModePolynomialProof

/-! The complex Wigner normalization and azimuthal phase of Arun (4.2–3)
and García-Quirós (2,4–9). The exported mode carrier uses the Fourier
minus sign. Inclination and azimuth can change along the same curve. -/
namespace TaylorModeProof
open TaylorModeRows TaylorParameterProof TaylorPhaseProof PhysicalTaylorAuthority
open TaylorProjectionProof GeneratorProof
noncomputable section

abbrev CCurve := ℝ → ℂ
abbrev CArgs := String → CCurve

def env (b : CArgs) (x y : ℝ) (s : String) : ℂ :=
  match s.toList with
  | 'd' :: ':' :: n => deriv (b (String.ofList n)) x
  | _ => b s y

structure Packed (table : Lean.Json) (k : String) (b : CArgs) (g : CCurve) (x : ℝ) : Prop where
  diff : DifferentiableAt ℝ g x
  packed : ∃ j d, table.getObjVal? k = .ok j ∧
    ExpressionDerivative.packed j = .ok (.arr #[j,d]) ∧
    Eval (env b x x) j (g x) ∧ Eval (env b x x) d (deriv g x)

theorem packed {table : Lean.Json} {k : String} {b : CArgs} {g : CCurve} {x : ℝ} (e : Term)
    (row : table.getObjVal? k = .ok e.json)
    (diff : ∀ s, DifferentiableAt ℝ (b s) x)
    (constants : ∀ s ∈ ["pi","gamma","i"], deriv (b s) x = 0)
    (reserved : ∀ s n, s.toList = 'd' :: ':' :: n → deriv (b s) x = 0)
    (smooth : e.SmoothAt (env b x x)) (primal : ∀ y, e.value (env b x y) = g y) :
    Packed table k b g x := by
  have inputs : ∀ s, HasDerivAt (fun t => env b x t s) (deriv (b s) x) x := by
    intro s
    unfold env
    generalize h : s.toList = l
    split
    · rename_i n
      rw [reserved s n h]
      exact hasDerivAt_const x _
    · exact (diff s).hasDerivAt
  have slots : ∀ s ∈ ExpressionDerivative.variables e.json, env b x x ("d:" ++ s) = deriv (b s) x := by
    intros; simp [env]
  obtain ⟨d,hd,he⟩ := DirectionalProof.packed_sound e inputs smooth constants slots
  have hg : DifferentiableAt ℝ g x := by
    rw [← funext primal]
    exact (DirectionalProof.hasDerivAt_value e inputs smooth).differentiableAt
  refine ⟨hg, e.json, d, row, hd, ⟨e, rfl, primal x⟩, (he _).mpr ?_⟩
  exact hg.hasDerivAt.congr_of_eventuallyEq (Filter.Eventually.of_forall primal)

def normalization (p : Mode) : Nat :=
  let (l,m) := p.indices
  let f := TaylorF2Family.factorial
  (2*l+1)*f (l+m)*f (l-m)*f (l+2)*f (l-2)

def norm (a : Analytic ℝ) (p : Mode) := a.pow ((normalization p : ℝ)/(4*a.π)) 1 2

def angular (a : Analytic ℝ) (p : Mode) (az : Curve) : CCurve := fun y =>
  norm a p * Complex.exp (-Complex.I * p.indices.2 * az y) / 2

def azArgs (az : Curve) : CArgs
  | "phi0" => fun y => az y | "pi" => fun _ => Real.pi
  | "i" => fun _ => Complex.I | _ => fun _ => 0

private def angularTree (p : Mode) : Term :=
  .div (.mul (.pow (.div (.int (normalization p)) (.mul (.int 4) (.input "pi"))) 1 2)
    (.exp (.mul (.mul (.neg (.input "i")) (.int p.indices.2)) (.input "phi0")))) (.int 2)

theorem angular_stage {a : Analytic ℝ} (op : RealPhase a) (p : Mode)
    {az : Curve} {x : ℝ} (h : DifferentiableAt ℝ az x) :
    Packed expressions ("angular" ++ p.tag) (azArgs az) (angular a p az) x := by
  have hnorm : 0 < normalization p := by cases p <;> decide
  have pos : 0 < (normalization p : ℝ) / (4 * Real.pi) := by positivity
  apply packed (angularTree p)
  · cases p <;> rfl
  · intro k
    unfold azArgs
    split <;> first | exact h.hasDerivAt.ofReal_comp.differentiableAt | exact differentiableAt_const _
  · simp [azArgs]
  · intro k n hk
    unfold azArgs
    split <;> simp_all
  · simp [angularTree, Term.SmoothAt, Term.value, env, azArgs, Real.pi_ne_zero]
    simpa using Complex.ofReal_mem_slitPlane.mpr pos
  · intro y
    simp [angularTree, Term.value, env, azArgs, angular, norm, op.pow, op.pi,
      Complex.ofReal_cpow pos.le]

def weightArgs (factor : CCurve) (w : Curve) : CArgs
  | "factor" => factor | "weight" => fun y => w y
  | "i" => fun _ => Complex.I | _ => fun _ => 0

def geometry (c : Channel) (factor : CCurve) (w : Curve) : CCurve := fun y =>
  match c with | .plus => factor y * w y | .cross => Complex.I * factor y * w y

theorem wigner_stage (c : Channel) {x : ℝ} {factor : CCurve} {w : Curve}
    (hf : DifferentiableAt ℝ factor x) (hw : DifferentiableAt ℝ w x) :
    Packed expressions ("wigner_" ++ c.name) (weightArgs factor w) (geometry c factor w) x := by
  let tree : Term := .mul (match c with
    | .plus => .input "factor" | .cross => .mul (.input "i") (.input "factor")) (.input "weight")
  apply packed tree
  · cases c <;> rfl
  · intro k
    unfold weightArgs
    split <;> first | exact hf | exact hw.hasDerivAt.ofReal_comp.differentiableAt | exact differentiableAt_const _
  · simp [weightArgs]
  · intro k n hk
    unfold weightArgs
    split <;> simp_all
  · cases c <;> simp [tree, Term.SmoothAt]
  · intro y; cases c <;> rfl

def modeArgs (amp phase : Curve) (wp wc : CCurve) : CArgs
  | "amplitude" => fun y => amp y | "phase" => fun y => phase y
  | "plusWeight" => wp | "crossWeight" => wc | "i" => fun _ => Complex.I | _ => fun _ => 0

def signal (c : Channel) (amp phase : Curve) (wp wc : CCurve) : CCurve := fun y =>
  (match c with | .plus => wp y | .cross => wc y) *
    (amp y * Complex.exp (-Complex.I * phase y))

theorem signal_stage (c : Channel) {amp phase : Curve} {wp wc : CCurve} {x : ℝ}
    (ha : DifferentiableAt ℝ amp x) (hp : DifferentiableAt ℝ phase x)
    (hl : DifferentiableAt ℝ wp x) (hr : DifferentiableAt ℝ wc x) :
    Packed TaylorCarrierAuthority.expressions ("mode_" ++ c.name) (modeArgs amp phase wp wc)
      (signal c amp phase wp wc) x := by
  let tree : Term := .mul (.input (c.name ++ "Weight"))
    (.mul (.input "amplitude") (.exp (.mul (.neg (.input "i")) (.input "phase"))))
  apply packed tree
  · cases c <;> rfl
  · intro k
    unfold modeArgs
    split <;> first | exact hl | exact hr | exact ha.hasDerivAt.ofReal_comp.differentiableAt |
      exact hp.hasDerivAt.ofReal_comp.differentiableAt | exact differentiableAt_const _
  · simp [modeArgs]
  · intro k n hk
    unfold modeArgs
    split <;> simp_all
  · simp [tree, Term.SmoothAt]
  · intro y; cases c <;> rfl

end
end TaylorModeProof
