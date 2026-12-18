import TaylorStageProof
import CatalogExportProof

/-! The emitted Peters–Kepler vector field (Peters, Phys. Rev. 136 B1224,
Eqs. 5.6–5.7) and the named coordinate expressions of classical RK4. The
step size, masses, state and all intermediate rates can carry tangents. -/
namespace OrbitKernelProof
open ExistingAuthority WaveformExpression TaylorParameterProof TaylorPhaseProof GeneratorProof
open scoped Topology
noncomputable section

inductive Field where | p | e | phase

def Field.name : Field → String | .p => "p" | .e => "e" | .phase => "phase"

def Field.get {A : Type} : Field → Orbit A → A
  | .p, y => y.1 | .e, y => y.2.1 | .phase, y => y.2.2

inductive Point where | initial | second | third | fourth | result

def Point.key (i : Point) (f : Field) := (match i with
  | .initial => "rk_stage_0_" | .second => "rk_stage_1_" | .third => "rk_stage_2_"
  | .fourth => "rk_stage_3_" | .result => "rk_result_") ++ f.name

/-- One coordinate of the standard four-stage tableau with independently
supplied rates. Both endpoint and midpoint factors are checked against the
states actually recorded by `ExistingAuthority.orbitStages`. -/
def rkValue {A : Type} [∀ n : Nat, OfNat A n] [Add A] [Mul A] [Div A]
    (point : Point) (h y k₀ k₁ k₂ k₃ : A) : A := match point with
  | .initial => y
  | .second => y+(h/2)*k₀
  | .third => y+(h/2)*k₁
  | .fourth => y+h*k₂
  | .result => y+(h/6)*(((k₀+2*k₁)+2*k₂)+1*k₃)

private def rkExpr (point : Point) (f : Field) : Scalar :=
  let k (j : Nat) := Scalar.input ("k" ++ toString j ++ "_" ++ f.name)
  rkValue point (.input "dt") (.input f.name) (k 0) (k 1) (k 2) (k 3)

private def ratesExpr (f : Field) : Scalar :=
  f.get (orbitRates (.input "mass" : Scalar) (.input "secondary")
    (fun e => .power (1-e^2) 1 2) (fun p => .power p 3 2) (.input "p",.input "e",.input "phase"))

private def ratesTree (f : Field) := (readTerm (ratesExpr f)).get (by cases f <;> rfl)

private def rkTree (i : Point) (f : Field) := (readTerm (rkExpr i f)).get (by cases i <;> cases f <;> rfl)

private theorem rateRow (f : Field) :
    RadiationKernels.expressions.getObjVal? ("peters_" ++ f.name) = .ok (ratesTree f).json := by
  cases f <;> rfl

private theorem rkRow (i : Point) (f : Field) :
    RadiationKernels.expressions.getObjVal? (i.key f) = .ok (rkTree i f).json := by
  cases i <;> cases f <;> rfl

def rateInputs (m μ p e phase : Curve) : Bindings
  | "mass" => m | "secondary" => μ | "p" => p | "e" => e | "phase" => phase | _ => fun _ => 0

def rates (m μ : ℝ) (y : Orbit ℝ) : Orbit ℝ :=
  orbitRates m μ (fun e => Real.sqrt (1-e^2)) (fun p => p^(3/2 : ℝ)) y

def Interior (y : Orbit ℝ) := 0 < y.1 ∧ 0 < 1-y.2.1^2

private theorem posPower {p : ℝ} (h : 0 < p) : (p : ℂ)^(3/2 : ℂ) ≠ 0 := by
  have pos := (Real.rpow_pos_of_pos h (3/2 : ℝ)).ne'
  exact_mod_cast (by simpa [Complex.ofReal_cpow h.le] using (Complex.ofReal_ne_zero.mpr pos))

private theorem ratesSmooth (f : Field) {m μ p e phase : Curve} {x : ℝ}
    (hm : 0 < m x) (hp : 0 < p x) (he : 0 < 1-(e x)^2) :
    (ratesTree f).SmoothAt (environment (rateInputs m μ p e phase) x x) := by
  have root : (1-(e x : ℂ)^2) ∈ Complex.slitPlane := by exact_mod_cast Complex.ofReal_mem_slitPlane.mpr he
  cases f <;> (conv => arg 2; cbv) <;>
    simp [Term.SmoothAt, Term.value, environment, rateInputs, hm.ne', hp.ne', hp, root, posPower hp]

private theorem ratesValue (f : Field) (m μ p e phase : Curve) (x t : ℝ)
    (hp : 0 < p t) (he : 0 < 1-(e t)^2) :
    (ratesTree f).value (environment (rateInputs m μ p e phase) x t) =
      ((f.get (rates (m t) (μ t) (p t,e t,phase t)) : ℝ) : ℂ) := by
  cases f <;> (conv => lhs; arg 2; cbv) <;>
    simp [rates, orbitRates, Real.sqrt_eq_rpow, Field.get, Term.value, environment, rateInputs,
      Complex.ofReal_cpow hp.le, Complex.ofReal_cpow he.le]

theorem rate_stage (f : Field) {m μ p e phase : Curve} {x : ℝ}
    (dm : DifferentiableAt ℝ m x) (dμ : DifferentiableAt ℝ μ x) (dp : DifferentiableAt ℝ p x)
    (de : DifferentiableAt ℝ e x) (dphase : DifferentiableAt ℝ phase x)
    (pm : 0 < m x) (hp : 0 < p x) (he : 0 < 1-(e x)^2) :
    Stage ("peters_" ++ f.name) (rateInputs m μ p e phase)
      (fun t => f.get (rates (m t) (μ t) (p t,e t,phase t))) x RadiationKernels.expressions := by
  apply stage _ (ratesTree f) _ _ _ (rateRow f)
  · intro s
    unfold rateInputs
    split <;> first | exact dm | exact dμ | exact dp | exact de | exact dphase | exact differentiableAt_const _
  · simp [rateInputs]
  · intro s _
    unfold seed
    split
    · rename_i h
      unfold rateInputs
      split <;> simp_all
    · rfl
  · exact ratesSmooth f pm hp he
  · have inner := (continuousAt_const.sub (de.continuousAt.pow 2)).eventually (lt_mem_nhds he)
    filter_upwards [dp.continuousAt.eventually (lt_mem_nhds hp), inner] with t ht he'
    exact ratesValue f m μ p e phase x t ht he'

/-- Only the state coordinate and the four matching rate coordinates enter
each scalar row. Gradients for earlier stages do not depend on later rates. -/
def rkInputs (f : Field) (h y a b c d : Curve) : Bindings := fun s =>
  if s = "dt" then h else if s = f.name then y else if s = "k0_" ++ f.name then a else
  if s = "k1_" ++ f.name then b else if s = "k2_" ++ f.name then c else
  if s = "k3_" ++ f.name then d else fun _ => 0

theorem rk_stage (i : Point) (f : Field) {h y a b c d : Curve} {x : ℝ}
    (dh : DifferentiableAt ℝ h x) (dy : DifferentiableAt ℝ y x) (da : DifferentiableAt ℝ a x)
    (db : DifferentiableAt ℝ b x) (dc : DifferentiableAt ℝ c x) (dd : DifferentiableAt ℝ d x) :
    Stage (i.key f) (rkInputs f h y a b c d)
      (fun t => rkValue i (h t) (y t) (a t) (b t) (c t) (d t)) x RadiationKernels.expressions := by
  apply stage _ (rkTree i f) _ _ _ (rkRow i f)
  · intro s
    unfold rkInputs
    split_ifs <;> first | exact dh | exact dy | exact da | exact db | exact dc | exact dd |
      exact differentiableAt_const _
  · cases f <;> simp [rkInputs, Field.name]
  · cases i <;> cases f <;> (conv in ExpressionDerivative.variables _ => cbv) <;> simp [seed]
  · cases i <;> cases f <;> (conv => arg 2; cbv) <;> simp [Term.SmoothAt, Term.value]
  · apply Filter.Eventually.of_forall
    intro t
    cases i <;> cases f <;> (conv => lhs; arg 2; cbv) <;>
      simp [Term.value, rkValue, rkInputs, Field.name, environment]

/-- Unpack the directional program consumed by the orbital evaluator. -/
theorem direction {key : String} {args : Bindings} {v : Curve} {x : ℝ}
    (cert : Stage key args v x RadiationKernels.expressions) :
    ∃ j d, RadiationKernels.expressions.getObjVal? key = .ok j ∧
      ExpressionDerivative.directional j = .ok d ∧
      Eval (environment args x x) d ((deriv v x : ℝ) : ℂ) ∧ HasDerivAt v (deriv v x) x := by
  obtain ⟨j,d,row,pack,_,ed⟩ := cert.packed
  cases hd : ExpressionDerivative.directional j with
  | error msg =>
    rw [ExpressionDerivative.packed, hd] at pack
    contradiction
  | ok result =>
    rw [ExpressionDerivative.packed, hd] at pack
    change Except.ok (Lean.Json.arr #[j,result]) = Except.ok (.arr #[j,d]) at pack
    have h : result = d := by simpa using pack
    exact ⟨j,d,row,h ▸ hd,ed,cert.diff.hasDerivAt⟩

inductive Partial where | p_p | e_p | e_e

def Partial.field : Partial → Field | .p_p => .p | .e_p | .e_e => .e
def Partial.axes : Partial → List String | .p_p => ["p"] | _ => ["p","e"]
def Partial.axis : Partial → String | .p_p | .e_p => "p" | .e_e => "e"

/-- Use an ordinary real coordinate line to define each exported sparse partial. -/
def partialInputs (q : Partial) (m μ p e phase t : ℝ) (s : String) : ℂ :=
  ((rateInputs (fun _ => m) (fun _ => μ) (fun _ => p) (fun _ => e) (fun _ => phase) s 0 +
    (if s = q.axis then t else 0) : ℝ) : ℂ)

def Partial.state (q : Partial) (p e phase t : ℝ) : Orbit ℝ := match q with
  | .p_p | .e_p => (p+t,e,phase)
  | .e_e => (p,e+t,phase)

private theorem probe_deriv (q : Partial) (m μ p e phase : ℝ) (s : String) :
    HasDerivAt (fun t => partialInputs q m μ p e phase t s) (basis q.axis s) 0 := by
  by_cases eq : s = q.axis
  · simpa [partialInputs, basis, eq] using ((hasDerivAt_id' (0 : ℝ)).const_add
      (rateInputs (fun _ => m) (fun _ => μ) (fun _ => p) (fun _ => e) (fun _ => phase) q.axis 0)).ofReal_comp
  · simpa [partialInputs, basis, eq] using (hasDerivAt_const (0 : ℝ)
      ((rateInputs (fun _ => m) (fun _ => μ) (fun _ => p) (fun _ => e) (fun _ => phase) s 0 : ℝ) : ℂ))

theorem sparse_partial {out : Lean.Json} (ok : WaveformAuthority.exportJson = .ok out)
    (q : Partial) (m μ p e phase : ℝ)
    (hm : 0 < m) (hp : 0 < p) (he : 0 < 1-e^2) :
    let value := fun t => q.field.get (rates m μ (q.state p e phase t))
    ∃ j d z, RadiationKernels.expressions.getObjVal? ("peters_" ++ q.field.name) = .ok j ∧
      CatalogExportProof.fetch out ("peters_" ++ q.field.name) q.axis = .ok d ∧
      Eval (partialInputs q m μ p e phase 0) d z ∧
      HasDerivAt (fun t => (value t : ℂ)) z 0 := by
  let g := partialInputs q m μ p e phase
  let t := ratesTree q.field
  have hroot : (1-(e : ℂ)^2) ∈ Complex.slitPlane := by exact_mod_cast Complex.ofReal_mem_slitPlane.mpr he
  have smooth : t.SmoothAt (g 0) := by
    change (ratesTree q.field).SmoothAt (g 0)
    cases q <;> (conv => arg 2; cbv) <;>
      simp [Term.SmoothAt, Term.value, g, partialInputs, Partial.axis, rateInputs, hm.ne', hp.ne', hp, hroot]
  obtain ⟨d, gen, ed⟩ := derivative_sound t q.axis (g 0) smooth
  have req : ("peters_" ++ q.field.name,q.axes) ∈ WaveformAuthority.radiationPartials := by
    cases q <;> decide
  have mem : q.axis ∈ q.axes := by cases q <;> decide
  have fetched := CatalogExportProof.partial_export ok .radiation (List.mem_append_left _ req) mem
    (rateRow q.field) gen
  refine ⟨t.json,d,t.slope (g 0) (basis q.axis),rateRow _,fetched,ed,?_⟩
  apply (DirectionalProof.hasDerivAt_value t (probe_deriv q m μ p e phase) smooth).congr_of_eventuallyEq
  have epos : ∀ᶠ x : ℝ in 𝓝 0, 0 < 1-(e+x)^2 :=
    (continuousAt_const.sub ((continuousAt_const.add continuousAt_id).pow 2)).eventually
      (lt_mem_nhds (show 0 < 1-(e+0)^2 by simpa only [add_zero] using he))
  filter_upwards [epos] with x ex
  change _ = (ratesTree q.field).value (g x)
  cases q <;> (conv => rhs; arg 2; cbv) <;>
    simp [rates, orbitRates, Real.sqrt_eq_rpow, Field.get, Partial.field, Partial.state, Partial.axis, Term.value,
      g, partialInputs, rateInputs, Complex.ofReal_cpow he.le, Complex.ofReal_cpow ex.le]

private theorem inverse_power (n : ℕ) (N D p : ℝ) (hd : D ≠ 0) (hp : p ≠ 0) :
    HasDerivAt (fun q : ℝ => N/(D*q^(n+1))) (-(n+1 : ℝ)*(N/(D*p^(n+1)))/p) p := by
  have den := ((hasDerivAt_id' p).pow (n+1)).const_mul D
  have h := (hasDerivAt_const p N).div den (mul_ne_zero hd (pow_ne_zero _ hp))
  convert h using 1
  simp [Pi.pow_apply, pow_succ]
  field_simp
  ring

/-- Peters' semilatus-rectum powers give independent closed checks for two
registered partials with respect to p, holding eccentricity fixed. -/
theorem p_partials (m μ p e phase : ℝ) (hm : 0 < m) (hp : 0 < p) :
    HasDerivAt (fun v => (rates m μ (v,e,phase)).1) (-3*(rates m μ (p,e,phase)).1/p) p ∧
    HasDerivAt (fun v => (rates m μ (v,e,phase)).2.1) (-4*(rates m μ (p,e,phase)).2.1/p) p := by
  dsimp only [rates,orbitRates]
  constructor
  · rw [show (-3:ℝ) = -(((2:ℕ):ℝ)+1) by norm_num]
    exact inverse_power 2 _ (m^2) p (pow_ne_zero _ hm.ne') hp.ne'
  · rw [show (-4:ℝ) = -(((3:ℕ):ℝ)+1) by norm_num]
    exact inverse_power 3 _ (15*m^2) p (mul_ne_zero (by norm_num) (pow_ne_zero _ hm.ne')) hp.ne'

theorem registered (f : Field) (i : Point) :
    "peters_" ++ f.name ∈ WaveformAuthority.kernelDirections ∧
    i.key f ∈ WaveformAuthority.kernelDirections := by
  cases i <;> cases f <;> decide

end
end OrbitKernelProof
