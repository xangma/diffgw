import OrbitKernelProof

/-! Compose the three input-coordinate jets through all four evaluations
of the physical Peters system. Interior conditions are checked separately
at the initial state and the three actual intermediate states. -/
namespace OrbitStepProof
open OrbitKernelProof ExistingAuthority TaylorParameterProof TaylorPhaseProof
noncomputable section

abbrev State := ℝ → Orbit ℝ

def fieldCurve (f : OrbitKernelProof.Field) (y : State) : Curve := fun t => f.get (y t)

def combine (i : Point) (h : Curve) (y a b c d : State) : State := fun t =>
  let f (k : OrbitKernelProof.Field) :=
    rkValue i (h t) (k.get (y t)) (k.get (a t)) (k.get (b t)) (k.get (c t)) (k.get (d t))
  (f .p,f .e,f .phase)

def zeroState : State := fun _ => (0,0,0)

def rate (m μ : Curve) (y : State) : State := fun t => rates (m t) (μ t) (y t)

def y1 (m μ h : Curve) (y : State) := combine .second h y (rate m μ y) zeroState zeroState zeroState
def y2 (m μ h : Curve) (y : State) := combine .third h y zeroState (rate m μ (y1 m μ h y)) zeroState zeroState
def y3 (m μ h : Curve) (y : State) := combine .fourth h y zeroState zeroState (rate m μ (y2 m μ h y)) zeroState

def step (m μ h : Curve) (y : State) : State := fun t =>
  orbitStep (m t) (μ t) (h t) (fun e => Real.sqrt (1-e^2)) (fun p => p^(3/2 : ℝ)) (y t)

private theorem actual (m μ h : Curve) (y : State) : step m μ h y =
    combine .result h y (rate m μ y) (rate m μ (y1 m μ h y))
      (rate m μ (y2 m μ h y)) (rate m μ (y3 m μ h y)) := by rfl

def DifferentiableState (y : State) (x : ℝ) := ∀ f, DifferentiableAt ℝ (fieldCurve f y) x

structure Regular (m μ h : Curve) (y : State) (x : ℝ) : Prop where
  mass : DifferentiableAt ℝ m x
  secondary : DifferentiableAt ℝ μ x
  dt : DifferentiableAt ℝ h x
  state : DifferentiableState y x
  positiveMass : 0 < m x
  initial : Interior (y x)
  second : Interior (y1 m μ h y x)
  third : Interior (y2 m μ h y x)
  fourth : Interior (y3 m μ h y x)

def RateCertificate (m μ : Curve) (y : State) (x : ℝ) := ∀ f : OrbitKernelProof.Field,
  Stage ("peters_" ++ f.name) (rateInputs m μ (fieldCurve .p y) (fieldCurve .e y) (fieldCurve .phase y))
    (fieldCurve f (rate m μ y)) x RadiationKernels.expressions

def StageCertificate (i : Point) (h : Curve) (y a b c d out : State) (x : ℝ) := ∀ f : OrbitKernelProof.Field,
  Stage (i.key f) (rkInputs f h (fieldCurve f y) (fieldCurve f a) (fieldCurve f b)
    (fieldCurve f c) (fieldCurve f d)) (fieldCurve f out) x RadiationKernels.expressions

private theorem rate_cert {m μ : Curve} {y : State} {x : ℝ} (dm : DifferentiableAt ℝ m x)
    (dμ : DifferentiableAt ℝ μ x) (dy : DifferentiableState y x) (pm : 0 < m x) (dom : Interior (y x)) :
    RateCertificate m μ y x := fun f => rate_stage f dm dμ (dy .p) (dy .e) (dy .phase) pm dom.1 dom.2

private theorem stage_cert (i : Point) {h : Curve} {y a b c d : State} {x : ℝ}
    (dh : DifferentiableAt ℝ h x) (dy : DifferentiableState y x) (da : DifferentiableState a x)
    (db : DifferentiableState b x) (dc : DifferentiableState c x) (dd : DifferentiableState d x) :
    StageCertificate i h y a b c d (combine i h y a b c d) x := by
  intro f
  have cert := rk_stage i f dh (dy f) (da f) (db f) (dc f) (dd f)
  cases f <;> exact cert

structure Certificate (m μ h : Curve) (y : State) (x : ℝ) : Prop where
  start : StageCertificate .initial h y zeroState zeroState zeroState zeroState y x
  k0 : RateCertificate m μ y x
  stage1 : StageCertificate .second h y (rate m μ y) zeroState zeroState zeroState (y1 m μ h y) x
  k1 : RateCertificate m μ (y1 m μ h y) x
  stage2 : StageCertificate .third h y zeroState (rate m μ (y1 m μ h y)) zeroState zeroState (y2 m μ h y) x
  k2 : RateCertificate m μ (y2 m μ h y) x
  stage3 : StageCertificate .fourth h y zeroState zeroState (rate m μ (y2 m μ h y)) zeroState (y3 m μ h y) x
  k3 : RateCertificate m μ (y3 m μ h y) x
  result : StageCertificate .result h y (rate m μ y) (rate m μ (y1 m μ h y))
    (rate m μ (y2 m μ h y)) (rate m μ (y3 m μ h y)) (step m μ h y) x

/-- Arbitrary simultaneous changes in both masses, step size and all three
initial coordinates. Each velocity in a later row is the derivative certified
at its actual predecessor, including those of both midpoint evaluations. -/
theorem step_parameters {m μ h : Curve} {y : State} {x : ℝ} (reg : Regular m μ h y x) :
    Certificate m μ h y x := by
  have dz : DifferentiableState zeroState x := by intro f; cases f <;> exact differentiableAt_const _
  have start := stage_cert .initial reg.dt reg.state dz dz dz dz
  have k0 := rate_cert reg.mass reg.secondary reg.state reg.positiveMass reg.initial
  have st1 := stage_cert .second reg.dt reg.state (fun f => (k0 f).diff) dz dz dz
  have k1 := rate_cert (y := y1 m μ h y) reg.mass reg.secondary (fun f => (st1 f).diff) reg.positiveMass reg.second
  have st2 := stage_cert .third reg.dt reg.state dz (fun f => (k1 f).diff) dz dz
  have k2 := rate_cert (y := y2 m μ h y) reg.mass reg.secondary (fun f => (st2 f).diff) reg.positiveMass reg.third
  have st3 := stage_cert .fourth reg.dt reg.state dz dz (fun f => (k2 f).diff) dz
  have k3 := rate_cert (y := y3 m μ h y) reg.mass reg.secondary (fun f => (st3 f).diff) reg.positiveMass reg.fourth
  refine ⟨?_, k0, st1, k1, st2, k2, st3, k3, ?_⟩
  · intro f
    cases f <;> exact start _
  · rw [actual]
    exact stage_cert .result reg.dt reg.state (fun f => (k0 f).diff) (fun f => (k1 f).diff)
      (fun f => (k2 f).diff) (fun f => (k3 f).diff)

private def weighted (a b c d : ℝ) := ((a+2*b)+2*c)+1*d

/-- Product rule for the time step and the four Peters rates. The derivatives
of those rates include the changes of their own midpoint or endpoint states. -/
def stepSlope (m μ h : Curve) (y : State) (f : OrbitKernelProof.Field) (x : ℝ) :=
  let a := fieldCurve f (rate m μ y)
  let b := fieldCurve f (rate m μ (y1 m μ h y))
  let c := fieldCurve f (rate m μ (y2 m μ h y))
  let d := fieldCurve f (rate m μ (y3 m μ h y))
  deriv (fieldCurve f y) x + (deriv h x / 6 * weighted (a x) (b x) (c x) (d x) +
    h x / 6 * weighted (deriv a x) (deriv b x) (deriv c x) (deriv d x))

theorem step_deriv {m μ h : Curve} {y : State} {x : ℝ} (reg : Regular m μ h y x)
    (f : OrbitKernelProof.Field) :
    HasDerivAt (fieldCurve f (step m μ h y)) (stepSlope m μ h y f x) x := by
  have cert := step_parameters reg
  have sum := ((((cert.k0 f).diff.hasDerivAt.add ((cert.k1 f).diff.hasDerivAt.const_mul 2)).add
    ((cert.k2 f).diff.hasDerivAt.const_mul 2)).add ((cert.k3 f).diff.hasDerivAt.const_mul 1))
  have update := (reg.state f).hasDerivAt.add ((reg.dt.hasDerivAt.div_const 6).mul sum)
  cases f <;> exact update

/-- The named directional kernel evaluates to the same explicit tangent as
the real derivative of the actual scalar orbit step. -/
theorem step_export {out : Lean.Json} (ok : WaveformAuthority.exportJson = .ok out)
    {m μ h : Curve} {y : State} {x : ℝ} (reg : Regular m μ h y x)
    (f : OrbitKernelProof.Field) :
    let args := rkInputs f h (fieldCurve f y) (fieldCurve f (rate m μ y))
      (fieldCurve f (rate m μ (y1 m μ h y))) (fieldCurve f (rate m μ (y2 m μ h y)))
      (fieldCurve f (rate m μ (y3 m μ h y)))
    ∃ j d, RadiationKernels.expressions.getObjVal? (Point.result.key f) = .ok j ∧
      CatalogExportProof.fetchDirection out (Point.result.key f) = .ok d ∧
      GeneratorProof.Eval (environment args x x) d (stepSlope m μ h y f x) ∧
      HasDerivAt (fieldCurve f (step m μ h y)) (stepSlope m μ h y f x) x := by
  obtain ⟨j,d,row,gen,ev,_⟩ := direction ((step_parameters reg).result f)
  have hd := step_deriv reg f
  rw [hd.deriv] at ev
  exact ⟨j,d,row,CatalogExportProof.direction_export ok .kernels (registered f .result).2 row gen,ev,hd⟩

end
end OrbitStepProof
