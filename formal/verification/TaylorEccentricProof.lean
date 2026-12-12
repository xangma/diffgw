import TaylorBinaryProof

/-! Simultaneous derivatives of Moore et al., arXiv:1605.00304v2, Eq. (6.26),
at each supplied PN truncation. The epoch setting the eccentricity can move
independently of the observation frequency and of the phase reference. -/
namespace TaylorEccentricProof
open EccentricAuthority PhysicalTaylorAuthority TaylorPhaseProof TaylorParameterProof
open GeneratorProof
open scoped Topology
noncomputable section

inductive Order where | n0 | n2 | n3 | n4 | n5 | n6

def Order.degree : Order → Nat
  | .n0 => 0 | .n2 => 2 | .n3 => 3 | .n4 => 4 | .n5 => 5 | .n6 => 6

def Order.key (o : Order) := "ecc_phase_" ++ toString o.degree

private def Order.tree (o : Order) : Term :=
  (readTerm (EccentricAuthority.phase o.degree)).get (by cases o <;> rfl)

private theorem row (o : Order) : phaseExpressions.getObjVal? o.key = .ok o.tree.json := by
  cases o <;> rfl

def bindings (a : Analytic ℝ) (η v u e : Curve) : Bindings
  | "eta" => η | "v" => v | "v0" => u | "e0" => e
  | "pi" => fun _ => a.π | "gamma" => fun _ => a.γ | _ => fun _ => 0

def rowValue (o : Order) (a : Analytic ℝ) (η v u e : Curve) : Curve := fun t =>
  value a (fun s => bindings a η v u e s t) (EccentricAuthority.phase o.degree)

private theorem validSeed (a : Analytic ℝ) (η v u e : Curve) (x : ℝ) (s : String) :
    seed (bindings a η v u e) x s = ((deriv (bindings a η v u e s) x : ℝ) : ℂ) := by
  unfold seed
  split
  · rename_i h
    unfold bindings
    split <;> simp_all
  · rfl

set_option maxHeartbeats 2400000 in
private theorem rowSmooth (o : Order) (a : Analytic ℝ) {η v u e : Curve} {x : ℝ}
    (he : 0 < η x) (hv : 0 < v x) (hu : 0 < u x) :
    o.tree.SmoothAt (environment (bindings a η v u e) x x) := by
  have ratio : (↑(u x) / ↑(v x) : ℂ) ∈ Complex.slitPlane := by
    rw [← Complex.ofReal_div]
    exact Complex.ofReal_mem_slitPlane.mpr (div_pos hu hv)
  have logArg {w : ℝ} (hw : 0 < w) : (16*(w : ℂ)^2) ∈ Complex.slitPlane := by
    exact_mod_cast Complex.ofReal_mem_slitPlane.mpr (show 0 < 16*w^2 by positivity)
  cases o <;> (conv => arg 2; cbv) <;>
    simp [Term.SmoothAt, Term.value, environment, bindings, he.ne', hv.ne', ratio, logArg hv, logArg hu]

set_option maxHeartbeats 2400000 in
private theorem rowValue_eq (o : Order) {a : Analytic ℝ} (op : RealPhase a)
    (η v u e : Curve) (x t : ℝ) (hv : 0 < v t) (hu : 0 < u t) :
    o.tree.value (environment (bindings a η v u e) x t) = (rowValue o a η v u e t : ℂ) := by
  have ratio : 0 ≤ u t / v t := (div_pos hu hv).le
  have posV : 0 ≤ 16 * v t ^ 2 := by positivity
  have posU : 0 ≤ 16 * u t ^ 2 := by positivity
  cases o <;> (conv => lhs; arg 2; cbv) <;>
    simp only [rowValue] <;> (conv => rhs; arg 1; arg 3; cbv) <;>
    simp [Term.value, value, environment, bindings, op.pow, op.log, Complex.ofReal_cpow ratio,
      Complex.ofReal_log posV, Complex.ofReal_log posU,
      Complex.ofReal_log (by norm_num : (0 : ℝ) ≤ 2), Complex.ofReal_log (by norm_num : (0 : ℝ) ≤ 3)]

theorem phase_stage (o : Order) {a : Analytic ℝ} (op : RealPhase a) {η v u e : Curve} {x : ℝ}
    (dη : DifferentiableAt ℝ η x) (dv : DifferentiableAt ℝ v x)
    (du : DifferentiableAt ℝ u x) (de : DifferentiableAt ℝ e x)
    (pη : 0 < η x) (pv : 0 < v x) (pu : 0 < u x) :
    Stage o.key (bindings a η v u e) (rowValue o a η v u e) x phaseExpressions := by
  apply stage _ o.tree _ _ _ (row o)
  · intro s
    unfold bindings
    split <;> first | exact dη | exact dv | exact du | exact de | exact differentiableAt_const _
  · simp [bindings]
  · exact fun s _ => validSeed _ _ _ _ _ _ s
  · exact rowSmooth o _ pη pv pu
  · filter_upwards [dv.continuousAt.eventually (lt_mem_nhds pv),
      du.continuousAt.eventually (lt_mem_nhds pu)] with y hyv hyu
    exact rowValue_eq o op _ _ _ _ _ _ hyv hyu

/-- Moore's correction has exactly one overall factor of e₀² at every order. -/
theorem quadratic_eccentricity (o : Order) (a : Analytic ℝ) (η v u e : Curve) (t : ℝ) :
    rowValue o a η v u e t = (e t)^2 * rowValue o a η v u (fun _ => 1) t := by
  let sum := ((orders.filter (· ≤ o.degree)).map increment).foldl (·+·) 0
  let atE (z : Curve) := value a (fun s => bindings a η v u z s t)
  have independent : atE e sum = atE (fun _ => 1) sum := by cases o <;> rfl
  have norm (z : Curve) : atE z normalization =
      -2355*3*(z t)^2*a.pow (u t/v t) 19 3 / (1462*128*η t*(v t)^5) := by rfl
  change atE e normalization * atE e sum = (e t)^2 * (atE (fun _ => 1) normalization * atE (fun _ => 1) sum)
  rw [norm, norm, independent]
  ring

/-- The eccentric phase tangent vanishes on a circular binary even when the
eccentricity, epoch, masses and evaluation frequency all have nonzero velocities. -/
theorem circular_limit (o : Order) {a : Analytic ℝ} (op : RealPhase a) {η v u e : Curve} {x : ℝ}
    (dη : DifferentiableAt ℝ η x) (dv : DifferentiableAt ℝ v x)
    (du : DifferentiableAt ℝ u x) (de : DifferentiableAt ℝ e x)
    (pη : 0 < η x) (pv : 0 < v x) (pu : 0 < u x) (zero : e x = 0) :
    rowValue o a η v u e x = 0 ∧ HasDerivAt (rowValue o a η v u e) 0 x := by
  constructor
  · rw [quadratic_eccentricity, zero]
    norm_num
  · have d := (phase_stage o op (e := fun _ => 1) dη dv du (differentiableAt_const _) pη pv pu).diff
    have vel := (de.hasDerivAt.pow 2).mul d.hasDerivAt
    have z : HasDerivAt (fun t => (e t)^2 * rowValue o a η v u (fun _ => 1) t) 0 x := by
      convert vel using 1
      simp [Pi.pow_apply, zero]
    exact z.congr_of_eventuallyEq (Filter.Eventually.of_forall (quadratic_eccentricity o a η v u e))

end
end TaylorEccentricProof
