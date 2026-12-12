import ScalarReader
import DirectionalProof
import SourceCompositions

/-! Physical parameter derivatives of the Yunes–Pretorius inspiral modification
    and the Mirshekari–Yunes–Will massive-graviton dispersion. Exponents, the
    two masses and other amplitudes are independent real coordinates. -/
namespace PPEProof
open WaveformExpression SourceCompositions GeneratorProof
noncomputable section

abbrev Values := String → ℝ

/-- Frequencies, masses, redshifts and fit parameters are real.
    The constants used by the executable complex multiplier are fixed. -/
def env (r : Values) : String → ℂ
  | "pi" => Real.pi
  | "i" => Complex.I
  | k => r k

inductive Row where
  | solar | metres | chirp | u | amplitude | chirpAmplitude | phase | multiplier | dispersion | variation
  | hubble | kernel | mean0 | mean2 | direct | luminosity

def Row.name : Row → String
  | .solar => "solar_seconds" | .metres => "metres_per_mpc"
  | .chirp => "chirp_mass" | .u => "ppe_u"
  | .amplitude => "ppe_amplitude" | .chirpAmplitude => "ppe_amplitude_chirp"
  | .phase => "ppe_phase" | .multiplier => "ppe_multiplier"
  | .dispersion => "dispersion_at" | .variation => "dispersion_variation"
  | .hubble => "cosmology_integrand_0" | .kernel => "cosmology_integrand_m2"
  | .mean0 => "cosmology_mean_0" | .mean2 => "cosmology_mean_m2"
  | .direct => "distance_direct" | .luminosity => "distance_from_luminosity"

def Row.expr : Row → Scalar
  | .solar => solarSeconds | .metres => metresPerMpc | .chirp => chirpMass | .u => chirpU
  | .amplitude => ppeAmplitude | .chirpAmplitude => amplitudeAt (.input "chirpMass")
  | .phase => ppePhase | .multiplier => ppeMultiplier | .dispersion => dispersionAt (.input "d0")
  | .variation => dispersionVariation
  | .hubble => inverseHubble (.input "t") | .kernel => gravitonKernel (.input "t")
  | .mean0 => inverseHubble (.input "redshift" * .input "u")
  | .mean2 => gravitonKernel (.input "redshift" * .input "u")
  | .direct => directDistance (.input "integral")
  | .luminosity => distanceFromLuminosity (.input "i2") (.input "i0")

def Row.tree (row : Row) : Term := (readScalar row.expr).get (by cases row <;> rfl)
set_option maxHeartbeats 3000000 in
theorem named (row : Row) : expressions.getObjVal? row.name = .ok row.tree.json := by cases row <;> rfl

def Inspiral (r : Values) := 0 < r "mass1" ∧ 0 < r "mass2" ∧ 0 < r "f"
def Propagation (r : Values) (z : ℝ) := 0 < r "wavelength" ∧ 0 < 1+z ∧ 0 < r "f"
def Cosmology (r : Values) (t : ℝ) := 0 < 1+t ∧ 0 < r "matter"*(1+t)^3+r "lambda"

/-- Row-local conditions. The luminosity-distance variation allows dz = 0 at
    redshift zero because it uses finite integral means. -/
def Domain (row : Row) (r : Values) : Prop := match row with
  | .solar | .metres => True
  | .chirp => 0 < r "mass1" ∧ 0 < r "mass2"
  | .u | .amplitude | .phase => Inspiral r
  | .chirpAmplitude => 0 < r "chirpMass" ∧ 0 < r "f"
  | .dispersion => Propagation r (r "redshift")
  | .multiplier => Inspiral r ∧ Propagation r (r "redshift")
  | .variation => Propagation r (r "redshift"+r "dz") ∧ r "i0"+r "dz"*r "di0" ≠ 0
  | .hubble | .kernel => Cosmology r (r "t")
  | .mean0 | .mean2 => Cosmology r (r "redshift"*r "u")
  | .direct => r "h0" ≠ 0 | .luminosity => r "i0" ≠ 0

private def Positive (z : ℂ) : Prop := ∃ u : ℝ, 0 < u ∧ z = u
private theorem positiveReal {u : ℝ} (hu : 0 < u) : Positive (u : ℂ) := ⟨u, hu, rfl⟩
private theorem Positive.slit {z : ℂ} (h : Positive z) : z ∈ Complex.slitPlane := by
  obtain ⟨v, hv, rfl⟩ := h
  exact Complex.ofReal_mem_slitPlane.mpr hv
private theorem Positive.nonzero {z : ℂ} (h : Positive z) : z ≠ 0 := Complex.slitPlane_ne_zero h.slit

private structure Good (ρ : String → ℂ) (e : Term) : Prop where
  smooth : e.SmoothAt ρ
  pos : Positive (e.value ρ)

private theorem natGood (ρ : String → ℂ) (n : Nat) (h : 0 < n) : Good ρ (.int n) :=
  ⟨trivial, n, by exact_mod_cast h, by simp [Term.value]⟩
private theorem mulGood {ρ a b} (ha : Good ρ a) (hb : Good ρ b) : Good ρ (.mul a b) := by
  obtain ⟨x, hx, ex⟩ := ha.pos; obtain ⟨y, hy, ey⟩ := hb.pos
  exact ⟨⟨ha.smooth, hb.smooth⟩, x*y, mul_pos hx hy, by simp [Term.value, ex, ey]⟩
private theorem addGood {ρ a b} (ha : Good ρ a) (hb : Good ρ b) : Good ρ (.add a b) := by
  obtain ⟨x, hx, ex⟩ := ha.pos; obtain ⟨y, hy, ey⟩ := hb.pos
  exact ⟨⟨ha.smooth, hb.smooth⟩, x+y, add_pos hx hy, by simp [Term.value, ex, ey]⟩
private theorem divGood {ρ a b} (ha : Good ρ a) (hb : Good ρ b) : Good ρ (.div a b) := by
  obtain ⟨x, hx, ex⟩ := ha.pos; obtain ⟨y, hy, ey⟩ := hb.pos
  exact ⟨⟨ha.smooth, hb.smooth, hb.pos.nonzero⟩, x/y, div_pos hx hy, by simp [Term.value, ex, ey]⟩
private theorem powGood {ρ a} (ha : Good ρ a) (n : Int) (d : Nat) (hd : d ≠ 0) : Good ρ (.pow a n d) := by
  obtain ⟨x, hx, ex⟩ := ha.pos
  refine ⟨⟨ha.smooth, hd, Or.inl ha.pos.slit⟩, x^((n:ℝ)/d), Real.rpow_pos_of_pos hx _, ?_⟩
  simp [Term.value, ex, Complex.ofReal_cpow hx.le]

private theorem solarGood (ρ) : Good ρ Row.solar.tree := by
  exact divGood (mulGood (divGood (natGood _ 66743 (by decide)) (powGood (natGood _ 10 (by decide)) _ _ (by decide)))
    (mulGood (natGood _ 19884098706980507 (by decide)) (powGood (natGood _ 10 (by decide)) _ _ (by decide))))
    (powGood (natGood _ 299792458 (by decide)) _ _ (by decide))

private theorem chirpGood (r) (h1 : 0 < r "mass1") (h2 : 0 < r "mass2") : Good (env r) Row.chirp.tree := by
  have a : Good (env r) (.input "mass1") := ⟨trivial, positiveReal h1⟩
  have b : Good (env r) (.input "mass2") := ⟨trivial, positiveReal h2⟩
  exact divGood (powGood (mulGood a b) 3 5 (by decide)) (powGood (addGood a b) 1 5 (by decide))

private theorem scaleGood (r) {mass : Term} (hm : Good (env r) mass) (hf : 0 < r "f") :
    Good (env r) (.mul (.mul (.mul (.input "pi") (.input "f")) Row.solar.tree) mass) :=
  mulGood (mulGood (mulGood ⟨trivial, positiveReal Real.pi_pos⟩ ⟨trivial, positiveReal hf⟩) (solarGood _)) hm

private theorem inspiralGood (r) (h : Inspiral r) : Good (env r) Row.u.tree :=
  scaleGood r (chirpGood r h.1 h.2.1) h.2.2

private theorem ampSmooth {ρ u} (h : Good ρ u) :
    Term.SmoothAt ρ (.add (.int 1) (.mul (.input "alpha") (.exp (.mul (.input "a") (.log u))))) :=
  ⟨trivial, trivial, trivial, h.smooth, h.pos.slit⟩

private theorem phaseSmooth (r) (h : Inspiral r) : Row.phase.tree.SmoothAt (env r) := by
  have hu := inspiralGood r h
  exact ⟨trivial, ⟨trivial, hu.smooth, hu.pos.slit⟩, trivial, by norm_num [Term.value]⟩

private theorem dispSmooth (r) {z D : Term} {v : ℝ} (hz : z.SmoothAt (env r)) (ez : z.value (env r) = v)
    (hd : D.SmoothAt (env r)) (h : Propagation r v) :
    Term.SmoothAt (env r) (.div (.mul (.mul (.neg (.input "pi")) D) (.int 299792458))
      (.mul (.mul (.pow (.input "wavelength") 2 1) (.add (.int 1) z)) (.input "f"))) := by
  have redshift : (1 : ℂ)+(v : ℂ) ≠ 0 := by exact_mod_cast h.2.1.ne'
  simp [Term.SmoothAt, Term.value, hd, hz, env, ez, redshift, h.1.ne', h.2.2.ne']

private theorem cosmoSmooth (r) {t : Term} {u : ℝ} (ht : t.SmoothAt (env r)) (et : t.value (env r) = u)
    (h : Cosmology r u) :
    let one := Term.add (.int 1) t
    let inv := Term.pow (.add (.mul (.input "matter") (.pow one 3 1)) (.input "lambda")) (-1) 2
    inv.SmoothAt (env r) ∧ (Term.div inv (.pow one 2 1)).SmoothAt (env r) := by
  have slit := Complex.ofReal_mem_slitPlane.mpr h.2
  have nz : (1:ℂ)+(u:ℂ) ≠ 0 := by exact_mod_cast h.1.ne'
  push_cast at slit
  simp [Term.SmoothAt, Term.value, env, ht, et, slit, nz]

theorem row_smooth (row : Row) (r : Values) (h : Domain row r) : row.tree.SmoothAt (env r) := by
  cases row with
  | solar => exact (solarGood _).smooth
  | metres => exact (mulGood (natGood _ 3085677581491367 (by decide)) (powGood (natGood _ 10 (by decide)) 7 1 (by decide))).smooth
  | chirp => exact (chirpGood r h.1 h.2).smooth
  | u => exact (inspiralGood r h).smooth
  | amplitude => exact ampSmooth (inspiralGood r h)
  | chirpAmplitude => exact ampSmooth (scaleGood r (mass := .input "chirpMass") ⟨trivial, positiveReal h.1⟩ h.2)
  | phase => exact phaseSmooth r h
  | dispersion => exact dispSmooth r (z := .input "redshift") (D := .input "d0") trivial rfl trivial h
  | multiplier => exact ⟨ampSmooth (inspiralGood r h.1), trivial, phaseSmooth r h.1,
      dispSmooth r (z := .input "redshift") (D := .input "d0") trivial rfl trivial h.2⟩
  | variation =>
    have denom : (r "i0":ℂ)+(r "dz":ℂ)*(r "di0":ℂ) ≠ 0 := by exact_mod_cast h.2
    apply dispSmooth r (z := .add (.input "redshift") (.input "dz")) (v := r "redshift"+r "dz")
    · exact ⟨trivial, trivial⟩
    · simp [Term.value, env]
    · change Term.SmoothAt _ (.div (.mul (.mul (.input "distanceMpc") Row.metres.tree)
        (.add (.input "i2") (.mul (.input "dz") (.input "di2")))) (.add (.input "i0") (.mul (.input "dz") (.input "di0"))))
      simp [Term.SmoothAt, Term.value, env, denom, row_smooth_metres]
    · exact h.1
  | hubble => exact (cosmoSmooth r (t := .input "t") trivial rfl h).1
  | kernel => exact (cosmoSmooth r (t := .input "t") trivial rfl h).2
  | mean0 | mean2 =>
    have c := cosmoSmooth r (t := .mul (.input "redshift") (.input "u")) (u := r "redshift"*r "u")
      ⟨trivial, trivial⟩ (by simp [Term.value, env]) h
    first | exact c.1 | exact c.2
  | direct =>
    change Term.SmoothAt _ (.div (.mul (.mul (.mul (.add (.int 1) (.input "redshift")) (.int 299792458))
      Row.metres.tree) (.input "integral")) (.mul (.int 1000) (.input "h0")))
    simp [Term.SmoothAt, Term.value, env, row_smooth_metres, show r "h0" ≠ 0 from h]
  | luminosity =>
    change Term.SmoothAt _ (.div (.mul (.mul (.input "distanceMpc") Row.metres.tree) (.input "i2")) (.input "i0"))
    simp [Term.SmoothAt, Term.value, env, row_smooth_metres, show r "i0" ≠ 0 from h]
where
  row_smooth_metres (ρ : String → ℂ) : Row.metres.tree.SmoothAt ρ :=
    (mulGood (natGood _ 3085677581491367 (by decide)) (powGood (natGood _ 10 (by decide)) 7 1 (by decide))).smooth

/-- Tangents of the real coordinates, with π and the Fourier imaginary unit fixed. -/
def velocity (v : Values) : String → ℂ
  | "i" | "pi" => 0 | k => v k

def output (row : Row) (r : Values) := row.tree.value (env r)

theorem parameters (row : Row) {r : ℝ → Values} {v : Values} {x : ℝ}
    (curves : ∀ k, HasDerivAt (fun t => r t k) (v k) x) (h : Domain row (r x)) :
    HasDerivAt (fun t => output row (r t)) (row.tree.slope (env (r x)) (velocity v)) x := by
  apply DirectionalProof.hasDerivAt_value _ _ (row_smooth row _ h)
  intro k
  by_cases ep : k = "pi"
  · subst k; exact hasDerivAt_const x _
  by_cases ei : k = "i"
  · subst k; exact hasDerivAt_const x _
  simpa [env, velocity, ep, ei] using (curves k).ofReal_comp

/-- Coordinate partials vary one physical parameter by a real increment. -/
def shift (r : Values) (p : String) (t : ℝ) : Values := fun k => r k + if k = p then t else 0

theorem partial_parameters (row : Row) (r : Values) (p : String) (hp : p ≠ "pi") (hi : p ≠ "i")
    (h : Domain row r) :
    ∃ d : Lean.Json, ExpressionDerivative.derivative p row.tree.json = .ok d ∧
      Eval (env r) d (row.tree.slope (env r) (basis p)) ∧
      HasDerivAt (fun t => output row (shift r p t)) (row.tree.slope (env r) (basis p)) 0 := by
  have smooth := row_smooth row r h
  obtain ⟨d, hd, he⟩ := derivative_sound _ p _ smooth
  refine ⟨d, hd, he, ?_⟩
  have origin : shift r p 0 = r := by funext k; simp [shift]
  rw [← origin] at smooth ⊢
  conv in shift (shift r p 0) p _ => rw [origin]
  apply DirectionalProof.hasDerivAt_value _ _ smooth
  intro k
  by_cases ep : k = "pi"
  · subst k
    simpa [env, basis, Ne.symm hp] using hasDerivAt_const (0 : ℝ) (Real.pi : ℂ)
  by_cases ei : k = "i"
  · subst k
    simpa [env, basis, Ne.symm hi] using hasDerivAt_const (0 : ℝ) Complex.I
  by_cases ek : k = p
  · subst k
    simpa [env, shift, hp, hi, basis] using ((hasDerivAt_id' (0 : ℝ)).const_add (r p)).ofReal_comp
  · simpa [env, ep, ei, shift, ek, basis] using hasDerivAt_const (0 : ℝ) (r k : ℂ)

/-- Differentiating the published negative-phase multiplier separates its
    amplitude derivative from its ppE and propagation phase derivatives. -/
theorem multiplier_parameters {r : ℝ → Values} {v : Values} {x : ℝ}
    (curves : ∀ k, HasDerivAt (fun t => r t k) (v k) x) (h : Domain .multiplier (r x)) :
    let slope (k : Row) := k.tree.slope (env (r x)) (velocity v)
    let a := output .amplitude (r x)
    let p := output .phase (r x) + output .dispersion (r x)
    HasDerivAt (fun t => output .multiplier (r t))
      (Complex.exp (-Complex.I*p) * (slope .amplitude - Complex.I*a*(slope .phase+slope .dispersion))) x := by
  dsimp only
  have amp := parameters .amplitude curves h.1
  have phase := parameters .phase curves h.1
  have disp := parameters .dispersion curves h.2
  convert amp.mul (((phase.add disp).const_mul (-Complex.I)).cexp) using 1
  · rfl
  · dsimp only [Pi.add_apply]
    ring

end
end PPEProof
