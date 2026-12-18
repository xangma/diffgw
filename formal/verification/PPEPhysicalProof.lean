import PPEExportProof
import TaylorUnitsProof

/-! The Yunes–Pretorius multiplier in real mass, frequency and exponent
    coordinates, and the luminosity-distance redshift variation in terms of
    differentiable cosmological integral means. -/
namespace PPEPhysicalProof
open GeneratorProof PPEProof
open scoped Topology
noncomputable section

def chirp (r : Values) : ℝ := (r "mass1"*r "mass2")^(3/5 : ℝ) / (r "mass1"+r "mass2")^(1/5 : ℝ)
def u (r : Values) : ℝ := Real.pi*r "f"*TaylorUnitsProof.solarMassSeconds*chirp r

def propagation (r : Values) (distance redshift : ℝ) : ℝ :=
  -Real.pi*distance*299792458 / ((r "wavelength")^2*(1+redshift)*r "f")

def multiplier (r : Values) : ℂ :=
  ((1+r "alpha"*(u r)^(r "a") : ℝ) : ℂ) *
    Complex.exp (-Complex.I * ((r "beta"*(u r)^(r "n"/3) + propagation r (r "d0") (r "redshift") : ℝ) : ℂ))

private theorem solarValue (r : Values) : output .solar r = (TaylorUnitsProof.solarMassSeconds : ℂ) := by
  change (66743 / (10 : ℂ)^((15:ℂ)/1))*(19884098706980507*(10:ℂ)^((14:ℂ)/1))/(299792458:ℂ)^((3:ℂ)/1) = _
  norm_num [TaylorUnitsProof.solarMassSeconds]

private theorem chirpValue (r : Values) (h : Inspiral r) : output .chirp r = (chirp r : ℂ) := by
  change ((r "mass1":ℂ)*(r "mass2":ℂ))^((3:ℂ)/5) / ((r "mass1":ℂ)+(r "mass2":ℂ))^((1:ℂ)/5) = _
  simp [chirp, Complex.ofReal_cpow (mul_pos h.1 h.2.1).le, Complex.ofReal_cpow (add_pos h.1 h.2.1).le]

private theorem scaleValue (r : Values) (h : Inspiral r) : output .u r = (u r : ℂ) := by
  change (Real.pi:ℂ)*(r "f":ℂ)*output .solar r*output .chirp r = _
  simp [u, solarValue, chirpValue r h]

private theorem scale_pos (r : Values) (h : Inspiral r) : 0 < u r := by
  have ⟨h1,h2,hf⟩ := h
  unfold u chirp TaylorUnitsProof.solarMassSeconds
  positivity

private theorem dispersionValue (r : Values) : output .dispersion r = (propagation r (r "d0") (r "redshift") : ℂ) := by
  change -(Real.pi:ℂ)*(r "d0":ℂ)*299792458 /
    ((r "wavelength":ℂ)^((2:ℂ)/1)*(1+(r "redshift":ℂ))*(r "f":ℂ)) = _
  norm_num [propagation]

set_option maxHeartbeats 800000 in
/-- On positive masses and frequency, the exported log/exponential law is the
    ppE power law for arbitrary real exponents, with the massive-graviton sign. -/
theorem multiplier_eq (r : Values) (h : Inspiral r) : output .multiplier r = multiplier r := by
  have hu := scale_pos r h
  have uval := scaleValue r h
  change (1+(r "alpha":ℂ)*Complex.exp ((r "a":ℂ)*Complex.log (output .u r))) *
    Complex.exp (-Complex.I*((r "beta":ℂ)*Complex.exp ((r "n":ℂ)*Complex.log (output .u r)/3) + output .dispersion r)) = _
  simp only [uval, dispersionValue, multiplier, Real.rpow_def_of_pos hu, Complex.ofReal_add,
    Complex.ofReal_one, Complex.ofReal_mul, Complex.ofReal_div, Complex.ofReal_exp, Complex.ofReal_log hu.le]
  rw [mul_comm (r "a" : ℂ) (Complex.log (u r : ℂ))]
  rw [show (r "n" : ℂ) * Complex.log (u r : ℂ) / 3 = Complex.log (u r : ℂ) * ((r "n" : ℂ)/3) by ring]
  norm_num

theorem physical_parameters {r : ℝ → Values} {v : Values} {x : ℝ}
    (curves : ∀ k, HasDerivAt (fun t => r t k) (v k) x) (h : Domain .multiplier (r x)) :
    HasDerivAt (fun t => multiplier (r t)) (Row.multiplier.tree.slope (env (r x)) (velocity v)) x := by
  apply (parameters .multiplier curves h).congr_of_eventuallyEq
  have pos (k : String) (p : 0 < r x k) := (curves k).continuousAt.eventually (lt_mem_nhds p)
  filter_upwards [pos "mass1" h.1.1, pos "mass2" h.1.2.1, pos "f" h.1.2.2] with t p q s
  exact (multiplier_eq _ ⟨p,q,s⟩).symm

def distance (r : Values) (i₂ i₀ : ℝ) : ℝ := r "distanceMpc" * (3085677581491367*10^7) * i₂ / i₀

private theorem variationValue (r : Values) : output .variation r =
    (propagation r (distance r (r "i2"+r "dz"*r "di2") (r "i0"+r "dz"*r "di0")) (r "redshift"+r "dz") : ℂ) := by
  change -(Real.pi : ℂ)*((r "distanceMpc" : ℂ)*(3085677581491367*(10:ℂ)^((7:ℂ)/1))*
    ((r "i2":ℂ)+(r "dz":ℂ)*(r "di2":ℂ)) / ((r "i0":ℂ)+(r "dz":ℂ)*(r "di0":ℂ)))*299792458 /
    ((r "wavelength":ℂ)^((2:ℂ)/1)*(1+((r "redshift":ℂ)+(r "dz":ℂ)))*(r "f":ℂ)) = _
  norm_num [propagation, distance]

/-- The shipped dz partial is also the derivative of the *actual* phase
    composed with any two differentiable integral means having the supplied
    values and derivatives. This includes measured distance at redshift zero. -/
theorem dispersion_redshift {out : Lean.Json} (ok : WaveformAuthority.exportJson = .ok out) (r : Values)
    (hz : r "dz" = 0) (hw : Propagation r (r "redshift")) (nz : r "i0" ≠ 0)
    {m₂ m₀ : ℝ → ℝ} (v₂ : m₂ 0 = r "i2") (v₀ : m₀ 0 = r "i0")
    (h₂ : HasDerivAt m₂ (r "di2") 0) (h₀ : HasDerivAt m₀ (r "di0") 0) :
    ∃ d, CatalogExportProof.fetch out "dispersion_variation" "dz" = .ok d ∧
      Eval (env r) d (Row.variation.tree.slope (env r) (basis "dz")) ∧
      HasDerivAt (fun t => (propagation r (distance r (m₂ t) (m₀ t)) (r "redshift"+t) : ℂ))
        (Row.variation.tree.slope (env r) (basis "dz")) 0 := by
  have dom : Domain .variation r := by simpa [Domain, hz] using And.intro hw nz
  obtain ⟨d, found, eval, stored⟩ := PPEExportProof.exported_partial .variation "dz" (by decide) r dom ok
  refine ⟨d, found, eval, ?_⟩
  let law (p : ℝ × ℝ × ℝ) := propagation r (distance r p.1 p.2.1) (r "redshift"+p.2.2)
  let physical (t : ℝ) := (m₂ t, m₀ t, t)
  let linear (t : ℝ) := (r "i2"+t*r "di2", r "i0"+t*r "di0", t)
  have atZero : physical 0 = linear 0 := by simp [physical, linear, v₂, v₀]
  have regular : DifferentiableAt ℝ law (linear 0) := by
    dsimp [law, propagation, distance]
    fun_prop (disch := simp_all [linear, hw.1.ne', hw.2.1.ne', hw.2.2.ne'])
  have cast : HasFDerivAt law (fderiv ℝ law (linear 0)) (physical 0) := by rw [atZero]; exact regular.hasFDerivAt
  have id0 := hasDerivAt_id' (0 : ℝ)
  have actual := (cast.comp_hasDerivAt 0 (h₂.prodMk (h₀.prodMk id0))).ofReal_comp
  have straight := (regular.hasFDerivAt.comp_hasDerivAt 0
    (((id0.mul_const (r "di2")).const_add (r "i2")).prodMk (((id0.mul_const (r "di0")).const_add (r "i0")).prodMk id0))).ofReal_comp
  have linear_eq : (fun t => (law (linear t) : ℂ)) = fun t => output .variation (shift r "dz" t) := by
    funext t
    rw [variationValue]
    simp [law, linear, propagation, distance, shift, hz]
  rw [← linear_eq] at stored
  apply actual.congr_deriv
  simpa only [one_mul] using straight.unique stored

end
end PPEPhysicalProof
