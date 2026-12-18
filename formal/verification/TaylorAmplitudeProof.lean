import TaylorPhaseProof

/-! Simultaneous derivatives of the restricted Taylor amplitude, Arun et al.,
    arXiv:0810.5336v1, Eqs. (6.13), (D1). Mass and distance are in seconds.
    Positive mass ratio, mass, frequency and distance define the physical branch. -/
namespace TaylorAmplitudeProof
noncomputable section
open GeneratorProof
open WaveformDerivativeProof (amplitude amplitude_eq_arun)

/-- Logarithmic differentiation of the paper amplitude. The four coefficients
    are the exponents of η, M, f and D respectively. -/
def slope (η M f D de dm df dd : ℝ) : ℝ :=
  amplitude η M D f * (de / (2*η) + 5*dm/(6*M) - 7*df/(6*f) - dd/D)

theorem amplitude_deriv {η M f D : ℝ → ℝ} {x de dm df dd : ℝ}
    (he : HasDerivAt η de x) (hm : HasDerivAt M dm x)
    (hf : HasDerivAt f df x) (hd : HasDerivAt D dd x)
    (pe : 0 < η x) (pm : 0 < M x) (pf : 0 < f x) (pd : 0 < D x) :
    HasDerivAt (fun t => amplitude (η t) (M t) (D t) (f t))
      (slope (η x) (M x) (f x) (D x) de dm df dd) x := by
  have scale : 0 < 5 * η x / 24 := by positivity
  have e := ((he.const_mul 5).div_const 24).rpow_const
    (p := (1/2 : ℝ)) (Or.inl scale.ne')
  have m := hm.rpow_const (p := (5/6 : ℝ)) (Or.inl pm.ne')
  have z := hf.rpow_const (p := (-7/6 : ℝ)) (Or.inl pf.ne')
  have h := (((e.mul_const (Real.pi ^ (-2/3 : ℝ))).mul m).mul z).div hd pd.ne'
  convert h using 1
  · funext t
    rw [amplitude_eq_arun]
    rfl
  simp only [slope, amplitude_eq_arun, Pi.mul_apply]
  rw [Real.rpow_sub_one scale.ne', Real.rpow_sub_one pm.ne', Real.rpow_sub_one pf.ne']
  field_simp
  ring

private def fixed (de dm df dd : ℝ) : String → ℂ
  | "pi" => Real.pi
  | "d:eta" => de | "d:mass" => dm | "d:f" => df | "d:distance" => dd | _ => 0

/-- Physical values and their actual derivative seed names in the packaged row. -/
def env (η M f D de dm df dd : ℝ) (s : String) : ℂ :=
  if s = "eta" then η else if s = "mass" then M else if s = "f" then f
  else if s = "distance" then D else fixed de dm df dd s

private def seed (de dm df dd : ℝ) (s : String) : ℂ :=
  if s = "eta" then de else if s = "mass" then dm else if s = "f" then df
  else if s = "distance" then dd else 0

private def tree := (TaylorPhaseProof.readTerm TaylorCarrierAuthority.amplitude).get (by rfl)

private theorem inputs {η M f D : ℝ → ℝ} {x de dm df dd : ℝ}
    (he : HasDerivAt η de x) (hm : HasDerivAt M dm x)
    (hf : HasDerivAt f df x) (hd : HasDerivAt D dd x) (s : String) :
    HasDerivAt (fun t => env (η t) (M t) (f t) (D t) de dm df dd s)
      (seed de dm df dd s) x := by
  by_cases a : s = "eta"
  · simpa [env, seed, a] using he.ofReal_comp
  by_cases b : s = "mass"
  · simpa [env, seed, b] using hm.ofReal_comp
  by_cases c : s = "f"
  · simpa [env, seed, c] using hf.ofReal_comp
  by_cases d : s = "distance"
  · simpa [env, seed, d] using hd.ofReal_comp
  simpa [env, seed, a, b, c, d] using hasDerivAt_const x (fixed de dm df dd s)

private theorem smooth (η M f D de dm df dd : ℝ)
    (pe : 0 < η) (pm : 0 < M) (pf : 0 < f) (pd : 0 < D) :
    tree.SmoothAt (env η M f D de dm df dd) := by
  have scale : 0 < 5 * η / 24 := by positivity
  have castScale : (5 : ℂ) * η / 24 = ((5 * η / 24 : ℝ) : ℂ) := by push_cast; rfl
  have slit : (5 : ℂ) * η / 24 ∈ Complex.slitPlane := castScale ▸ Complex.ofReal_mem_slitPlane.mpr scale
  conv in tree => cbv
  norm_num [Term.SmoothAt, Term.value, env, fixed, slit, Complex.ofReal_mem_slitPlane,
    Real.pi_pos, pm, pf, pd.ne']

private theorem value (η M f D de dm df dd : ℝ) (pe : 0 < η) (pm : 0 < M) (pf : 0 < f) :
    tree.value (env η M f D de dm df dd) = (amplitude η M D f : ℂ) := by
  have scale : 0 < 5 * η / 24 := by positivity
  conv in tree => cbv
  rw [amplitude_eq_arun]
  simp [Term.value, env, fixed, Complex.ofReal_cpow scale.le,
    Complex.ofReal_cpow Real.pi_pos.le, Complex.ofReal_cpow pm.le, Complex.ofReal_cpow pf.le]

/-- The actual packed primal and seeded tangent agree with the same physical
    values for all four simultaneous input velocities. -/
theorem amplitude_export {η M f D : ℝ → ℝ} {x de dm df dd : ℝ}
    (he : HasDerivAt η de x) (hm : HasDerivAt M dm x)
    (hf : HasDerivAt f df x) (hd : HasDerivAt D dd x)
    (pe : 0 < η x) (pm : 0 < M x) (pf : 0 < f x) (pd : 0 < D x) :
    TaylorPhaseProof.Export "amplitude" (env (η x) (M x) (f x) (D x) de dm df dd)
      (amplitude (η x) (M x) (D x) (f x)) (slope (η x) (M x) (f x) (D x) de dm df dd) := by
  apply TaylorPhaseProof.certify "amplitude" tree (by cbv) _ _ (inputs he hm hf hd)
    (smooth _ _ _ _ _ _ _ _ pe pm pf pd) _ _ _ (amplitude_deriv he hm hf hd pe pm pf pd)
  · simp [seed]
  · have h : ExpressionDerivative.variables tree.json = ["eta", "mass", "f", "distance"] := by cbv
    rw [h]
    simp [seed, env, fixed]
  · filter_upwards [he.continuousAt.eventually (lt_mem_nhds pe),
      hm.continuousAt.eventually (lt_mem_nhds pm), hf.continuousAt.eventually (lt_mem_nhds pf)]
      with t et mt ft
    exact value _ _ _ _ _ _ _ _ et mt ft

end
end TaylorAmplitudeProof
