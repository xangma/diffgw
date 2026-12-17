import ScalarReader
import DirectionalProof
import DetectorAuthority
import Mathlib.Analysis.Calculus.FDeriv.OfCompLeft

/-! The coupled finite 220 equations of Cook and Zalutskiy (1410.7698v2,
Eqs. 23–32, 39–43 and 48–57). Differentiate the physical root itself
using the real Jacobian, including phase fixing and Hermitian normalization.
No derivative of the root finder is supplied. -/
namespace KerrProof
open WaveformExpression GeneratorProof
open scoped Topology
noncomputable section

/-- The default is unreachable for every certified row. -/
def decode (s : Scalar) : Term := (readScalar s).getD (.int 0)

def RegularRow (s : Scalar) (ρ : String → ℂ) :=
  readScalar s = some (decode s) ∧ (decode s).SmoothAt ρ

theorem RegularRow.source {s : Scalar} {ρ : String → ℂ} (h : RegularRow s ρ) :
    (decode s).json = s.json := readScalar_json s h.1

private theorem diff_term {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (a : Term) {ρ : E → String → ℂ} {x : E}
    (inputs : ∀ s, DifferentiableAt ℝ (fun z => ρ z s) x)
    (smooth : a.SmoothAt (ρ x)) :
    DifferentiableAt ℝ (fun z => a.value (ρ z)) x := by
  induction a with
  | int | scientific | decimal => exact differentiableAt_const _
  | input s => exact inputs s
  | add _ _ ha hb => exact (ha smooth.1).add (hb smooth.2)
  | sub _ _ ha hb => exact (ha smooth.1).sub (hb smooth.2)
  | mul _ _ ha hb => exact (ha smooth.1).mul (hb smooth.2)
  | div _ _ ha hb =>
    simp only [Term.value, div_eq_mul_inv]
    exact (ha smooth.1).mul ((hb smooth.2.1).inv smooth.2.2)
  | neg _ ha => exact (ha smooth).neg
  | pow a n d ha =>
    have hx := ha smooth.1
    rcases smooth.2.2 with h | ⟨rfl,hn⟩
    · exact ((Complex.hasStrictDerivAt_cpow_const h).hasDerivAt.differentiableAt.restrictScalars ℝ).comp x hx
    · simp only [Term.value, Nat.cast_one, div_one, Complex.cpow_intCast]
      exact ((hasDerivAt_zpow n (a.value (ρ x)) hn.symm).differentiableAt.restrictScalars ℝ).comp x hx
  | log a ha =>
    exact ((Complex.hasDerivAt_log smooth.2).differentiableAt.restrictScalars ℝ).comp x (ha smooth.1)
  | exp a ha => exact (ha smooth).cexp
  | cos a ha => exact ((Complex.hasDerivAt_cos _).differentiableAt.restrictScalars ℝ).comp x (ha smooth)
  | sin a ha => exact ((Complex.hasDerivAt_sin _).differentiableAt.restrictScalars ℝ).comp x (ha smooth)

/-- n+1 spherical basis elements, degrees 2 through n+2.
The unknowns are the dimensionless complex QNM, separation constant and
complex spherical coefficients. The control coordinate is the spin. -/
abbrev Spectrum (n : ℕ) := ℂ × ℂ × (Fin (n+1) → ℂ)
abbrev State (n : ℕ) := ℝ × Spectrum n
abbrev Equations (n : ℕ) := ℝ × ℂ × (Fin (n+1) → ℂ) × ℝ × ℝ

variable {n : ℕ}

def coefficient (l : ℕ) : Scalar := .input (toString l)

def coeff (s : Spectrum n) (key : String) : ℂ :=
  let l := key.toNat?.getD 0
  if hj : 2 ≤ l ∧ l-2 < n+1 then s.2.2 ⟨l-2,hj.2⟩ else 0

theorem coeff_degree (s : Spectrum n) (j : Fin (n+1)) :
    coeff s (toString (j.val+2)) = s.2.2 j := by
  simp [coeff, j.isLt]

def spectrumEnv (z : State n) (key : String) : ℂ :=
  if key = "a" then z.1 else if key = "omega" then z.2.1
  else if key = "angular" then z.2.2.1 else if key = "i" then Complex.I
  else if key = "pi" then Real.pi else coeff z.2 key

def radial (n depth : ℕ) := (DetectorAuthority.qnm220 (n+2) depth coefficient).1

def angular (depth : ℕ) (j : Fin (n+1)) : Scalar :=
  let rows := (DetectorAuthority.qnm220 (n+2) depth coefficient).2
  rows[j.val]'(by
    simpa [rows, DetectorAuthority.qnm220, DetectorAuthority.angularResidual] using j.isLt)

/-- Zero of the last four fields imposes the radial root, every angular
row, unit norm and a real anchor. The first field preserves the control. -/
def constraints (depth : ℕ) (z : State n) : Equations n :=
  (z.1, (decode (radial n depth)).value (spectrumEnv z),
   fun j => (decode (angular depth j)).value (spectrumEnv z),
   (∑ j : Fin (n+1), ((z.2.2.2 j).re^2 + (z.2.2.2 j).im^2)) - 1,
   (z.2.2.2 0).im)

structure Interior (depth : ℕ) (z : State n) : Prop where
  subextremal : |z.1| < 1
  anchor : 0 < (z.2.2.2 0).re
  fraction : RegularRow (radial n depth) (spectrumEnv z)
  matrix : ∀ j : Fin (n+1), RegularRow (angular depth j) (spectrumEnv z)

theorem constraints_diff {depth : ℕ} {z : State n} (h : Interior depth z) :
    DifferentiableAt ℝ (constraints depth) z := by
  have de (s : String) : DifferentiableAt ℝ (fun v : State n => spectrumEnv v s) z := by
    unfold spectrumEnv coeff
    dsimp only
    split_ifs <;> fun_prop
  exact differentiableAt_fst.prodMk ((diff_term _ de h.fraction.2).prodMk
    ((differentiableAt_pi.mpr (fun j => diff_term _ de (h.matrix j).2)).prodMk
      (DifferentiableAt.prodMk (by fun_prop) (by fun_prop))))

/-- The chosen continuous solution stays on the same branch of the finite
system. A left inverse of the joint real Jacobian is the simple-root test. -/
structure Branch (depth : ℕ) (z : ℝ → State n) (x : ℝ)
    (solve : Equations n →L[ℝ] State n) : Prop where
  continuous : ContinuousAt z x
  root : ∀ᶠ t in 𝓝 x, constraints depth (z t) = ((z t).1, 0)
  interior : Interior depth (z x)
  simple : Function.LeftInverse solve (fderiv ℝ (constraints depth) (z x))

theorem spectrum_deriv {depth : ℕ} {z : ℝ → State n} {x da : ℝ} {solve : Equations n →L[ℝ] State n}
    (h : Branch depth z x solve) (spin : HasDerivAt (fun t => (z t).1) da x) :
    HasDerivAt z (solve (da,0)) x := by
  have target : HasDerivAt (fun t => ((z t).1, 0) : ℝ → Equations n) (da,0) x :=
    spin.prodMk (hasDerivAt_const x _)
  have hd := HasFDerivAt.of_comp_of_leftInverse h.continuous
    (constraints_diff h.interior).hasFDerivAt target.hasFDerivAt h.root h.simple
  simpa using hd.hasDerivAt

end
end KerrProof
