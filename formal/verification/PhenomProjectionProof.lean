import PhenomDAuthority
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.NumberTheory.Harmonic.EulerMascheroni

/-! Real derivatives of the IMRPhenomD Fourier phase adapter and polarization
projection used by `PhenomDAuthority.waveform`. Frequency, time, orbital phase,
inclination and the supplied amplitude, intrinsic phase and peak-gauge slope
can all vary. In the finite-reference gauge both reference values can move.
The Fourier sign follows Khan et al., arXiv:1508.07253v2, Eq. (7), and the
inclination weights follow Cutler & Flanagan, gr-qc/9402014v1, Eq. (62).
The reference and peak-gauge offsets are project conventions. Upstream fits,
intrinsic branches, remnant/QNM data and cutoffs are outside these two functions. -/
namespace PhenomProjectionProof
open PhenomDAuthority

@[instance_reducible] noncomputable def realScalar : Scalar ℝ where
  toAdd := inferInstance
  toSub := inferInstance
  toMul := inferInstance
  toDiv := inferInstance
  toNeg := inferInstance
  rational r := (r : ℝ)
  pi := Real.pi
  euler := Real.eulerMascheroniConstant
  powQ x r := x ^ (r : ℝ)
  exp := Real.exp
  log := Real.log
  atan := Real.arctan
  sin := Real.sin
  cos := Real.cos
  lt x y := decide (x < y)

attribute [local instance] realScalar

/-- An arbitrary real input curve and its derivative at the point under test. -/
structure InputAt (t : ℝ) where
  curve : ℝ → ℝ
  tangent : ℝ
  hasDeriv : HasDerivAt curve tangent t

def InputAt.jet {t : ℝ} (a : InputAt t) : Jet ℝ := ⟨a.curve t, a.tangent⟩

/-- The jet stores both the scalar value and the derivative of a real curve. -/
structure Tracks (t : ℝ) (f : ℝ → ℝ) (j : Jet ℝ) : Prop where
  value : j.val = f t
  deriv : HasDerivAt f j.slope t

namespace Tracks
variable {t : ℝ} {f g : ℝ → ℝ} {a b : Jet ℝ}

theorem input (c : InputAt t) : Tracks t c.curve c.jet := ⟨rfl, c.hasDeriv⟩

/-- The unit seed for differentiating directly with respect to frequency. -/
theorem identity (t : ℝ) : Tracks t id (⟨t,1⟩ : Jet ℝ) := ⟨rfl, hasDerivAt_id t⟩

theorem frozen_slope (c : ℝ) : (frozen c).slope = (0 : ℝ) := by
  change ((0 : Rat) : ℝ) = 0
  exact Rat.cast_zero

theorem constant (t c : ℝ) : Tracks t (fun _ => c) (frozen c) := by
  refine ⟨rfl, ?_⟩
  rw [frozen_slope]
  exact hasDerivAt_const t c

theorem add (hf : Tracks t f a) (hg : Tracks t g b) :
    Tracks t (fun s => f s + g s) (a+b) :=
  ⟨congrArg₂ (· + ·) hf.value hg.value, hf.deriv.add hg.deriv⟩

theorem sub (hf : Tracks t f a) (hg : Tracks t g b) :
    Tracks t (fun s => f s - g s) (a-b) :=
  ⟨congrArg₂ (· - ·) hf.value hg.value, hf.deriv.sub hg.deriv⟩

theorem neg (hf : Tracks t f a) : Tracks t (fun s => -f s) (-a) :=
  ⟨congrArg Neg.neg hf.value, hf.deriv.neg⟩

theorem mul (hf : Tracks t f a) (hg : Tracks t g b) :
    Tracks t (fun s => f s * g s) (a*b) := by
  refine ⟨congrArg₂ (· * ·) hf.value hg.value, ?_⟩
  change HasDerivAt _ (a.slope*b.val + a.val*b.slope) t
  rw [hf.value, hg.value]
  exact hf.deriv.mul hg.deriv

theorem divConst (hf : Tracks t f a) (c : ℝ) :
    Tracks t (fun s => f s / c) (a / frozen c) := by
  refine ⟨congrArg (· / c) hf.value, ?_⟩
  change HasDerivAt _ ((a.slope - a.val/c*((frozen c).slope))/c) t
  rw [frozen_slope, mul_zero, sub_zero]
  exact hf.deriv.div_const c

theorem div (hf : Tracks t f a) (hg : Tracks t g b) (hn : g t ≠ 0) :
    Tracks t (fun s => f s / g s) (a/b) := by
  refine ⟨congrArg₂ (· / ·) hf.value hg.value, ?_⟩
  change HasDerivAt _ ((a.slope-a.val/b.val*b.slope)/b.val) t
  rw [hf.value, hg.value]
  convert hf.deriv.div hg.deriv hn using 1
  field_simp

theorem exp (hf : Tracks t f a) : Tracks t (fun s => Real.exp (f s)) (Scalar.exp a) := by
  refine ⟨congrArg Real.exp hf.value, ?_⟩
  change HasDerivAt _ (Real.exp a.val*a.slope) t
  rw [hf.value]
  exact hf.deriv.exp

theorem log (hf : Tracks t f a) (hn : f t ≠ 0) :
    Tracks t (fun s => Real.log (f s)) (Scalar.log a) := by
  refine ⟨congrArg Real.log hf.value, ?_⟩
  change HasDerivAt _ (a.slope/a.val) t
  rw [hf.value]
  exact hf.deriv.log hn

/-- The scalar authority computes integer powers by repeated multiplication. -/
theorem natPower_real (a : ℝ) (n : Nat) : PhenomDAuthority.natPower a n = a^n := by
  induction n with
  | zero => change ((1 : Rat) : ℝ) = _; norm_num
  | succ n ih => change a*PhenomDAuthority.natPower a n = _; rw [ih, pow_succ']

theorem natPower (hf : Tracks t f a) (n : Nat) :
    Tracks t (fun s => PhenomDAuthority.natPower (f s) n) (PhenomDAuthority.natPower a n) := by
  induction n with
  | zero => exact constant t 1
  | succ n ih => exact hf.mul ih

theorem powQ (hf : Tracks t f a) (r : Rat) (hp : 0 < f t) :
    Tracks t (fun s => Scalar.powQ (f s) r) (Scalar.powQ a r) := by
  refine ⟨congrArg (fun w : ℝ => w^(r : ℝ)) hf.value, ?_⟩
  change HasDerivAt _ ((r : ℝ)*a.val^((r-1 : Rat) : ℝ)*a.slope) t
  rw [hf.value, Rat.cast_sub, Rat.cast_one]
  rw [mul_comm _ a.slope, ← mul_assoc]
  exact hf.deriv.rpow_const (p := (r : ℝ)) (Or.inl hp.ne')

theorem atan (hf : Tracks t f a) :
    Tracks t (fun s => Real.arctan (f s)) (Scalar.atan a) := by
  refine ⟨congrArg Real.arctan hf.value, ?_⟩
  change HasDerivAt _ (a.slope / (1+PhenomDAuthority.natPower a.val 2)) t
  rw [hf.value, natPower_real]
  rw [div_eq_inv_mul, ← one_div]
  exact hf.deriv.arctan

theorem sin (hf : Tracks t f a) :
    Tracks t (fun s => Real.sin (f s)) (Scalar.sin a) := by
  refine ⟨congrArg Real.sin hf.value, ?_⟩
  change HasDerivAt _ (Real.cos a.val * a.slope) t
  rw [hf.value]
  exact hf.deriv.sin

theorem cos (hf : Tracks t f a) :
    Tracks t (fun s => Real.cos (f s)) (Scalar.cos a) := by
  refine ⟨congrArg Real.cos hf.value, ?_⟩
  change HasDerivAt _ (-Real.sin a.val * a.slope) t
  rw [hf.value]
  exact hf.deriv.cos

end Tracks

/-- The actual coalescence-gauge phase jet differentiates the value adapter. -/
theorem phaseAdapter_none_hasDerivAt {t : ℝ} (phi u gauge f tc phic : InputAt t) :
    HasDerivAt (fun s => phaseAdapter (phi.curve s) (u.curve s) (gauge.curve s)
      (f.curve s) (tc.curve s) (phic.curve s) none)
      (phaseAdapter phi.jet u.jet gauge.jet f.jet tc.jet phic.jet none).slope t := by
  let two := Tracks.constant t 2
  let pi := Tracks.constant t Real.pi
  let intrinsic := ((Tracks.input phi).sub (pi.divConst 4)).sub
    ((Tracks.input gauge).mul (Tracks.input u))
  exact ((intrinsic.add (((two.mul pi).mul (Tracks.input f)).mul (Tracks.input tc))).sub
    (two.mul (Tracks.input phic))).deriv

/-- The reference frequency and its supplied intrinsic phase each carry a tangent. -/
theorem phaseAdapter_ref_hasDerivAt {t : ℝ} (phi u gauge f tc phic ur pr : InputAt t) :
    HasDerivAt (fun s => phaseAdapter (phi.curve s) (u.curve s) (gauge.curve s)
      (f.curve s) (tc.curve s) (phic.curve s) (some (ur.curve s, pr.curve s)))
      (phaseAdapter phi.jet u.jet gauge.jet f.jet tc.jet phic.jet (some (ur.jet, pr.jet))).slope t := by
  let two := Tracks.constant t 2
  let pi := Tracks.constant t Real.pi
  let intrinsic := ((Tracks.input phi).sub (Tracks.input pr)).sub
    ((Tracks.input gauge).mul ((Tracks.input u).sub (Tracks.input ur)))
  exact ((intrinsic.add (((two.mul pi).mul (Tracks.input f)).mul (Tracks.input tc))).sub
    (two.mul (Tracks.input phic))).deriv

/-- Every projected real quadrature and the reported phase inherit the correct
derivative for simultaneously varying amplitude, Fourier phase and inclination. -/
theorem polarizations_hasDerivAt {t : ℝ} (amplitude phase inclination : InputAt t) :
    let z := fun s => polarizations (amplitude.curve s) (phase.curve s) (inclination.curve s)
    let dz := strainTangent (polarizations amplitude.jet phase.jet inclination.jet)
    HasDerivAt (fun s => (z s).plusRe) dz.plusRe t ∧
    HasDerivAt (fun s => (z s).plusIm) dz.plusIm t ∧
    HasDerivAt (fun s => (z s).crossRe) dz.crossRe t ∧
    HasDerivAt (fun s => (z s).crossIm) dz.crossIm t ∧
    HasDerivAt (fun s => (z s).phase) dz.phase t := by
  let one := Tracks.constant t 1
  let c := (Tracks.input inclination).cos
  let re := (Tracks.input amplitude).mul (Tracks.input phase).cos
  let im := (Tracks.input amplitude).neg.mul (Tracks.input phase).sin
  -- The scalar library computes the integer power c² recursively as c*(c*1).
  let plusWeight := one.add (c.mul (c.mul one))
  exact ⟨((plusWeight.mul re).divConst 2).deriv, ((plusWeight.mul im).divConst 2).deriv,
    (c.mul im).deriv, (c.neg.mul re).deriv, phase.hasDeriv⟩

end PhenomProjectionProof
