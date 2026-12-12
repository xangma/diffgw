import PhenomProjectionProof
import Mathlib.Tactic.IntervalCases

/-! Frequency derivatives of the live IMRPhenomD intrinsic branches, Khan et al.,
arXiv:1508.07253v2, Eqs. (14), (16), (19), (27)–(30) and Appendix B.
Binary coordinates, ringdown and damping frequencies are held fixed. The
frequency may itself follow any differentiable real curve. -/
namespace PhenomIntrinsicProof
open PhenomDAuthority PhenomProjectionProof
attribute [local instance] PhenomProjectionProof.realScalar

/-- Holding a coefficient fixed in the jet algebra commutes with the rational
arithmetic used by the PN coefficients and calibrated fits. -/
private theorem freeze_eq {j : Jet ℝ} {v : ℝ} (h : Tracks 0 (fun _ => v) j) : j = frozen v := by
  have hs := h.deriv.unique (hasDerivAt_const (0 : ℝ) v)
  have hv := h.value
  cases j with
  | mk a d =>
    change a = v at hv
    change d = 0 at hs
    subst a
    change Jet.mk v d = Jet.mk v (frozen v).slope
    rw [hs, Tracks.frozen_slope]

private theorem frozen_add (a b : ℝ) : frozen a + frozen b = frozen (a+b) :=
  freeze_eq ((Tracks.constant 0 a).add (Tracks.constant 0 b))
private theorem frozen_sub (a b : ℝ) : frozen a - frozen b = frozen (a-b) :=
  freeze_eq ((Tracks.constant 0 a).sub (Tracks.constant 0 b))
private theorem frozen_mul (a b : ℝ) : frozen a * frozen b = frozen (a*b) :=
  freeze_eq ((Tracks.constant 0 a).mul (Tracks.constant 0 b))
private theorem frozen_div (a b : ℝ) : frozen a / frozen b = frozen (a/b) :=
  freeze_eq ((Tracks.constant 0 a).divConst b)
private theorem frozen_neg (a : ℝ) : -frozen a = frozen (-a) :=
  freeze_eq (Tracks.constant 0 a).neg
private theorem frozen_natPower (a : ℝ) (n : Nat) :
    @HPow.hPow (Jet ℝ) Nat (Jet ℝ) ⟨natPower⟩ (frozen a) n =
      frozen (@HPow.hPow ℝ Nat ℝ ⟨natPower⟩ a n) :=
  freeze_eq ((Tracks.constant 0 a).natPower n)

theorem fitted_frozen (c : Coordinates ℝ) (p : Parameter) :
    fitted (liftCoordinates c) p = frozen (fitted c p) := by
  let row (i : Fin 11) : ℝ := ((printedRow p)[i] : Rat)
  change fitPolynomial (fun i => frozen (row i)) (frozen 1) (frozen c.eta) (frozen c.chiPN) =
    frozen (fitPolynomial row 1 c.eta c.chiPN)
  simp only [fitPolynomial, frozen_add, frozen_mul, frozen_sub]

variable {t : ℝ} {u : ℝ → ℝ} {j : Jet ℝ}

private theorem coefficient (c : Coordinates ℝ) (p : Parameter) :
    Tracks t (fun _ => fitted c p) (fitted (liftCoordinates c) p) := by
  rw [fitted_frozen]
  exact Tracks.constant t _

/- Distribute the zero tangent through each published Appendix B coefficient.
The powers use the source library's natural-power instance. -/
local macro "freeze_arithmetic" : tactic =>
  `(tactic| first | rfl | (simp only [← frozen_add, ← frozen_sub, ← frozen_mul,
    ← frozen_neg, ← frozen_div, ← frozen_natPower]; rfl))

theorem amplitudePN_frozen (c : Coordinates ℝ) :
    amplitudePN (liftCoordinates c) = (amplitudePN c).map frozen := by
  apply Vector.ext
  intro i hi
  rw [Vector.getElem_map]
  interval_cases i <;> dsimp [amplitudePN, liftCoordinates] <;> freeze_arithmetic

theorem phasePNCoefficients_frozen (c : Coordinates ℝ) :
    phasePNCoefficients (liftCoordinates c) = (phasePNCoefficients c).map frozen := by
  apply Vector.ext
  intro i hi
  rw [Vector.getElem_map]
  interval_cases i <;> dsimp [phasePNCoefficients, liftCoordinates] <;> freeze_arithmetic

private theorem polynomial_fixed (cs : Array ℝ) (hu : Tracks t u j) :
    Tracks t (fun s => polynomial cs (u s)) (polynomial (cs.map frozen) j) := by
  obtain ⟨cs⟩ := cs
  simp only [polynomial, List.map_toArray, List.foldr_toArray]
  induction cs with
  | nil => exact Tracks.constant t 0
  | cons c cs ih => exact (Tracks.constant t c).add (hu.mul ih)

/-- Horner evaluation also differentiates coefficients that depend on frequency,
such as the two logarithmic terms in the inspiral phase. -/
private theorem polynomial_curves {cs : List (ℝ → ℝ)} {js : List (Jet ℝ)}
    (hu : Tracks t u j) (h : List.Forall₂ (Tracks t) cs js) :
    Tracks t (fun s => polynomial ((cs.map (fun c => c s)).toArray) (u s))
      (polynomial js.toArray j) := by
  induction h with
  | nil => exact Tracks.constant t 0
  | cons hc _ ih =>
    simpa only [polynomial, List.foldr_toArray, List.map_cons, List.foldr_cons] using hc.add (hu.mul ih)

theorem amplitudeInspiral_frequency (c : Coordinates ℝ) (hu : Tracks t u j)
    (positive : 0 < u t) :
    Tracks t (fun s => amplitudeInspiral c (u s)) (amplitudeInspiral (liftCoordinates c) j) := by
  unfold amplitudeInspiral
  rw [amplitudePN_frozen, Vector.toArray_map]
  let root := hu.powQ (1/3) positive
  let pu := (Tracks.constant t Real.pi).mul hu
  let v := pu.powQ (1/3) (mul_pos Real.pi_pos positive)
  let tail := (coefficient c .rho1).add (root.mul
    ((coefficient c .rho2).add (root.mul (coefficient c .rho3))))
  exact (polynomial_fixed (amplitudePN c).toArray v).add ((root.natPower 7).mul tail)

theorem phasePN_frequency (c : Coordinates ℝ) (hu : Tracks t u j)
    (positive : 0 < u t) (eta : c.eta ≠ 0) :
    Tracks t (fun s => phasePN c (u s)) (phasePN (liftCoordinates c) j) := by
  let a := phasePNCoefficients c
  let fixed (i : Fin 9) : Tracks t (fun _ => a[i.val])
      ((phasePNCoefficients (liftCoordinates c))[i.val]) := by
    rw [phasePNCoefficients_frozen, Vector.getElem_map]
    exact Tracks.constant t _
  let pu := (Tracks.constant t Real.pi).mul hu
  have positivePi : 0 < Real.pi * u t := mul_pos Real.pi_pos positive
  let v := pu.powQ (1/3) positivePi
  let log5 := (fixed 4).add (((fixed 5).mul (pu.log positivePi.ne')).divConst 3)
  let pu64 := ((Tracks.constant t 64).mul (Tracks.constant t Real.pi)).mul hu
  have positive64 : 0 < 64 * Real.pi * u t := by positivity
  let log6 := (fixed 6).add (((fixed 7).mul (pu64.log positive64.ne')).divConst 3)
  let rows := List.Forall₂.cons (R := Tracks t) (fixed 0) (.cons (Tracks.constant t 0)
    (.cons (fixed 1) (.cons (fixed 2) (.cons (fixed 3) (.cons log5 (.cons log6 (.cons (fixed 8) .nil)))))))
  let denom := ((Tracks.constant t 128).mul (Tracks.constant t c.eta)).mul (v.natPower 5)
  have positiveV : 0 < Scalar.powQ (Real.pi*u t) (1/3) := Real.rpow_pos_of_pos positivePi _
  have denom_ne : 128*c.eta*natPower (Scalar.powQ (Real.pi*u t) (1/3)) 5 ≠ 0 := by
    rw [Tracks.natPower_real]
    exact mul_ne_zero (mul_ne_zero (by norm_num) eta) (pow_ne_zero 5 positiveV.ne')
  exact ((Tracks.constant t 3).mul (polynomial_curves v rows)).div denom denom_ne

theorem phaseInspiral_frequency (c : Coordinates ℝ) (hu : Tracks t u j)
    (positive : 0 < u t) (eta : c.eta ≠ 0) :
    Tracks t (fun s => phaseInspiral c (u s)) (phaseInspiral (liftCoordinates c) j) := by
  let root := hu.powQ (1/3) positive
  let s2 := ((Tracks.constant t 3).mul (coefficient c .sigma2)).divConst 4
  let s3 := ((Tracks.constant t 3).mul (coefficient c .sigma3)).divConst 5
  let s4 := (root.mul (coefficient c .sigma4)).divConst 2
  let tail := (coefficient c .sigma1).add (root.mul (s2.add (root.mul (s3.add s4))))
  exact (phasePN_frequency c hu positive eta).add ((hu.mul tail).div (Tracks.constant t c.eta) eta)

theorem phaseIntermediate_frequency (c : Coordinates ℝ) (hu : Tracks t u j)
    (positive : 0 < u t) (eta : c.eta ≠ 0) :
    Tracks t (fun s => phaseIntermediate c (u s)) (phaseIntermediate (liftCoordinates c) j) := by
  let denom := (Tracks.constant t 3).mul (hu.natPower 3)
  have denom_ne : (3 : ℝ)*natPower (u t) 3 ≠ 0 := by
    rw [Tracks.natPower_real]; positivity
  let logTerm := (coefficient c .beta2).mul (hu.log positive.ne')
  let invTerm := (coefficient c .beta3).div denom denom_ne
  exact (logTerm.sub invTerm).div (Tracks.constant t c.eta) eta

theorem phaseMR_frequency (c : Coordinates ℝ) (rd damp : ℝ) (hu : Tracks t u j)
    (positive : 0 < u t) (eta : c.eta ≠ 0) (width : damp ≠ 0) :
    Tracks t (fun s => phaseMR c rd damp (u s))
      (phaseMR (liftCoordinates c) (frozen rd) (frozen damp) j) := by
  let invTerm := (coefficient c .alpha2).neg.div hu positive.ne'
  let powTerm := (((Tracks.constant t 4).mul (coefficient c .alpha3)).mul
    (hu.powQ (3/4) positive)).divConst 3
  let offset := hu.sub ((coefficient c .alpha5).mul (Tracks.constant t rd))
  let atanTerm := (coefficient c .alpha4).mul ((offset.div (Tracks.constant t damp) width).atan)
  exact ((invTerm.add powTerm).add atanTerm).div (Tracks.constant t c.eta) eta

theorem amplitudeMR_frequency (rd damp g1 g2 g3 : ℝ) (hu : Tracks t u j)
    (width : g3*damp ≠ 0) :
    Tracks t (fun s => amplitudeMR (u s) rd damp g1 g2 g3)
      (amplitudeMR j (frozen rd) (frozen damp) (frozen g1) (frozen g2) (frozen g3)) := by
  let w := (Tracks.constant t g3).mul (Tracks.constant t damp)
  let off := hu.sub (Tracks.constant t rd)
  let envelope := (((Tracks.constant t g2).neg.mul off).div w width).exp
  have denom_ne : natPower (u t-rd) 2 + natPower (g3*damp) 2 ≠ 0 := by
    simp only [Tracks.natPower_real]
    exact (add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_ne_zero width)).ne'
  exact (((Tracks.constant t g1).mul w).mul envelope).div
    ((off.natPower 2).add (w.natPower 2)) denom_ne

end PhenomIntrinsicProof
