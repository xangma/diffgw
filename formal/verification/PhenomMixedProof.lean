import PhenomSourceProof
import Mathlib.Tactic.IntervalCases

/-! Derivatives of the frequency slopes used at moving joins. The inner jet
differentiates along the source path. The outer jet is the frequency seed
already used by the matching code. Both fields must follow their own curves. -/
namespace PhenomMixedProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

structure Mixed (t : ℝ) (f : ℝ → Jet ℝ) (j : Jet (Jet ℝ)) : Prop where
  val : Tracks t (fun v => (f v).val) j.val
  slope : Tracks t (fun v => (f v).slope) j.slope

namespace Mixed
variable {t : ℝ} {f g : ℝ → Jet ℝ} {a b : Jet (Jet ℝ)}

theorem freeze {u : ℝ → ℝ} {ju : Jet ℝ} (h : Tracks t u ju) :
    Mixed t (fun v => frozen (u v)) (frozen ju) :=
  ⟨h, Tracks.constant t 0⟩

def unit {A : Type} [Scalar A] (u : A) : Jet A := ⟨u,q 1⟩

theorem moving {u : ℝ → ℝ} {ju : Jet ℝ} (h : Tracks t u ju) :
    Mixed t (fun v => unit (u v)) (unit ju) :=
  ⟨h, Tracks.constant t 1⟩

theorem constant (t c : ℝ) : Mixed t (fun _ => frozen c) (frozen (frozen c)) :=
  freeze (Tracks.constant t c)

theorem add (p : Mixed t f a) (r : Mixed t g b) :
    Mixed t (fun v => f v + g v) (a+b) :=
  ⟨p.val.add r.val, p.slope.add r.slope⟩

theorem sub (p : Mixed t f a) (r : Mixed t g b) :
    Mixed t (fun v => f v - g v) (a-b) :=
  ⟨p.val.sub r.val, p.slope.sub r.slope⟩

theorem neg (p : Mixed t f a) : Mixed t (fun v => -f v) (-a) :=
  ⟨p.val.neg, p.slope.neg⟩

theorem mul (p : Mixed t f a) (r : Mixed t g b) :
    Mixed t (fun v => f v * g v) (a*b) :=
  ⟨p.val.mul r.val, (p.slope.mul r.val).add (p.val.mul r.slope)⟩

theorem div (p : Mixed t f a) (r : Mixed t g b) (nz : (g t).val ≠ 0) :
    Mixed t (fun v => f v / g v) (a/b) := by
  have qv := p.val.div r.val nz
  exact ⟨qv, (p.slope.sub (qv.mul r.slope)).div r.val nz⟩

theorem divConst (p : Mixed t f a) (c : ℝ) :
    Mixed t (fun v => f v / frozen c) (a/frozen (frozen c)) := by
  have qv := p.val.divConst c
  exact ⟨qv, (p.slope.sub (qv.mul (Tracks.constant t 0))).divConst c⟩

theorem natPower (p : Mixed t f a) (n : Nat) :
    Mixed t (fun v => PhenomDAuthority.natPower (f v) n) (PhenomDAuthority.natPower a n) := by
  induction n with
  | zero => exact constant t 1
  | succ n ih => exact p.mul ih

theorem powQ (p : Mixed t f a) (r : Rat) (pos : 0 < (f t).val) :
    Mixed t (fun v => Scalar.powQ (f v) r) (Scalar.powQ a r) :=
  ⟨p.val.powQ r pos, ((Tracks.constant t (q r)).mul (p.val.powQ (r-1) pos)).mul p.slope⟩

theorem exp (p : Mixed t f a) : Mixed t (fun v => Scalar.exp (f v)) (Scalar.exp a) :=
  ⟨p.val.exp, p.val.exp.mul p.slope⟩

theorem log (p : Mixed t f a) (nz : (f t).val ≠ 0) :
    Mixed t (fun v => Scalar.log (f v)) (Scalar.log a) :=
  ⟨p.val.log nz, p.slope.div p.val nz⟩

theorem atan (p : Mixed t f a) : Mixed t (fun v => Scalar.atan (f v)) (Scalar.atan a) := by
  refine ⟨p.val.atan, p.slope.div ((Tracks.constant t 1).add (p.val.natPower 2)) ?_⟩
  change 1 + PhenomDAuthority.natPower (f t).val 2 ≠ 0
  rw [Tracks.natPower_real]
  positivity

end Mixed

variable {t : ℝ} {c : ℝ → Coordinates ℝ} {jc : Coordinates (Jet ℝ)}
variable {u rd damp : ℝ → ℝ} {ju jr jd : Jet ℝ}

theorem fit_mixed (hc : CoordinateTracks t c jc) (p : Parameter) :
    Mixed t (fun v => fitted (liftCoordinates (c v)) p) (fitted (liftCoordinates jc) p) := by
  let row (i : Fin 11) := Mixed.constant t ((printedRow p)[i] : ℝ)
  let e := Mixed.freeze hc.eta
  let x := (Mixed.freeze hc.chiPN).sub (Mixed.constant t 1)
  let a := (row 2).add (e.mul ((row 3).add (e.mul (row 4))))
  let b := (row 5).add (e.mul ((row 6).add (e.mul (row 7))))
  let d := (row 8).add (e.mul ((row 9).add (e.mul (row 10))))
  exact ((row 0).add ((row 1).mul e)).add (x.mul (a.add (x.mul (b.add (x.mul d)))))

/-- Apply the jet product and sum rules to each printed Appendix B expression.
Its scalar coordinates and its jet always come from the same coefficient. -/
local macro "track_pn" h:term : tactic =>
  `(tactic| repeat' first
    | exact Mixed.freeze ($h).eta | exact Mixed.freeze ($h).delta
    | exact Mixed.freeze ($h).chiA | exact Mixed.freeze ($h).chiS
    | exact Mixed.constant _ _
    | apply Mixed.divConst | apply Mixed.natPower | apply Mixed.neg
    | apply Mixed.add | apply Mixed.sub | apply Mixed.mul)

theorem amplitudePN_mixed (hc : CoordinateTracks t c jc) (i : Fin 7) :
    Mixed t (fun v => (amplitudePN (liftCoordinates (c v)))[i.val]) (amplitudePN (liftCoordinates jc))[i.val] := by
  obtain ⟨i,hi⟩ := i
  interval_cases i <;> dsimp [amplitudePN] <;> track_pn hc

theorem phasePNCoefficients_mixed (hc : CoordinateTracks t c jc) (i : Fin 9) :
    Mixed t (fun v => (phasePNCoefficients (liftCoordinates (c v)))[i.val])
      (phasePNCoefficients (liftCoordinates jc))[i.val] := by
  obtain ⟨i,hi⟩ := i
  interval_cases i <;> dsimp [phasePNCoefficients] <;> track_pn hc

/-- Horner evaluation differentiates both its argument and every coefficient. -/
private theorem polynomial_mixed {cs : List (ℝ → Jet ℝ)} {js : List (Jet (Jet ℝ))}
    {x : ℝ → Jet ℝ} {jx : Jet (Jet ℝ)}
    (hu : Mixed t x jx) (rows : List.Forall₂ (Mixed t) cs js) :
    Mixed t (fun v => polynomial ((cs.map (fun a => a v)).toArray) (x v))
      (polynomial js.toArray jx) := by
  induction rows with
  | nil => exact Mixed.constant t 0
  | cons hp _ ih =>
    simpa only [polynomial, List.foldr_toArray, List.map_cons, List.foldr_cons] using hp.add (hu.mul ih)

theorem amplitudeInspiral_mixed (hc : CoordinateTracks t c jc) (hu : Tracks t u ju)
    (positive : 0 < u t) :
    Mixed t (fun v => amplitudeInspiral (liftCoordinates (c v)) (Mixed.unit (u v)))
      (amplitudeInspiral (liftCoordinates jc) (Mixed.unit ju)) := by
  let seed := Mixed.moving hu
  let pn := amplitudePN_mixed hc
  let rows := List.Forall₂.cons (R := Mixed t) (pn 0) (.cons (pn 1) (.cons (pn 2)
    (.cons (pn 3) (.cons (pn 4) (.cons (pn 5) (.cons (pn 6) .nil))))))
  let root := seed.powQ (1/3) positive
  let v := ((Mixed.constant t Real.pi).mul seed).powQ (1/3) (mul_pos Real.pi_pos positive)
  let fit := fit_mixed hc
  let tail := (fit .rho1).add (root.mul ((fit .rho2).add (root.mul (fit .rho3))))
  exact (polynomial_mixed v rows).add ((root.natPower 7).mul tail)

set_option maxHeartbeats 1400000 in
theorem phasePN_mixed (hc : CoordinateTracks t c jc) (hu : Tracks t u ju)
    (positive : 0 < u t) (eta : (c t).eta ≠ 0) :
    Mixed t (fun v => phasePN (liftCoordinates (c v)) (Mixed.unit (u v))) (phasePN (liftCoordinates jc) (Mixed.unit ju)) := by
  let seed := Mixed.moving hu
  let pn := phasePNCoefficients_mixed hc
  let pu := (Mixed.constant t Real.pi).mul seed
  have positivePi : 0 < Real.pi * u t := mul_pos Real.pi_pos positive
  let v := pu.powQ (1/3) positivePi
  let log5 := (pn 4).add (((pn 5).mul (pu.log positivePi.ne')).divConst 3)
  let pu64 := ((Mixed.constant t 64).mul (Mixed.constant t Real.pi)).mul seed
  have positive64 : 0 < 64 * Real.pi * u t := by positivity
  let log6 := (pn 6).add (((pn 7).mul (pu64.log positive64.ne')).divConst 3)
  let rows := List.Forall₂.cons (R := Mixed t) (pn 0) (.cons (Mixed.constant t 0)
    (.cons (pn 1) (.cons (pn 2) (.cons (pn 3) (.cons log5 (.cons log6 (.cons (pn 8) .nil)))))))
  let denom := ((Mixed.constant t 128).mul (Mixed.freeze hc.eta)).mul (v.natPower 5)
  have positiveV : 0 < Scalar.powQ (Real.pi*u t) (1/3) := Real.rpow_pos_of_pos positivePi _
  have denom_ne : 128*(c t).eta*natPower (Scalar.powQ (Real.pi*u t) (1/3)) 5 ≠ 0 := by
    rw [Tracks.natPower_real]
    exact mul_ne_zero (mul_ne_zero (by norm_num) eta) (pow_ne_zero 5 positiveV.ne')
  exact ((Mixed.constant t 3).mul (polynomial_mixed v rows)).div denom denom_ne

theorem phaseInspiral_mixed (hc : CoordinateTracks t c jc) (hu : Tracks t u ju)
    (positive : 0 < u t) (eta : (c t).eta ≠ 0) :
    Mixed t (fun v => phaseInspiral (liftCoordinates (c v)) (Mixed.unit (u v)))
      (phaseInspiral (liftCoordinates jc) (Mixed.unit ju)) := by
  let seed := Mixed.moving hu
  let root := seed.powQ (1/3) positive
  let fit := fit_mixed hc
  let s2 := ((Mixed.constant t 3).mul (fit .sigma2)).divConst 4
  let s3 := ((Mixed.constant t 3).mul (fit .sigma3)).divConst 5
  let s4 := (root.mul (fit .sigma4)).divConst 2
  let tail := (fit .sigma1).add (root.mul (s2.add (root.mul (s3.add s4))))
  exact (phasePN_mixed hc hu positive eta).add ((seed.mul tail).div (Mixed.freeze hc.eta) eta)

theorem phaseIntermediate_mixed (hc : CoordinateTracks t c jc) (hu : Tracks t u ju)
    (positive : 0 < u t) (eta : (c t).eta ≠ 0) :
    Mixed t (fun v => phaseIntermediate (liftCoordinates (c v)) (Mixed.unit (u v)))
      (phaseIntermediate (liftCoordinates jc) (Mixed.unit ju)) := by
  let seed := Mixed.moving hu
  let denom := (Mixed.constant t 3).mul (seed.natPower 3)
  have denom_ne : (3 : ℝ)*natPower (u t) 3 ≠ 0 := by
    rw [Tracks.natPower_real]; positivity
  let logTerm := (fit_mixed hc .beta2).mul (seed.log positive.ne')
  let invTerm := (fit_mixed hc .beta3).div denom denom_ne
  exact (logTerm.sub invTerm).div (Mixed.freeze hc.eta) eta

theorem phaseMR_mixed (hc : CoordinateTracks t c jc) (hr : Tracks t rd jr) (hd : Tracks t damp jd)
    (hu : Tracks t u ju) (positive : 0 < u t) (eta : (c t).eta ≠ 0) (width : damp t ≠ 0) :
    Mixed t (fun v => phaseMR (liftCoordinates (c v)) (frozen (rd v)) (frozen (damp v)) (Mixed.unit (u v)))
      (phaseMR (liftCoordinates jc) (frozen jr) (frozen jd) (Mixed.unit ju)) := by
  let seed := Mixed.moving hu
  let fit := fit_mixed hc
  let invTerm := (fit .alpha2).neg.div seed positive.ne'
  let powTerm := (((Mixed.constant t 4).mul (fit .alpha3)).mul (seed.powQ (3/4) positive)).divConst 3
  let offset := seed.sub ((fit .alpha5).mul (Mixed.freeze hr))
  let atanTerm := (fit .alpha4).mul ((offset.div (Mixed.freeze hd) width).atan)
  exact ((invTerm.add powTerm).add atanTerm).div (Mixed.freeze hc.eta) eta

theorem amplitudeMR_mixed {g1 g2 g3 : ℝ → ℝ} {j1 j2 j3 : Jet ℝ}
    (hu : Tracks t u ju) (hr : Tracks t rd jr) (hd : Tracks t damp jd)
    (h1 : Tracks t g1 j1) (h2 : Tracks t g2 j2) (h3 : Tracks t g3 j3) (width : g3 t * damp t ≠ 0) :
    Mixed t (fun v => amplitudeMR (Mixed.unit (u v)) (frozen (rd v)) (frozen (damp v)) (frozen (g1 v)) (frozen (g2 v)) (frozen (g3 v)))
      (amplitudeMR (Mixed.unit ju) (frozen jr) (frozen jd) (frozen j1) (frozen j2) (frozen j3)) := by
  let w := (Mixed.freeze h3).mul (Mixed.freeze hd)
  let off := (Mixed.moving hu).sub (Mixed.freeze hr)
  let envelope := (((Mixed.freeze h2).neg.mul off).div w width).exp
  have denom_ne : natPower (u t-rd t) 2 + natPower (g3 t*damp t) 2 ≠ 0 := by
    simp only [Tracks.natPower_real]
    exact (add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_ne_zero width)).ne'
  exact ((((Mixed.freeze h1).mul w).mul envelope).div ((off.natPower 2).add (w.natPower 2)) denom_ne)

end
end PhenomMixedProof
