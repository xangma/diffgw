import PhenomMixedProof

/-! Khan et al. (arXiv:1508.07253v2), Eqs. (19), (27–30), (35).
A join moves at velocity k'. The inner jet differentiates the changing
source along the join and the outer seed is a unit frequency perturbation.
Changing frequency velocity to u' adds (u'-k') times the frequency slope.
This identity is purely algebraic, including for coefficients that move. -/
namespace PhenomJetShift
open PhenomDAuthority PhenomProjectionProof PhenomMixedProof
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000

abbrev J := Jet ℝ
abbrev JJ := Jet J

def along (d : ℝ) (a : JJ) : J := ⟨a.val.val, a.val.slope + a.slope.val * d⟩

theorem jet_eq {a b : J} (v : a.val = b.val) (s : a.slope = b.slope) : a = b := by
  cases a; cases b; congr

variable (d : ℝ) (a b : JJ)

theorem along_add : along d (a+b) = along d a + along d b := by
  refine jet_eq ?_ ?_
  · exact rfl
  change a.val.slope+b.val.slope+(a.slope.val+b.slope.val)*d =
    (a.val.slope+a.slope.val*d)+(b.val.slope+b.slope.val*d)
  ring

theorem along_sub : along d (a-b) = along d a - along d b := by
  refine jet_eq ?_ ?_
  · exact rfl
  change a.val.slope-b.val.slope+(a.slope.val-b.slope.val)*d =
    (a.val.slope+a.slope.val*d)-(b.val.slope+b.slope.val*d)
  ring

theorem along_neg : along d (-a) = -along d a := by
  refine jet_eq ?_ ?_
  · exact rfl
  change -a.val.slope + -a.slope.val*d = -(a.val.slope+a.slope.val*d)
  ring

theorem along_mul : along d (a*b) = along d a * along d b := by
  refine jet_eq ?_ ?_
  · exact rfl
  change a.val.slope*b.val.val+a.val.val*b.val.slope +
    (a.slope.val*b.val.val+a.val.val*b.slope.val)*d =
    (a.val.slope+a.slope.val*d)*b.val.val+a.val.val*(b.val.slope+b.slope.val*d)
  ring

theorem along_div : along d (a/b) = along d a / along d b := by
  refine jet_eq ?_ ?_
  · exact rfl
  change (a.val.slope-a.val.val/b.val.val*b.val.slope)/b.val.val +
    (a.slope.val-a.val.val/b.val.val*b.slope.val)/b.val.val*d =
    ((a.val.slope+a.slope.val*d)-a.val.val/b.val.val*(b.val.slope+b.slope.val*d))/b.val.val
  ring

theorem along_frozen (v : J) : along d (frozen v) = v := by
  refine jet_eq ?_ ?_
  · exact rfl
  change v.slope+0*d = v.slope
  ring

theorem along_unit {u k : J} (eq : u.val = k.val) :
    along (u.slope-k.slope) (Mixed.unit k) = u := by
  refine jet_eq ?_ ?_
  · exact eq.symm
  change k.slope+1*(u.slope-k.slope) = u.slope
  ring

theorem along_q (r : Rat) : along d (Scalar.rational r) = Scalar.rational r := along_frozen _ _
theorem along_pi : along d Scalar.pi = Scalar.pi := along_frozen _ _
theorem along_euler : along d Scalar.euler = Scalar.euler := along_frozen _ _
theorem along_nat (n : Nat) : along d (natPower a n) = natPower (along d a) n := by
  induction n with
  | zero => exact along_frozen _ _
  | succ n ih => exact (along_mul d a (natPower a n)).trans (congrArg (along d a * ·) ih)

theorem along_pow (r : Rat) : along d (Scalar.powQ a r) = Scalar.powQ (along d a) r := by
  refine jet_eq ?_ ?_
  · exact rfl
  let p := (r : ℝ)*Scalar.powQ a.val.val (r-1)
  change p*a.val.slope+p*a.slope.val*d = p*(a.val.slope+a.slope.val*d)
  ring

theorem along_exp : along d (Scalar.exp a) = Scalar.exp (along d a) := by
  refine jet_eq ?_ ?_
  · exact rfl
  let p := Scalar.exp a.val.val
  change p*a.val.slope+p*a.slope.val*d = p*(a.val.slope+a.slope.val*d)
  ring

theorem along_log : along d (Scalar.log a) = Scalar.log (along d a) := by
  refine jet_eq ?_ ?_
  · exact rfl
  change a.val.slope/a.val.val+a.slope.val/a.val.val*d = (a.val.slope+a.slope.val*d)/a.val.val
  ring

theorem along_atan : along d (Scalar.atan a) = Scalar.atan (along d a) := by
  refine jet_eq ?_ ?_
  · exact rfl
  let p := 1 + natPower a.val.val 2
  change a.val.slope/p+a.slope.val/p*d = (a.val.slope+a.slope.val*d)/p
  ring

attribute [local simp] along_add along_sub along_neg along_mul along_div along_q along_pi along_euler
  along_nat along_pow along_exp along_log along_atan along_frozen

theorem along_fit (c : Coordinates J) (i : Parameter) :
    along d (fitted (liftCoordinates c) i) = fitted c i := by
  simp only [fitted, fit, evaluateFit, fitPolynomial, liftCoordinates, OfNat.ofNat, q,
    along_add, along_mul, along_sub, along_frozen, along_q]
  rfl

theorem along_hpow (n : Nat) :
    along d (@HPow.hPow JJ Nat JJ ⟨natPower⟩ a n) =
      @HPow.hPow J Nat J ⟨natPower⟩ (along d a) n := along_nat d a n

theorem along_polynomial (cs : Array JJ) :
    along d (polynomial cs a) = polynomial (cs.map (along d)) (along d a) := by
  obtain ⟨cs⟩ := cs
  simp only [polynomial, List.map_toArray, List.foldr_toArray]
  induction cs with
  | nil => exact along_frozen _ _
  | cons x xs ih =>
    simp only [List.foldr_cons, List.map_cons, along_add, along_mul, ih]

local macro "project_arithmetic" : tactic =>
  `(tactic| simp only [along_add, along_sub, along_neg, along_mul, along_div, along_q, along_pi,
    along_euler, along_hpow, along_nat, along_pow, along_exp, along_log, along_atan, along_frozen,
    along_fit, OfNat.ofNat, q])

theorem along_amplitudePN (c : Coordinates J) :
    (amplitudePN (liftCoordinates c)).toArray.map (along d) = (amplitudePN c).toArray := by
  apply Array.ext (by simp)
  intro i hi _
  rw [Array.getElem_map]
  simp only [Array.size_map, Vector.size_toArray] at hi
  interval_cases i <;> dsimp [amplitudePN, liftCoordinates] <;> project_arithmetic
  all_goals rfl

theorem along_coeff (c : Coordinates J) (i : Fin 9) :
    along d (phasePNCoefficients (liftCoordinates c))[i.val] = (phasePNCoefficients c)[i.val] := by
  obtain ⟨i,hi⟩ := i
  interval_cases i <;> dsimp [phasePNCoefficients, liftCoordinates] <;> project_arithmetic
  all_goals rfl

variable (c : Coordinates J) {k u : J} (eq : u.val = k.val)
include eq

theorem amplitude_low :
    along (u.slope-k.slope) (amplitudeInspiral (liftCoordinates c) (Mixed.unit k)) =
      amplitudeInspiral c u := by
  unfold amplitudeInspiral
  simp only [along_add, along_mul, along_polynomial, along_amplitudePN, along_pow, along_pi,
    along_hpow, along_fit, along_unit eq]
  rfl

theorem amplitude_high (r w x y z : J) :
    along (u.slope-k.slope) (amplitudeMR (Mixed.unit k) (frozen r) (frozen w)
      (frozen x) (frozen y) (frozen z)) = amplitudeMR u r w x y z := by
  unfold amplitudeMR
  simp only [along_add, along_sub, along_neg, along_mul, along_div, along_exp, along_hpow,
    along_frozen, along_unit eq]
  rfl

theorem phase_pn :
    along (u.slope-k.slope) (phasePN (liftCoordinates c) (Mixed.unit k)) = phasePN c u := by
  have coeff (n : Nat) (hn : n < 9) :
      along (u.slope-k.slope) (phasePNCoefficients (liftCoordinates c))[n] =
        (phasePNCoefficients c)[n] := along_coeff _ c ⟨n,hn⟩
  unfold phasePN
  simp only [along_add, along_mul, along_div, along_polynomial, List.map_toArray, List.map_cons, List.map_nil,
    along_pow, along_pi, along_hpow, along_log, along_unit eq, OfNat.ofNat, along_q,
    show (liftCoordinates c).eta = frozen c.eta from rfl, along_frozen,
    coeff 0 (by decide), coeff 1 (by decide), coeff 2 (by decide), coeff 3 (by decide),
    coeff 4 (by decide), coeff 5 (by decide), coeff 6 (by decide), coeff 7 (by decide),
    coeff 8 (by decide)]
  rfl

theorem phase_low :
    along (u.slope-k.slope) (phaseInspiral (liftCoordinates c) (Mixed.unit k)) =
      phaseInspiral c u := by
  unfold phaseInspiral
  simp only [along_add, along_mul, along_div, phase_pn c eq, along_pow, along_fit, along_unit eq,
    OfNat.ofNat, along_q, show (liftCoordinates c).eta = frozen c.eta from rfl, along_frozen]

theorem phase_mid :
    along (u.slope-k.slope) (phaseIntermediate (liftCoordinates c) (Mixed.unit k)) =
      phaseIntermediate c u := by
  unfold phaseIntermediate
  simp only [along_sub, along_mul, along_div, along_log, along_hpow, along_fit, along_unit eq,
    OfNat.ofNat, along_q, show (liftCoordinates c).eta = frozen c.eta from rfl, along_frozen]
  rfl

theorem phase_high (r w : J) :
    along (u.slope-k.slope) (phaseMR (liftCoordinates c) (frozen r) (frozen w) (Mixed.unit k)) =
      phaseMR c r w u := by
  unfold phaseMR
  simp only [along_add, along_sub, along_neg, along_mul, along_div, along_pow, along_atan,
    along_fit, along_unit eq, OfNat.ofNat, along_q,
    show (liftCoordinates c).eta = frozen c.eta from rfl, along_frozen]

end
end PhenomJetShift
