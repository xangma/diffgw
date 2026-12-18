import XASAmpJoinProof

/-! Pratten et al., arXiv:2001.11412v1, Sec. VII and App. A. Differentiate
the primitives of the v1 carrier (including the positive intermediate
Lorentzian) and verify both affine adjustments inside phaseCalibration.
The arguments of the collocation solves need not satisfy any residual
assumption for the resulting branches to join. -/
namespace XASProof
open PhenomDAuthority PhenomProjectionProof PhenomJoinProof
open XASAuthority PhenomXASHMAuthority.XAS
attribute [local instance] PhenomProjectionProof.realScalar XASAuthority.ops
noncomputable section

set_option maxHeartbeats 1800000
set_option maxRecDepth 5000

private theorem inv_frequency (a f : ℝ) (hf : 0 < f) (n : ℕ) (hn : 0 < n) :
    HasDerivAt (fun u => a / ((n : ℝ)*u^n)) (-(a/f^(n+1))) f := by
  apply ((hasDerivAt_const f a).div (((hasDerivAt_id' f).pow n).const_mul (n : ℝ))
    (show (n : ℝ)*f^n ≠ 0 by positivity)).congr_deriv
  simp only [Pi.pow_apply]
  rw [pow_sub₀ _ hf.ne' hn, pow_one, pow_succ]
  field_simp
  ring

private theorem lorentz_frequency (a f rd d k : ℝ) (hd : d ≠ 0) (hk : k ≠ 0) :
    HasDerivAt (fun u => k*a/d * Real.arctan ((u-rd)/(k*d)))
      (a/(d^2*(1+((f-rd)/(k*d))^2))) f := by
  apply ((((hasDerivAt_id' f).sub_const rd).div_const (k*d)).arctan.const_mul
    (k*a/d)).congr_deriv
  field_simp

theorem ringAt_frequency (l : Landmarks ℝ) (c : Five ℝ) (e f : ℝ)
    (hf : 0 < f) (hd : l.damp ≠ 0) :
    HasDerivAt (fun u => (ringAt l c e u)[1]) (ringAt l c e f)[0] f := by
  let x := hasDerivAt_id' f
  have r := x.rpow_const (p := ((2/3 : Rat) : ℝ)) (Or.inl hf.ne')
  have den := inv_frequency (c 2) f hf 1 (by decide)
  simp only [Nat.cast_one, one_mul, pow_one] at den
  have lor := lorentz_frequency (c 4) f l.rd l.damp 1 hd one_ne_zero
  simp only [one_mul] at lor
  change HasDerivAt (fun u => (c 0*u + ((1.5 : Rat) : ℝ)*c 1*u^((2/3 : Rat) : ℝ) -
    c 2/u - c 3/(((3.0 : Rat) : ℝ)*natPower u 3) +
    c 4*1/l.damp*Real.arctan ((u-l.rd)/l.damp))/e)
    ((c 0 + c 1*f^((-1/3 : Rat) : ℝ) + c 2/natPower f 2 + c 3/natPower f 4 +
      c 4*1/(natPower l.damp 2*(1+natPower ((f-l.rd)/l.damp) 2)))/e) f
  simp only [Tracks.natPower_real, mul_one]
  have base := ((x.const_mul (c 0)).add (r.const_mul (((1.5 : Rat) : ℝ)*c 1))).sub den
  have h := ((base.sub (inv_frequency (c 3) f hf 3 (by decide))).add lor).div_const e
  norm_num at h ⊢
  apply h.congr_deriv
  ring

theorem midAt_frequency (l : Landmarks ℝ) (b : Five ℝ) (ca e f : ℝ)
    (hf : 0 < f) (hd : l.damp ≠ 0) :
    HasDerivAt (fun u => (midAt l b ca e u)[1]) (midAt l b ca e f)[0] f := by
  let x := hasDerivAt_id' f
  have den := inv_frequency (b 2) f hf 1 (by decide)
  simp only [Nat.cast_one, one_mul, pow_one] at den
  have lor := lorentz_frequency ca f l.rd l.damp 2 hd (by norm_num)
  change HasDerivAt (fun u => (b 0*u + b 1*Real.log u - b 2/u -
    b 3/(((2.0 : Rat) : ℝ)*natPower u 2) - b 4/(((3.0 : Rat) : ℝ)*natPower u 3) +
    1*2*ca/l.damp*Real.arctan ((u-l.rd)/(2*l.damp)))/e)
    ((b 0+1/f*(b 1+1/f*(b 2+1/f*(b 3+1/f*(b 4+1/f*0)))) +
      1*ca/(natPower l.damp 2*(1+natPower ((f-l.rd)/(2*l.damp)) 2)))/e) f
  simp only [Tracks.natPower_real, one_mul]
  have base := ((x.const_mul (b 0)).add ((x.log hf.ne').const_mul (b 1))).sub den
  have h := (((base.sub (inv_frequency (b 3) f hf 2 (by decide))).sub
    (inv_frequency (b 4) f hf 3 (by decide))).add lor).div_const e
  norm_num at h ⊢
  apply h.congr_deriv
  ring

def basePN (c : Coordinates ℝ) (u : ℝ) :=
  PhenomXASHMAuthority.XAS.phasePN u c.eta c.delta c.chiS c.chiA +
    spinTail u c.eta c.delta c.chiS c.chiA

/-- Hold source coordinates fixed, retaining the frequency dependence
    of the PN logarithms and spin-orbit tail in the calibration seed. -/
private theorem pn_frequency (c : Coordinates ℝ) (f : ℝ) (hf : 0 < f) (he : 0 < c.eta) :
    Tracks f (basePN c) (pnAt c f) := by
  let x := Tracks.identity f
  let k := Tracks.constant f
  let pu := (k Real.pi).mul x
  have hlog := pu.log (mul_pos Real.pi_pos hf).ne'
  have htwo := (k 2).log (by norm_num)
  let z := pu.powQ (1/3) (mul_pos Real.pi_pos hf)
  let d := liftCoordinates c
  have row (i : Fin 8) : Tracks f (fun u =>
      (PhenomXASHMAuthority.XAS.phasePNCoefficients u c.eta c.delta c.chiS c.chiA)[i.val])
      (PhenomXASHMAuthority.XAS.phasePNCoefficients (unit f) d.eta d.delta d.chiS d.chiA)[i.val] := by
    obtain ⟨i,hi⟩ := i
    interval_cases i <;> dsimp [PhenomXASHMAuthority.XAS.phasePNCoefficients] <;>
      repeat' first
        | assumption | exact Tracks.constant _ _
        | apply Tracks.divConst | apply Tracks.natPower
        | apply Tracks.add | apply Tracks.sub | apply Tracks.mul
  let a := horner z (.cons (row 0) (.cons (row 1) (.cons (row 2) (.cons (row 3)
    (.cons (row 4) (.cons (row 5) (.cons (row 6) (.cons (row 7) .nil))))))))
  let den := (k 128).mul (k c.eta)
  have nz : 128 * c.eta ≠ 0 := by positivity
  have nz' : natPower (Scalar.powQ (Real.pi*f) (1/3)) 5 ≠ 0 := by
    rw [Tracks.natPower_real]
    exact pow_ne_zero _ (Real.rpow_pos_of_pos (mul_pos Real.pi_pos hf) _).ne'
  let main := (((k 3).mul a).div (den.mul (z.natPower 5)) (mul_ne_zero nz nz')).sub
    ((k Real.pi).divConst 4)
  unfold basePN pnAt
  apply Tracks.add main
  unfold spinTail
  apply Tracks.div _ den nz
  repeat' first
    | assumption | exact Tracks.constant _ _
    | apply Tracks.divConst | apply Tracks.natPower
    | apply Tracks.add | apply Tracks.sub | apply Tracks.mul

private theorem pseudo_frequency (f e offset linear : ℝ) (a : Fin 4 → ℝ) (hf : 0 < f) :
    HasDerivAt (fun u => phasePseudoPN u e #v[offset,linear,a 1,a 2,a 3])
      ((linear+extraSlope a f)/e) f := by
  let x := hasDerivAt_id' f
  have v := x.rpow_const (p := ((1/3 : Rat) : ℝ)) (Or.inl hf.ne')
  rw [Real.rpow_sub_one hf.ne'] at v
  let t := (v.const_mul (((0.75 : Rat) : ℝ)*a 1)).const_add linear
  let t' := t.add ((v.pow 2).const_mul (((0.6 : Rat) : ℝ)*a 2))
  have h := ((x.mul (t'.add ((x.const_mul (a 3)).div_const 2))).const_add offset).div_const e
  change HasDerivAt (fun u => (offset+u*(linear+((0.75 : Rat) : ℝ)*a 1*u^((1/3 : Rat) : ℝ)+
    ((0.6 : Rat) : ℝ)*a 2*natPower (u^((1/3 : Rat) : ℝ)) 2+a 3*u/2))/e)
    ((linear+(a 1*f^((1/3 : Rat) : ℝ)+a 2*natPower (f^((1/3 : Rat) : ℝ)) 2+a 3*f))/e) f
  simp only [Tracks.natPower_real]
  apply h.congr_deriv
  norm_num
  congr 1
  field_simp
  ring

/-- The nonlinear pseudo-PN terms have the derivative used by joinSigma.
    Thus both its offset and its linear coefficient match the mid branch. -/
theorem joinSigma_frequency (c : Coordinates ℝ) (a : Fin 4 → ℝ) (m : Vector ℝ 2)
    (f : ℝ) (hf : 0 < f) (he : 0 < c.eta) :
    let σ := joinSigma f c.eta (pnAt c f) m a
    Tracks f (fun u => basePN c u + phasePseudoPN u c.eta (asVector σ)) ⟨m[1],m[0]⟩ := by
  let pn := pnAt c f
  let d := c.eta*(m[0]-pn.slope)-extraSlope a f
  let b := c.eta*(m[1]-pn.val-phasePseudoPN f c.eta #v[q 0,d,a 1,a 2,a 3])
  have h := pn_frequency c f hf he
  constructor
  · change m[1] = basePN c f + phasePseudoPN f c.eta #v[b,d,a 1,a 2,a 3]
    rw [← h.value]
    let v := Scalar.powQ f (1/3)
    let w := f*(d+((0.75 : Rat) : ℝ)*a 1*v+((0.6 : Rat) : ℝ)*a 2*natPower v 2+a 3*f/2)
    change m[1] = pn.val + (c.eta*(m[1]-pn.val-(0+w)/c.eta)+w)/c.eta
    field_simp
    ring
  · apply (h.deriv.add (pseudo_frequency f c.eta b d a hf)).congr_deriv
    change pn.slope + (c.eta*(m[0]-pn.slope)-extraSlope a f+extraSlope a f)/c.eta = m[0]
    field_simp
    ring

/-- Slope and primitive of the fitted middle branch in the evaluator. -/
def midData (s : Source ℝ) (p : Samples ℝ) (f : ℝ) :=
  let fit := calibrate s p
  midAt (landmarks p) (fun i => fit (.mid i)) (fit (.ring 4)) s.coords.eta f

/-- Both joins of the calibrated raw phase, including the v1 evaluator's
    choice of the lower branch at equality. The common slopes are in Mf. -/
theorem calibrated_raw_joins (s : Source ℝ) (p : Samples ℝ)
    (eta : 0 < s.coords.eta) (pos : 0 < (landmarks p).left)
    (order : (landmarks p).left < (landmarks p).right) (hd : (landmarks p).damp ≠ 0) :
    let l := landmarks p
    let f := raw s (calibrate s p)
    HasDerivAt f (midData s p l.left)[0] l.left ∧
    HasDerivAt f (midData s p l.right)[0] l.right := by
  let l := landmarks p
  let e := s.coords.eta
  let fit := calibrate s p
  let c := fun i => fit (.ring i)
  let b := fun i => fit (.mid i)
  let i := fun u => basePN s.coords u + phasePseudoPN u e (five fit .sigma)
  let m := fun u => (midData s p u)[1]
  let r := fun u => (ringAt l c e u)[1] + fit .dt*u + fit .dphi
  have eq : raw s fit = joined l.left i (joined l.right m r) := by
    funext u
    unfold raw branch
    simp only [branch_le, joined]
    change (match (if u ≤ l.left then 0 else if u ≤ l.right then 1 else 2 : Nat) with
      | 0 => i u | 1 => m u | _ => r u) = _
    split_ifs <;> rfl
  have ins : Tracks l.left i ⟨m l.left,(midData s p l.left)[0]⟩ :=
    joinSigma_frequency s.coords (insFit l p) (midData s p l.left) l.left pos eta
  have ml : HasDerivAt m (midData s p l.left)[0] l.left :=
    midAt_frequency l b (c 4) e l.left pos hd
  have mr : HasDerivAt m (midData s p l.right)[0] l.right :=
    midAt_frequency l b (c 4) e l.right (pos.trans order) hd
  have dt : fit .dt = (midData s p l.right)[0] - (ringAt l c e l.right)[0] := rfl
  have dphi : fit .dphi = m l.right - (ringAt l c e l.right)[1] - fit .dt*l.right := rfl
  have dr : HasDerivAt r (midData s p l.right)[0] l.right := by
    have ring := ringAt_frequency l c e l.right (pos.trans order) hd
    apply ((ring.add ((hasDerivAt_id' l.right).const_mul (fit .dt))).add_const
      (fit .dphi)).congr_deriv
    rw [dt]
    ring
  have val : m l.right = r l.right := by
    unfold r
    rw [dphi]
    ring
  rw [eq]
  exact both_joins order (join_deriv ins.deriv ml ins.value.symm) (join_deriv mr dr val)

end
end XASProof
