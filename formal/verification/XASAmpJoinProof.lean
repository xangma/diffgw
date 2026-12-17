import XASCalibration
import XASAmpCalibrationProof
import PhenomJoinProof

/-! Pratten et al., arXiv:2001.11412v1, Sec. VI, Table II. In the v1
carrier the quartic interpolates the reciprocal of B = u^(-7/6) shape,
where u = Mf. Restore the factor u^(7/6) before gluing the branches of
the actual shape evaluator. No zero-free claim about the whole quartic
interval is needed for these local statements. -/
namespace XASProof
open PhenomDAuthority PhenomProjectionProof PhenomJoinProof
open XASAuthority PhenomXASHMAuthority.XAS
attribute [local instance] PhenomProjectionProof.realScalar XASAuthority.ops
noncomputable section

set_option maxHeartbeats 1200000
set_option maxRecDepth 5000

theorem branch_le (u k : ℝ) : Ops.le u k = true ↔ u ≤ k := by
  change (!decide (k < u)) = true ↔ _
  simp

/-- Undo the span scaling in the Hermite data on the actual Horner series. -/
private theorem hermite_frequency (l r : ℝ) (L R : Jet ℝ) (m : ℝ) (order : l < r) :
    let h := r-l
    let c := ampHermite L.val m R.val (h*L.slope) (h*R.slope)
    let p := fun u => series ((u-l)/h) (asVector c)
    Tracks l p L ∧ Tracks r p R := by
  let h := r-l
  have hn : h ≠ 0 := sub_ne_zero.mpr order.ne'
  let c := ampHermite L.val m R.val (h*L.slope) (h*R.slope)
  obtain ⟨lo, _, hi, dlo, dhi⟩ :=
    ampHermite_conditions L.val m R.val (h*L.slope) (h*R.slope)
  let f := fun t => series t (asVector c)
  have eq (t : ℝ) : f t = c 0+t*(c 1+t*(c 2+t*(c 3+t*(c 4+t*0)))) := by rfl
  have df (t : ℝ) : HasDerivAt f
      (c 1+2*t*c 2+3*t^2*c 3+4*t^3*c 4) t := by
    have dt := hasDerivAt_id' t
    have d3 := (dt.mul_const (c 4)).const_add (c 3)
    have d2 := (dt.mul d3).const_add (c 2)
    have d1 := (dt.mul d2).const_add (c 1)
    rw [show f = _ from funext eq]
    simp only [mul_zero, add_zero]
    convert (dt.mul d1).const_add (c 0) using 1
    simp only [Pi.mul_apply]
    ring
  have d (u : ℝ) := (df ((u-l)/h)).comp u (((hasDerivAt_id' u).sub_const l).div_const h)
  change Tracks l (fun u => f ((u-l)/h)) L ∧ Tracks r (fun u => f ((u-l)/h)) R
  refine ⟨⟨?_, (d l).congr_deriv ?_⟩, ⟨?_, (d r).congr_deriv ?_⟩⟩
  · simpa [eq] using lo.symm
  · simp only [sub_self, zero_div, mul_zero, zero_mul, zero_pow (by decide : 2 ≠ 0),
      zero_pow (by decide : 3 ≠ 0), add_zero]
    rw [show c 1 = h * L.slope from dlo]
    field_simp
  · rw [show (r-l)/h = 1 from div_self hn, eq]
    simp only [one_mul, mul_zero, add_zero]
    exact hi.symm.trans (by change c 0+c 1+c 2+c 3+c 4 = _; ring)
  · rw [show (r-l)/h = 1 from div_self hn]
    simp only [one_pow, mul_one]
    rw [show c 1+2*c 2+3*c 3+4*c 4 = h*R.slope from dhi]
    field_simp

private theorem reciprocal {u : ℝ} {p : ℝ → ℝ} {j : Jet ℝ}
    (hp : Tracks u p (q 1 / j)) (hn : j.val ≠ 0) :
    Tracks u (fun v => 1 / p v) j := by
  have val : 1 / j.val = p u := hp.value
  have slope : HasDerivAt p ((0 - 1 / j.val * j.slope) / j.val) u := hp.deriv
  have nz : p u ≠ 0 := val ▸ one_div_ne_zero hn
  constructor
  · rw [← val, one_div_one_div]
  · apply ((hasDerivAt_const u (1 : ℝ)).div slope nz).congr_deriv
    rw [← val]
    field_simp
    ring

private def insShape (s : Source ℝ) (a : AmpInputs ℝ) (u : ℝ) :=
  ampPseudoPN u s.coords.eta s.coords.delta s.chi1 s.chi2 #v[a.rho 0,a.rho 1,a.rho 2]

private def ringShape (a : AmpInputs ℝ) (u : ℝ) :=
  ringAmp u a.rd a.damp a.gamma3 a.gamma2 a.height

private theorem ins_frequency (s : Source ℝ) (a : AmpInputs ℝ) (pos : 0 < a.left) :
    Tracks a.left (fun u => Scalar.powQ u (-7/6) * insShape s a u) (a.insBoundary s) := by
  let x := Tracks.identity a.left
  let k := Tracks.constant a.left
  let z := ((k Real.pi).mul x).powQ (1/3) (mul_pos Real.pi_pos pos)
  let c := ampPNCoefficients s.coords.eta s.coords.delta s.chi1 s.chi2
  let pn := horner z (.cons (k c[0]) (.cons (k c[1]) (.cons (k c[2]) (.cons (k c[3])
    (.cons (k c[4]) (.cons (k c[5]) (.cons (k c[6]) .nil)))))))
  let tail := horner z (.cons (k (a.rho 0)) (.cons (k (a.rho 1)) (.cons (k (a.rho 2)) .nil)))
  simp only [AmpInputs.insBoundary, series, Vector.toList_map]
  exact (x.powQ (-7/6) pos).mul (pn.add ((z.natPower 7).mul tail))

private theorem ring_frequency (a : AmpInputs ℝ) (pos : 0 < a.peak) (nw : a.width ≠ 0) :
    Tracks a.peak (fun u => Scalar.powQ u (-7/6) * ringShape a u) a.ringBoundary := by
  let x := Tracks.identity a.peak
  let k := Tracks.constant a.peak
  let w := (k a.gamma3).mul (k a.damp)
  let z := (x.sub (k a.rd)).div w nw
  let top := (k a.height).mul (((k a.gamma2).neg.mul z).exp)
  have nz (v : ℝ) : 1 + natPower v 2 ≠ 0 := by rw [Tracks.natPower_real]; positivity
  exact (x.powQ (-7/6) pos).mul
    (top.div (w.mul ((k 1).add (z.natPower 2))) (mul_ne_zero nw (nz _)))

def restoredShapeJet (u : ℝ) (j : Jet ℝ) := Scalar.powQ (unit u) (7/6) * j

private theorem restore {u : ℝ} {f : ℝ → ℝ} {j : Jet ℝ} (pos : 0 < u)
    (hf : Tracks u (fun v => Scalar.powQ v (-7/6) * f v) j) :
    Tracks u f (restoredShapeJet u j) := by
  have h := ((Tracks.identity u).powQ (7/6) pos).mul hf
  have eq : ∀ᶠ v in nhds u, f v = Scalar.powQ v (7/6) * (Scalar.powQ v (-7/6) * f v) := by
    filter_upwards [lt_mem_nhds pos] with v hv
    change f v = v ^ ((7/6 : Rat) : ℝ) * (v ^ ((-7/6 : Rat) : ℝ) * f v)
    rw [← mul_assoc, ← Real.rpow_add hv]
    norm_num
  exact ⟨h.value.trans eq.self_of_nhds.symm, h.deriv.congr_of_eventuallyEq eq⟩

/-- Both joins of the calibrated amplitude shape, with slopes in Mf.
    The endpoint jets here are computed by the v1 calibration itself. -/
theorem calibrated_shape_joins (s : Source ℝ) (p : Samples ℝ)
    (domain : AmpDomain s (ampInputs (landmarks p) p)) :
    let a := ampInputs (landmarks p) p
    let f := shape s (calibrate s p)
    HasDerivAt f (restoredShapeJet a.left (a.insBoundary s)).slope a.left ∧
    HasDerivAt f (restoredShapeJet a.peak a.ringBoundary).slope a.peak := by
  let a := ampInputs (landmarks p) p
  let m := fun u => Scalar.powQ u (7/6) * (1 / denominator (calibrate s p) u)
  obtain ⟨pos, order, width, _, _, _, _, lin, rin⟩ := domain
  have damp : a.damp ≠ 0 := right_ne_zero_of_mul width.ne'
  have eq : shape s (calibrate s p) = joined a.left (insShape s a)
      (joined a.peak m (ringShape a)) := by
    funext u
    unfold shape branch
    simp only [branch_le, joined]
    change (match (if u ≤ a.left then 0 else if u ≤ a.peak then 1 else 2 : Nat) with
      | 0 => insShape s a u
      | 1 => Scalar.powQ u (7/6) / denominator (calibrate s p) u
      | _ => ringAmp u a.rd a.damp (a.gamma3*a.damp/a.damp) a.gamma2 a.height) = _
    rw [mul_div_cancel_right₀ _ damp]
    split_ifs <;> simp [m, ringShape, div_eq_mul_inv]
  have den : Tracks a.left (denominator (calibrate s p)) (q 1 / a.insBoundary s) ∧
      Tracks a.peak (denominator (calibrate s p)) (q 1 / a.ringBoundary) :=
    hermite_frequency _ _ _ _ (q 1 / a.va) order
  have lo := restore pos (ins_frequency s a pos)
  have hi := restore (pos.trans order) (ring_frequency a (pos.trans order) width.ne')
  have ml : Tracks a.left m (restoredShapeJet a.left (a.insBoundary s)) :=
    ((Tracks.identity a.left).powQ (7/6) pos).mul (reciprocal den.1 lin)
  have mr : Tracks a.peak m (restoredShapeJet a.peak a.ringBoundary) :=
    ((Tracks.identity a.peak).powQ (7/6) (pos.trans order)).mul (reciprocal den.2 rin)
  rw [eq]
  exact both_joins order (join_deriv lo.deriv ml.deriv (lo.value.symm.trans ml.value))
    (join_deriv mr.deriv hi.deriv (mr.value.symm.trans hi.value))

end
end XASProof
