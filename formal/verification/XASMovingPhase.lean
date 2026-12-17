import PhenomMovingJoin
import XASBranchProof
import XASPhaseJoinProof
import XASJoinCalibrationProof

/-! Moving XAS phase joins, Pratten et al., arXiv:2001.11412v1, Sec. VII.
The observation and moving join need only agree in value. Projecting
the nested frequency seed accounts for their relative velocity. -/
namespace XASProof
open PhenomDAuthority PhenomProjectionProof PhenomMixedProof PhenomJetShift PhenomMovingJoin
open XASAuthority PhenomXASHMAuthority.XAS
attribute [local instance] PhenomProjectionProof.realScalar XASAuthority.ops
noncomputable section

set_option maxHeartbeats 2000000
set_option maxRecDepth 6000

private def liftL {A : Type} [Scalar A] (l : Landmarks A) : Landmarks (Jet A) :=
  ⟨frozen l.meco, frozen l.isco, frozen l.rd, frozen l.damp⟩

private def vals (l : Landmarks J) : Landmarks ℝ :=
  ⟨l.meco.val, l.isco.val, l.rd.val, l.damp.val⟩

private theorem constant_tracks (l : Landmarks ℝ) (t : ℝ) :
    LandmarkTracks t (fun _ => l) (liftL l) :=
  ⟨Tracks.constant _ _, Tracks.constant _ _, Tracks.constant _ _, Tracks.constant _ _⟩

private theorem along_logX (d : ℝ) (x : JJ) : along d (Ops.log x) = Ops.log (along d x) :=
  along_log _ _

private theorem along_atanX (d : ℝ) (x : JJ) : along d (Ops.atan x) = Ops.atan (along d x) :=
  along_atan _ _

private theorem along_powX (d : ℝ) (x : JJ) (r : Exponent) :
    along d (Ops.power x r) = Ops.power (along d x) r := along_pow _ _ _

private theorem along_scientific (d : ℝ) (n : Nat) (s : Bool) (e : Nat) :
    along d (OfScientific.ofScientific n s e) = OfScientific.ofScientific n s e :=
  along_frozen _ _

local macro "project_xas" h:ident : tactic =>
  `(tactic| simp only [along_add, along_sub, along_neg, along_mul, along_div, along_logX,
    along_atanX, along_powX, along_hpow, along_frozen, along_unit $h, along_q,
    along_scientific, OfNat.ofNat, q])

/-- The outer seed's slope value is the frequency derivative. Uniqueness
    identifies it with the first output of midAt, using fixed source data
    only in this identification. The inner jet retains all source motion. -/
private theorem shift_mid (l : Landmarks J) (b : Five J) (ca e u k : J)
    (eq : u.val = k.val) (hf : 0 < u.val) (he : 0 < e.val) (hd : l.damp.val ≠ 0) :
    (midAt l b ca e u)[1] = along (u.slope-k.slope)
      ⟨(midAt l b ca e k)[1],(midAt l b ca e k)[0]⟩ := by
  let j := (midAt (liftL l) (fun i => frozen (b i)) (frozen ca) (frozen e) (Mixed.unit k))[1]
  have hk : 0 < k.val := eq ▸ hf
  have h := midAt_tracks (constant_tracks (vals l) k.val)
    (c := fun _ i => (b i).val) (jc := fun i => frozen (b i).val) (fun i => Tracks.constant _ _)
    (Tracks.constant _ ca.val) (Tracks.constant _ e.val) (Tracks.identity k.val)
    hd he hk 1
  have deriv : j.slope.val = (midAt l b ca e k)[0].val :=
    h.deriv.unique (midAt_frequency (vals l) (fun i => (b i).val) ca.val e.val k.val hk hd)
  have proj : along (u.slope-k.slope) j = (midAt l b ca e u)[1] := by
    dsimp [j, midAt, intermediate, liftL, asVector]
    project_xas eq
    rfl
  rw [← proj]
  apply jet_eq
  · rfl
  · simp only [along, deriv]
    rfl

private theorem shift_ring (l : Landmarks J) (b : Five J) (e u k : J)
    (eq : u.val = k.val) (hf : 0 < u.val) (he : 0 < e.val) (hd : l.damp.val ≠ 0) :
    (ringAt l b e u)[1] = along (u.slope-k.slope)
      ⟨(ringAt l b e k)[1],(ringAt l b e k)[0]⟩ := by
  let j := (ringAt (liftL l) (fun i => frozen (b i)) (frozen e) (Mixed.unit k))[1]
  have hk : 0 < k.val := eq ▸ hf
  have h := ringAt_tracks (constant_tracks (vals l) k.val)
    (c := fun _ i => (b i).val) (jc := fun i => frozen (b i).val) (fun i => Tracks.constant _ _)
    (Tracks.constant _ e.val) (Tracks.identity k.val)
    hd he hk 1
  have deriv : j.slope.val = (ringAt l b e k)[0].val :=
    h.deriv.unique (ringAt_frequency (vals l) (fun i => (b i).val) e.val k.val hk hd)
  have proj : along (u.slope-k.slope) j = (ringAt l b e u)[1] := by
    dsimp [j, ringAt, ringPhase, liftL, asVector]
    project_xas eq
    rfl
  rw [← proj]
  apply jet_eq
  · rfl
  · simp only [along, deriv]
    rfl

private theorem along_circleX (d : ℝ) : along d Ops.circle = Ops.circle := along_pi _
private theorem along_eulerX (d : ℝ) : along d Ops.euler = Ops.euler := along_euler _

private theorem along_series (d : ℝ) (x : JJ) {n : Nat} (c : Vector JJ n) :
    along d (series x c) = series (along d x) (c.map (along d)) := by
  simp only [series, Vector.toList_map]
  generalize c.toList = cs
  induction cs with
  | nil => exact along_frozen _ _
  | cons y ys ih =>
    simp only [List.foldr_cons, List.map_cons, along_add, along_mul, ih]

private theorem shift_pn (c : Coordinates J) (u k : J) (eq : u.val = k.val) :
    along (u.slope-k.slope) (pnAt c k) =
    PhenomXASHMAuthority.XAS.phasePN u c.eta c.delta c.chiS c.chiA +
      spinTail u c.eta c.delta c.chiS c.chiA := by
  let z := liftCoordinates c
  have rows : (PhenomXASHMAuthority.XAS.phasePNCoefficients (Mixed.unit k) z.eta z.delta
      z.chiS z.chiA).map (along (u.slope-k.slope)) =
      PhenomXASHMAuthority.XAS.phasePNCoefficients u c.eta c.delta c.chiS c.chiA := by
    apply Vector.ext
    intro i hi
    rw [Vector.getElem_map]
    interval_cases i <;> dsimp [PhenomXASHMAuthority.XAS.phasePNCoefficients, z, liftCoordinates]
    all_goals
      simp only [along_circleX, along_eulerX, along_add, along_sub, along_neg, along_mul,
        along_div, along_logX, along_hpow, along_frozen, along_unit eq, along_q, OfNat.ofNat, q]
    all_goals rfl
  change along (u.slope-k.slope)
    (PhenomXASHMAuthority.XAS.phasePN (Mixed.unit k) z.eta z.delta z.chiS z.chiA +
      spinTail (Mixed.unit k) z.eta z.delta z.chiS z.chiA) = _
  unfold PhenomXASHMAuthority.XAS.phasePN spinTail
  simp only [along_add, along_sub, along_mul, along_div, along_logX, along_powX,
    along_circleX, along_hpow, along_unit eq, along_q, OfNat.ofNat, q, along_series, rows]
  simp only [z, liftCoordinates, along_frozen]
  rfl

/-- The pseudo-PN polynomial contributes the linear coefficient and
    extraSlope to the frequency seed before division by η. -/
private theorem pseudo_slope (k e b d x y z : ℝ) (hf : 0 < k) :
    (phasePseudoPN (Mixed.unit k) (frozen e)
      #v[frozen b,frozen d,frozen x,frozen y,frozen z]).slope =
    (d+x*Scalar.powQ k (1/3)+y*natPower (Scalar.powQ k (1/3)) 2+z*k)/e := by
  let v := Scalar.powQ k (1/3)
  let w := ((1/3 : Rat) : ℝ) * Scalar.powQ k (1/3-1) * 1
  have hw : w = (1/3)*v/k := by
    change ((1/3 : Rat) : ℝ) * k^((1/3-1 : Rat) : ℝ)*1 = (1/3)*(k^((1/3 : Rat) : ℝ))/k
    rw [Rat.cast_sub, Rat.cast_one, Real.rpow_sub_one hf.ne']
    norm_num
    ring
  let V : J := ⟨v,w⟩
  let F : J := ⟨k,1⟩
  let cn := fun a : ℝ => (⟨a,0⟩ : J)
  change ((cn b + F*(cn d + cn ((0.75 : Rat) : ℝ)*cn x*V +
    cn ((0.6 : Rat) : ℝ)*cn y*(V*(V*cn 1)) + cn z*F/cn 2))/cn e).slope =
    (d+x*v+y*(v*(v*1))+z*k)/e
  simp only [sm, sa, sqt, vm, va, vq, V, F, cn, hw]
  norm_num
  congr 1
  field_simp
  ring

private theorem shift_pseudo (u k e b d : J) (a : Fin 4 → J) (eq : u.val = k.val)
    (hf : 0 < u.val) :
    phasePseudoPN u e #v[b,d,a 1,a 2,a 3] = along (u.slope-k.slope)
      ⟨phasePseudoPN k e #v[b,d,a 1,a 2,a 3], (d+extraSlope a k)/e⟩ := by
  let j := phasePseudoPN (Mixed.unit k) (frozen e)
    #v[frozen b,frozen d,frozen (a 1),frozen (a 2),frozen (a 3)]
  have deriv : j.slope.val = ((d+extraSlope a k)/e).val := by
    have h := pseudo_slope k.val e.val b.val d.val (a 1).val (a 2).val (a 3).val (eq ▸ hf)
    refine h.trans ?_
    unfold extraSlope
    simp only [vq, va, add_assoc]
    rfl
  have proj : along (u.slope-k.slope) j = phasePseudoPN u e #v[b,d,a 1,a 2,a 3] := by
    dsimp [j, phasePseudoPN]
    project_xas eq
    rfl
  rw [← proj]
  apply jet_eq
  · rfl
  · simp only [along, deriv]
    rfl

/-- Cancellation of the fitted offset also holds in its source tangent. -/
private theorem recover_offset (e x y w : J) (he : 0 < e.val) :
    x + ((e * (y-x-(q 0+w)/e)+w)/e) = y := by
  apply jet_eq <;> simp only [va, vs, vm, vq, sa, ss, sm, sqt,
    show (q 0 : J).val = 0 from rfl, show (q 0 : J).slope = 0 from rfl, zero_add]
  all_goals
    field_simp
    ring

private theorem shift_insp (u k e : J) (pn : JJ) (mid : Vector J 2) (a : Fin 4 → J)
    (eq : u.val = k.val) (hf : 0 < u.val) (he : 0 < e.val) :
    along (u.slope-k.slope) pn +
      phasePseudoPN u e (asVector (joinSigma k e pn mid a)) =
      along (u.slope-k.slope) ⟨mid[1],mid[0]⟩ := by
  let d := e*(mid[0]-pn.slope)-extraSlope a k
  let b := e*(mid[1]-pn.val-phasePseudoPN k e #v[q 0,d,a 1,a 2,a 3])
  change along (u.slope-k.slope) pn + phasePseudoPN u e #v[b,d,a 1,a 2,a 3] = _
  rw [shift_pseudo u k e b d a eq hf, ← along_add]
  have value : pn.val + phasePseudoPN k e #v[b,d,a 1,a 2,a 3] = mid[1] := by
    let v := Scalar.powQ k (1/3)
    let w := k*(d+q 0.75*a 1*v+q 0.6*a 2*natPower v 2+a 3*k/q 2)
    exact recover_offset e pn.val mid[1] w he
  have slope : pn.slope.val + ((d+extraSlope a k)/e).val = mid[0].val := by
    simp only [d, va, vq, vs, vm]
    field_simp
    ring
  change along (u.slope-k.slope)
    ⟨pn.val + phasePseudoPN k e #v[b,d,a 1,a 2,a 3],pn.slope + (d+extraSlope a k)/e⟩ = _
  simp only [along, va, value, slope]

private theorem shift_affine (u k : J) (mid ring : Vector J 2) (eq : u.val = k.val) :
    let dt := mid[0]-ring[0]
    along (u.slope-k.slope) ⟨mid[1],mid[0]⟩ =
      along (u.slope-k.slope) ⟨ring[1],ring[0]⟩ + dt*u + (mid[1]-ring[1]-dt*k) := by
  apply jet_eq <;> simp only [along, va, vs, vm, sa, ss, sm, eq] <;> ring

/-- Left XAS phase boundary for arbitrary source and calibration jets. -/
theorem moving_phase_left (s : Source J) (p : Samples J) (u : J)
    (he : 0 < s.coords.eta.val) (hd : (landmarks p).damp.val ≠ 0)
    (hf : 0 < u.val) (eq : u.val = (landmarks p).left.val) :
    let fit := calibrate s p
    let l := landmarks p
    let z := s.coords
    insp z fit u = (midAt l (fun i => fit (.mid i)) (fit (.ring 4)) z.eta u)[1] := by
  let l := landmarks p
  let fit := calibrate s p
  let mid := midAt l (fun i => fit (.mid i)) (fit (.ring 4)) s.coords.eta
  dsimp only [insp]
  rw [← shift_pn s.coords u l.left eq, shift_mid _ _ _ _ u l.left eq hf he hd]
  exact shift_insp u l.left s.coords.eta (pnAt s.coords l.left) (mid l.left)
    (insFit l p) eq hf he

/-- Right XAS phase boundary, retaining both velocities in the affine term. -/
theorem moving_phase_right (s : Source J) (p : Samples J) (u : J)
    (he : 0 < s.coords.eta.val) (hd : (landmarks p).damp.val ≠ 0)
    (hf : 0 < u.val) (eq : u.val = (landmarks p).right.val) :
    let fit := calibrate s p
    let l := landmarks p
    let z := s.coords
    (midAt l (fun i => fit (.mid i)) (fit (.ring 4)) z.eta u)[1] =
      (ringAt l (fun i => fit (.ring i)) z.eta u)[1]+fit .dt*u+fit .dphi := by
  let l := landmarks p
  let fit := calibrate s p
  let mid := midAt l (fun i => fit (.mid i)) (fit (.ring 4)) s.coords.eta
  let ring := ringAt l (fun i => fit (.ring i)) s.coords.eta
  dsimp only
  rw [shift_mid _ _ _ _ u l.right eq hf he hd, shift_ring _ _ _ u l.right eq hf he hd]
  exact shift_affine u l.right (mid l.right) (ring l.right) eq

end
end XASProof
