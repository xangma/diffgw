import PhenomMovingJoin
import XASIntrinsicProof

/-! Selected intrinsic XAS branches, including independent, moving joins
for phase and amplitude. -/
namespace XASProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof PhenomPhysicalProof
open XASAuthority PhenomXASHMAuthority.XAS
attribute [local instance] PhenomProjectionProof.realScalar XASAuthority.ops
open scoped Topology
noncomputable section

set_option maxHeartbeats 2400000
set_option maxRecDepth 5000

variable {t : ℝ} {s : ℝ → Source ℝ} {js : Source (Jet ℝ)}
  {p : ℝ → Fits ℝ} {jp : Fits (Jet ℝ)} {u : ℝ → ℝ} {ju : Jet ℝ}

def insp {A : Type} [Scalar A] (c : Coordinates A) (p : Fits A) (u : A) :=
  PhenomXASHMAuthority.XAS.phasePN u c.eta c.delta c.chiS c.chiA +
    spinTail u c.eta c.delta c.chiS c.chiA + phasePseudoPN u c.eta (five p .sigma)

theorem inspiral_phase (_hs : SourceTracks t s js)
    (hc : CoordinateTracks t (fun v => (s v).coords) js.coords)
    (hu : Tracks t u ju) (pos : 0 < u t) (eta : 0 < (s t).coords.eta) (hp : FitTracks t p jp) :
    Tracks t (fun v => insp (s v).coords (p v) (u v)) (insp js.coords jp ju) := by
  let k := Tracks.constant t
  let pu := (k Real.pi).mul hu
  have hlog := pu.log (mul_pos Real.pi_pos pos).ne'
  let z := pu.powQ (1/3) (mul_pos Real.pi_pos pos)
  let c := phase_coefficients _hs hc hu pos
  let a := horner z (.cons (c 0) (.cons (c 1) (.cons (c 2) (.cons (c 3)
    (.cons (c 4) (.cons (c 5) (.cons (c 6) (.cons (c 7) .nil))))))))
  let den := (k 128).mul hc.eta
  have nz : 128 * (s t).coords.eta ≠ 0 := by positivity
  have nz' : natPower (Scalar.powQ (Real.pi*u t) (1/3)) 5 ≠ 0 := by
    rw [Tracks.natPower_real]
    exact pow_ne_zero _ (Real.rpow_pos_of_pos (mul_pos Real.pi_pos pos) _).ne'
  let pn := (((k 3).mul a).div (den.mul (z.natPower 5)) (mul_ne_zero nz nz')).sub
    ((k Real.pi).divConst 4)
  have tail : Tracks t (fun v => spinTail (u v) (s v).coords.eta (s v).coords.delta
      (s v).coords.chiS (s v).coords.chiA)
      (spinTail ju js.coords.eta js.coords.delta js.coords.chiS js.coords.chiA) := by
    unfold spinTail
    apply Tracks.div _ den nz
    xas_track_coeffs _hs hc
  let r := hu.powQ (1/3) pos
  let g := fun i => hp (.sigma i)
  let fit := (g 0).add (hu.mul ((((g 1).add (((k ((0.75 : Rat) : ℝ)).mul (g 2)).mul r)).add
    (((k ((0.6 : Rat) : ℝ)).mul (g 3)).mul (r.natPower 2))).add (((g 4).mul hu).divConst 2)))
  exact (pn.add tail).add (fit.div hc.eta eta.ne')

/-- A join is safe along the actual direction when the two one-sided
jets agree. Strictly interior evaluations discharge both implications. -/
structure ShapeMatch (s : Source (Jet ℝ)) (p : Fits (Jet ℝ)) (u : Jet ℝ) : Prop where
  left_ne : u.val = (p .ampLeft).val → (denominator p u).val ≠ 0
  right_ne : u.val = (p .ampRight).val → (denominator p u).val ≠ 0
  left : u.val = (p .ampLeft).val →
    ampPseudoPN u s.coords.eta s.coords.delta s.chi1 s.chi2 #v[p (.rho 0),p (.rho 1),p (.rho 2)] =
      Scalar.powQ u (7/6) / denominator p u
  right : u.val = (p .ampRight).val →
    Scalar.powQ u (7/6) / denominator p u =
      ringAmp u (p .rd) (p .damp) (p .width / p .damp) (p .lam) (p .ringHeight)

structure PhaseMatch (s : Source (Jet ℝ)) (p : Fits (Jet ℝ)) (u : Jet ℝ) : Prop where
  left : u.val = (p .phaseLeft).val →
    insp s.coords p u =
      (intermediate (q 1) u s.coords.eta (p .rd) (p .damp) (p (.ring 4)) (five p .mid))[1]
  right : u.val = (p .phaseRight).val →
    (intermediate (q 1) u s.coords.eta (p .rd) (p .damp) (p (.ring 4)) (five p .mid))[1] =
      (ringPhase u s.coords.eta (p .rd) (p .damp) (q 1) (five p .ring))[1] + p .dt*u + p .dphi

private def pick {A : Type} [Scalar A] (v l h a b c : A) :=
  match branch v l h with | 0 => a | 1 => b | _ => c

private theorem pick_eq {A : Type} [Scalar A] (v l h a b c : A) :
    pick v l h a b c =
      if !Scalar.lt l v then a else if !Scalar.lt h v then b else c := by
  unfold pick branch
  change (match (if !Scalar.lt l v then 0 else if !Scalar.lt h v then 1 else 2 : Nat) with
    | 0 => a | 1 => b | _ => c) = _
  split_ifs <;> rfl

private theorem picked {l h a b c : ℝ → ℝ} {jl jh ja jb jc : Jet ℝ}
    (hu : Tracks t u ju) (hl : Tracks t l jl) (hh : Tracks t h jh)
    (order : l t < h t)
    (ha : Tracks t a ja) (hb : l t ≤ u t → u t ≤ h t → Tracks t b jb) (hc : Tracks t c jc)
    (left : ju.val = jl.val → ja = jb) (right : ju.val = jh.val → jb = jc) :
    Tracks t (fun v => pick (u v) (l v) (h v) (a v) (b v) (c v))
      (pick ju jl jh ja jb jc) := by
  simp only [pick_eq]
  exact PhenomMovingJoin.chooseNot_on hl hu (fun _ => ha)
    (fun lo => PhenomMovingJoin.chooseNot_on hh hu (hb lo) (fun _ => hc) right) (fun e =>
    (left e).trans (PhenomMovingJoin.low_eq' (PhenomMovingJoin.ordered hl hh order) e).symm)

structure ShapeDomain (p : Fits ℝ) (u : ℝ) : Prop where
  pos : 0 < u
  damp : p .damp ≠ 0
  width : p .width ≠ 0
  order : p .ampLeft < p .ampRight
  nonzero : p .ampLeft < u → u < p .ampRight → denominator p u ≠ 0

structure PhaseDomain (p : Fits ℝ) (u : ℝ) : Prop where
  pos : 0 < u
  damp : p .damp ≠ 0
  order : p .phaseLeft < p .phaseRight

theorem shape_parameters (hs : SourceTracks t s js)
    (hc : CoordinateTracks t (fun v => (s v).coords) js.coords)
    (hu : Tracks t u ju) (hp : FitTracks t p jp) (dom : ShapeDomain (p t) (u t))
    (matched : ShapeMatch js jp ju) :
    Tracks t (fun v => shape (s v) (p v) (u v)) (shape js jp ju) := by
  let k := Tracks.constant t
  let left := hp .ampLeft
  let right := hp .ampRight
  let width := hp .width
  let damp := hp .damp
  let w := (width.div damp dom.damp).mul damp
  have nw : p t .width / p t .damp * p t .damp ≠ 0 :=
    mul_ne_zero (div_ne_zero dom.width dom.damp) dom.damp
  let z := (hu.sub (hp .rd)).div w nw
  let top := (hp .ringHeight).mul (((hp .lam).neg.mul z).exp)
  have positive (x : ℝ) : 1 + natPower x 2 ≠ 0 := by rw [Tracks.natPower_real]; positivity
  let bottom := w.mul ((k 1).add (z.natPower 2))
  let ring := top.div bottom (mul_ne_zero nw (positive _))
  let x := (hu.sub left).div (right.sub left) (sub_pos.mpr dom.order).ne'
  let coefficients := five_series hp .quartic x
  have nz (a : p t .ampLeft ≤ u t) (b : u t ≤ p t .ampRight) : denominator (p t) (u t) ≠ 0 := by
    rcases a.eq_or_lt with e | lt
    · have h := matched.left_ne (by rw [hu.value, left.value, e])
      exact fun hz => h (coefficients.value.trans hz)
    rcases b.eq_or_lt with e | gt
    · have h := matched.right_ne (by rw [hu.value, right.value, e])
      exact fun hz => h (coefficients.value.trans hz)
    exact dom.nonzero lt gt
  exact picked hu left right dom.order (inspiral_shape hs hc hu dom.pos hp)
    (fun a b => (hu.powQ (7/6) dom.pos).div coefficients (nz a b)) ring matched.left matched.right

theorem raw_parameters (hs : SourceTracks t s js)
    (hc : CoordinateTracks t (fun v => (s v).coords) js.coords)
    (hu : Tracks t u ju) (hp : FitTracks t p jp) (dom : PhaseDomain (p t) (u t))
    (matched : PhaseMatch js jp ju) (eta : 0 < (s t).coords.eta) :
    Tracks t (fun v => raw (s v) (p v) (u v)) (raw js jp ju) := by
  let k := Tracks.constant t
  let b := fun i => hp (.mid i)
  let c := fun i => hp (.ring i)
  let d := hp .damp
  let x := hu.sub (hp .rd)
  let zm := x.div ((k 2).mul d) (mul_ne_zero (by norm_num) dom.damp)
  let zr := x.div d dom.damp
  have nz (a : Rat) (ha : 0 < (a : ℝ)) (i : Nat) : (a : ℝ) * natPower (u t) i ≠ 0 := by
    rw [Tracks.natPower_real]
    exact (mul_pos ha (pow_pos dom.pos i)).ne'
  let inv (i : Nat) (a : Rat) := (k (a : ℝ)).mul (hu.natPower i)
  let two := inv 2 2.0
  let three := inv 3 3.0
  let mid := ((((b 0).mul hu).add ((b 1).mul (hu.log dom.pos.ne'))).sub
    ((b 2).div hu dom.pos.ne')).sub ((b 3).div two (nz 2.0 (by norm_num) 2))
  let m := ((mid.sub ((b 4).div three (nz 3.0 (by norm_num) 3))).add
    (((((k 1).mul (k 2)).mul (c 4)).div d dom.damp).mul zm.atan)).div hc.eta eta.ne'
  let ring := (((c 0).mul hu).add (((k ((1.5 : Rat) : ℝ)).mul (c 1)).mul
    (hu.powQ (2/3) dom.pos))).sub ((c 2).div hu dom.pos.ne')
  let r := ((ring.sub ((c 3).div three (nz 3.0 (by norm_num) 3))).add
    ((((c 4).mul (k 1)).div d dom.damp).mul zr.atan)).div hc.eta eta.ne'
  exact picked hu (hp .phaseLeft) (hp .phaseRight) dom.order (inspiral_phase hs hc hu dom.pos eta hp)
    (fun _ _ => m) ((r.add ((hp .dt).mul hu)).add (hp .dphi)) matched.left matched.right

end
end XASProof
