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

/-- A moving frequency stays strictly on the same side of each moving join. -/
structure Interior (u l h : ℝ) : Prop where
  order : l < h
  left : u ≠ l
  right : u ≠ h

private def pick {A : Type} [Scalar A] (v l h a b c : A) :=
  match branch v l h with | 0 => a | 1 => b | _ => c

private theorem pick_eq {l h : ℝ → ℝ} {jl jh : Jet ℝ} (hu : Tracks t u ju)
    (hl : Tracks t l jl) (hh : Tracks t h jh)
    (reg : Interior (u t) (l t) (h t)) :
    ∀ᶠ v in 𝓝 t, branch (u v) (l v) (h v) = branch ju jl jh := by
  have eq : branch ju jl jh = branch (u t) (l t) (h t) := by
    change branch ju.val jl.val jh.val = _
    rw [hu.value, hl.value, hh.value]
  rw [eq]
  have stable {a : ℝ → ℝ} {ja : Jet ℝ} (ha : Tracks t a ja) (hn : u t ≠ a t) :
      ∀ᶠ v in 𝓝 t, Ops.le (u v) (a v) = Ops.le (u t) (a t) := by
    have cu := hu.deriv.continuousAt
    have ca := ha.deriv.continuousAt
    rcases hn.lt_or_gt with lt | gt
    · filter_upwards [cu.eventually_lt ca lt] with v hv
      change (!decide (a v < u v)) = (!decide (a t < u t))
      simp [not_lt.mpr lt.le, not_lt.mpr hv.le]
    · filter_upwards [ca.eventually_lt cu gt] with v hv
      change (!decide (a v < u v)) = (!decide (a t < u t))
      simp [gt,hv]
  filter_upwards [stable hl reg.left, stable hh reg.right] with v a b
  simp only [branch,a,b]

private theorem picked {l h a b c : ℝ → ℝ} {jl jh ja jb jc : Jet ℝ}
    (hu : Tracks t u ju) (hl : Tracks t l jl) (hh : Tracks t h jh)
    (reg : Interior (u t) (l t) (h t))
    (ha : Tracks t a ja) (hb : l t < u t → u t < h t → Tracks t b jb) (hc : Tracks t c jc) :
    Tracks t (fun v => pick (u v) (l v) (h v) (a v) (b v) (c v))
      (pick ju jl jh ja jb jc) := by
  have stable := pick_eq hu hl hh reg
  have eq := stable.self_of_nhds
  have transfer {d : ℝ → ℝ} {jd : Jet ℝ} (hd : Tracks t d jd)
      (ek : pick ju jl jh ja jb jc = jd)
      (ev : ∀ᶠ v in 𝓝 t, pick (u v) (l v) (h v) (a v) (b v) (c v) = d v) :
      Tracks t (fun v => pick (u v) (l v) (h v) (a v) (b v) (c v)) (pick ju jl jh ja jb jc) := by
    rw [ek]
    exact ⟨hd.value.trans ev.self_of_nhds.symm, hd.deriv.congr_of_eventuallyEq ev⟩
  cases hk : branch ju jl jh with
  | zero =>
    apply transfer ha (by simp [pick,hk])
    filter_upwards [stable] with v hv using by simp [pick,hv,hk]
  | succ n => cases n with
    | zero =>
      have mid : l t < u t ∧ u t < h t := by
        rw [hk] at eq
        change (if !decide (l t < u t) then 0 else if !decide (h t < u t) then 1 else 2) = (1 : Nat) at eq
        rcases reg.left.lt_or_gt with lt | gt
        · simp [not_lt.mpr lt.le] at eq
        rcases reg.right.lt_or_gt with lt | gt'
        · exact ⟨gt,lt⟩
        simp [gt,gt'] at eq
      apply transfer (hb mid.1 mid.2) (by simp [pick,hk])
      filter_upwards [stable] with v hv using by simp [pick,hv,hk]
    | succ n =>
      apply transfer hc (by simp [pick,hk])
      filter_upwards [stable] with v hv using by simp [pick,hv,hk]

structure ShapeDomain (p : Fits ℝ) (u : ℝ) : Prop where
  pos : 0 < u
  damp : p .damp ≠ 0
  width : p .width ≠ 0
  joins : Interior u (p .ampLeft) (p .ampRight)
  nonzero : p .ampLeft < u → u < p .ampRight → denominator p u ≠ 0

structure PhaseDomain (p : Fits ℝ) (u : ℝ) : Prop where
  pos : 0 < u
  damp : p .damp ≠ 0
  joins : Interior u (p .phaseLeft) (p .phaseRight)

theorem shape_parameters (hs : SourceTracks t s js)
    (hc : CoordinateTracks t (fun v => (s v).coords) js.coords)
    (hu : Tracks t u ju) (hp : FitTracks t p jp) (dom : ShapeDomain (p t) (u t)) :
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
  let x := (hu.sub left).div (right.sub left) (sub_pos.mpr dom.joins.order).ne'
  let coefficients := five_series hp .quartic x
  exact picked hu left right dom.joins (inspiral_shape hs hc hu dom.pos hp)
    (fun a b => (hu.powQ (7/6) dom.pos).div coefficients (dom.nonzero a b)) ring

theorem raw_parameters (hs : SourceTracks t s js)
    (hc : CoordinateTracks t (fun v => (s v).coords) js.coords)
    (hu : Tracks t u ju) (hp : FitTracks t p jp) (dom : PhaseDomain (p t) (u t))
    (eta : 0 < (s t).coords.eta) :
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
  exact picked hu (hp .phaseLeft) (hp .phaseRight) dom.joins (inspiral_phase hs hc hu dom.pos eta hp)
    (fun _ _ => m) ((r.add ((hp .dt).mul hu)).add (hp .dphi))

end
end XASProof
