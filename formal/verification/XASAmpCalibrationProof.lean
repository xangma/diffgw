import XASAmpCalibration
import XASSolveProof
import XASIntrinsicProof
import PhenomMixedProof

/-! Calibration through moving XAS amplitude nodes, stationary peak,
ringdown normalization and inverse-amplitude Hermite interpolation.
The mixed jets track the source derivatives of both endpoint slopes. -/
namespace XASProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof PhenomMixedProof
open XASAuthority PhenomXASHMAuthority.XAS
attribute [local instance] PhenomProjectionProof.realScalar XASAuthority.ops
noncomputable section

set_option maxHeartbeats 1200000
set_option maxRecDepth 5000

structure AmpTracks (t : ℝ) (a : ℝ → AmpInputs ℝ) (ja : AmpInputs (Jet ℝ)) : Prop where
  meco : Tracks t (fun v => (a v).meco) ja.meco
  isco : Tracks t (fun v => (a v).isco) ja.isco
  rd : Tracks t (fun v => (a v).rd) ja.rd
  damp : Tracks t (fun v => (a v).damp) ja.damp
  gamma3 : Tracks t (fun v => (a v).gamma3) ja.gamma3
  gamma2 : Tracks t (fun v => (a v).gamma2) ja.gamma2
  v1 : Tracks t (fun v => (a v).v1) ja.v1
  va : Tracks t (fun v => (a v).va) ja.va
  residual : ∀ i, Tracks t (fun v => (a v).residual i) (ja.residual i)

def AmpDomain (s : Source ℝ) (a : AmpInputs ℝ) : Prop :=
  0 < a.left ∧ a.left < a.peak ∧ 0 < a.width ∧ 0 < a.gamma2 ∧ a.gamma2 < 1 ∧
  Pivots a.matrix ∧ a.va ≠ 0 ∧ (a.insBoundary s).val ≠ 0 ∧ a.ringBoundary.val ≠ 0

variable {t : ℝ} {s : ℝ → Source ℝ} {js : Source (Jet ℝ)}
  {a : ℝ → AmpInputs ℝ} {ja : AmpInputs (Jet ℝ)}

namespace AmpTracks

theorem left (ha : AmpTracks t a ja) :
    Tracks t (fun v => (a v).left) ja.left :=
  ha.meco.add ((ha.isco.sub ha.meco).divConst 4)

theorem width (ha : AmpTracks t a ja) :
    Tracks t (fun v => (a v).width) ja.width :=
  ha.gamma3.mul ha.damp

theorem peak (ha : AmpTracks t a ja) (lo : 0 < (a t).gamma2) (hi : (a t).gamma2 < 1) :
    Tracks t (fun v => (a v).peak) ja.peak := by
  have pos : 0 < 1 - natPower (a t).gamma2 2 := by
    rw [Tracks.natPower_real]
    nlinarith
  let one := Tracks.constant t 1
  let root := (one.sub (ha.gamma2.natPower 2)).powQ (1/2) pos
  have nz : 1 + Scalar.powQ (1 - natPower (a t).gamma2 2) (1/2) ≠ 0 :=
    (add_pos zero_lt_one (Real.rpow_pos_of_pos pos _)).ne'
  exact ha.rd.sub ((ha.width.mul ha.gamma2).div (one.add root) nz)

theorem rho (ha : AmpTracks t a ja) (pos : 0 < (a t).left)
    (hp : Pivots (a t).matrix) (i : Fin 3) :
    Tracks t (fun v => (a v).rho i) (ja.rho i) := by
  refine solve_tracks (m := fun v => (a v).matrix) (jm := ja.matrix)
    (b := fun v => (a v).residual) ?_ ha.residual hp i
  intro j k
  have fraction : 0 < (q ((j.val + 2 : Nat) / (4 : Rat)) : ℝ) := by
    change 0 < (((j.val + 2 : Nat) / (4 : Rat) : Rat) : ℝ)
    positivity
  let node := ha.left.mul (Tracks.constant t (q ((j.val + 2 : Nat) / (4 : Rat))))
  let z := ((Tracks.constant t Real.pi).mul node).powQ (1/3)
    (mul_pos Real.pi_pos (mul_pos pos fraction))
  exact z.natPower (7+k.val)

private theorem ring_mixed (ha : AmpTracks t a ja)
    (hp : Tracks t (fun v => (a v).peak) ja.peak) (nw : (a t).width ≠ 0)
    {h : ℝ → ℝ} {jh : Jet ℝ} (hh : Tracks t h jh) :
    Mixed t (fun v => ringAmp (Mixed.unit (a v).peak) (frozen (a v).rd) (frozen (a v).damp)
        (frozen (a v).gamma3) (frozen (a v).gamma2) (frozen (h v)))
      (ringAmp (Mixed.unit ja.peak) (frozen ja.rd) (frozen ja.damp)
        (frozen ja.gamma3) (frozen ja.gamma2) (frozen jh)) := by
  let w := (Mixed.freeze ha.gamma3).mul (Mixed.freeze ha.damp)
  let z := ((Mixed.moving hp).sub (Mixed.freeze ha.rd)).div w nw
  let top := (Mixed.freeze hh).mul (((Mixed.freeze ha.gamma2).neg.mul z).exp)
  have nz (x : ℝ) : 1 + natPower x 2 ≠ 0 := by rw [Tracks.natPower_real]; positivity
  exact top.div (w.mul ((Mixed.constant t 1).add (z.natPower 2))) (mul_ne_zero nw (nz _))

theorem height (ha : AmpTracks t a ja)
    (hp : Tracks t (fun v => (a v).peak) ja.peak) (nw : (a t).width ≠ 0) :
    Tracks t (fun v => (a v).height) ja.height := by
  have nz : (a t).unitRing ≠ 0 := by
    have den (x : ℝ) : 1 + natPower x 2 ≠ 0 := by rw [Tracks.natPower_real]; positivity
    exact div_ne_zero (mul_ne_zero one_ne_zero (Real.exp_pos _).ne') (mul_ne_zero nw (den _))
  have unit : Tracks t (fun v => (a v).unitRing) ja.unitRing :=
    (ha.ring_mixed hp nw (Tracks.constant t 1)).val
  exact ha.v1.div unit nz

private theorem mixed_series {cs : List (ℝ → Jet ℝ)} {js : List (Jet (Jet ℝ))}
    {x : ℝ → Jet ℝ} {jx : Jet (Jet ℝ)}
    (hx : Mixed t x jx) (rows : List.Forall₂ (Mixed t) cs js) :
    Mixed t (fun v => (cs.map (· v)).foldr (fun c b => c + x v*b) (frozen 0))
      (js.foldr (fun c b => c + jx*b) (frozen (frozen 0))) := by
  induction rows with
  | nil => exact Mixed.constant t 0
  | cons h _ ih =>
    simp only [List.map_cons, List.foldr_cons]
    exact h.add (hx.mul ih)

theorem insBoundary (ha : AmpTracks t a ja) (hs : SourceTracks t s js)
    (hc : CoordinateTracks t (fun v => (s v).coords) js.coords)
    (pos : 0 < (a t).left) (hp : Pivots (a t).matrix) :
    Mixed t (fun v => (a v).insBoundary (s v)) (ja.insBoundary js) := by
  let u := Mixed.moving ha.left
  let z := ((Mixed.constant t Real.pi).mul u).powQ (1/3) (mul_pos Real.pi_pos pos)
  let c := fun i => Mixed.freeze (amplitude_coefficients hs hc i)
  let r := fun i => Mixed.freeze (ha.rho pos hp i)
  let pn := mixed_series z (.cons (c 0) (.cons (c 1) (.cons (c 2) (.cons (c 3)
    (.cons (c 4) (.cons (c 5) (.cons (c 6) .nil)))))))
  let tail := mixed_series z (.cons (r 0) (.cons (r 1) (.cons (r 2) .nil)))
  simp only [AmpInputs.insBoundary, series, Vector.toList_map]
  exact (u.powQ (-7/6) pos).mul (pn.add ((z.natPower 7).mul tail))

theorem ringBoundary (ha : AmpTracks t a ja)
    (hp : Tracks t (fun v => (a v).peak) ja.peak) (nw : (a t).width ≠ 0)
    (pos : 0 < (a t).peak) :
    Mixed t (fun v => (a v).ringBoundary) ja.ringBoundary :=
  ((Mixed.moving hp).powQ (-7/6) pos).mul (ha.ring_mixed hp nw (ha.height hp nw))

end AmpTracks

/-- Check all five normalized interpolation constraints of Table II. -/
theorem ampHermite_conditions (l m r d e : ℝ) :
    let c := ampHermite l m r d e
    c 0 = l ∧ c 0 + c 1/2 + c 2/4 + c 3/8 + c 4/16 = m ∧
    c 0 + c 1 + c 2 + c 3 + c 4 = r ∧ c 1 = d ∧
    c 1 + 2*c 2 + 3*c 3 + 4*c 4 = e := by
  have hq (n : Rat) : (q n : ℝ) = (n : ℝ) := rfl
  norm_num [ampHermite, hq]
  exact ⟨by ring, by ring, by ring⟩

private theorem ampHermite_tracks {l m r d e : ℝ → ℝ} {jl jm jr jd je : Jet ℝ}
    (hl : Tracks t l jl) (hm : Tracks t m jm) (hr : Tracks t r jr)
    (hd : Tracks t d jd) (he : Tracks t e je) (i : Fin 5) :
    Tracks t (fun v => ampHermite (l v) (m v) (r v) (d v) (e v) i)
      (ampHermite jl jm jr jd je i) := by
  let two := Tracks.constant t 2
  let c := (((Tracks.constant t 16).mul hm).sub
    ((Tracks.constant t 8).mul (hl.add hr))).sub (two.mul (hd.sub he))
  obtain ⟨i,hi⟩ := i
  interval_cases i
  · exact hl
  · exact hd
  · exact ((((Tracks.constant t 3).mul (hr.sub hl)).sub (two.mul hd)).sub he).add c
  · exact (((two.mul (hl.sub hr)).add hd).add he).sub (two.mul c)
  · exact c

theorem amp_tracks (hs : SourceTracks t s js)
    (hc : CoordinateTracks t (fun v => (s v).coords) js.coords)
    (ha : AmpTracks t a ja) (hd : AmpDomain (s t) (a t)) :
    FitTracks t (fun v => ampCalibration (s v) (a v)) (ampCalibration js ja) := by
  obtain ⟨pos, order, w, lo, hi, pivots, va, lin, rin⟩ := hd
  have peak := ha.peak lo hi
  intro key
  cases key with
  | ampLeft => exact ha.left
  | ampRight => exact peak
  | width => exact ha.width
  | lam => exact ha.gamma2
  | ringHeight => exact ha.height peak w.ne'
  | rho i => exact ha.rho pos pivots i
  | quartic i =>
    let h := peak.sub ha.left
    let left := (Mixed.constant t 1).div (ha.insBoundary hs hc pos pivots) lin
    let right := (Mixed.constant t 1).div (ha.ringBoundary peak w.ne' (pos.trans order)) rin
    let mid := (Tracks.constant t 1).div ha.va va
    exact ampHermite_tracks left.val mid right.val (h.mul left.slope) (h.mul right.slope) i
  | _ => exact Tracks.constant t 0

end
end XASProof
