import XASPhaseCalibration
import PhenomMixedProof
import XASIntrinsicProof

/-! Moving phase joins in Pratten et al., arXiv:2001.11412v1, Sec. VII
and Appendix A. The PN frequency seed tracks both the moving value and
the frequency slope, including the logarithms and 4PN spin-orbit tail.
Ringdown and intermediate return their slopes and primitives explicitly. -/
namespace XASProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof PhenomMixedProof
open XASAuthority PhenomXASHMAuthority.XAS
attribute [local instance] PhenomProjectionProof.realScalar XASAuthority.ops
noncomputable section

set_option maxHeartbeats 2400000
set_option maxRecDepth 5000

structure LandmarkTracks (t : ℝ) (l : ℝ → Landmarks ℝ) (jl : Landmarks (Jet ℝ)) : Prop where
  meco : Tracks t (fun v => (l v).meco) jl.meco
  isco : Tracks t (fun v => (l v).isco) jl.isco
  rd : Tracks t (fun v => (l v).rd) jl.rd
  damp : Tracks t (fun v => (l v).damp) jl.damp

variable {t : ℝ} {z : ℝ → Coordinates ℝ} {jz : Coordinates (Jet ℝ)}
  {u : ℝ → ℝ} {ju : Jet ℝ}

local macro "track_phase_pn" hc:ident : tactic =>
  `(tactic| repeat' first
    | exact Mixed.freeze ($hc).eta | exact Mixed.freeze ($hc).delta
    | exact Mixed.freeze ($hc).chiS | exact Mixed.freeze ($hc).chiA
    | assumption | exact Mixed.constant _ _
    | apply Mixed.divConst | apply Mixed.natPower | apply Mixed.neg
    | apply Mixed.add | apply Mixed.sub | apply Mixed.mul)

private def pnCoeffs {A : Type} [Scalar A] (c : Coordinates A) (f : A) :=
  let d := liftCoordinates c
  PhenomXASHMAuthority.XAS.phasePNCoefficients (Mixed.unit f) d.eta d.delta d.chiS d.chiA

private theorem pnCoeffs_tracks (hc : CoordinateTracks t z jz)
    (hu : Tracks t u ju) (pos : 0 < u t) (i : Fin 8) :
    Mixed t (fun v => (pnCoeffs (z v) (u v))[i.val]) (pnCoeffs jz ju)[i.val] := by
  have hlog := ((Mixed.constant t Real.pi).mul (Mixed.moving hu)).log (mul_pos Real.pi_pos pos).ne'
  have htwo := (Mixed.constant t 2).log (by change (2 : ℝ) ≠ 0; norm_num)
  obtain ⟨i,hi⟩ := i
  interval_cases i <;> dsimp [pnCoeffs, PhenomXASHMAuthority.XAS.phasePNCoefficients] <;>
    track_phase_pn hc

private theorem mixed_horner {cs : List (ℝ → Jet ℝ)} {js : List (Jet (Jet ℝ))}
    {x : ℝ → Jet ℝ} {jx : Jet (Jet ℝ)}
    (hx : Mixed t x jx) (rows : List.Forall₂ (Mixed t) cs js) :
    Mixed t (fun v => (cs.map (· v)).foldr (fun c b => c + x v*b) (frozen 0))
      (js.foldr (fun c b => c + jx*b) (frozen (frozen 0))) := by
  induction rows with
  | nil => exact Mixed.constant t 0
  | cons h _ ih =>
    simp only [List.map_cons, List.foldr_cons]
    exact h.add (hx.mul ih)

theorem pnAt_tracks (hc : CoordinateTracks t z jz) (hu : Tracks t u ju)
    (eta : 0 < (z t).eta) (pos : 0 < u t) :
    Mixed t (fun v => pnAt (z v) (u v)) (pnAt jz ju) := by
  let k := Mixed.constant t
  let pu := (k Real.pi).mul (Mixed.moving hu)
  have hlog := pu.log (mul_pos Real.pi_pos pos).ne'
  let root := pu.powQ (1/3) (mul_pos Real.pi_pos pos)
  let c := pnCoeffs_tracks hc hu pos
  let p := mixed_horner root (.cons (c 0) (.cons (c 1) (.cons (c 2) (.cons (c 3)
    (.cons (c 4) (.cons (c 5) (.cons (c 6) (.cons (c 7) .nil))))))))
  let den := (k 128).mul (Mixed.freeze hc.eta)
  have nz : 128 * (z t).eta ≠ 0 := by positivity
  have nz' : natPower (Scalar.powQ (Real.pi * u t) (1/3)) 5 ≠ 0 := by
    rw [Tracks.natPower_real]
    exact pow_ne_zero _ (Real.rpow_pos_of_pos (mul_pos Real.pi_pos pos) _).ne'
  let pn := (((k 3).mul p).div (den.mul (root.natPower 5)) (mul_ne_zero nz nz')).sub
    ((k Real.pi).divConst 4)
  unfold pnAt
  apply Mixed.add pn
  unfold spinTail
  apply Mixed.div _ den nz
  track_phase_pn hc

variable {l : ℝ → Landmarks ℝ} {jl : Landmarks (Jet ℝ)}
  {c : ℝ → Five ℝ} {jc : Five (Jet ℝ)} {e : ℝ → ℝ} {je : Jet ℝ}

private theorem lorentz_ne {d : ℝ} (hd : d ≠ 0) (x : ℝ) :
    natPower d 2 * (1 + natPower x 2) ≠ 0 := by
  rw [Tracks.natPower_real, Tracks.natPower_real]
  exact mul_ne_zero (pow_ne_zero 2 hd) (by positivity)

private theorem freq_ne (pos : 0 < u t) (i : Nat) :
    natPower (u t) i ≠ 0 := by
  rw [Tracks.natPower_real]
  exact (pow_pos pos i).ne'

private theorem scaled_freq_ne (pos : 0 < u t) (a : Rat) (ha : 0 < (a : ℝ)) (i : Nat) :
    (a : ℝ) * natPower (u t) i ≠ 0 := mul_ne_zero ha.ne' (freq_ne pos i)

theorem ringAt_tracks (hl : LandmarkTracks t l jl)
    (hc : ∀ i, Tracks t (fun v => c v i) (jc i)) (he : Tracks t e je)
    (hu : Tracks t u ju) (hd : (l t).damp ≠ 0) (eta : 0 < e t) (pos : 0 < u t) (i : Fin 2) :
    Tracks t (fun v => (ringAt (l v) (c v) (e v) (u v))[i.val]) (ringAt jl jc je ju)[i.val] := by
  let k := Tracks.constant t
  let x := (hu.sub hl.rd).div hl.damp hd
  let h := (hc 4).mul (k 1)
  obtain ⟨i,hi⟩ := i
  interval_cases i
  · let base := ((hc 0).add ((hc 1).mul (hu.powQ (-1/3) pos))).add
      ((hc 2).div (hu.natPower 2) (freq_ne pos 2))
    let den := (hl.damp.natPower 2).mul ((k 1).add (x.natPower 2))
    exact ((base.add ((hc 3).div (hu.natPower 4) (freq_ne pos 4))).add
      (h.div den (lorentz_ne hd _))).div he eta.ne'
  · let base := (((hc 0).mul hu).add (((k ((1.5 : Rat) : ℝ)).mul (hc 1)).mul
      (hu.powQ (2/3) pos))).sub ((hc 2).div hu pos.ne')
    let three := (k ((3.0 : Rat) : ℝ)).mul (hu.natPower 3)
    exact ((base.sub ((hc 3).div three (scaled_freq_ne pos 3.0 (by norm_num) 3))).add
      ((h.div hl.damp hd).mul x.atan)).div he eta.ne'

theorem midAt_tracks {ca : ℝ → ℝ} {jca : Jet ℝ} (hl : LandmarkTracks t l jl)
    (hc : ∀ i, Tracks t (fun v => c v i) (jc i)) (hca : Tracks t ca jca) (he : Tracks t e je)
    (hu : Tracks t u ju) (hd : (l t).damp ≠ 0) (eta : 0 < e t) (pos : 0 < u t) (i : Fin 2) :
    Tracks t (fun v => (midAt (l v) (c v) (ca v) (e v) (u v))[i.val])
      (midAt jl jc jca je ju)[i.val] := by
  let k := Tracks.constant t
  let x := (hu.sub hl.rd).div ((k 2).mul hl.damp) (mul_ne_zero (by norm_num) hd)
  obtain ⟨i,hi⟩ := i
  interval_cases i
  · let p := horner ((k 1).div hu pos.ne') (.cons (hc 0) (.cons (hc 1) (.cons (hc 2)
      (.cons (hc 3) (.cons (hc 4) .nil)))))
    let den := (hl.damp.natPower 2).mul ((k 1).add (x.natPower 2))
    exact (p.add (((k 1).mul hca).div den (lorentz_ne hd _))).div he eta.ne'
  · let two := (k ((2.0 : Rat) : ℝ)).mul (hu.natPower 2)
    let three := (k ((3.0 : Rat) : ℝ)).mul (hu.natPower 3)
    let base := ((((hc 0).mul hu).add ((hc 1).mul (hu.log pos.ne'))).sub
      ((hc 2).div hu pos.ne')).sub ((hc 3).div two (scaled_freq_ne pos 2.0 (by norm_num) 2))
    exact ((base.sub ((hc 4).div three (scaled_freq_ne pos 3.0 (by norm_num) 3))).add
      (((((k 1).mul (k 2)).mul hca).div hl.damp hd).mul x.atan)).div he eta.ne'

end
end XASProof
