import XASCalibrationDataProof
import XASJoinCalibrationProof
import XASSolveProof

/-! The three moving phase systems and their affine matching terms. All
regularity assumptions concern the unperturbed physical data. -/
namespace XASProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof PhenomMixedProof
open XASAuthority PhenomXASHMAuthority.XAS
attribute [local instance] PhenomProjectionProof.realScalar XASAuthority.ops
noncomputable section
set_option maxHeartbeats 1800000
set_option maxRecDepth 5000

structure PhaseFitDomain (l : Landmarks ℝ) : Prop where
  damp : l.damp ≠ 0
  start : 0 < l.start
  left : 0 < l.left
  right : 0 < l.right
  shift : 0 < l.rd-l.damp
  ins : ∀ i, 0 < l.insNode i
  ring : ∀ i, 0 < l.ringNode i
  mid : ∀ i, 0 < l.midNode i
  insPivot : Pivots l.insMatrix
  ringPivot : Pivots l.ringMatrix
  midPivot : Pivots l.midMatrix

variable {t : ℝ} {l : ℝ → Landmarks ℝ} {jl : Landmarks (Jet ℝ)}
  {p : ℝ → Samples ℝ} {jp : Samples (Jet ℝ)}
  {z : ℝ → Coordinates ℝ} {jz : Coordinates (Jet ℝ)}

namespace LandmarkTracks
theorem start (hl : LandmarkTracks t l jl) :
    Tracks t (fun v => (l v).start) jl.start :=
  (Tracks.constant t (q 0.6)).mul ((hl.rd.divConst 2).add hl.isco)

theorem span (hl : LandmarkTracks t l jl) :
    Tracks t (fun v => (l v).span) jl.span :=
  (Tracks.constant t (q 0.03)).mul (hl.start.sub hl.meco)

theorem left (hl : LandmarkTracks t l jl) :
    Tracks t (fun v => (l v).left) jl.left := hl.meco.sub hl.span

theorem right (hl : LandmarkTracks t l jl) :
    Tracks t (fun v => (l v).right) jl.right := hl.start.add (hl.span.divConst 2)

local macro "node_rules" : tactic =>
  `(tactic| repeat' first
    | assumption | exact Tracks.constant _ _
    | apply Tracks.divConst | apply Tracks.add | apply Tracks.sub | apply Tracks.mul)

theorem insNode (hl : LandmarkTracks t l jl) (i : Fin 4) :
    Tracks t (fun v => (l v).insNode i) (jl.insNode i) := by
  have h := hl.meco
  obtain ⟨i,hi⟩ := i
  interval_cases i <;> dsimp [Landmarks.insNode] <;> node_rules

theorem ringNode (hl : LandmarkTracks t l jl) (i : Fin 5) :
    Tracks t (fun v => (l v).ringNode i) (jl.ringNode i) := by
  have hs := hl.start
  have hr := hl.rd
  have hd := hl.damp
  have hx := (Tracks.constant t 2).powQ (-1/2) (by norm_num)
  obtain ⟨i,hi⟩ := i
  interval_cases i <;> dsimp [Landmarks.ringNode] <;> node_rules

theorem midNode (hl : LandmarkTracks t l jl) (i : Fin 5) :
    Tracks t (fun v => (l v).midNode i) (jl.midNode i) := by
  have ha := hl.left
  have hb := hl.right
  have hx := (Tracks.constant t 2).powQ (-1/2) (by norm_num)
  obtain ⟨i,hi⟩ := i
  interval_cases i <;> dsimp [Landmarks.midNode] <;> node_rules
end LandmarkTracks

local macro "target_rules" hp:ident : tactic =>
  `(tactic| repeat' first
    | assumption | exact $hp _ | exact Tracks.constant _ _
    | apply Tracks.divConst | apply Tracks.neg | apply Tracks.add | apply Tracks.sub | apply Tracks.mul)

theorem insFit_tracks (hl : LandmarkTracks t l jl) (hp : SampleTracks t p jp)
    (h : PhaseFitDomain (l t)) (i : Fin 4) :
    Tracks t (fun v => insFit (l v) (p v) i) (insFit jl jp i) := by
  have a : Tracks t (fun v => solve (l v).insMatrix (insTarget (p v)) i)
      (solve jl.insMatrix (insTarget jp) i) := by
    refine solve_tracks ?_ ?_ h.insPivot i
    · exact fun j k => (((hl.insNode j).powQ (1/3) (h.ins j)).natPower k.val)
    · rintro ⟨j,hj⟩
      interval_cases j <;> dsimp [insTarget] <;> target_rules hp
  let k := Tracks.constant t
  let d := (k 128).mul ((k Real.pi).powQ (5/3) Real.pi_pos)
  exact ((k 5).mul a).neg.div d (mul_ne_zero (by change (128 : ℝ) ≠ 0; norm_num)
    (Real.rpow_pos_of_pos Real.pi_pos _).ne')

theorem ringFit_tracks (hl : LandmarkTracks t l jl) (hp : SampleTracks t p jp)
    (h : PhaseFitDomain (l t)) (i : Fin 5) :
    Tracks t (fun v => solve (l v).ringMatrix (ringTarget (p v)) i)
      (solve jl.ringMatrix (ringTarget jp) i) := by
  refine solve_tracks ?_ ?_ h.ringPivot i
  · intro j k
    exact ringAt_tracks (c := fun _ => unitColumn k) (jc := unitColumn k) hl
      (fun _ => Tracks.constant _ _) (Tracks.constant t 1) (hl.ringNode j) h.damp
      zero_lt_one (h.ring j) 0
  · rintro ⟨j,hj⟩
    interval_cases j <;> dsimp [ringTarget] <;> target_rules hp

theorem midFit_tracks {c : ℝ → Five ℝ} {jc : Five (Jet ℝ)}
    {initial : ℝ → ℝ} {ji : Jet ℝ}
    (hl : LandmarkTracks t l jl) (hp : SampleTracks t p jp)
    (hc : ∀ i, Tracks t (fun v => c v i) (jc i)) (hi : Tracks t initial ji)
    (h : PhaseFitDomain (l t)) (i : Fin 5) :
    Tracks t (fun v => solve (l v).midMatrix (midTarget (l v) (p v) (c v) (initial v)) i)
      (solve jl.midMatrix (midTarget jl jp jc ji) i) := by
  refine solve_tracks ?_ ?_ h.midPivot i
  · exact fun j k => ((Tracks.constant t 1).div (hl.midNode j) (h.mid j).ne').natPower k.val
  · intro j
    let last := ringAt_tracks hl hc (Tracks.constant t 1) hl.start h.damp zero_lt_one h.start 0
    let fixed := midAt_tracks (c := fun _ _ => q 0) (jc := fun _ => q 0) hl
      (fun _ => Tracks.constant t 0) (hc 4) (Tracks.constant t 1) (hl.midNode j)
      h.damp zero_lt_one (h.mid j) 0
    unfold midTarget
    refine Tracks.sub ?_ fixed
    obtain ⟨j,hj⟩ := j
    interval_cases j <;> dsimp <;> target_rules hp

private theorem extra_tracks {a : ℝ → Fin 4 → ℝ} {ja : Fin 4 → Jet ℝ}
    {f : ℝ → ℝ} {jf : Jet ℝ} (ha : ∀ i, Tracks t (fun v => a v i) (ja i))
    (hf : Tracks t f jf) (pos : 0 < f t) :
    Tracks t (fun v => extraSlope (a v) (f v)) (extraSlope ja jf) := by
  let u := hf.powQ (1/3) pos
  exact (((ha 1).mul u).add ((ha 2).mul (u.natPower 2))).add ((ha 3).mul hf)

theorem sigma_tracks {a : ℝ → Fin 4 → ℝ} {ja : Fin 4 → Jet ℝ}
    {f e : ℝ → ℝ} {jf je : Jet ℝ} {pn : ℝ → Jet ℝ} {jn : Jet (Jet ℝ)}
    {m : ℝ → Vector ℝ 2} {jm : Vector (Jet ℝ) 2}
    (hf : Tracks t f jf) (he : Tracks t e je) (hn : Mixed t pn jn)
    (hm : ∀ i : Fin 2, Tracks t (fun v => (m v)[i.val]) jm[i.val])
    (ha : ∀ i, Tracks t (fun v => a v i) (ja i)) (pos : 0 < f t) (eta : 0 < e t) (i : Fin 5) :
    Tracks t (fun v => joinSigma (f v) (e v) (pn v) (m v) (a v) i)
      (joinSigma jf je jn jm ja i) := by
  let k := Tracks.constant t
  let u := hf.powQ (1/3) pos
  let linear := (he.mul ((hm 0).sub hn.slope)).sub (extra_tracks ha hf pos)
  let terms := ((linear.add (((k (q 0.75)).mul (ha 1)).mul u)).add
    (((k (q 0.6)).mul (ha 2)).mul (u.natPower 2))).add (((ha 3).mul hf).divConst 2)
  let fit := ((k 0).add (hf.mul terms)).div he eta.ne'
  let offset := he.mul (((hm 1).sub hn.val).sub fit)
  obtain ⟨i,hi⟩ := i
  interval_cases i
  · exact offset
  · exact linear
  · exact ha 1
  · exact ha 2
  · exact ha 3

theorem phaseFit_tracks (hz : CoordinateTracks t z jz) (hl : LandmarkTracks t l jl)
    (hp : SampleTracks t p jp) (eta : 0 < (z t).eta) (h : PhaseFitDomain (l t)) :
    FitTracks t (fun v => phaseCalibration (z v) (l v) (p v)) (phaseCalibration jz jl jp) := by
  let a := insFit_tracks hl hp h
  let c := ringFit_tracks hl hp h
  let pn := pnAt_tracks hz hl.left eta h.left
  let initial := ((hz.eta.mul pn.slope).add (a 0)).add (extra_tracks a hl.left h.left)
  let b := midFit_tracks hl hp c initial h
  let lo := midAt_tracks hl b (c 4) hz.eta hl.left h.damp eta h.left
  let hi := midAt_tracks hl b (c 4) hz.eta hl.right h.damp eta h.right
  let r := ringAt_tracks hl c hz.eta hl.right h.damp eta h.right
  let atShift := ringAt_tracks hl c hz.eta (hl.rd.sub hl.damp) h.damp eta h.shift 0
  let dt := (hi 0).sub (r 0)
  let dp := ((hi 1).sub (r 1)).sub (dt.mul hl.right)
  let shift := ((alignment_tracks hz).sub atShift).sub dt
  let sig := sigma_tracks hl.left hz.eta pn lo a h.left eta
  intro k
  cases k with
  | phaseLeft => exact hl.left
  | phaseRight => exact hl.right
  | rd => exact hl.rd
  | damp => exact hl.damp
  | dt => exact dt
  | dphi => exact dp
  | shift => exact shift
  | sigma i => exact sig i
  | mid i => exact b i
  | ring i => exact c i
  | _ => exact Tracks.constant t 0

end
end XASProof
