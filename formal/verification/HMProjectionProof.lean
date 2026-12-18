import HMModeProof

namespace HMProof
open PhenomDAuthority PhenomHMCarrier PhenomProjectionProof PhenomSourceProof
open PhenomAssemblyProof PhenomPeakProof PhenomCyclicProof
open scoped Topology
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section
set_option maxHeartbeats 1600000
set_option maxRecDepth 3000

variable {t : ℝ} {p : ℝ → Physical ℝ} {jp : Physical D} {c : ℝ → Carrier ℝ} {jc : Carrier D}

private theorem term_tracks (e m : Int) (k : Nat) {i : Curve} {ji : D} (hi : Tracks t i ji) :
    Tracks t (fun x => wignerTerm e m (i x) k) (wignerTerm e m ji k) := by
  let c := (hi.divConst 2).cos
  let s := (hi.divConst 2).sin
  let fact (x : Int) := PhenomHMCarrier.factorial x.toNat
  let d := fact (e+2-k)*fact k*fact (m-2+k)*fact (e-m-k)
  let a : Rat := (if (m-2+(k:Int))%2 == 0 then 1 else -1) / (d : Rat)
  let first := c.natPower (2*e+2-m-2*(k:Int)).toNat
  let last := s.natPower (m-2+2*(k:Int)).toNat
  unfold wignerTerm
  dsimp only
  split
  · exact ((Tracks.constant t (q a)).mul first).mul last
  · exact Tracks.constant t 0

private theorem sum_tracks (e m : Int) (ks : List Nat) {i : Curve} {ji : D} (hi : Tracks t i ji) :
    Tracks t (fun x => wignerSum e m (i x) ks) (wignerSum e m ji ks) := by
  induction ks with
  | nil => exact Tracks.constant t 0
  | cons k ks rest => exact (term_tracks e m k hi).add rest

private theorem factorial_pos (n : Nat) : 0 < PhenomHMCarrier.factorial n := by
  suffices ∀ (ks : List Nat) (a : Nat), 0 < a → 0 < ks.foldl (fun b k => b*(k+1)) a from
    this _ _ (by decide)
  intro ks
  induction ks with
  | nil => exact fun _ h => h
  | cons k ks ih => exact fun a h => ih _ (Nat.mul_pos h (Nat.succ_pos k))

private theorem angular_pos (l : Multipole) (m : Int) : 0 < angularSquare l m := by
  unfold angularSquare
  apply div_pos _ (by norm_num)
  apply Nat.cast_pos.mpr
  repeat' first | apply Nat.mul_pos | exact factorial_pos _ | exact Nat.succ_pos _

theorem harmonic_tracks (l : Multipole) (m : Int) {i : Curve} {ji : D} (hi : Tracks t i ji)
    (pos : 0 < angularSquare l m) :
    Tracks t (fun x => harmonicValue l m (i x)) (harmonicValue l m ji) := by
  have hp : 0 < (q (angularSquare l m) : ℝ) := by
    change 0 < ((angularSquare l m : Rat) : ℝ)
    exact_mod_cast pos
  let norm := ((Tracks.constant t (q (angularSquare l m))).div
    (Tracks.constant t Real.pi) Real.pi_pos.ne').powQ (1/2) (div_pos hp Real.pi_pos)
  exact norm.mul (sum_tracks _ _ _ hi)

theorem angle_tracks (orbital spa : Bool) (l : Multipole) (hp : PhysicalTracks t p jp)
    (hc : CarrierTracks t c jc) :
    Tracks t (fun x => angle orbital spa (p x) (c x) l) (angle orbital spa jp jc l) := by
  let k := Tracks.constant t
  let m := k (q (l.order : Rat))
  let source := m.mul (hp.phase.add hp.az)
  let delay := (((k 2).mul (k Real.pi)).mul hp.freq).mul hp.time
  let weight := (m.divConst 2).sub (k 1)
  let correction := ((k 3).mul (k Real.pi)).divConst 4
  cases orbital <;> cases spa
  · exact (source.sub delay).add (weight.mul (hc.shift.add (k 0)))
  · exact (source.sub delay).add (weight.mul (hc.shift.add correction))
  · exact (source.sub delay).add (weight.mul ((k 0).add (k 0)))
  · exact (source.sub delay).add (weight.mul ((k 0).add correction))

def StrainTracks (t : ℝ) (z : ℝ → Strains ℝ) (j : Strains D) : Prop :=
  PairTracks t (fun x => (z x).1) j.1 ∧ PairTracks t (fun x => (z x).2) j.2

theorem project_tracks (orbital spa : Bool) (l : Multipole) (hp : PhysicalTracks t p jp)
    (hc : CarrierTracks t c jc) {z : ℝ → ℝ × ℝ} {jz : D × D} (hz : PairTracks t z jz) :
    StrainTracks t (fun x => projectMode orbital spa (p x) (c x) l (z x))
      (projectMode orbital spa jp jc l jz) := by
  have ha := angle_tracks orbital spa l hp hc
  have re := (ha.cos.mul hz.1).sub (ha.sin.mul hz.2)
  have im := (ha.cos.mul hz.2).add (ha.sin.mul hz.1)
  let sign := Tracks.constant t (q (if l.ell%2 == 0 then 1 else -1))
  have neg := sign.mul (harmonic_tracks l (-(l.order : Int)) hp.inc (angular_pos _ _))
  have pos := harmonic_tracks l l.order hp.inc (angular_pos _ _)
  let plus := (neg.add pos).divConst 2
  let cross := (neg.sub pos).divConst 2
  exact ⟨⟨plus.mul re, plus.mul im⟩, ⟨(cross.mul im).neg, cross.mul re⟩⟩

theorem add_tracks {z w : ℝ → Strains ℝ} {jz jw : Strains D} (hz : StrainTracks t z jz)
    (hw : StrainTracks t w jw) :
    StrainTracks t (fun x => addStrains (z x) (w x)) (addStrains jz jw) :=
  ⟨⟨hz.1.1.add hw.1.1, hz.1.2.add hw.1.2⟩, ⟨hz.2.1.add hw.2.1, hz.2.2.add hw.2.2⟩⟩

end
end HMProof
