import XASAuthority
import PhenomPhysicalProof
import Mathlib.Tactic.IntervalCases

/-! Pratten et al. (arXiv:2001.11412v1), App. A and Secs. VI–VII.
Differentiate the PN coefficients including their frequency logarithms,
body spins, mass ratio and spin-tail term. -/
namespace XASProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof PhenomPhysicalProof
open XASAuthority PhenomXASHMAuthority.XAS
attribute [local instance] PhenomProjectionProof.realScalar XASAuthority.ops
open scoped Topology
noncomputable section

set_option maxHeartbeats 2400000
set_option maxRecDepth 5000

def FitTracks (t : ℝ) (p : ℝ → Fits ℝ) (jp : Fits (Jet ℝ)) : Prop :=
  ∀ k, Tracks t (fun v => p v k) (jp k)

variable {t : ℝ} {s : ℝ → Source ℝ} {js : Source (Jet ℝ)}
  {p : ℝ → Fits ℝ} {jp : Fits (Jet ℝ)} {u : ℝ → ℝ} {ju : Jet ℝ}

/-- The argument and all coefficients may move together. -/
theorem horner {cs : List (ℝ → ℝ)} {js : List (Jet ℝ)}
    (hu : Tracks t u ju) (rows : List.Forall₂ (Tracks t) cs js) :
    Tracks t (fun v => (cs.map (· v)).foldr (fun a b => a+u v*b) 0)
      (js.foldr (fun a b => a+ju*b) (frozen 0)) := by
  induction rows with
  | nil => exact Tracks.constant t 0
  | cons h _ ih =>
    simp only [List.map_cons, List.foldr_cons]
    exact h.add (hu.mul ih)

theorem five_series (hp : FitTracks t p jp) (k : Fin 5 → Key) (hu : Tracks t u ju) :
    Tracks t (fun v => series (u v) (five (p v) k)) (series ju (five jp k)) := by
  exact horner hu (.cons (hp (k 0)) (.cons (hp (k 1)) (.cons (hp (k 2))
    (.cons (hp (k 3)) (.cons (hp (k 4)) .nil)))))

macro "xas_track_coeffs" hs:ident hc:ident : tactic =>
  `(tactic| repeat' first
    | exact ($hs).chi1 | exact ($hs).chi2 | exact ($hc).eta | exact ($hc).delta
    | exact ($hc).chiS | exact ($hc).chiA
    | assumption | exact Tracks.constant _ _
    | apply Tracks.divConst | apply Tracks.natPower | apply Tracks.neg
    | apply Tracks.add | apply Tracks.sub | apply Tracks.mul)

theorem amplitude_coefficients (hs : SourceTracks t s js)
    (hc : CoordinateTracks t (fun v => (s v).coords) js.coords) (i : Fin 7) :
    Tracks t (fun v => (ampPNCoefficients (s v).coords.eta (s v).coords.delta
      (s v).chi1 (s v).chi2)[i.val])
      (ampPNCoefficients js.coords.eta js.coords.delta js.chi1 js.chi2)[i.val] := by
  obtain ⟨i,hi⟩ := i
  interval_cases i <;> dsimp [ampPNCoefficients] <;> xas_track_coeffs hs hc

theorem inspiral_shape (hs : SourceTracks t s js)
    (hc : CoordinateTracks t (fun v => (s v).coords) js.coords)
    (hu : Tracks t u ju) (pos : 0 < u t) (hp : FitTracks t p jp) :
    Tracks t (fun v => ampPseudoPN (u v) (s v).coords.eta (s v).coords.delta
      (s v).chi1 (s v).chi2 #v[p v (.rho 0),p v (.rho 1),p v (.rho 2)])
      (ampPseudoPN ju js.coords.eta js.coords.delta js.chi1 js.chi2
        #v[jp (.rho 0),jp (.rho 1),jp (.rho 2)]) := by
  let z := ((Tracks.constant t Real.pi).mul hu).powQ (1/3) (mul_pos Real.pi_pos pos)
  let c := amplitude_coefficients hs hc
  let a := horner z (.cons (c 0) (.cons (c 1) (.cons (c 2) (.cons (c 3)
    (.cons (c 4) (.cons (c 5) (.cons (c 6) .nil)))))))
  let b := horner z (.cons (hp (.rho 0)) (.cons (hp (.rho 1)) (.cons (hp (.rho 2)) .nil)))
  exact a.add ((z.natPower 7).mul b)

theorem phase_coefficients (_hs : SourceTracks t s js)
    (hc : CoordinateTracks t (fun v => (s v).coords) js.coords)
    (hu : Tracks t u ju) (pos : 0 < u t) (i : Fin 8) :
    Tracks t (fun v => (PhenomXASHMAuthority.XAS.phasePNCoefficients (u v)
      (s v).coords.eta (s v).coords.delta (s v).coords.chiS (s v).coords.chiA)[i.val])
      (PhenomXASHMAuthority.XAS.phasePNCoefficients ju js.coords.eta js.coords.delta
        js.coords.chiS js.coords.chiA)[i.val] := by
  have hlog := ((Tracks.constant t Real.pi).mul hu).log (mul_pos Real.pi_pos pos).ne'
  have htwo := (Tracks.constant t 2).log (by norm_num)
  obtain ⟨i,hi⟩ := i
  interval_cases i <;> dsimp [PhenomXASHMAuthority.XAS.phasePNCoefficients] <;> xas_track_coeffs _hs hc

end
end XASProof
