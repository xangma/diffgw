import XASSurfaces
import XASIntrinsicProof

/-! Real derivatives of externally supplied XAS parameter and QNM fit trees. -/
namespace XASProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof XASAuthority
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

def SurfaceValid (x : SurfaceArg → ℝ) : SurfaceExpr → Prop
  | .literal _ | .arg _ => True
  | .neg a | .pow a _ => SurfaceValid x a
  | .add a b | .sub a b | .mul a b => SurfaceValid x a ∧ SurfaceValid x b
  | .div a b => SurfaceValid x a ∧ SurfaceValid x b ∧ evalSurface x b ≠ 0
  | .sqrt a => SurfaceValid x a ∧ 0 < evalSurface x a

structure SurfaceDomain (rows : SurfaceTable) (s : Source ℝ) : Prop where
  pn : 1 - 76 * s.coords.eta / 113 ≠ 0
  valid : ∀ k, SurfaceValid (surfaceVars s (rowSpin rows s k)) (rows k).2

variable {t : ℝ} {s : ℝ → Source ℝ} {js : Source (Jet ℝ)}

theorem evalSurface_tracks {x : ℝ → SurfaceArg → ℝ} {jx : SurfaceArg → Jet ℝ}
    (hx : ∀ i, Tracks t (fun v => x v i) (jx i))
    (e : SurfaceExpr) (hd : SurfaceValid (x t) e) :
    Tracks t (fun v => evalSurface (x v) e) (evalSurface jx e) := by
  induction e with
  | literal r => exact Tracks.constant t (q r)
  | arg i => exact hx i
  | neg a ha => exact (ha hd).neg
  | add a b ha hb => exact (ha hd.1).add (hb hd.2)
  | sub a b ha hb => exact (ha hd.1).sub (hb hd.2)
  | mul a b ha hb => exact (ha hd.1).mul (hb hd.2)
  | div a b ha hb => exact (ha hd.1).div (hb hd.2.1) hd.2.2
  | pow a n ha => exact (ha hd).natPower n
  | sqrt a ha => exact (ha hd.1).powQ (1/2) hd.2

theorem surfaceVars_tracks (hs : SourceTracks t s js)
    (hc : CoordinateTracks t (fun v => (s v).coords) js.coords)
    {z : ℝ → ℝ} {jz : Jet ℝ} (hz : Tracks t z jz) (i : SurfaceArg) :
    Tracks t (fun v => surfaceVars (s v) (z v) i) (surfaceVars js jz i) := by
  cases i with
  | eta => exact hc.eta
  | delta => exact hc.delta
  | m1 => exact ((Tracks.constant t 1).add hc.delta).divConst 2
  | m2 => exact ((Tracks.constant t 1).sub hc.delta).divConst 2
  | chi1 => exact hs.chi1
  | chi2 => exact hs.chi2
  | spin => exact hz

theorem surfaceSpin_tracks (hc : CoordinateTracks t (fun v => (s v).coords) js.coords)
    (hp : 1 - 76 * (s t).coords.eta / 113 ≠ 0) (kind : SpinKind) :
    Tracks t (fun v => surfaceSpin (s v) kind) (surfaceSpin js kind) := by
  cases kind with
  | sTotR => exact hc.spinHat
  | chiPNhat =>
    exact hc.chiPN.div ((Tracks.constant t 1).sub
      (((Tracks.constant t 76).mul hc.eta).divConst 113)) hp

/-- From source masses and spins through all moving fit arguments, including
the final-spin input to the two QNM rows. Assumes fixed external trees. -/
theorem surfaces_tracks (rows : SurfaceTable) (hs : SourceTracks t s js)
    (hc : CoordinateTracks t (fun v => (s v).coords) js.coords)
    (hd : SurfaceDomain rows (s t)) (k : Sample) :
    Tracks t (fun v => surfaces rows (s v) k) (surfaces rows js k) := by
  have spin := surfaceSpin_tracks hc hd.pn
  have final := evalSurface_tracks
    (surfaceVars_tracks hs hc (spin (rows .final_spin).1))
    (rows .final_spin).2 (hd.valid .final_spin)
  have hrow : Tracks t (fun v => rowSpin rows (s v) k) (rowSpin rows js k) := by
    cases k <;> first | exact final | exact spin _
  exact evalSurface_tracks (surfaceVars_tracks hs hc hrow) (rows k).2 (hd.valid k)

end
end XASProof
