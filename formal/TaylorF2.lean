import Std

open Lean.Grind
namespace TaylorF2

/- Nonspinning TaylorF2, tf2.ns35.phi2.v1. Buonanno et al., arXiv:0907.0700v1,
   Eqs. (3.1–3.3, 3.14). The stationary-phase and energy-balance laws give
   d/dv ((dΨ/dv)/(6v²)) = -E'/flux. For a phase term v^n, the two derivatives
   supply n*(n-3). At 1PN the balance side has relative coefficient 2E₂-F₂.
   This specification starts at that coefficient equation. -/
def curvatureFactor {K : Type} [Field K] (n : K) : K := n * (n - 3)

def Matches1PN {K : Type} [Field K] (eta phi2 : K) : Prop :=
  let energy2 := -(3 / 4 + eta / 12)
  let flux2 := -(1247 / 336 + 35 * eta / 12)
  curvatureFactor (-3 : K) * phi2 =
    curvatureFactor (-5 : K) * (2 * energy2 - flux2)

theorem phi2_unique {K : Type} [Field K] [IsCharP K 0] {eta a b : K}
    (ha : Matches1PN eta a) (hb : Matches1PN eta b) : a = b := by
  unfold Matches1PN curvatureFactor at ha hb
  grind

end TaylorF2
