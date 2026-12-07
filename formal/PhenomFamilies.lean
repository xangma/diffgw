import Std

open Lean.Grind

namespace PhenomFamilies

def quarticValue {K : Type} [Field K] (t a b c d e : K) : K :=
  a + t * (b + t * (c + t * (d + t * e)))

/- Khan et al., https://arxiv.org/pdf/1508.07253v2, Eqs. (21)–(26), Table II.
   Coefficients are in ascending powers of t=(f-f₁)/(f₃-f₁). The input
   slopes are with respect to f, so endpoint slopes in t acquire width h. -/
def PhenomDQuartic {K : Type} [Field K]
    (h v₁ v₂ v₃ d₁ d₃ a b c d e : K) : Prop :=
  a = v₁ ∧ a + b/2 + c/4 + d/8 + e/16 = v₂ ∧ a + b + c + d + e = v₃ ∧
    b = h*d₁ ∧ b + 2*c + 3*d + 4*e = h*d₃

/- Khan et al., https://arxiv.org/pdf/1508.07253v2, p. 9 Eqs. (14), (16),
   p. 14 Eq. (35) [HTML (37)] and its adjacent C¹ and frequency conditions.
   The branch equations use β for intermediate and α for merger-ringdown.
   At frequency u=Mf, g and r are the non-affine intermediate and ringdown numerators.
   Primes are derivatives in u under the same intrinsic phase convention. -/
def PhenomDPhaseJoins {K : Type} [Field K]
    (η rd u f₁ f₂ ins₁ ins₁' g₁ g₁' g₂ g₂' r₂ r₂' g r β₀ β₁ α₀ α₁ middle ring : K) : Prop :=
  f₁ = 9/500 ∧ 2*f₂ = rd ∧
    ins₁ = (β₀ + β₁*f₁ + g₁)/η ∧ ins₁' = (β₁ + g₁')/η ∧
    (β₀ + β₁*f₂ + g₂)/η = (α₀ + α₁*f₂ + r₂)/η ∧
    (β₁ + g₂')/η = (α₁ + r₂')/η ∧
    middle = (β₀ + β₁*u + g)/η ∧ ring = (α₀ + α₁*u + r)/η

/- London et al., https://arxiv.org/pdf/1708.00404v4, pp. 2–3, Eqs. (5), (8).
   Joining the SPA and QNM anchors gives the barycentric relation in the
   middle branch. Above ringdown, amplitude preserves the frequency difference;
   the PhenomD phase prescription preserves the frequency ratio. -/
def PhenomHMMaps {K : Type} [Field K]
    (f f₀ r q m low mid highAmp lowPhase midPhase highPhase : K) : Prop :=
  m*low = 2*f ∧
    m*(r-f₀)*mid = (r-f)*(2*f₀) + (f-f₀)*(m*q) ∧
    lowPhase = low ∧ midPhase = mid ∧
    highAmp - q = f - r ∧ r*highPhase = q*f

/- Pratten et al., https://arxiv.org/pdf/2001.11412v1, Sec. VII.B–C,
   Eqs. (7.6), (7.12) [HTML (90), (96)] give the derivative ansätze.
   The reference joins these primitives by adding slope*f + intercept to the
   ringdown branch. Match the supplied values and frequency derivatives. -/
def PhenomXASJoin {K : Type} [Field K]
    (f left leftSlope right rightSlope slope intercept : K) : Prop :=
  right + slope*f + intercept = left ∧ rightSlope + slope = leftSlope

/- Pratten et al., https://arxiv.org/pdf/2001.11412v1, pp. 11–12, Eqs. (6.2),
   (6.6)–(6.18) [HTML (67), (71)–(83)], Tables I and II. For the quartic we use
   Table II's three nodes. The right node is f₄ in (6.16) and f₃ in (6.18).
   Paper N=K f^(-7/6) has N'=-7N/(6f). The project sets N=K, N'=0 for its
   carrier variant, compared against the pinned LALSimulation 5.3.1 binary
   in tests/test_imrphenomxas_math_reference.py.
   For physical A=N/P, require A*P=N at each node. Differentiating in Mf
   gives h*A'*P + A*P_t = h*N' at the endpoints, where h=f₃-f₁. -/
def XASQuarticData {K : Type} [Field K]
    (h a₁ a₂ a₃ da₁ da₃ n₁ n₂ n₃ dn₁ dn₃ c₀ c₁ c₂ c₃ c₄ : K) : Prop :=
  let p₃ := c₀ + c₁ + c₂ + c₃ + c₄
  a₁*c₀ = n₁ ∧ a₂*quarticValue (1/2) c₀ c₁ c₂ c₃ c₄ = n₂ ∧ a₃*p₃ = n₃ ∧
    h*da₁*c₀ + a₁*c₁ = h*dn₁ ∧
    h*da₃*p₃ + a₃*(c₁ + 2*c₂ + 3*c₃ + 4*c₄) = h*dn₃

def XASPaperQuarticData {K : Type} [Field K]
    (lo h k a b c da dc w₁ w₂ w₃ c₀ c₁ c₂ c₃ c₄ : K) : Prop :=
  XASQuarticData h a b c da dc (k*w₁) (k*w₂) (k*w₃)
    (-7*k*w₁/(6*lo)) (-7*k*w₃/(6*(lo+h))) c₀ c₁ c₂ c₃ c₄

def XASCarrierQuarticData {K : Type} [Field K]
    (h k a b c da dc c₀ c₁ c₂ c₃ c₄ : K) : Prop :=
  XASQuarticData h a b c da dc k k k 0 0 c₀ c₁ c₂ c₃ c₄

/- PDF Eqs. (6.2), (6.6), (6.7) at positive physical frequency f=r⁶.
   The project applies constant normalization to its quartic carrier. -/
def XASAmplitudeNumerators {K : Type} [Field K]
    (r k p₄ p₅ paper carrier fifth : K) : Prop :=
  paper*p₄*r^7 = k ∧ carrier*p₄ = k ∧ fifth*p₅*r^7 = k

/- Eq. (6.7), Table I and (6.8)–(6.13). The inner normalized frequencies u,v
   are supplied independently. Write yᵢ=P(tᵢ), d₁=P_t(0), d₄=P_t(1). Since
   A=N/P, these span all physical node values Aᵢ=Nᵢ/yᵢ and endpoint slopes
   A'ᵢ=N'ᵢ/yᵢ-Aᵢ*dᵢ/(h*yᵢ) for positive N,y and ordered frequencies. -/
def XASQuinticData {K : Type} [Field K]
    (u v y₁ y₂ y₃ y₄ d₁ d₄ c₀ c₁ c₂ c₃ c₄ c₅ : K) : Prop :=
  let p (t : K) := quarticValue t c₀ c₁ c₂ c₃ c₄ + c₅*t^5
  c₀ = y₁ ∧ p u = y₂ ∧ p v = y₃ ∧ p 1 = y₄ ∧
    c₁ = d₁ ∧ c₁ + 2*c₂ + 3*c₃ + 4*c₄ + 5*c₅ = d₄

theorem quinticData_of_scaled {K : Type} [Field K] [IsCharP K 0]
    (u v y₁ y₂ y₃ y₄ d₁ d₄ c₀ c₁ c₂ c₃ c₄ c₅ scale : K) (regular : scale ≠ 0)
    (scaled : XASQuinticData u v (scale*y₁) (scale*y₂) (scale*y₃) (scale*y₄)
      (scale*d₁) (scale*d₄) c₀ c₁ c₂ c₃ c₄ c₅) :
    XASQuinticData u v y₁ y₂ y₃ y₄ d₁ d₄
      (c₀/scale) (c₁/scale) (c₂/scale) (c₃/scale) (c₄/scale) (c₅/scale) := by
  unfold XASQuinticData quarticValue at *
  grind

end PhenomFamilies
