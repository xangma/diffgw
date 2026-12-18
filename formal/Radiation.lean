import Std

open Lean.Grind
namespace Radiation

variable {K : Type} [Field K]

/- Exact SI c and the numerical value of G adopted from CODATA 2018. -/
section
variable {S : Type} [∀ n : Nat, OfNat S n] [Add S] [Sub S] [Mul S] [Div S] [HPow S Nat S]
def lightSpeed : S := 299792458
def gravitationalConstant : S := 66743 / 10^15
abbrev helicityNumerator (h c fp fx cp sp : S) :=
  h*((1+c)^2*(fp*cp + fx*sp) + (1-c)^2*(fp*cp - fx*sp))
abbrev triaxialNumerator (f inertiaDifference pi : S) :=
  gravitationalConstant * inertiaDifference * (2*pi*f)^2
abbrev memoryNumerator (distance flux x : S) :=
  distance*flux*(120*(1-x^2) + (1-x^2)*(7*x^2-1))

/-- Intrinsic phase integral in GW cycles, through the second frequency
    derivative at the reference epoch. JKS gr-qc/9804014v1, Eq. (14). -/
def cycles (t f fd fdd : S) : S := f*t + fd*t^2/2 + fdd*t^3/6

/-- Evaluate the intrinsic cubic at the geometrically delayed time. -/
def barycentricPhase (t delay f fd fdd origin pi : S) : S :=
  origin + 2*pi*cycles (t+delay) f fd fdd

/-- JKS Eqs. (14), (131). The delay multiplies the instantaneous
    GW frequency at the undelayed time. -/
def jksPhase (t delay f fd fdd origin pi : S) : S :=
  origin + 2*pi*(cycles t f fd fdd + delay*(f + fd*t + fdd*t^2/2))
end

/- Ruiz et al., arXiv:0707.4654v3 Eq. (2.8). A unit-normalized decaying mode
   contributes |A|²(λ²+ω²) exp(-2λt) to the flux. Its time integral is
   |A|²(λ²+ω²)/(2λ). The condition below is for one angular mode. -/
def modeEnergy (amplitudeSquared distance decay omega pi energy mass : K) : Prop :=
  amplitudeSquared * distance^2 * (decay^2 + omega^2) = 32 * pi * energy * mass * decay

/- For the real part of a causal damped mode, the oscillator's Laplace
   denominator is s²+ω². Its initial displacement and velocity determine
   the numerator. Time translation and overall amplitude factor out. -/
def oscillatorResponse (response s omega i projection mirror : K) : Prop :=
  2 * response * (s^2 + omega^2) =
    (projection + mirror) * s + i * omega * (projection - mirror)

def firstOrderDelay (phase t delay f fd fdd origin pi : K) : Prop :=
  barycentricPhase t delay f fd fdd origin pi - phase =
    2*pi*(delay^2*(fd+fdd*t)/2 + delay^3*fdd/6)

/-- Exact difference between the two exported timing conventions. -/
theorem jksPhase_remainder [IsCharP K 0] (t delay f fd fdd origin pi : K) :
    firstOrderDelay (jksPhase t delay f fd fdd origin pi) t delay f fd fdd origin pi := by
  unfold firstOrderDelay barycentricPhase jksPhase cycles
  grind

/- Circular polarizations reproduce JKS Eqs. (19–22) for a triaxial source. -/
def helicityResponse (strain h c fp fx cp sp : K) : Prop :=
  4*strain = helicityNumerator h c fp fx cp sp

/- JKS Eqs. (23–24), with GW frequency twice the principal-axis rotation
   frequency and Izz * ellipticity = I1 - I2. -/
def triaxialAmplitude (strain f distance inertiaDifference pi : K) : Prop :=
  strain * distance * lightSpeed^4 = triaxialNumerator f inertiaDifference pi

/- Favata, arXiv:1003.3486v1 Eq. (21), resolved into the unnormalized
   spin-weight -2, m=0 quadrupole and hexadecapole angular polynomials. -/
def memoryMultipoles (strain distance flux x pi c : K) : Prop :=
  1344*pi*c*strain = memoryNumerator distance flux x

/- Project Favata Eq. (21) on spin -2 Y20 with the unit normalization of
   Talbot et al., 1807.00990v2 Eqs. (1–9). The azimuth integrates to 2π.
   An antiderivative of (1-x²)^2 (17+x²) is evaluated at cos(iota)=±1.
   For r=sqrt(30/π), the Y20 normalization sqrt(15/(32π)) is r/8. -/
def memory20Projection (coefficient r : K) : Prop :=
  let primitive := fun (x : K) => 17*x - 11*x^3 + 3*x^5 + x^7/7
  96*coefficient = (r/8) * (primitive 1 - primitive (-1))

/- Peters, Phys. Rev. 136 B1224 Eqs. (5.6–5.7). With p=a(1-e²), the
   chain rule combines both secular rates. root is sqrt(1-e²). -/
def petersChangeOfVariable (dp de m mu p e root : K) : Prop :=
  let aFactor := 1 + (73/24)*e^2 + (37/96)*e^4
  let eFactor := 1 + (121/304)*e^2
  dp*m^2*p^3 = mu*root*(-(64/5)*aFactor + (608/15)*e^2*eFactor) ∧
  de*m^2*p^4 = -(304/15)*mu*e*root^3*eFactor

/- Barack & Cutler, gr-qc/0310125 Eqs. (7–10). For the circular n=2
   quadrupole, rotate twice the orbital phase by twice the periapsis angle. -/
def circularQuadrupole (hp hc amp u d cp sp cg sg : K) : Prop :=
  d*hp = 2*amp*(1+u^2)*(cg*cp - sg*sp) ∧
  d*hc = -(4*amp*u)*(sg*cp + cg*sp)

/- Barack & Cutler, Eqs. (6), (7), (10). The trace, difference and shear
   of the transverse quadrupole each have their own Fourier coefficient.
   jm2 ... jp2 denote J_{n-2}(ne) ... J_{n+2}(ne); cp,sp are the nth
   phase quadratures and cg,sg are the twice-periapsis quadratures. -/
def eccentricQuadrupole (hp hc n e root amp u d jm2 jm1 j0 jp1 jp2 cp sp cg sg : K) : Prop :=
  let difference := -amp*cp*(n*(jm2-jp2+2*e*(jp1-jm1)) + 2*j0)
  let shear := -amp*n*root*sp*(jm2+jp2-2*j0)
  let trace := 2*amp*cp*j0
  d*hp = (1-u^2)*trace - (1+u^2)*(cg*difference-sg*shear) ∧
  d*hc = 2*u*(sg*difference+cg*shear)

/- Yunes & Pretorius, arXiv:0909.3328v2 Eqs. (1), (43), (52), use
   u=π𝓜f in geometrized units. The SI decimal conversions here are the
   declared project convention from src/diffgw_core/constants.py (MIT,
   revision 973399a5), independently of the optional symbolic reference.
   CODATA 2018 supplies G and c. The solar mass and Mpc decimals are rounded. -/
def solarSeconds : K := gravitationalConstant * (19884098706980507 * 10^14) / lightSpeed^3
def metresPerMpc : K := 3085677581491367 * 10^7

def chirpScale (u5 m1 m2 f pi : K) : Prop :=
  u5 * (m1+m2) = (pi*f*solarSeconds)^5 * (m1*m2)^3

/- Yunes & Pretorius Eq. (1). up=u^a and vp=u^(n/3) are supplied positive
   real powers. Relative PN order p shifts the Newtonian v^(-5) to v^(2p-5). -/
def inspiralModifiers (amplitude phase alpha beta up vp selector p : K) : Prop :=
  amplitude = 1+alpha*up ∧ phase = beta*vp ∧ selector+5 = 2*p

/- Yunes & Pretorius Eq. (1) with opposite powers of u. Here the phase
   order n is written in thirds, so the complementary order is n = -3a. -/
def complementaryPowers (amplitude phase alpha beta : K) : Prop :=
  (amplitude-1)*phase = alpha*beta

/- Mirshekari, Yunes & Will, arXiv:1110.2720v2 Eqs. (15–16), (28–30).
   Set their dispersion exponent to zero for a massive graviton. H0 is
   in km/s/Mpc, wavelength in metres. The two integrals are supplied. -/
def flatCosmologyKernels (i₀ iₘ lo₀ hi₀ loₘ hiₘ z x hubble matter lambda : K) : Prop :=
  hubble^2 = matter*(1+x)^3+lambda ∧
  i₀*hubble = 1 ∧ iₘ*hubble*(1+x)^2 = 1 ∧
  lo₀ = 0 ∧ hi₀ = z ∧ loₘ = 0 ∧ hiₘ = z

def dispersionDistance (dlMpc d0 converted phase z im iz h wave f pi : K) : Prop :=
  let scale : K := (1+z) * lightSpeed * metresPerMpc / (1000*h)
  dlMpc * metresPerMpc = scale*iz ∧
  d0 = scale*im ∧ converted = scale*im ∧
  phase * wave^2 * (1+z) * f = -pi * (scale*im) * lightSpeed

end Radiation
