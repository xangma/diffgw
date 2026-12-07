import Std

open Lean.Grind
namespace TaylorF2Family

attribute [local instance] Semiring.natCast

/- The source-side energy, flux, spin/finite-size phase, eccentric clock
   and angular formulas below are inputs from the cited papers. The Python
   exporter supplies the model side of each equality. Interpreting these
   algebraic identities as physical phasing assumes the stated PN truncation,
   stationary phase law, positive-frequency powers and logarithm identities. -/

/- Buonanno et al., arXiv:0907.0700v1, Eqs. (3.1) and (3.2).
   The Newtonian factors -ηv²/2 and 32η²v¹⁰/5 have been removed. The energy
   is per unit total mass. In the flux, ln(16v²) = 4 ln 2 + 2 ln v for v>0. -/
def energy {K : Type} [Field K] (eta pi : K) : Nat → K
  | 0 => 1
  | 2 => -(3/4 + eta/12)
  | 4 => -(27/8 - 19*eta/8 + eta^2/24)
  | 6 => -(675/64 - (34445/576 - 205*pi^2/96)*eta + 155*eta^2/96 + 35*eta^3/5184)
  | _ => 0

def flux {K : Type} [Field K] (eta pi gamma ln2 lv : K) : Nat → K
  | 0 => 1
  | 2 => -(1247/336 + 35*eta/12)
  | 3 => 4*pi
  | 4 => -(44711/9072 - 9271*eta/504 - 65*eta^2/18)
  | 5 => -(8191/672 + 583*eta/24)*pi
  | 6 => 6643739519/69854400 + 16*pi^2/3 - 1712*gamma/105
         + (41*pi^2/48 - 134543/7776)*eta - 94403*eta^2/3024
         - 775*eta^3/324 - 856*(4*ln2 + 2*lv)/105
  | 7 => -(16285/504 - 214745*eta/1728 - 193385*eta^2/3024)*pi
  | _ => 0

/-- d/dv [v^n(a + b ln v)] has exponent n-1 and this new coefficient pair. -/
def logDerivative {K : Type} [Field K] (n : K) (ab : K × K) : K × K :=
  (n*ab.1 + ab.2, n*ab.2)

/-- For f proportional to v³, the SPA clock applies d/dv [v⁻² d/dv].
    After the first derivative and the v⁻² shift, the exponent is n-3.
    The leading phase n=-5 supplies the relative normalization 40. -/
def curvature {K : Type} [Field K] (k : Nat) (ab : K × K) (lv : K) : K :=
  let n := (k : K) - 5
  let second := logDerivative (n-3) (logDerivative n ab)
  (second.1 + second.2*lv)/40

/-- Coefficient k of a Cauchy product. Both functions index relative powers of v. -/
def productAt {K : Type} [Field K] (a b : Nat → K) : Nat → K
  | 0 => a 0 * b 0
  | k + 1 => a 0 * b (k+1) + productAt (fun i => a (i+1)) b k

/-- Eqs. (3.3a–b), (3.14–17) give flux times SPA clock curvature equal to -E'.
    pi, gamma, ln2, lv are formal parameters interpreted as π, γ, ln 2, ln v. -/
def balanceAt {K : Type} [Field K] (k : Nat) (eta pi gamma ln2 lv : K)
    (phase : Nat → K × K) : Prop :=
  productAt (flux eta pi gamma ln2 lv) (fun j => curvature j (phase j) lv) k =
    ((k : K)+2) / 2 * energy eta pi k

/-- Buonanno et al. 0907.0700v1 (3.18) uses 1+3 ln(v/v_lso),
    v_lso=1/√6. Balance fixes b, the coefficient multiplying ln v.
    The paper-minus-carrier shift has the common 3/(128η) removed. -/
def phaseGauge {K : Type} [Field K] (a b shift ln2 ln3 : K) : Prop :=
  3*a=b ∧ shift=b*(ln2+ln3)/2

/-- Low-order aligned-spin terms of Pratten et al. 2001.11412v1, (A15–17),
    in symmetric/antisymmetric spins. Their log(πMf) is 3 ln v. -/
def spinThrough25PN {K : Type} [Field K] (v delta chiA chiB lv : K) : K :=
  let eta := (1-delta^2)/4
  let s := (chiA+chiB)/2
  let a := (chiA-chiB)/2
  let p3 := 113*delta*a/3 + (113-76*eta)*s/3
  let p4 := -405*delta*a*s/4 + (200*eta-405/8)*a^2 + (5*eta/2-405/8)*s^2
  let p5 := -(140*eta/9+732985/2268)*delta*a + (340*eta^2/9+24260*eta/81-732985/2268)*s
  p3*v^3 + p4*v^4 + p5*(1+3*lv)*v^5

/-- Aligned black-hole spin-squared input in individual rescaled spins.
    Bohé et al. 1501.01529v1 (3.33, 4.14) and Messina & Nagar 1703.08107v4 (23, 26).
    Expanding -(dE/dv)/F to v⁷, then applying the k=7 SPA factor -20, gives SS7. -/
def spinSquaredBalance {K : Type} [Field K] (delta a b pi : K) : K :=
  let eta := (1-delta^2)/4
  let s := ((1+delta)*a + (1-delta)*b)/2
  let sig := b-a
  -- Bohé (3.33, 4.14), using their κ₊=2 and κ₋=0 for Kerr.
  let e4 := -4*s^2 - 4*delta*s*sig + (-1+4*eta)*sig^2
  let f3 := 4*pi
  let f4 := 8*s^2 + 8*delta*s*sig + (2+1/16-8*eta)*sig^2
  let f7 := pi*(65*(a^2+b^2)/8 + 63*a*b/4)
  (-20)*(2*f3*f4 - 3*e4*f3 - f7)

/-- Nagar et al. 1812.07923v1 (2, 38, 46). a,b are their mass-weighted
    individual spins. Kerr gives a_Q²=(a+b)² and C_QA=C_QB=1. -/
def nagar6 {K : Type} [Field K] (delta eta a b pi : K) : K :=
  let s := a+b
  let d := a-b
  pi*(1880*s/3 + 130*delta*d) + (15635/21 + 120*eta)*s^2 - 5570*s^2/9
    - (40795/2016 + 1255*eta/36)*d^2 + delta*(-250*s*d/9 + 2215*(a^2-b^2)/12)

/-- Linear-spin part of Nagar et al. (47). The quadratic tail is checked separately. -/
def nagarSO7 {K : Type} [Field K] (delta eta a b : K) : K :=
  (-8980424995/1524096 + 6586595*eta/1512 - 305*eta^2/72)*(a+b)
    + (-7189233785/3048192 + 458555*eta/6048 - 5345*eta^2/144)*delta*(a-b)

/-- Marsat 1411.4118v1 (6.20–21), *orbital* TaylorT2 cubic coefficient.
    Insert the Kerr values κ₊=λ₊=2, κ₋=λ₋=0 and G=c=M=1.
    S=S₁+S₂, Σ=S₂/X₂-S₁/X₁ are projected onto the orbital axis. -/
def marsatCubic {K : Type} [Field K] (delta eta s sig : K) : K :=
  (185-110+515)*s^3 + (1105/4-165+3085/4)*delta*s^2*sig
    + (2095/6-165+24815/96 + eta*(-550+330-1540))*s*sig^2
    + ((385/3-55+55/64) + eta*(-365/4+55-1025/4))*delta*sig^3

/-- For φ_orb=-P v^n/(32η), integration of dt/dv=(M/v³)dφ_orb/dv
    multiplies P by n/(n-3) in t. Combining 2v³t/M−2φ_orb and dividing by
    3/(128η) gives the relative Fourier coefficient. Here n=7-5=2. -/
def cubicToFourier {K : Type} [Field K] (orbital : K) : K :=
  let n : K := 2
  let clock := n*orbital/(n-3)
  (2*128)/(32*3)*(orbital-clock)

theorem cubicConversion {K : Type} [Field K] [IsCharP K 0] (p : K) : cubicToFourier p = 8*p := by
  dsimp [cubicToFourier]
  grind

/-- The source spins a_i=X_i χ_i and signed mass difference delta=X_A-X_B. -/
def massSpins {K : Type} [Field K] (delta chiA chiB : K) : K × K :=
  ((1+delta)*chiA/2, (1-delta)*chiB/2)

def spinSquaredPhase7 {K : Type} [Field K] (v delta chiA chiB pi : K) : K :=
  let ab := massSpins delta chiA chiB
  v^7*spinSquaredBalance delta ab.1 ab.2 pi

/-- Reversing both spins separates the odd SO6 and even SS6 in Nagar (46). -/
def nagar6Phase {K : Type} [Field K] (odd : Bool) (v delta chiA chiB pi : K) : K :=
  let ab := massSpins delta chiA chiB
  let eta := (1-delta^2)/4
  let p := nagar6 delta eta ab.1 ab.2 pi
  let reverse := nagar6 delta eta (-ab.1) (-ab.2) pi
  v^6*(if odd then p-reverse else p+reverse)/2

def nagarSO7Phase {K : Type} [Field K] (v delta chiA chiB : K) : K :=
  let ab := massSpins delta chiA chiB
  v^7*nagarSO7 delta ((1-delta^2)/4) ab.1 ab.2

def marsatCubicPhase {K : Type} [Field K] (v delta chiA chiB : K) : K :=
  let x := (1+delta)/2
  let y := (1-delta)/2
  let a := x*chiA
  let b := y*chiB
  v^7*cubicToFourier (marsatCubic delta (x*y) (x*a+y*b) (b-a))

/-- The fixed-reference eccentric contribution to the TaylorT2 clock from
    Moore et al. 1605.00304v2 (6.7a–b), pp. 26–27. The arguments v,w are
    v and v₀. The prefactor -157 e₀² (w/v)^(19/3)/43 is applied separately.
    lv16 and lw16 denote ln(16 v²) and ln(16 w²). -/
def eccentricClockIncrement {K : Type} [Field K]
    (k : Nat) (v w eta pi gamma ln2 ln3 lv16 lw16 : K) : K :=
  match k with
  | 0 => 1
  | 2 => (17592719/5855472 + 1103939*eta/209124)*v^2 + (2833/1008-197*eta/36)*w^2
  | 3 => -2819123*pi*v^3/384336 + 377*pi*w^3/72
  | 4 => (955157839/302766336 + 1419591809*eta/88306848 + 91918133*eta^2/6307632)*v^4
      + (49840172927/5902315776 - 42288307*eta/26349624 - 217475983*eta^2/7528464)*v^2*w^2
      + (-1193251/3048192 - 66317*eta/9072 + 18155*eta^2/1296)*w^4
  | 5 => -(166558393/12462660 + 679533343*eta/28486080)*pi*v^5
      + (-7986575459/387410688 + 555367231*eta/13836096)*pi*v^3*w^2
      + (6632455063/421593984 + 416185003*eta/15056928)*pi*v^2*w^3
      + (764881/90720 - 949457*eta/22680)*pi*w^5
  | 6 => (-2604595243207055311/16582316889600000 + 31576663*gamma/2472750
       + 924853159*pi^2/40694400 + (17598403624381/86141905920 - 886789*pi^2/180864)*eta
       + 203247603823*eta^2/5127494400 + 2977215983*eta^3/109874880
       + 226088539*ln2/7418250 - 65964537*ln3/2198000 + 31576663*lv16/4945500)*v^6
      + (2705962157887/305188466688 + 14910082949515*eta/534079816704
       - 99638367319*eta^2/2119364352 - 18107872201*eta^3/227074752)*v^4*w^2
      - 1062809371*pi^2*v^3*w^3/27672192
      + (-20992529539469/17848602906624 - 15317632466765*eta/637450103808
       + 8852040931*eta^2/2529563904 + 20042012545*eta^3/271024704)*v^2*w^4
      + (26531900578691/168991764480 - 3317*gamma/126 + 122833*pi^2/10368
       + (9155185261/548674560 - 3977*pi^2/1152)*eta - 5732473*eta^2/1306368
       - 3090307*eta^3/139968 + 87419*ln2/1890 - 26001*ln3/560 - 3317*lw16/252)*w^6
  | _ => 0

/-- At s=∛v a term s^j (a+b ln s) in the normalized eccentric phase
    has exponent j-34 in the original phase. Converting the derivative
    d/d ln v=(s/3)d/ds to the relative Newtonian clock divides by -5. -/
def eccClockTerm {K : Type} [Field K] (j : Nat) (a b s ls : K) : K :=
  let d := logDerivative ((j : K)-34) (a,b)
  (d.1 + d.2*ls)*s^j/(-15)

/-- Moore (6.7a–b) in s=∛v, u=∛v₀, ls=ln s, lu=ln u. -/
def eccTime {K : Type} [Field K] (k : Nat) (s u e0 eta pi gamma ln2 ln3 ls lu : K) : K :=
  (-157/43)*e0^2*u^19*eccentricClockIncrement k (s^3) (u^3) eta pi gamma ln2 ln3
    (4*ln2+6*ls) (4*ln2+6*lu)

def eccTimeThrough1PN {K : Type} [Field K] (s u e0 eta : K) : K :=
  eccTime 0 s u e0 eta 0 0 0 0 0 0 + eccTime 2 s u e0 eta 0 0 0 0 0 0

/-- Wade et al. 1402.5156v1 (5, 6). delta is signed under body exchange. -/
def effectiveTides {K : Type} [Field K] (delta lamA lamB : K) : K × K :=
  let eta := (1-delta^2)/4
  let s := lamA + lamB
  let a := lamA - lamB
  (8/13*((1+7*eta-31*eta^2)*s + delta*(1+9*eta-11*eta^2)*a),
   (delta*(1-13272*eta/1319+8944*eta^2/1319)*s
    + (1-15910*eta/1319+32850*eta^2/1319+3380*eta^3/1319)*a)/2)

/-- Wade et al. 1402.5156v1 (4–6) in effective tidal coordinates,
    with the relative -π tail from Damour et al. 1203.4352v1 (B8–B12). -/
def tidalBracket {K : Type} [Field K] (k : Nat) (v delta lamA lamB pi : K) : K :=
  let t := effectiveTides delta lamA lamB
  match k with
  | 10 => v^10*(-39*t.1/2)
  | 12 => v^12*(-3115*t.1/64 + 6595*delta*t.2/364)
  | 13 => v^13*(39*pi*t.1/2)
  | _ => 0

/-- Full normalized quadrupole phase from Nagar et al. 1812.07923v1 (50–52).
    Each q is the full C_Q a² contribution minus its Kerr value a². -/
def nagarFinite {K : Type} [Field K] (k : Nat) (delta qa qb pi : K) : K :=
  let eta := (1-delta^2)/4
  match k with
  | 4 => (-75/64)*(qa+qb)
  | 6 => (45*eta/16+15635/896)*(qa+qb) + 2215*delta*(qa-qb)/512
  | 7 => (-75*pi/8)*(qa+qb)
  | _ => 0

/-- Dietrich et al. 1905.06011v2 (26–27), one body's complete 3.5PN
    finite-quadrupole term after setting its independent octupole to Kerr. -/
def finiteQuadrupole7 {K : Type} [Field K] (x y chiA chiB cq pi : K) : K :=
  10*((x^2+308*x/3)*chiA + (y^2-89*y/3)*chiB - 40*pi)*(cq-1)*x^2*chiA^2

/-- Remove the Kerr baseline body by body and restore the paper's 3/128
    normalization. The common η was cleared from both phases on η>0. -/
def nagarFinitePhase {K : Type} [Field K] (k : Nat)
    (v delta chiA chiB cqA cqB pi candidate : K) : Prop :=
  let ab := massSpins delta chiA chiB
  let qa := cqA*ab.1^2-ab.1^2
  let qb := cqB*ab.2^2-ab.2^2
  (3/128)*candidate = v^k*nagarFinite k delta qa qb pi

def finiteQuadrupolePhase7 {K : Type} [Field K] (v delta chiA chiB cqA cqB pi : K) : K :=
  let x := (1+delta)/2
  let y := (1-delta)/2
  v^7*(finiteQuadrupole7 x y chiA chiB cqA pi + finiteQuadrupole7 y x chiB chiA cqB pi)

/-- Mishra et al. 1601.05588v1 (11) has V_m=(2/m)^(1/3)v at observed v.
    r2,r3 are positive sixth roots. Rationalized expressions avoid field inverses. -/
def harmonicVelocity {K : Type} [Field K] (m : Nat) (r2 r3 v : K) : K :=
  match m with
  | 1 => r2^2*v
  | 3 => r2^2*r3^4*v/3
  | 4 => r2^4*v/2
  | _ => v

/-- Numerator and denominator of V_m^(-7/2)/v^(-7/2)=(m/2)^(7/6). -/
def harmonicPrefactor {K : Type} [Field K] (m : Nat) (r2 r3 : K) : K × K :=
  match m with
  | 1 => (1, 2*r2)
  | 3 => (3*r3, 2*r2)
  | 4 => (2*r2, 1)
  | _ => (1, 1)

/-- Leading terms of Mishra et al. (12a–h), divided by their Ĥ22=-1.
    z=V_m. r5,r7 are positive square roots, so sqrt(5/7)=r5*r7/7.
    These are the real carrier coefficients, before applying Eq. (11). -/
def mishraMode {K : Type} [Field K] (l m : Nat) (delta z r2 r3 r5 r7 : K) : K :=
  let eta := (1-delta^2)/4
  match l, m with
  | 2, 2 => 1
  | 2, 1 => r2^3*delta*z/3
  | 3, 1 => r7*delta*z/84
  | 3, 2 => r5*r7*(1-3*eta)*z^2/21
  | 3, 3 => 3*r5*r7*delta*z/28
  | 4, 2 => r5*(1-3*eta)*z^2/63
  | 4, 3 => 3*r3^3*r5*r7*delta*(1-2*eta)*z^3/140
  | 4, 4 => 4*r2^3*r5*r7*(1-3*eta)*z^2/63
  | _, _ => 0

/-- Compare a real leading carrier with Mishra (11) and (12a–h) at
    the *observed* frequency, cross-multiplying the positive SPA scale. -/
def leadingModeLaw {K : Type} [Field K] (l m : Nat) (v delta r2 r3 r5 r7 candidate : K) : Prop :=
  let z := harmonicVelocity m r2 r3 v
  let scale := harmonicPrefactor m r2 r3
  scale.2*candidate = scale.1*mishraMode l m delta z r2 r3 r5 r7

/-- Independent finite Wigner-d sum from Arun et al. 0810.5336v1 (4.2–3).
    q=l+m allows both signs of m using natural indices. c=cos(ι/2), s=sin(ι/2).
    Factor out the common strictly positive harmonic normalization
    sqrt[(2l+1)(l+m)!(l-m)!(l+2)!(l-2)!/(4π)] and azimuthal exponential. -/
def factorial : Nat → Nat
  | 0 => 1
  | n+1 => (n+1)*factorial n

section
variable {S : Type} [NatCast S] [OfNat S 0] [OfNat S 1] [Neg S] [Mul S] [Add S] [Div S] [HPow S Nat S]
def wignerTerm (l q k : Nat) (c s : S) : S :=
  let den := factorial k * factorial (k+l+2-q) * factorial (q-k) * factorial (l-k-2)
  (-1 : S)^k*c^(l+q-2*k-2)*s^(2*k+l+2-q) / (den : S)

def wignerSum (l q : Nat) (c s : S) : Nat → Nat → S
  | 0, _ => 0
  | count+1, k => wignerTerm l q k c s + wignerSum l q c s count (k+1)

def reducedHarmonic (l q : Nat) (c s : S) : S :=
  let low := q-(l+2)
  let high := if q ≤ l-2 then q else l-2
  wignerSum l q c s (high-low+1) low
end

/-- García-Quirós et al. 2001.10914v1 (2, 4–9): the positive-frequency
    carrier is h_(l,-m), with h=h₊−i h×. After removing exp(-imφ) and the
    positive normalization from Arun (4.2–3), the two real amplitudes
    equal the sum and difference below. Cross has also been divided by i. -/
def projectionLaw {K : Type} [Field K] (l m : Nat) (c s plus cross : K) : Prop :=
  let negM := reducedHarmonic l (l-m) c s
  let partner := (-1 : K)^l*reducedHarmonic l (l+m) c s
  plus=negM+partner ∧ cross=negM-partner

end TaylorF2Family
