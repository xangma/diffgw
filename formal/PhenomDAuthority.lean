import Lean

/-! IMRPhenomD, aligned spins and dominant harmonic. Sources are Khan et al.,
arXiv:1508.07253v2 (Paper II), Husa et al., arXiv:1508.07250v2 (Paper I),
and Cutler & Flanagan, gr-qc/9402014v1 (62–63). Paper equation numbering
here follows the PDFs. The calibration inputs are the printed decimals only.
Scalar supplies real arithmetic and the named analytic functions. The laws
specialize to binary64 for execution and to forward-mode jets for derivatives.
Exact rational polynomial identities use the same calibration law. The domain
uses positive frequencies, masses and distance, ordered nondegenerate joins
and valid, increasing QNM knots. Derivatives are taken inside smooth branches. -/
namespace PhenomDAuthority

/-- Paper II Table V, in its printed left-to-right column order
λ00, λ10, λ01, λ11, λ21, λ02, λ12, λ22, λ03, λ13, λ23. -/
inductive Parameter where
  | rho1 | rho2 | rho3 | v2 | gamma1 | gamma2 | gamma3
  | sigma1 | sigma2 | sigma3 | sigma4 | beta1 | beta2 | beta3
  | alpha1 | alpha2 | alpha3 | alpha4 | alpha5
deriving Repr, BEq

def printedRow : Parameter → Vector Rat 11
  | .rho1 => #v[3931.9, -17395.8, 3132.38, 343966, -1216260, -70698, 1383910, -3966280, -60017.5, 803515, -2091710]
  | .rho2 => #v[-40105.5, 112253, 23561.7, -3476180, 11375900, 754313, -13084800, 36444600, 596227, -7427790, 18929000]
  | .rho3 => #v[83208.4, -191238, -210916, 8717980, -26914900, -1988980, 30888000, -83908700, -1453500, 17063500, -42748700]
  | .v2 => #v[0.814984, 2.57476, 1.16102, -2.36278, 6.77104, 0.757078, -2.72569, 7.11404, 0.176693, -0.797869, 2.11624]
  | .gamma1 => #v[0.0069274, 0.0302047, 0.00630802, -0.120741, 0.262716, 0.00341518, -0.107793, 0.27099, 0.000737419, -0.0274962, 0.0733151]
  | .gamma2 => #v[1.01034, 0.000899312, 0.283949, -4.04975, 13.2078, 0.103963, -7.02506, 24.7849, 0.030932, -2.6924, 9.60937]
  | .gamma3 => #v[1.30816, -0.00553773, -0.0678292, -0.668983, 3.40315, -0.0529658, -0.992379, 4.82068, -0.00613414, -0.384293, 1.75618]
  | .sigma1 => #v[2096.55, 1463.75, 1312.55, 18307.3, -43534.1, -833.289, 32047.3, -108609, 452.251, 8353.44, -44531.3]
  | .sigma2 => #v[-10114.1, -44631, -6541.31, -266959, 686328, 3405.64, -437508, 1631820, -7462.65, -114585, 674402]
  | .sigma3 => #v[22933.7, 230960, 14961.1, 1194020, -3104220, -3038.17, 1872030, -7309150, 42738.2, 467502, -3064850]
  | .sigma4 => #v[-14621.7, -377813, -9608.68, -1710890, 4332920, -22366.7, -2501970, 10274500, -85360.3, -570025, 4396840]
  | .beta1 => #v[97.8975, -42.6597, 153.484, -1417.06, 2752.86, 138.741, -1433.66, 2857.74, 41.0251, -423.681, 850.359]
  | .beta2 => #v[-3.2827, -9.05138, -12.4154, 55.4716, -106.051, -11.953, 76.807, -155.332, -3.41293, 25.5724, -54.408]
  | .beta3 => #v[-0.0000251564, 0.0000197503, -0.0000183707, 0.0000218863, 0.0000825024, 0.00000715737, -0.00005578, 0.000191421, 0.00000544717, -0.0000322061, 0.0000797402]
  | .alpha1 => #v[43.3151, 638.633, -32.8577, 2415.89, -5766.88, -61.8546, 2953.97, -8986.29, -21.5714, 981.216, -3239.57]
  | .alpha2 => #v[-0.0702021, -0.162698, -0.187251, 1.13831, -2.83342, -0.17138, 1.71975, -4.53972, -0.0499834, 0.606207, -1.68277]
  | .alpha3 => #v[9.59881, -397.054, 16.2021, -1574.83, 3600.34, 27.0924, -1786.48, 5152.92, 11.1757, -577.8, 1808.73]
  | .alpha4 => #v[-0.0298949, 1.40221, -0.0735605, 0.833701, 0.224001, -0.0552029, 0.566719, 0.718693, -0.0155074, 0.157503, 0.210768]
  | .alpha5 => #v[0.997441, -0.00788445, -0.0590469, 1.39587, -4.51663, -0.0558534, 1.75166, -5.99021, -0.0179453, 0.59651, -2.06089]

/-- The printed calibration defines the published model. Test drivers may
    explicitly supply differently rounded empirical data for compatibility
    variants, while executing exactly the same waveform and tangent laws. -/
structure Calibration where
  row : Parameter → Vector Rat 11 := printedRow
  spinEta : Vector Rat 3 := #v[-4.399,9.397,-13.181]
  spinLinear : Vector Rat 4 := #v[-0.085,0.102,-1.355,-0.868]
  spinQuadratic : Vector Rat 4 := #v[-5.837,-2.097,4.109,2.064]
  energyNS : Vector Rat 4 := #v[0.0559745,0.580951,-0.960673,3.35241]
  energyNum : Vector Rat 3 := #v[-0.00303023,-2.00661,7.70506]
  energyDen : Vector Rat 3 := #v[-0.67144,-1.47569,7.30468]

class Scalar (A : Type) extends Add A, Sub A, Mul A, Div A, Neg A where
  calibration : Calibration := {}
  rational : Rat → A
  pi : A
  euler : A
  powQ : A → Rat → A
  exp : A → A
  log : A → A
  atan : A → A
  sin : A → A
  cos : A → A
  lt : A → A → Bool

variable {A : Type} [Scalar A]

local instance (n : Nat) : OfNat A n := ⟨Scalar.rational n⟩
def natPower (a : A) : Nat → A
  | 0 => 1
  | n+1 => a * natPower a n
local instance : HPow A Nat A := ⟨natPower⟩
local instance : Inhabited A := ⟨0⟩
abbrev q (a : Rat) : A := Scalar.rational a

private def ratFloat (r : Rat) := Float.ofInt r.num / Float.ofNat r.den

instance binary64 : Scalar Float where
  rational := ratFloat
  pi := 3.14159265358979323846
  euler := 0.57721566490153286061
  powQ x r := Float.pow x (ratFloat r)
  exp := Float.exp
  log := Float.log
  atan := Float.atan
  sin := Float.sin
  cos := Float.cos
  lt x y := decide (x < y)

/-- Value and directional derivative. Nesting this algebra propagates an
intrinsic tangent through the frequency derivatives used for matching joins. -/
structure Jet (B : Type) where
  val : B
  slope : B

instance : Scalar (Jet A) where
  calibration := Scalar.calibration (A := A)
  add x y := ⟨x.val+y.val, x.slope+y.slope⟩
  sub x y := ⟨x.val-y.val, x.slope-y.slope⟩
  mul x y := ⟨x.val*y.val, x.slope*y.val+x.val*y.slope⟩
  div x y := ⟨x.val/y.val, (x.slope-x.val/y.val*y.slope)/y.val⟩
  neg x := ⟨-x.val,-x.slope⟩
  rational r := ⟨q r,0⟩
  pi := ⟨Scalar.pi,0⟩
  euler := ⟨Scalar.euler,0⟩
  powQ x r := ⟨Scalar.powQ x.val r, q r * Scalar.powQ x.val (r-1) * x.slope⟩
  exp x := ⟨Scalar.exp x.val, Scalar.exp x.val*x.slope⟩
  log x := ⟨Scalar.log x.val,x.slope/x.val⟩
  atan x := ⟨Scalar.atan x.val,x.slope/(1+x.val^2)⟩
  sin x := ⟨Scalar.sin x.val,Scalar.cos x.val*x.slope⟩
  cos x := ⟨Scalar.cos x.val,-Scalar.sin x.val*x.slope⟩
  lt x y := Scalar.lt x.val y.val

def frozen (x : A) : Jet A := ⟨x,0⟩
def absolute (x : A) := if Scalar.lt x 0 then -x else x

/-- Eq. (31). The fit uses the unscaled reduced spin rather than χ̂. -/
def fitPolynomial {B : Type} [Add B] [Mul B] [Sub B] (a : Fin 11 → B)
    (one eta chiPN : B) : B :=
  let x := chiPN-one
  a 0+a 1*eta + x*(a 2+eta*(a 3+eta*a 4)
    + x*(a 5+eta*(a 6+eta*a 7) + x*(a 8+eta*(a 9+eta*a 10))))

def evaluateFit (r : Vector Rat 11) (eta chiPN : A) : A :=
  fitPolynomial (fun i => q r[i]) 1 eta chiPN

/-- The same calibration law over exact rationals, for symbolic conformance. -/
def rationalFit (p : Parameter) (eta chiPN : Rat) : Rat :=
  fitPolynomial (fun i => (printedRow p)[i]) 1 eta chiPN

def fit (p : Parameter) (eta chiPN : A) : A := evaluateFit ((Scalar.calibration (A := A)).row p) eta chiPN
def rho1Fit (eta chiPN : A) := fit .rho1 eta chiPN
def rho2Fit (eta chiPN : A) := fit .rho2 eta chiPN
def rho3Fit (eta chiPN : A) := fit .rho3 eta chiPN
def v2Fit (eta chiPN : A) := fit .v2 eta chiPN
def gamma1Fit (eta chiPN : A) := fit .gamma1 eta chiPN
def gamma2Fit (eta chiPN : A) := fit .gamma2 eta chiPN
def gamma3Fit (eta chiPN : A) := fit .gamma3 eta chiPN
def sigma1Fit (eta chiPN : A) := fit .sigma1 eta chiPN
def sigma2Fit (eta chiPN : A) := fit .sigma2 eta chiPN
def sigma3Fit (eta chiPN : A) := fit .sigma3 eta chiPN
def sigma4Fit (eta chiPN : A) := fit .sigma4 eta chiPN
def beta1Fit (eta chiPN : A) := fit .beta1 eta chiPN
def beta2Fit (eta chiPN : A) := fit .beta2 eta chiPN
def beta3Fit (eta chiPN : A) := fit .beta3 eta chiPN
def alpha1Fit (eta chiPN : A) := fit .alpha1 eta chiPN
def alpha2Fit (eta chiPN : A) := fit .alpha2 eta chiPN
def alpha3Fit (eta chiPN : A) := fit .alpha3 eta chiPN
def alpha4Fit (eta chiPN : A) := fit .alpha4 eta chiPN
def alpha5Fit (eta chiPN : A) := fit .alpha5 eta chiPN

structure Coordinates (B : Type) where
  eta : B
  delta : B
  chiS : B
  chiA : B
  chiPN : B
  spin : B
  spinHat : B

/-- Paper II (2–4), (B2–5) and Paper I III.A. Signs follow the input labels. -/
def coordinates (m1 m2 chi1 chi2 : A) : Coordinates A :=
  let x := m1/(m1+m2)
  let y := m2/(m1+m2)
  let eta := x*y
  let spin := x^2*chi1+y^2*chi2
  ⟨eta,x-y,(chi1+chi2)/2,(chi1-chi2)/2,x*chi1+y*chi2-38*eta*(chi1+chi2)/113,
   spin,spin/(1-2*eta)⟩

def liftCoordinates (c : Coordinates A) : Coordinates (Jet A) :=
  ⟨frozen c.eta,frozen c.delta,frozen c.chiS,frozen c.chiA,frozen c.chiPN,
   frozen c.spin,frozen c.spinHat⟩

/-- Absolute coefficients of Khan (B14–B20), after factoring the Newtonian amplitude. -/
def amplitudePN (c : Coordinates A) : Vector A 7 :=
  let e := c.eta
  let d := c.delta
  let a := c.chiA
  let s := c.chiS
  let p : A := Scalar.pi
  #v[1,0, -323/224+451*e/168, 27*d*a/8+(27/8-11*e/6)*s,
    -27312085/8128512-1975055*e/338688+105271*e^2/24192
      +(-81/32+8*e)*a^2-81*d*a*s/16+(-81/32+17*e/8)*s^2,
    -85*p/64+85*p*e/16+d*(285197/16128-1579*e/4032)*a
      +(285197/16128-15317*e/672-2227*e^2/1008)*s,
    -177520268561/8583708672+(545384828789/5007163392-205*p^2/48)*e
      -3248849057*e^2/178827264+34473079*e^3/6386688
      +(1614569/64512-1873643*e/16128+2167*e^2/42)*a^2
      +(31*p/12-7*p*e/3)*s+(1614569/64512-61391*e/1344+57451*e^2/4032)*s^2
      +d*a*(31*p/12+(1614569/32256-165961*e/2688)*s)]

def polynomial (coefficients : Array A) (x : A) : A :=
  coefficients.foldr (fun coefficient rest => coefficient+x*rest) 0

def fitted (c : Coordinates A) (p : Parameter) := fit p c.eta c.chiPN

/-- Khan (29–30). The phenomenological powers use u=Mf, not πu. -/
def amplitudeInspiral (c : Coordinates A) (u : A) : A :=
  let t := Scalar.powQ u (1/3)
  polynomial (amplitudePN c).toArray (Scalar.powQ (Scalar.pi*u) (1/3))
    + t^7*(fitted c .rho1+t*(fitted c .rho2+t*fitted c .rho3))

/-- The Lorentzian-exponential in Khan (19), after removing A₀. -/
def amplitudeMR (u rd damp g1 g2 g3 : A) : A :=
  let w := g3*damp
  let off := u-rd
  g1*w*Scalar.exp (-g2*off/w)/(off^2+w^2)

/-- Khan (20). DiffGW extends the square root by zero at |γ₂|≥1 and
uses the absolute frequency. The rationalized interior quotient also has its
continuous value at γ₂=0. -/
def amplitudePeak (rd damp g2 g3 : A) : A :=
  let off := if Scalar.lt (absolute g2) 1 then -g2/(1+Scalar.powQ (1-g2^2) (1/2)) else -1/g2
  absolute (rd+damp*g3*off)

/-- Solve the five conditions of Khan (21–26) in the polynomial 1,t,t²,t³,t⁴,
with t=(u-left)/(right-left). Values at t=0,1/2,1 and endpoint slopes fix it. -/
def collocation (u left right leftVal midVal rightVal leftSlope rightSlope : A) : A :=
  let h := right-left
  let t := (u-left)/h
  let slope := h*leftSlope
  let y := rightVal-leftVal-slope
  let d := h*rightSlope-slope
  let w := 16*(midVal-leftVal-slope/2)
  leftVal+t*(slope+t*((-5*y+d+w)+t*((14*y-3*d-2*w)+t*(2*d-8*y+w))))

/-- Khan (34), (36). At a join the project selects the lower-frequency branch. -/
def amplitude (c : Coordinates A) (rd damp u : A) : A :=
  let left := q (14/1000)
  let g1 := fitted c .gamma1
  let g2 := fitted c .gamma2
  let g3 := fitted c .gamma3
  let right := amplitudePeak rd damp g2 g3
  if !Scalar.lt left u then amplitudeInspiral c u
  else if Scalar.lt right u then amplitudeMR u rd damp g1 g2 g3
  else
    let i := amplitudeInspiral (liftCoordinates c) ⟨left,1⟩
    let m := amplitudeMR ⟨right,1⟩ (frozen rd) (frozen damp) (frozen g1) (frozen g2) (frozen g3)
    collocation u left right i.val (fitted c .v2) m.val i.slope m.slope

/-- Khan (B6–B13). The PDF's log(πu) and log(64πu) are used directly. -/
def phasePNCoefficients (c : Coordinates A) : Vector A 9 :=
  let e := c.eta
  let d := c.delta
  let a := c.chiA
  let s := c.chiS
  let p : A := Scalar.pi
  let p2 := 3715/756+55*e/9
  let p3 := -16*p+113*d*a/3+(113/3-76*e/3)*s
  let p4 := 15293365/508032+27145*e/504+3085*e^2/72
    +(-405/8+200*e)*a^2-405*d*a*s/4+(-405/8+5*e/2)*s^2
  let p5 := 38645*p/756-65*p*e/9
    +d*(-732985/2268-140*e/9)*a+(-732985/2268+24260*e/81+340*e^2/9)*s
  let p6 := 11583231236531/4694215680-6848*Scalar.euler/21-640*p^2/3
    +(-15737765635/3048192+2255*p^2/12)*e+76055*e^2/1728-127825*e^3/1296
    +2270*p*d*a/3+(2270*p/3-520*p*e)*s
  let p7 := 77096675*p/254016+378515*p*e/1512-74045*p*e^2/756
    +d*(-25150083775/3048192+26804935*e/6048-1985*e^2/48)*a
    +(-25150083775/3048192+10566655595*e/762048-1042165*e^2/3024+5345*e^3/36)*s
  #v[1,p2,p3,p4,p5,3*p5,p6,-6848/21,p7]

def phasePN (c : Coordinates A) (u : A) : A :=
  let a := phasePNCoefficients c
  let v := Scalar.powQ (Scalar.pi*u) (1/3)
  -- The input logs use log(v) and log(4v), equivalently one third
  -- of the paper's log(πu) and log(64πu).
  let p5 := a[4]+a[5]*Scalar.log (Scalar.pi*u)/3
  let p6 := a[6]+a[7]*Scalar.log (64*Scalar.pi*u)/3
  (3 : A)*polynomial #[a[0],0,a[1],a[2],a[3],p5,p6,a[8]] v/((128 : A)*c.eta*v^5)

/-- Khan (27–28) with the free phase offset σ₀ set to zero. -/
def phaseInspiral (c : Coordinates A) (u : A) : A :=
  let t := Scalar.powQ u (1/3)
  phasePN c u + u*(fitted c .sigma1 + t*(3*fitted c .sigma2/4
    + t*(3*fitted c .sigma3/5+t*fitted c .sigma4/2)))/c.eta

/-- Non-affine part of (16). β₀ and β₁ are fixed by the join. -/
def phaseIntermediate (c : Coordinates A) (u : A) : A :=
  (fitted c .beta2*Scalar.log u-fitted c .beta3/(3*u^3))/c.eta

/-- Non-affine part of (14). α₀ and α₁ are fixed by the join. -/
def phaseMR (c : Coordinates A) (rd damp u : A) : A :=
  (-fitted c .alpha2/u+4*fitted c .alpha3*Scalar.powQ u (3/4)/3
    +fitted c .alpha4*Scalar.atan ((u-fitted c .alpha5*rd)/damp))/c.eta

/-- C¹ phase matching, Khan (35). Corrections in the affine basis 1,u-fjoin. -/
def phase (c : Coordinates A) (rd damp u : A) : A :=
  let left := q (18/1000)
  let right := rd/2
  if !Scalar.lt left u then phaseInspiral c u else
    let lift := liftCoordinates c
    let diff := phaseInspiral lift ⟨left,1⟩ - phaseIntermediate lift ⟨left,1⟩
    let mid (x : A) := phaseIntermediate c x + diff.val+diff.slope*(x-left)
    if !Scalar.lt right u then mid u else
      let offset := mid right - phaseMR c rd damp right
      let tangent := (phaseIntermediate lift ⟨right,1⟩).slope+diff.slope
        -(phaseMR lift (frozen rd) (frozen damp) ⟨right,1⟩).slope
      phaseMR c rd damp u + offset+tangent*(u-right)

/-- DiffGW phase-origin convention, revision 06198dbd, docs/math/imrphenomd-phase.md.
It uses the *raw fitted* α₁ in (13), independently of the joined linear term. -/
def peakGauge (c : Coordinates A) (rd damp : A) : A :=
  let peak := amplitudePeak rd damp (fitted c .gamma2) (fitted c .gamma3)
  fitted c .alpha1/c.eta + (phaseMR (liftCoordinates c) (frozen rd) (frozen damp) ⟨peak,1⟩).slope

/-- Horner evaluation in the listed order of the Husa calibration coefficients. -/
def calibrationPolynomial {n : Nat} (x : A) (v : Vector Rat n) : A :=
  v.toList.foldr (fun a h => q a+x*h) 0

/-- Husa (3.6), PDF p. 10. In particular the printed ηS² coefficient is 0.102. -/
def finalSpin (eta spin : A) : A :=
  let cal := Scalar.calibration (A := A)
  spin + eta*(2*Scalar.powQ 3 (1/2) + eta*calibrationPolynomial eta cal.spinEta) +
    eta*spin*(calibrationPolynomial spin cal.spinLinear+eta*calibrationPolynomial spin cal.spinQuadratic)

def radiatedDenominator (eta spinHat : A) : A :=
  1+spinHat*calibrationPolynomial eta (Scalar.calibration (A := A)).energyDen

/-- Husa (3.7–3.8), normalized radiated energy. -/
def radiated (eta spinHat : A) : A :=
  let cal := Scalar.calibration (A := A)
  eta*calibrationPolynomial eta cal.energyNS*(1+spinHat*calibrationPolynomial eta cal.energyNum)/
    radiatedDenominator eta spinHat

def finalMass (mass fraction : A) : A := mass*(1-fraction)

/-- Paper I Sec. III and (3.1). Input is cyclic M_f f_QNM. -/
def qnmTotalMass (mass remnant ordinate : A) := mass*ordinate/remnant

/-- Berti, Cardoso & Will, gr-qc/0512160, author-hosted Schwarzschild s=ℓ=2
data, https://pages.jh.edu/eberti2/ringdown/s2l2.dat, row n=0. The columns
are 2Mωᵣ and 2M|ωᵢ|. Division by 4π gives a cyclic (frequency,damping) anchor
independent of the supplied Kerr grid. -/
def schwarzschildQNM : A × A :=
  (q 0.7473433688360838/(4*Scalar.pi), q 0.1779246313778714/(4*Scalar.pi))

/-- Range and cell selection are the only query-dependent decisions in
the natural cubic. The upper endpoint belongs to the final cell. -/
def naturalCell (knots values : Array Rat) (x : A) : Option Nat := Id.run do
  let n := knots.size
  if n < 3 || values.size != n then return none
  if Scalar.lt x (q knots[0]!) || Scalar.lt (q knots[n-1]!) x then return none
  let mut cell := 0
  for i in [0:n-1] do
    if knots[i]! ≥ knots[i+1]! then return none
    if !Scalar.lt x (q knots[i]!) then cell := i
  return some cell

/-- Eliminate the interior rows of the tridiagonal system in order, keeping
the (upper, right-hand side) pairs in reverse order for back substitution. -/
def eliminate (knots values : Array Rat) (rows : List (A × A)) (i : Nat) :=
  let prev := rows.headD (0,0)
  let h : A := q (knots[i]!-knots[i-1]!)
  let k : A := q (knots[i+1]!-knots[i]!)
  let pivot := 2*(h+k)-h*prev.1
  let change := q (values[i+1]!-values[i]!)/k-q (values[i]!-values[i-1]!)/h
  (k/pivot,(6*change-h*prev.2)/pivot) :: rows

def backSubstitute (seconds : List A) (row : A × A) :=
  (row.2-row.1*seconds.headD 0) :: seconds

/-- Natural endpoints have zero second derivative. -/
def naturalSeconds (knots values : Array Rat) : List A :=
  let rows := (List.range' 1 (knots.size-2)).foldl (eliminate knots values) []
  0 :: rows.foldl backSubstitute [0]

def cubicValue (knots values : Array Rat) (cell : Nat) (x : A) : A :=
  let second : List A := naturalSeconds knots values
  let h : A := q (knots[cell+1]!-knots[cell]!)
  let t := (x-q knots[cell]!)/h
  let r := 1-t
  r*q values[cell]!+t*q values[cell+1]!
    + h^2*((r^3-r)*second.getD cell 0+(t^3-t)*second.getD (cell+1) 0)/6

/-- Project interpolation rule on supplied cyclic Kerr ordinates. -/
def naturalCubic (knots values : Array Rat) (x : A) : Option A :=
  (naturalCell knots values x).map (fun cell => cubicValue knots values cell x)

structure KerrSpline where
  knots : Array Rat
  angularRe : Array Rat
  angularIm : Array Rat
  degree : Nat

/-- Supplied numerical data for the Kerr (2,2,0) mode. The 1,001-knot rounded
cyclic grid and signed high-spin angular spline coefficients in DiffGW 06198dbd
are inputs to the interpolation claim. The Kerr eigenproblem lies outside it. -/
structure QNMData where
  spins : Array Rat
  cyclicRe : Array Rat
  cyclicDamp : Array Rat
  endpoints : Option (KerrSpline × KerrSpline) := none

/-- Validate the knots, coefficient count and input range. The closed right
endpoint selects the last active span, as in the project Kerr interpolation. -/
private def bSplineSpanBy (knots : Array Rat) (count degree : Nat)
    (below above : Nat → Bool) : Option Nat := Id.run do
  let n := knots.size-degree-1
  if n ≤ degree || count < n then return none
  if below degree || above n then return none
  let mut span := degree
  for j in [0:knots.size-1] do
    if knots[j]! > knots[j+1]! then return none
    if degree ≤ j && j < n && !below j then span := j
  return some span

def bSplineSpan (knots : Array Rat) (count degree : Nat) (x : A) : Option Nat :=
  bSplineSpanBy knots count degree
    (fun i => knots[i]?.any fun k => Scalar.lt x (q k))
    (fun i => knots[i]?.any fun k => Scalar.lt (q k) x)

structure SplineStep (degree : Nat) where
  index : Fin (degree+1)
  left : Rat
  width : Rat

/-- The same de Boor updates, in row order and descending column order within
each row. All denominators depend only on the static knots and the span. -/
def bSplineSteps (knots : Array Rat) (degree span : Nat) : Option (List (SplineStep degree)) := Id.run do
  let mut steps := #[]
  for r in [1:degree+1] do
    for back in [0:degree-r+1] do
      let j := degree-back
      let i := span-degree+j
      let width := knots[i+degree-r+1]!-knots[i]!
      if width = 0 then return none
      steps := steps.push ⟨⟨j, by dsimp [j]; omega⟩, knots[i]!, width⟩
  return some steps.toList

def SplineStep.previous {degree : Nat} (s : SplineStep degree) : Fin (degree+1) :=
  ⟨s.index.val-1, by have := s.index.isLt; omega⟩

def SplineStep.apply {degree : Nat} (s : SplineStep degree) (x : A) (d : Vector A (degree+1)) :
    Vector A (degree+1) :=
  let t := (x-q s.left)/q s.width
  d.set s.index.val ((1-t)*d[s.previous.val]+t*d[s.index.val])

def bSplineEval (coeffs : Array Rat) (degree span : Nat) (steps : List (SplineStep degree))
    (x : A) : A :=
  let d := Vector.ofFn (fun j : Fin (degree+1) => (q coeffs[span-degree+j.val]! : A))
  (steps.foldl (fun state step => step.apply x state) d)[degree]

/-- De Boor interpolation on supplied coefficients. Repeated clamped knots
are allowed, and an active zero-width update gives no value. -/
def bSpline (knots coeffs : Array Rat) (degree : Nat) (x : A) : Option A := do
  let span ← bSplineSpan knots coeffs.size degree x
  let steps ← bSplineSteps knots degree span
  return bSplineEval coeffs degree span steps x

def activeSpline (data : QNMData) (spin : A) : Option KerrSpline := do
  let (positive,negative) ← data.endpoints
  if Scalar.lt (q 0.994) (absolute spin) then
    return if Scalar.lt spin 0 then negative else positive
  else none

def endpointArgument (spin : A) := -Scalar.log (1-absolute spin)

/-- DiffGW's Kerr continuation (docs/math/imrphenomd-intrinsic.md, 06198dbd).
Above |a|=.994, provided endpoint data are angular in x=-ln(1-|a|).
Use the signed branch and convert the negative imaginary frequency to damping. -/
def cyclicQNM (data : QNMData) (spin : A) : Option (A × A) := do
  match activeSpline data spin with
  | some curve =>
    let x := endpointArgument spin
    let re ← bSpline curve.knots curve.angularRe curve.degree x
    let im ← bSpline curve.knots curve.angularIm curve.degree x
    return (re/(2*Scalar.pi),-im/(2*Scalar.pi))
  | none =>
    let re ← naturalCubic data.spins data.cyclicRe spin
    let damp ← naturalCubic data.spins data.cyclicDamp spin
    return (re,damp)

structure Source (B : Type) where
  m1 : B
  m2 : B
  chi1 : B
  chi2 : B

def Source.coords (s : Source A) := coordinates s.m1 s.m2 s.chi1 s.chi2

def remnantCoordinates (s : Source A) : A × A × A × A :=
  let c := s.coords
  (s.m1+s.m2,c.eta,c.spin,c.spinHat)

structure Remnant (B : Type) where
  mass : B
  spin : B
  rd : B
  damp : B

/-- Cap the spin at the tabulated project limit before the Kerr lookup. -/
def capFinalSpin (raw : A) : A :=
  let cap : A := q 0.999
  if Scalar.lt raw (-cap) then -cap else if Scalar.lt cap raw then cap else raw

def remnantQNM (data : QNMData) (s : Source A) : Option (Remnant A) := do
  let (total,eta,spin,hat) := remnantCoordinates s
  let mf := finalMass total (radiated eta hat)
  let raw := finalSpin eta spin
  let a := capFinalSpin raw
  let (re,im) ← cyclicQNM data a
  return ⟨mf,a,qnmTotalMass total mf re,qnmTotalMass total mf im⟩

structure Observer (B : Type) where
  frequency : B
  distance : B
  inclination : B
  tc : B
  phic : B
  referenceHz : Option B

structure Strain (B : Type) where
  plusRe : B
  plusIm : B
  crossRe : B
  crossIm : B
  phase : B

/-- Cutler & Flanagan (62–63), with masses and distances in seconds. -/
def physicalScale (f mSec dSec eta : A) : A :=
  Scalar.powQ (5*eta/24) (1/2)*Scalar.powQ mSec (5/6)/
    (Scalar.powQ Scalar.pi (2/3)*dSec*Scalar.powQ f (7/6))

/-- Project phase origin: the argument gives (u_ref, Φ_ref) when requested.
Khan (7) sets the negative Fourier exponent. The time and orbital-phase
origin, reference subtraction and peak gauge are DiffGW conventions. -/
def phaseAdapter (phi u slope f tc phic : A) (reference : Option (A × A)) : A :=
  let intrinsic := match reference with
    | none => phi-Scalar.pi/4-slope*u
    | some (ur,pr) => phi-pr-slope*(u-ur)
  intrinsic+2*Scalar.pi*f*tc-2*phic

/-- Cutler & Flanagan (62) supplies (1+cos²ι)/2 and −i cos ι. The complex
carrier uses Khan (7) and the project phase origin above. -/
def polarizations (amplitude psi inclination : A) : Strain A :=
  let c := Scalar.cos inclination
  let re := amplitude*Scalar.cos psi
  let im := -amplitude*Scalar.sin psi
  ⟨(1+c^2)*re/2,(1+c^2)*im/2,c*im,-c*re,psi⟩

/-- Untapered project cutoff on the positive-frequency domain, including Mf=0.2. -/
def withinCutoff (u : A) := !Scalar.lt (q (1/5)) u

/-- IAU nominal solar GM, exact speed of light and au, parsec=648000 au/π.
Observations use nominal solar masses, Mpc, Hz, seconds and radians. -/
def waveform (source : Source A) (obs : Observer A) (rd damp : A) : Strain A :=
  let c := source.coords
  let light : A := 299792458
  let mSec := (source.m1+source.m2)*132712440000000000000/light^3
  let dSec := obs.distance*1000000*648000*149597870700/(Scalar.pi*light)
  let u := mSec*obs.frequency
  if !withinCutoff u then ⟨0,0,0,0,0⟩ else
    let pref := physicalScale obs.frequency mSec dSec c.eta
    let reference := obs.referenceHz.map (fun f => (mSec*f,phase c rd damp (mSec*f)))
    let psi := phaseAdapter (phase c rd damp u) u (peakGauge c rd damp)
      obs.frequency obs.tc obs.phic reference
    polarizations (pref*amplitude c rd damp u) psi obs.inclination

def strainTangent (s : Strain (Jet A)) : Strain A :=
  ⟨s.plusRe.slope,s.plusIm.slope,s.crossRe.slope,s.crossIm.slope,s.phase.slope⟩

/-- Held-QNM directional derivative, including the analytic complex product rule. -/
def polarizationDerivative (source : Source (Jet A)) (obs : Observer (Jet A)) (rd damp : A) :=
  strainTangent (waveform source obs (frozen rd) (frozen damp))

def intrinsicWaveform (data : QNMData) (source : Source A) (obs : Observer A) : Option (Strain A) := do
  let rem ← remnantQNM data source
  return waveform source obs rem.rd rem.damp

/-- Chain the intrinsic tangent through remnant, QNM interpolants, all fits,
moving joins, peak gauge and polarization. At an active cap the spin tangent
is zero. At a nondifferentiable switch or cutoff the selected branch tangent
is outside the mathematical derivative claim. -/
def intrinsicDerivative (data : QNMData) (source : Source (Jet A)) (obs : Observer (Jet A)) :=
  (intrinsicWaveform data source obs).map strainTangent

def components : List (String × Lean.Name) := [
  ("phenomd.amp.fit.rho1.v1", ``PhenomDAuthority.rho1Fit),
  ("phenomd.amp.fit.rho2.v1", ``PhenomDAuthority.rho2Fit),
  ("phenomd.amp.fit.rho3.v1", ``PhenomDAuthority.rho3Fit),
  ("phenomd.amp.fit.v2.v1", ``PhenomDAuthority.v2Fit),
  ("phenomd.amp.fit.gamma1.v1", ``PhenomDAuthority.gamma1Fit),
  ("phenomd.amp.fit.gamma2.v1", ``PhenomDAuthority.gamma2Fit),
  ("phenomd.amp.fit.gamma3.v1", ``PhenomDAuthority.gamma3Fit),
  ("phenomd.phase.fit.sigma1.v1", ``PhenomDAuthority.sigma1Fit),
  ("phenomd.phase.fit.sigma2.v1", ``PhenomDAuthority.sigma2Fit),
  ("phenomd.phase.fit.sigma3.v1", ``PhenomDAuthority.sigma3Fit),
  ("phenomd.phase.fit.sigma4.v1", ``PhenomDAuthority.sigma4Fit),
  ("phenomd.phase.fit.beta1.v1", ``PhenomDAuthority.beta1Fit),
  ("phenomd.phase.fit.beta2.v1", ``PhenomDAuthority.beta2Fit),
  ("phenomd.phase.fit.beta3.v1", ``PhenomDAuthority.beta3Fit),
  ("phenomd.phase.fit.alpha1.v1", ``PhenomDAuthority.alpha1Fit),
  ("phenomd.phase.fit.alpha2.v1", ``PhenomDAuthority.alpha2Fit),
  ("phenomd.phase.fit.alpha3.v1", ``PhenomDAuthority.alpha3Fit),
  ("phenomd.phase.fit.alpha4.v1", ``PhenomDAuthority.alpha4Fit),
  ("phenomd.phase.fit.alpha5.v1", ``PhenomDAuthority.alpha5Fit),
  ("phenomd.amp.spin_coordinates.v1", ``PhenomDAuthority.coordinates),
  ("phenomd.amp.pn.v1", ``PhenomDAuthority.amplitudePN),
  ("phenomd.amp.inspiral.v1", ``PhenomDAuthority.amplitudeInspiral),
  ("phenomd.amp.merger_ringdown.v1", ``PhenomDAuthority.amplitudeMR),
  ("phenomd.amp.peak.v1", ``PhenomDAuthority.amplitudePeak),
  ("phenomd.phase.pn.v1", ``PhenomDAuthority.phasePN),
  ("phenomd.phase.inspiral.v1", ``PhenomDAuthority.phaseInspiral),
  ("phenomd.phase.intermediate.v1", ``PhenomDAuthority.phaseIntermediate),
  ("phenomd.phase.merger_ringdown.v1", ``PhenomDAuthority.phaseMR),
  ("phenomd.phase.frontend_gauge.v1", ``PhenomDAuthority.peakGauge),
  ("phenomd.remnant.coordinates.v1", ``PhenomDAuthority.remnantCoordinates),
  ("phenomd.remnant.spin.v1", ``PhenomDAuthority.finalSpin),
  ("phenomd.remnant.energy.v1", ``PhenomDAuthority.radiated),
  ("phenomd.remnant.mass.v1", ``PhenomDAuthority.finalMass),
  ("phenomd.qnm.total_mass_scaling.v1", ``PhenomDAuthority.qnmTotalMass),
  ("phenomd.qnm.natural_cubic_compatibility.v1", ``PhenomDAuthority.naturalCubic),
  ("phenomd.waveform.physical_scale.v1", ``PhenomDAuthority.physicalScale),
  ("phenomd.waveform.phase_adapter.v1", ``PhenomDAuthority.phaseAdapter),
  ("phenomd.waveform.polarizations.v1", ``PhenomDAuthority.polarizations),
  ("phenomd.waveform.default_cutoff.v1", ``PhenomDAuthority.withinCutoff),
  ("phenomd.waveform.polarization_derivatives.v1", ``PhenomDAuthority.polarizationDerivative),
  ("phenomd.intrinsic.remnant_qnm.v1", ``PhenomDAuthority.remnantQNM),
  ("phenomd.intrinsic.polarizations.v1", ``PhenomDAuthority.intrinsicWaveform),
  ("phenomd.intrinsic.derivatives.v1", ``PhenomDAuthority.intrinsicDerivative)
]

end PhenomDAuthority
