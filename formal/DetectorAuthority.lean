import WaveformExpression
import TaylorF2Family

namespace DetectorAuthority
open WaveformExpression
private def x := Scalar.input
private def pi := x "pi"
private def i := x "i"

/-- Aoki et al. (1982), Eqs. (13),(19), IERS TN 13, p. 42. Julian centuries
    from J2000 at 0h UT1. The v1 clock uses UTC for UT1, with the fixed
    GPS−UTC of IERS Bulletin C49 in its specified epoch. Angle in radians. -/
def siderealRate (t : Scalar) : Scalar :=
  1002737909350795/10^15 + 59006/10^15*t - 59/10^16*t^2

def siderealClock : Scalar :=
  let utc := x "gps"-17
  let day := Scalar.floor (utc/86400)
  let t := (day-14601/2)/36525
  let midnight := 2411054841/100000 + 8640184812866/1000000*t +
    93104/1000000*t^2 - 62/10000000*t^3
  let seconds := midnight + siderealRate t*(utc-86400*day)
  2*pi*(seconds/86400 - .floor (seconds/86400))

/-- LIGO-T980044-10, Table 4. Decimal strings preserve the survey's printed
    precision for both the metre position and the two Earth-fixed arm vectors. -/
def h1Survey : List (String × List String) := [
  ("vertex_ecef", ["-2161414.9","-3834695.2","4600350.2"]),
  ("x_arm_ecef", ["-0.223892","0.799831","0.556905"]),
  ("y_arm_ecef", ["-0.913978","0.0260945","-0.404923"])]

/-- Survey Section 2.1 and Table 4, WGS-84 geodetic vertex to Earth-fixed metres. -/
def geodeticVertex : Scalar × Scalar × Scalar :=
  let lat := (46+27/60+18528/3600000)*pi/180
  let lon := -(119+24/60+275657/36000000)*pi/180
  let h : Scalar := 142554/1000
  let a : Scalar := 6378137
  let b : Scalar := 6356752314/1000
  let ratio := (b/a)^2
  let n := a / .power (1-(1-ratio)*(.sin lat)^2) 1 2
  ((n+h)* .cos lat* .cos lon, (n+h)* .cos lat* .sin lon, (n*ratio+h)* .sin lat)

/-- Jaranowski, Królak & Schutz (gr-qc/9804014v1, PDF Eqs. 1–6).
    Dot each Earth-fixed arm into the rotated transverse basis. -/
def projectedArm (u v w : Scalar) : Scalar × Scalar :=
  let h := x "ra"-x "gmst"
  let e := u* .sin h - v* .cos h
  let n := -(u* .cos h+v* .sin h)* .sin (x "dec")+w* .cos (x "dec")
  let p := x "psi"
  (e* .cos p+n* .sin p,n* .cos p-e* .sin p)

def antenna : Scalar × Scalar :=
  let (u,v) := projectedArm (x "xx") (x "xy") (x "xz")
  let (w,z) := projectedArm (x "yx") (x "yy") (x "yz")
  ((u^2-v^2-w^2+z^2)/2,u*v-w*z)

/-- JKS Eq. (18) with the circular-orbit epoch convention. The surveyed
    Earth-fixed vertex rotates by GMST. Return the geometric delay in seconds. -/
def roemerDelayAt (θ : Scalar) : Scalar :=
  let t := (x "gps"-x "epoch")
  let ra := x "ra"
  let dec := x "dec"
  let eps : Scalar := 4090928042223289/10^16
  let orbit := 2*pi*t/((365256363004/10^9)*86400)
  let projection := .cos dec* .cos ra* .cos orbit +
    (.cos eps* .cos dec* .sin ra+ .sin eps* .sin dec)* .sin orbit
  let v := x "vertexX"* .cos dec* .cos (ra-θ) +
    x "vertexY"* .cos dec* .sin (ra-θ)+x "vertexZ"* .sin dec
  (149597870700*projection+v)/299792458

def roemerDelay : Scalar := roemerDelayAt siderealClock

/-- Monochromatic limit of JKS Eq. (14) at the GW carrier frequency. -/
def delayPhase : Scalar :=
  x "origin"+2*pi*x "frequency"*(x "gps"-x "epoch"+roemerDelay)

/-- Cook & Zalutskiy (1410.7698v2), Eqs. 48–57. x₁ and x₂ are the matrix
    elements of cos θ and cos²θ in the unit spherical basis with s=−2.
    The selected eigenpair continues from ℓ at c=0, with positive ℓ anchor. -/
def angularMatrix : Scalar :=
  let l := x "ell"
  (l*(l+1)-2)*x "diagonal" - 4*x "c"*x "x1"-(x "c")^2*x "x2"

/-- Cook–Zalutskiy (52–57), s=−2. The three nonzero elements of cos θ
    determine the cos²θ elements before projecting to a finite basis. -/
def upperMoment (l m : Scalar) : Scalar :=
  let t := (l+1)^2
  .power ((t-m^2)*(t-4)/(t*(2*l+1)*(2*l+3))) 1 2
def centerMoment (l m : Scalar) : Scalar := 2*m/(l*(l+1))

private def firstMoment (j k : Nat) : Scalar :=
  if j < 2 ∨ k < 2 then 0
  else if j == k then centerMoment (.integer k) 2
  else if j == k+1 then upperMoment (.integer k) 2
  else if k == j+1 then upperMoment (.integer j) 2
  else 0
def secondMoment (j k : Nat) : Scalar :=
  ([k-1,k,k+1].map fun r => firstMoment j r * firstMoment r k).foldl (·+·) 0
def matrix220 (j k : Nat) (c : Scalar) : Scalar :=
  let l := Scalar.integer j
  (if j == k then l*(l+1)-2 else 0)-4*c*firstMoment j k-c^2*secondMoment j k

def angularRowTerm (element eigenvalue diagonal coefficient : Scalar) : Scalar :=
  (element - eigenvalue*diagonal)*coefficient

/-- The residuals of M(c)b=A(c)b in the basis ℓ=2,…,ℓmax. Choose the
    normalized branch with b₂=1 at c=0, continued with a positive real b₂. -/
def angularResidual (lmax : Nat) (c a : Scalar) (b : Nat → Scalar) : List Scalar :=
  let degrees := (List.range (lmax-1)).map (·+2)
  degrees.map fun j =>
    (degrees.map fun k => angularRowTerm (matrix220 j k c) a (if j == k then 1 else 0) (b k)).foldl (·+·) 0

/-- Mirror-pair projection in the adopted h₊−i h× convention. Evaluate the
    same normalized spherical expansion at θ and π−θ. -/
def mirrorProjection : Scalar × Scalar :=
  ((x "positive"+x "mirror")/2,(x "positive"-x "mirror")/(2*i))

local instance : NatCast Scalar := ⟨Scalar.integer⟩

/-- Arun et al. (4.2–3) for spin −2 and nonnegative m. Unit sphere normalization. -/
def sphericalBasis (l m : Nat) (θ φ : Scalar) : Scalar :=
  if l < 2 ∨ l < m then 0 else
  let fact := TaylorF2Family.factorial
  let c := Scalar.cos (θ/2)
  let s := Scalar.sin (θ/2)
  let norm := fact (l+m)*fact (l-m)*fact (l+2)*fact (l-2)
  .power (.integer ((2*l+1)*norm)/(4*pi)) 1 2 *
    TaylorF2Family.reducedHarmonic l (l+m) c s * .exp (.integer m*i*φ)

def spherical22Basis (l : Nat) := sphericalBasis l 2

/-- Unit-normalized spheroidal eigenpair projected onto the two polarizations.
    b_l are complex spherical expansion coefficients. normSq is the complex
    modulus squared. Follow the branch from b₂=1 and choose a positive b₂. -/
def angular220 (lmax : Nat) (c a θ φ : Scalar) (b : Nat → Scalar) (normSq : Scalar → Scalar) :
    List Scalar × Scalar × Scalar × Scalar :=
  let degrees := (List.range (lmax-1)).map (·+2)
  let atAngle (angle : Scalar) := (degrees.map fun l => b l*spherical22Basis l angle φ).foldl (·+·) 0
  let pos := atAngle θ
  let mirror := atAngle (pi-θ)
  let bind (n : String) := if n == "positive" then pos else if n == "mirror" then mirror else x n
  (angularResidual lmax c a b,(degrees.map fun l => normSq (b l)).foldl (·+·) 0-1,
   mirrorProjection.1.bind bind,mirrorProjection.2.bind bind)

/-- Cook & Zalutskiy Eqs. 23–31. G=c=M=1, m=2, s=−2. The horizon and
    infinity signs impose ingoing and outgoing conditions respectively. -/
def radialD : List Scalar :=
  let a := x "a"
  let w := x "omega"
  let b := Scalar.power (1-a^2) 1 2
  let horizon (r : Scalar) := (2*w*r-2*a)/(2*b)
  let ξ := 2-i*horizon (1+b)
  let η := 2+i*horizon (1-b)
  let p := i*b*w
  let α := 1-4*i*w
  let γ := -1+2*η
  let δ := -1+2*ξ
  let half := (γ+δ)/2
  let σ := x "angular"+(a^2-8)*w^2+p*(2*α+γ-δ)+(-1-half)*(-2+half)
  [δ,4*p-2*α+γ-δ-2,2*α-γ+2,α*(4*p-δ)-σ,α*(α-γ+1)]

/-- Three-term recurrence and its finite backward continued fraction, Eqs.
    32,39–43. A zero tail at depth N is a numerical approximation to the
    minimal solution. Select the 220 root by continuation from Schwarzschild. -/
def radialStep (n ratio : Scalar) : Scalar :=
  let α := n^2+(x "d0"+1)*n+x "d0"
  let β := -(2*n^2)+(x "d1"+2)*n+x "d3"
  let γ := n^2+(x "d2"-3)*n+x "d4"-x "d2"+2
  (-γ) / (β+α*ratio)
def radialFinish (ratio : Scalar) : Scalar := x "d3"+x "d0"*ratio
def radialResidual (depth : Nat) : Scalar := radialFinish <|
  (List.range depth).foldr (fun k r => radialStep (.integer (k+1)) r) 0

/-- Coupled mode equations with all Heun parameters instantiated at the same
    spin, frequency and angular eigenvalue. All residuals vanish at the
    truncated root. Depth and basis size are independent convergence controls. -/
def qnm220 (lmax depth : Nat) (b : Nat → Scalar) : Scalar × List Scalar :=
  let d := radialD
  let subst (s : String) : Scalar := match s with
    | "d0" => d[0]! | "d1" => d[1]! | "d2" => d[2]! | "d3" => d[3]! | "d4" => d[4]!
    | key => x key
  ((radialResidual depth).bind subst, angularResidual lmax (x "a"*x "omega") (x "angular") b)

/-- Positive-m basis of the qualified angular projection and its derivatives. -/
def sphericalModes : List (Nat × Nat) :=
  ((List.range 11).map (fun j => (j+2,2))) ++ [(2,1),(3,3),(4,3),(4,4)]

private def kernels : List (String × Scalar) := [
  ("cw_roemer_delay",roemerDelay),
  ("sidereal_clock",siderealClock), ("cw_delay_phase",delayPhase), ("sidereal_rate",siderealRate (x "t")),
  ("geodetic_x",geodeticVertex.1),("geodetic_y",geodeticVertex.2.1),("geodetic_z",geodeticVertex.2.2),
  ("antenna_plus",antenna.1),("antenna_cross",antenna.2),("angular_matrix",angularMatrix),
  ("angular_up",upperMoment (x "ell") (x "m")),("angular_diag",centerMoment (x "ell") (x "m")),
  ("mirror_plus",mirrorProjection.1),("mirror_cross",mirrorProjection.2),
  ("radial_step",radialStep (x "n") (x "ratio")), ("radial_finish",radialFinish (x "ratio"))] ++
  sphericalModes.map (fun (l,m) =>
    ("basis_" ++ toString l ++ toString m,sphericalBasis l m (x "theta") (x "phi"))) ++
  radialD.zipIdx.map (fun (d,k) => ("radial_d" ++ toString k,d))

def expressions : Lean.Json := Lean.Json.mkObj <| kernels.map fun (k,v) => (k,v.json)

def components : List (String × Lean.Name) := [
  ("cw.direct_h1.clock.v1",``siderealClock),("cw.direct_h1.site.v1",``h1Survey),
  ("cw.direct_h1.antenna.v1",``antenna),("kerr.direct220.qnm.v1",``qnm220),
  ("kerr.direct220.angular.v1",``angular220)]

end DetectorAuthority
