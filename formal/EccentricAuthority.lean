import WaveformExpression
namespace EccentricAuthority
open WaveformExpression
private def x := Scalar.input
private def v := x "v"
private def u := x "v0"
private def η := x "eta"
private def π := x "pi"

/-- Moore et al. 1605.00304v2, PDF pp. 31–32, Eq. (6.26). The second
    harmonic has a fixed eccentricity epoch v₀, and order is twice PN order.
    Each coefficient is a relative increment to the Newtonian O(e₀²) term. -/
def increment : Nat → Scalar
  | 0 => 1
  | 2 => (299076223/81976608+18766963*η/2927736)*v^2 + (2833/1008-197*η/36)*u^2
  | 3 => -2819123*π*v^3/282600+377*π*u^3/72
  | 4 => (16237683263/3330429696+24133060753*η/971375328+1562608261*η^2/69383952)*v^4 +
    (847282939759/82632420864-718901219*η/368894736-3697091711*η^2/105398496)*v^2*u^2 +
    (-1193251/3048192-66317*η/9072+18155*η^2/1296)*u^4
  | 5 => π*( -(2831492681/118395270+11552066831*η/270617760)*v^5 +
    (-7986575459/284860800+555367231*η/10173600)*v^3*u^2 +
    (112751736071/5902315776+7075145051*η/210796992)*v^2*u^3 +
    (764881/90720-949457*η/22680)*u^5)
  | 6 => let γ := x "gamma"
         let l2 := Scalar.log 2
         let l3 := Scalar.log 3
         let a := -43603153867072577087/132658535116800000 + 536803271*γ/19782000 +
           15722503703*π^2/325555200 + (299172861614477/689135247360-15075413*π^2/1446912)*η +
           3455209264991*η^2/41019955200 + 50612671711*η^3/878999040 +
           3843505163*l2/59346000-1121397129*l3/17584000+536803271* .log (16*v^2)/39564000
         let b := 46001356684079/3357073133568+253471410141755*η/5874877983744 -
           1693852244423*η^2/23313007872-307833827417*η^3/2497822272
         let d := -356873002170973/249880440692736-260399751935005*η/8924301453312+
           150484695827*η^2/35413894656+340714213265*η^3/3794345856
         let e := 26531900578691/168991764480-3317*γ/126+122833*π^2/10368+
           (9155185261/548674560-3977*π^2/1152)*η-5732473*η^2/1306368-3090307*η^3/139968+
           87419*l2/1890-26001*l3/560-3317* .log (16*u^2)/252
         a*v^6 + b*v^4*u^2 - 1062809371*π^2*v^3*u^3/20347200 + d*v^2*u^4 + e*u^6
  | _ => 0

def normalization : Scalar :=
  -2355*3*(x "e0")^2* .power (u/v) 19 3 /(1462*128*η*v^5)
def orders := [0,2,3,4,5,6]
def phase (order : Nat) : Scalar :=
  normalization*((orders.filter (· ≤ order)).map increment).foldl (·+·) 0

/-- The cumulative phase rows packed by the Taylor test exporter. -/
def phaseRows : List (String × Scalar) :=
  orders.map fun k => ("ecc_phase_" ++ toString k,phase k)

def phaseExpressions := Lean.Json.mkObj (phaseRows.map fun (key,expr) => (key,expr.json))

def expressions : Lean.Json := Lean.Json.mkObj <|
  ("ecc_normalization",normalization.json) ::
  orders.map (fun k => ("ecc_increment_" ++ toString k,(increment k).json))

def components : List (String × Lean.Name) := [("tf2.ecc.paper_phase.v1",``phase)]
end EccentricAuthority
