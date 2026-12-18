import XASStrainProof

/-! Closed-form derivatives of the XAS v1 carrier. The analytic product
rules used in its exported oracle are evaluated here over the reals. -/
namespace XASProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof PhenomPhysicalProof
open XASAuthority PhenomXASHMAuthority.XAS
attribute [local instance] PhenomProjectionProof.realScalar XASAuthority.ops
open scoped Topology
noncomputable section

set_option maxHeartbeats 2400000
set_option maxRecDepth 5000

/-- A logarithmic derivative certificate written without dividing by the
value, so a vanishing numerator also satisfies the product rule. -/
private def Scales (a : Jet ℝ) (r : ℝ) := a.slope = a.val * r

namespace Scales
variable {a b : Jet ℝ} {x y : ℝ}

private theorem self (ha : 0 < a.val) : Scales a (a.slope/a.val) := by
  unfold Scales
  field_simp

private theorem fixed (a : ℝ) : Scales (frozen a) 0 := by
  unfold Scales
  rw [Tracks.frozen_slope, mul_zero]

private theorem mul (ha : Scales a x) (hb : Scales b y) : Scales (a*b) (x+y) := by
  change a.slope*b.val+a.val*b.slope = a.val*b.val*(x+y)
  rw [ha,hb]; ring

private theorem div (ha : Scales a x) (hb : Scales b y) : Scales (a/b) (x-y) := by
  change (a.slope-a.val/b.val*b.slope)/b.val = a.val/b.val*(x-y)
  rw [ha,hb]
  by_cases h : b.val = 0
  · simp [h]
  field_simp

private theorem pow (ha : Scales a x) (r : Rat) (hp : 0 < a.val) :
    Scales (Scalar.powQ a r) ((r : ℝ)*x) := by
  change (r:ℝ)*a.val^((r-1:Rat):ℝ)*a.slope = a.val^(r:ℝ)*((r : ℝ)*x)
  rw [Rat.cast_sub,Rat.cast_one,Real.rpow_sub_one hp.ne',ha]
  field_simp

end Scales

theorem scale_slope (f m d e : Jet ℝ)
    (hf : 0 < f.val) (hm : 0 < m.val) (hd : 0 < d.val) (he : 0 < e.val) :
    (spaScale f m d e).slope = (spaScale f m d e).val *
      (e.slope/(2*e.val)+5*m.slope/(6*m.val)-7*f.slope/(6*f.val)-d.slope/d.val) := by
  let k := Scales.fixed
  have dist := ((((Scales.self hd).mul (k 1000000)).mul (k 648000)).mul (k 149597870700)).div
    ((k Real.pi).mul (k 299792458))
  have num := (((k 5).mul (Scales.self he)).div (k 24)).pow (1/2)
    (by change 0 < 5*e.val / 24; positivity)
  have top := num.mul ((Scales.self hm).pow (5/6) hm)
  have bottom := (((k Real.pi).pow (2/3) Real.pi_pos).mul ((Scales.self hf).pow (7/6) hf)).mul dist
  have fact := top.div bottom
  change Scales (spaScale f m d e) _
  convert fact using 1
  · rfl
  norm_num
  ring

abbrev Pair := (ℝ × ℝ) × (ℝ × ℝ)
def pack (z : Pair) (p : ℝ) : Strain ℝ := ⟨z.1.1,z.1.2,z.2.1,z.2.2,p⟩

private theorem product (x y : Jet ℝ) : (x*y).slope = x.slope*y.val+x.val*y.slope := rfl
private theorem quotient (x y : Jet ℝ) : (x/y).slope = (x.slope-x.val/y.val*y.slope)/y.val := rfl
private theorem plus (x y : Jet ℝ) : (x+y).slope = x.slope+y.slope := rfl
private theorem minus (x y : Jet ℝ) : (x-y).slope = x.slope-y.slope := rfl
private theorem negative (x : Jet ℝ) : (-x).slope = -x.slope := rfl
private theorem cos (x : Jet ℝ) : (Ops.cos x).slope = -Real.sin x.val*x.slope := rfl
private theorem sin (x : Jet ℝ) : (Ops.sin x).slope = Real.cos x.val*x.slope := rfl
private theorem vp (x y : Jet ℝ) : (x*y).val = x.val*y.val := rfl
private theorem vq (x y : Jet ℝ) : (x/y).val = x.val/y.val := rfl
private theorem va (x y : Jet ℝ) : (x+y).val = x.val+y.val := rfl
private theorem vs (x y : Jet ℝ) : (x-y).val = x.val-y.val := rfl
private theorem vn (x : Jet ℝ) : (-x).val = -x.val := rfl
private theorem vc (x : Jet ℝ) : (Ops.cos x).val = Real.cos x.val := rfl
private theorem vi (x : Jet ℝ) : (Ops.sin x).val = Real.sin x.val := rfl
private theorem val_num (n : Nat) : (q (n:Rat) : Jet ℝ).val = ((n:Rat):ℝ) := rfl
private theorem slope_num (n : Nat) : (q (n:Rat) : Jet ℝ).slope = 0 := Tracks.frozen_slope _
private theorem castQ (r : Rat) : (q r : ℝ) = (r : ℝ) := rfl
private theorem realCos (a : ℝ) : Ops.cos a = Real.cos a := rfl
private theorem realSin (a : ℝ) : Ops.sin a = Real.sin a := rfl

theorem polarization_slope (a ψ i : Jet ℝ) :
    strainTangent (strain a ψ i) =
      pack (polTangent a.val ψ.val i.val a.slope ψ.slope i.slope) ψ.slope := by
  simp only [strain, strainTangent, PhenomXASHMAuthority.XAS.polarizations, polTangent, project, scale,
    mul, add, timesI, cis, pack, Strain.mk.injEq]
  simp only [product, quotient, plus, negative, cos, sin, vp, vq, va, vn, vc, vi]
  simp only [realCos, realSin, OfNat.ofNat, val_num, slope_num]
  norm_num [castQ]
  constructor <;> ring_nf
  trivial

/-- Logarithmic derivative of the dimensional scale, chain rule for the
carrier gauge and derivative of the signed polarization projection. -/
def closed (f r m d e a ψ i shift tc : ℝ)
    (df dr dm dd de da dφ dref di dshift dtc dphic : ℝ) : Strain ℝ :=
  let n := spaScale f m d e
  let dA := n * ((de/(2*e)+5*dm/(6*m)-7*df/(6*f)-dd/d)*a + da)
  let dψ := dφ-dref + dshift*(f-r) + shift*(df-dr) + 2*Real.pi*(df*tc+f*dtc) - 2*dphic
  pack (polTangent (n*a) ψ i dA dψ di) dψ

private theorem phase_slope (a f shift tc phic : Jet ℝ) (ref : Option (Jet ℝ × Jet ℝ)) :
    let (p,r) := ref.getD (frozen 0,frozen 0)
    (PhenomXASHMAuthority.XAS.phaseAdapter a ref f shift tc phic).slope =
      a.slope-p.slope + shift.slope*(f.val-r.val) + shift.val*(f.slope-r.slope) +
        2*Real.pi*(f.slope*tc.val+f.val*tc.slope) - 2*phic.slope := by
  let p := ref.getD (frozen 0,frozen 0)
  change (a-p.1+shift*(f-p.2)+frozen 2*frozen Real.pi*f*tc-frozen 2*phic+
    frozen 3*frozen Real.pi/frozen 4).slope = _
  simp only [plus,minus,quotient,product,vp,vs,Tracks.frozen_slope]
  unfold p
  cases ref <;> simp [frozen] <;> ring

/-- The complete jet computes the closed derivative, including the slope
of the reference phase and of the dimensionful time shift. -/
theorem closed_tangent (s : Source (Jet ℝ)) (p : Fits (Jet ℝ)) (o : Observer (Jet ℝ))
    (hf : 0 < o.frequency.val) (hm : 0 < (mass s).val)
    (hd : 0 < o.distance.val) (he : 0 < s.coords.eta.val) :
    let u := mass s * o.frequency
    let a := shape s p u
    let (pr,r) := (reference s p o.referenceHz).getD (frozen 0,frozen 0)
    let shift := mass s * p .shift
    tangent s p o = closed o.frequency.val r.val (mass s).val o.distance.val s.coords.eta.val
      a.val (XASAuthority.phase s p o).val o.inclination.val shift.val o.tc.val
      o.frequency.slope r.slope (mass s).slope o.distance.slope s.coords.eta.slope
      a.slope (raw s p u).slope pr.slope o.inclination.slope shift.slope o.tc.slope o.phic.slope := by
  have unmask : masked o.frequency = false := by
    change (!decide ((0:ℝ) < o.frequency.val)) = false
    simp [hf]
  have norm : (spaScale o.frequency (mass s) o.distance s.coords.eta).val =
      spaScale o.frequency.val (mass s).val o.distance.val s.coords.eta.val := rfl
  dsimp only
  unfold tangent
  simp only [XASAuthority.waveform, unmask, Bool.false_eq_true, ↓reduceIte, polarization_slope]
  unfold XASAuthority.amplitude XASAuthority.phase closed
  rw [product,scale_slope _ _ _ _ hf hm hd he,vp,norm,phase_slope]
  rw [mul_assoc, ← mul_add]
  cases reference s p o.referenceHz <;> rfl

variable (f r m d e a ψ i shift tc : ℝ)

/-- Unit frequency seed at fixed intrinsic parameters, reference and observer. -/
theorem frequency_tangent (da dφ : ℝ) :
    closed f r m d e a ψ i shift tc 1 0 0 0 0 (m*da) (m*dφ) 0 0 0 0 0 =
      pack (frequencyTangent f m e d a da dφ shift tc ψ i) (m*dφ+shift+2*Real.pi*tc) := by
  let n := spaScale f m d e
  change _ = pack (polTangent (n*a) ψ i (n*(m*da-7*a/(6*f))) (m*dφ+shift+2*Real.pi*tc) 0)
    (m*dφ+shift+2*Real.pi*tc)
  dsimp only [closed,n]
  congr 2 <;> ring

/-- Common log-mass seed at fixed mass ratio and dimensionless fits. -/
theorem mass_tangent (da dφ dref : ℝ) (hm : 0 < m) :
    closed f r m d e a ψ i shift tc 0 0 m 0 0 (m*f*da) (m*f*dφ) (m*r*dref) 0 shift 0 0 =
      pack (massTangent f r m e d a da dφ dref shift ψ i).1
        (massTangent f r m e d a da dφ dref shift ψ i).2 := by
  let n := spaScale f m d e
  let dp := m*(f*dφ-r*dref)+shift*(f-r)
  change _ = pack (polTangent (n*a) ψ i (n*(5*a/6+m*f*da)) dp 0) dp
  dsimp only [closed,n,dp]
  congr 2 <;> field_simp <;> ring

/-- Intrinsic fit variations at fixed total mass. -/
theorem intrinsic_tangent (de da dφ dref ds : ℝ) :
    closed f r m d e a ψ i shift tc 0 0 0 0 de da dφ dref 0 ds 0 0 =
      pack (intrinsicTangent f r m e d a ψ i de da dφ dref ds).1
        (intrinsicTangent f r m e d a ψ i de da dφ dref ds).2 := by
  let n := spaScale f m d e
  let dp := dφ-dref+ds*(f-r)
  change _ = pack (polTangent (n*a) ψ i (n*(da+a*de/(2*e))) dp 0) dp
  dsimp only [closed,n,dp]
  congr 2 <;> ring

open PhenomXASHMAuthority (Extrinsic)

def observerSeed : Extrinsic → ℝ × ℝ × ℝ × ℝ
  | .distance => (1,0,0,0)
  | .time => (0,0,1,0)
  | .orbital => (0,0,0,1)
  | .inclination => (0,1,0,0)

/-- Distance, inclination, arrival time and orbital phase seeds. -/
theorem extrinsic_tangent (which : Extrinsic) :
    let (dd,di,dtc,dphic) := observerSeed which
    closed f r m d e a ψ i shift tc 0 0 0 dd 0 0 0 0 di 0 dtc dphic =
      pack (extrinsic which f d (spaScale f m d e*a) ψ i) (2*Real.pi*f*dtc-2*dphic) := by
  cases which <;> dsimp only [observerSeed,closed,extrinsic] <;>
    simp only [OfNat.ofNat,castQ,show (Ops.circle : ℝ) = Real.pi from rfl] <;>
    norm_num
  congr 2
  ring

end
end XASProof
